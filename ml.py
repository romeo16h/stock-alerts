"""النموذج المتقدم: أشجار متعزّزة عميقة (HistGradientBoosting) تتدرّب على كل الأسهم مع بعض.

- تتعلّم من كل الأسهم (مع رقم السهم كمؤشر) → بيانات أكثر بكثير.
- الأيام الأحدث لها وزن أكبر.
- مؤشرات على أكثر من إطار زمني (1د، 5د، 15د، يومي) + مدى الافتتاح + ضغط الشراء/البيع داخل الشمعة.
- 5 نماذج بأرقام عشوائية مختلفة تصوّت (متوسط).
- اختيار حجم الأشجار وعمقها تلقائيًا على أيام ما شافها، وضبط خاص لكل سهم.
- تصحيح الثقة (لو قال 70% يصدق تقريبًا 70%).
- صفقات الفريق وصفقات الكشف وزنها أكبر.
يتدرّب مرة باليوم في تشغيلة مستقلة (MODE=train) ويحفظ النماذج في كاش GitHub، والماسح يستخدمها.
"""
import json
import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

import learn

NY = ZoneInfo("America/New_York")
DIR = os.environ.get("ML_DIR", "models")
FILE = os.path.join(DIR, "ml.joblib")
POOL_EXTRA = ["AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "TSM", "MU"]
EXTRA_NAMES = ["حركته آخر ساعة", "اتجاه شموع 5 دقائق", "اتجاه شموع 15 دقيقة", "الاتجاه اليومي (آخر 5 أيام)",
               "بعده عن أعلى مدى الافتتاح", "بعده عن أدنى مدى الافتتاح", "وقت الجلسة", "يوم الأسبوع",
               "ضغط الشراء داخل الشموع", "مستوى السعر", "السهم نفسه"]
NAMES = learn.NAMES + EXTRA_NAMES
LABELS = ["up"] + [f"{k}{c}" for c in learn.TARGETS for k in ("hit", "stop")]
SEEDS_UP, SEEDS_TG = 5, 3
VAL_DAYS = 40
HALF_LIFE = 120  # أيام: وزن العيّنة ينقص للنص كل 120 يوم
GRID = [dict(max_leaf_nodes=15, min_samples_leaf=2000), dict(max_leaf_nodes=31, min_samples_leaf=1000),
        dict(max_leaf_nodes=63, min_samples_leaf=500), dict(max_leaf_nodes=127, min_samples_leaf=300),
        dict(max_leaf_nodes=255, min_samples_leaf=300), dict(max_leaf_nodes=511, min_samples_leaf=500)]

_M = {"obj": None, "mtime": None}


# ---------- المؤشرات الإضافية ----------
def _ema(a, n):
    out = np.empty_like(a)
    k = 2 / (n + 1)
    m = a[0]
    for i, v in enumerate(a):
        m = m + k * (v - m)
        out[i] = m
    return out


def extra(P, tid):
    """مصفوفة المؤشرات الإضافية لكل شمعة."""
    c, h, l, t, v = P["c"], P["h"], P["l"], P["t"], P["v"]
    n = len(c)
    E = np.zeros((n, len(EXTRA_NAMES)), np.float32)
    if n < 2:
        return E
    sh = lambda a, k: np.concatenate([np.full(k, a[0]), a[:-k]]) if k < n else np.full(n, a[0])
    E[:, 0] = np.clip((c / sh(c, 60) - 1) * 100, -5, 5)
    e45, e105, e135, e315 = _ema(c, 45), _ema(c, 105), _ema(c, 135), _ema(c, 315)
    E[:, 1] = np.clip((e45 / e105 - 1) * 100, -2, 2)
    E[:, 2] = np.clip((e135 / e315 - 1) * 100, -3, 3)
    days = np.array([x[:10] for x in t])
    hm = np.array([x[11:16] for x in t])
    # إغلاق كل يوم (آخر شمعة في الجلسة الرسمية)
    closes, order = {}, []
    for k in range(n):
        if "09:30" <= hm[k] < "16:00":
            if days[k] not in closes:
                order.append(days[k])
            closes[days[k]] = c[k]
    pos = {d: i for i, d in enumerate(order)}
    orh, orl = {}, {}
    for k in range(n):
        if "09:30" <= hm[k] < "09:45":
            orh[days[k]] = max(orh.get(days[k], -1e18), h[k])
            orl[days[k]] = min(orl.get(days[k], 1e18), l[k])
    for k in range(n):
        d = days[k]
        j = pos.get(d)
        if j is not None and j >= 5:
            prev = [closes[order[q]] for q in range(j - 5, j)]
            E[k, 3] = np.clip((prev[-1] / np.mean(prev) - 1) * 100, -10, 10)
        if hm[k] >= "09:45" and d in orh:
            E[k, 4] = np.clip((c[k] / orh[d] - 1) * 100, -5, 5)
            E[k, 5] = np.clip((c[k] / orl[d] - 1) * 100, -5, 5)
        mm = int(hm[k][:2]) * 60 + int(hm[k][3:5]) - 570
        E[k, 6] = np.clip(mm / 390, -1, 1.7)
        try:
            E[k, 7] = datetime.fromisoformat(d).weekday()
        except ValueError:
            pass
    rng = np.where(h - l > 0, h - l, np.nan)
    pr = np.nan_to_num((c - l) / rng - 0.5)
    vw = np.convolve(v, np.ones(5), "full")[:n]
    pv = np.convolve(pr * v, np.ones(5), "full")[:n]
    E[:, 8] = np.where(vw > 0, pv / np.maximum(vw, 1), 0)
    E[:, 9] = np.log10(np.maximum(c, 0.01))
    E[:, 10] = tid
    return E


def rows(P, Q, S, N, tid, ix):
    """مصفوفة كاملة للصفوف المطلوبة (المؤشرات الأساسية + الإضافية)."""
    qi, si = learn._q_index(Q), learn._q_index(S)
    E = extra(P, tid)
    X = []
    for i in ix:
        b = learn.feats(P, i, Q, qi, S, si, N)
        X.append((b if b is not None else [0.0] * len(learn.NAMES)) + E[i].tolist())
    return np.array(X, np.float32)


# ---------- التدريب ----------
def _clf(params, seed, iters):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cat = np.zeros(len(NAMES), bool)
    cat[-1] = True
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=iters, l2_regularization=1.0, max_bins=255,
                                          early_stopping=False, random_state=seed, categorical_features=cat,
                                          warm_start=True, **params)


def _ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_es(Xtr, ytr, wtr, Xva, yva, params, seed, step=20, max_it=2000, patience=4):
    """يزيد الأشجار 20 بـ 20 ويوقّف لما تبطّل الدقة تتحسّن على أيام ما شافها."""
    m = _clf(params, seed, step)
    best, best_it, bad, it = 1e9, step, 0, 0
    while it < max_it:
        it += step
        m.set_params(max_iter=it)
        m.fit(Xtr, ytr, sample_weight=wtr)
        ll = _ll(yva, m.predict_proba(Xva)[:, 1])
        if ll < best - 1e-5:
            best, best_it, bad = ll, it, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return m, best_it, best


def _acc(y, p):
    c = (p >= 0.58) | (p <= 0.42)
    if c.sum() < 20:
        return None
    return {"hit": round(100 * float(((p[c] >= 0.5) == (y[c] == 1)).mean())), "n": int(c.sum()), "base": round(100 * float(y.mean()))}


def _auc(y, p):
    try:
        from sklearn.metrics import roc_auc_score
        return round(float(roc_auc_score(y, p)), 3) if 0 < y.mean() < 1 else None
    except Exception:
        return None


def _iso(y, p):
    from sklearn.isotonic import IsotonicRegression
    r = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
    r.fit(p, y)
    return r


def build(series, ctx, team_pts, log, cap=25000):
    """series: {t: (P, N)} · ctx: {"QQQ": P, "SOXX": P} · team_pts: {t: [NY time 'YYYY-MM-DD HH:MM']}"""
    X, Y, D, W, T = [], {k: [] for k in LABELS}, [], [], []
    tids = {}
    today = datetime.now(NY).date()
    for t, (P, N) in series.items():
        tid = tids.setdefault(t, len(tids))
        Q, S = ctx.get("QQQ") if t != "QQQ" else None, ctx.get("SOXX") if t != "SOXX" else None
        _, y_up, d, ix = learn.dataset(P, Q, 5, S, N, want_ix=True, cap=cap)
        if len(ix) < 200:
            continue
        # نقاط دخول الفريق/الكشف: نضيفها بوزن أكبر
        pos = {tt: i for i, tt in enumerate(P["t"])}
        extra_ix = [pos[x] for x in team_pts.get(t, []) if x in pos and pos[x] + learn.H < len(P["t"]) and pos[x] >= 21]
        ix_all = list(ix) + extra_ix
        Xt = rows(P, Q, S, N, tid, ix_all)
        c = P["c"]
        up = np.array([1.0 if c[i + learn.H] > c[i] else 0.0 for i in ix_all])
        Y["up"].append(up)
        for ct in learn.TARGETS:
            hit, stp = learn._labels(P, ix_all, ct)
            Y[f"hit{ct}"].append(hit)
            Y[f"stop{ct}"].append(stp)
        dd = [P["t"][i][:10] for i in ix_all]
        age = np.array([(today - datetime.fromisoformat(x).date()).days for x in dd], float)
        w = 0.5 ** (age / HALF_LIFE)
        w[len(ix):] *= 5.0
        X.append(Xt)
        D += dd
        W.append(w)
        T += [t] * len(ix_all)
        log(f"🧠 {t}: {len(ix)} حالة من الأرشيف + {len(extra_ix)} من صفقاتكم · {len(set(dd))} يوم")
    if not X:
        return None
    return {"X": np.vstack(X), "Y": {k: np.concatenate(v) for k, v in Y.items()}, "D": np.array(D), "W": np.concatenate(W),
            "T": np.array(T), "tids": tids}


def train(series, ctx, team_pts, log, watched=(), old_cmp=None):
    t0 = time.time()
    B = build(series, ctx, team_pts, log)
    if B is None:
        log("🧠 ما فيه بيانات كفاية للتدريب")
        return None
    X, Y, D, W, T = B["X"], B["Y"], B["D"], B["W"], B["T"]
    days = sorted(set(D))
    cut = days[-VAL_DAYS] if len(days) > VAL_DAYS + 20 else days[int(len(days) * 0.8)]
    tr, va = D < cut, D >= cut
    log(f"🧠 المجموع {len(D):,} حالة من {len(B['tids'])} سهم · تدريب لين {cut} · اختبار {va.sum():,} حالة")
    # 1) لكل سؤال: نجرّب أحجام وأعماق مختلفة للأشجار ونختار اللي أدق على أيام ما شافها
    P_BEST = {}
    for lab in LABELS:
        y = Y[lab]
        if not (0.002 < y.mean() < 0.998):
            continue
        best = None
        for g in GRID:
            _, it, ll = fit_es(X[tr], y[tr], W[tr], X[va], y[va], g, 1)
            if best is None or ll < best[2]:
                best = (g, it, ll)
        P_BEST[lab] = best[0]
        log(f"🌳 {lab}: أفضل حجم {best[0]['max_leaf_nodes']} ورقة · {best[1]} شجرة · خطأ {best[2]:.4f} (العشوائي {_ll(y[va], np.full(va.sum(), y[tr].mean())):.4f}) ({time.time() - t0:.0f}ث)")
    params = P_BEST.get("up") or GRID[1]
    models, cals, metrics = {}, {}, {"labels": {}, "tickers": {}}
    for lab in LABELS:
        seeds = SEEDS_UP if lab == "up" else SEEDS_TG
        y = Y[lab]
        if not (0.002 < y.mean() < 0.998):
            continue
        pv, its = [], []
        pl = P_BEST.get(lab, params)
        for sd in range(seeds):
            m, it, _ = fit_es(X[tr], y[tr], W[tr], X[va], y[va], pl, 11 + sd)
            pv.append(m.predict_proba(X[va])[:, 1])
            its.append(it)
        p = np.mean(pv, 0)
        cal = _iso(y[va], p)
        pc = cal.predict(p)
        metrics["labels"][lab] = {"acc": _acc(y[va], pc), "auc": _auc(y[va], p), "trees": int(np.mean(its)), "leaves": pl["max_leaf_nodes"],
                                  "base": round(100 * float(y[va].mean()))}
        if lab == "up":
            for t in sorted(set(T[va])):
                k = T[va] == t
                metrics["tickers"][t] = {"acc": _acc(y[va][k], pc[k]), "auc": _auc(y[va][k], p[k]), "n": int(k.sum())}
        # النماذج النهائية: نفس عدد الأشجار، على كل البيانات (عشان آخر الأيام تدخل)
        fin = []
        for sd, it in zip(range(seeds), its):
            m = _clf(pl, 11 + sd, int(it * 1.1))
            m.fit(X, y, sample_weight=W)
            fin.append(m)
        models[lab], cals[lab] = fin, cal
        log(f"🧠 {lab}: {seeds} نماذج × ~{int(np.mean(its))} شجرة · دقة {metrics['labels'][lab]['acc']} · AUC {metrics['labels'][lab]['auc']} ({time.time() - t0:.0f}ث)")
    # 2) ضبط خاص لكل سهم: نموذج للسهم لحاله لو طلع أدق من النموذج العام عليه
    per = {}
    for t in watched:
        k_tr, k_va = tr & (T == t), va & (T == t)
        if k_tr.sum() < 2000 or k_va.sum() < 300 or "up" not in models:
            continue
        m, it, ll_own = fit_es(X[k_tr], Y["up"][k_tr], W[k_tr], X[k_va], Y["up"][k_va], params, 5)
        p_pool = np.mean([mm.predict_proba(X[k_va])[:, 1] for mm in models["up"]], 0)
        ll_pool = _ll(Y["up"][k_va], p_pool)
        own = ll_own < ll_pool - 0.002
        metrics["tickers"].setdefault(t, {})["own"] = own
        if own:
            k = T == t
            mf = _clf(params, 5, int(it * 1.1))
            mf.fit(X[k], Y["up"][k], sample_weight=W[k])
            per[t] = (mf, _iso(Y["up"][k_va], m.predict_proba(X[k_va])[:, 1]))
        log(f"🎯 {t}: {'نموذج خاص له أدق' if own else 'النموذج العام أدق'} ({ll_own:.4f} مقابل {ll_pool:.4f})")
    # 3) المقارنة مع النموذج القديم على نفس الأيام
    if old_cmp:
        metrics["old"] = old_cmp(cut)
        for t, a in metrics["old"].items():
            log(f"⚖️ {t}: القديم {a} ← الجديد {(metrics['tickers'].get(t) or {}).get('acc')}")
    # 4) أهم المؤشرات (نخربط كل مؤشر ونشوف كم تنزل الدقة)
    top = []
    if "up" in models:
        rs = np.random.default_rng(3)
        sub = np.where(va)[0]
        sub = rs.choice(sub, min(20000, len(sub)), replace=False)
        Xs, ys = X[sub], Y["up"][sub]
        base = _auc(ys, np.mean([m.predict_proba(Xs)[:, 1] for m in models["up"][:2]], 0)) or 0.5
        for k in range(X.shape[1]):
            Xp = Xs.copy()
            Xp[:, k] = rs.permutation(Xp[:, k])
            a = _auc(ys, np.mean([m.predict_proba(Xp)[:, 1] for m in models["up"][:2]], 0)) or 0.5
            top.append((NAMES[k], round(base - a, 4)))
        top.sort(key=lambda z: -z[1])
    med = np.median(X, 0).astype(np.float32)
    meta = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": int(len(D)), "days": len(days),
            "tids": B["tids"], "params": params, "params_by": P_BEST, "cut": cut, "top": top[:8], "med": med.tolist(), "names": NAMES}
    obj = {"models": models, "cals": cals, "per": per, "meta": meta, "metrics": metrics}
    import joblib
    os.makedirs(DIR, exist_ok=True)
    joblib.dump(obj, FILE, compress=3)
    json.dump({"meta": {k: v for k, v in meta.items() if k != "med"}, "metrics": metrics}, open(os.path.join(DIR, "metrics.json"), "w"), ensure_ascii=False)
    log(f"✅ خلص التدريب في {(time.time() - t0) / 60:.1f} دقيقة · حجم الملف {os.path.getsize(FILE) / 1e6:.1f}MB")
    return obj


# ---------- الاستخدام في الماسح ----------
def load():
    if not os.path.exists(FILE):
        return None
    mt = os.path.getmtime(FILE)
    if _M["obj"] is None or _M["mtime"] != mt:
        try:
            import joblib
            _M["obj"], _M["mtime"] = joblib.load(FILE), mt
        except Exception:
            _M["obj"] = None
    return _M["obj"]


def ready():
    return load() is not None


def metrics():
    o = load()
    return (o or {}).get("metrics"), (o or {}).get("meta")


def _ens(o, lab, X, t=None):
    if lab == "up" and t in o["per"]:
        m, cal = o["per"][t]
        return cal.predict(m.predict_proba(X)[:, 1])
    ms = o["models"].get(lab)
    if not ms:
        return None
    p = np.mean([m.predict_proba(X)[:, 1] for m in ms], 0)
    return o["cals"][lab].predict(p)


def predict(t, P, Q=None, S=None, N=None):
    o = load()
    if not o or len(P["c"]) < 40:
        return None
    tid = o["meta"]["tids"].get(t)
    if tid is None:
        tid = len(o["meta"]["tids"])  # سهم جديد: النموذج العام بدون خصوصية السهم
    i = len(P["c"]) - 1
    X = rows(P, Q, S, N, tid, [i])
    # المؤشرات اللي دفعت التوقع: نرجّع كل مؤشر للمعتاد ونشوف الفرق
    med = np.array(o["meta"]["med"], np.float32)
    Z = np.repeat(X, X.shape[1] + 1, 0)
    for k in range(X.shape[1] - 1):
        Z[k + 1, k] = med[k]
    pu = _ens(o, "up", Z, t)
    if pu is None:
        return None
    p0 = float(pu[0])
    dif = p0 - pu[1:-1]
    order = np.argsort(-np.abs(dif))[:4]
    drv = [[NAMES[k], "ok" if dif[k] > 0 else "no"] for k in order if abs(dif[k]) > 0.01]
    mt = o["metrics"]
    acc_t = (mt.get("tickers", {}).get(t) or {}).get("acc") or (mt["labels"].get("up") or {}).get("acc")
    price = float(P["c"][-1])
    rows_ = []
    stop_c = price * learn.STOP_PCT
    for ct in learn.TARGETS:
        ph, ps = _ens(o, f"hit{ct}", X), _ens(o, f"stop{ct}", X)
        if ph is None or ps is None:
            continue
        ph, ps = float(ph[0]), float(ps[0])
        rows_.append({"c": ct, "p": round(100 * ph), "s": round(100 * ps), "ev": round(ph * ct - ps * stop_c, 1),
                      "acc": ((mt["labels"].get(f"hit{ct}") or {}).get("acc") or {}).get("hit")})
    tg = None
    if rows_:
        b = max(rows_, key=lambda r: r["ev"])
        tg = {"rows": rows_, "best": b["c"] if b["ev"] > 0 else None, "px": round(price, 2),
              "sell": round(price + b["c"] / 100, 2), "stop": round(price * (1 - learn.STOP_PCT / 100), 2)}
    top = [[nm, round(v * 100, 2)] for nm, v in o["meta"]["top"][:5]]
    return {"p": round(100 * p0), "drivers": drv, "acc": acc_t, "n": o["meta"]["n"], "days": o["meta"]["days"], "top": top,
            "tg": tg, "kind": "ml", "trained": o["meta"]["at"], "own": t in o["per"]}
