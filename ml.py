"""النموذج المتقدم (v117): قياس نظيف أولًا، ثم نموذج ثلاثي النتائج.

- سؤالان: اتجاه 30د (ثنائي) و«الهدف قبل الوقف» لكل هدف ATR (ثلاثي:
  هدف أول / وقف أول / ولا واحد، احتمالاتها مجموعها 1).
- قياس نظيف: walk-forward بثلاث نوافذ متدحرجة + آخر 20 يوم محجوبة للقياس
  النهائي فقط. الضبط (حجم الأشجار/الإيقاف المبكر) على جزء «ضبط» والمعايرة
  عليه، ولا يلمس أيٌّ منهما نوافذ القياس ولا المحجوب.
- النموذج المنشور: إعادة تدريب على كل البيانات بنفس الوصفة المقاسة بالضبط
  (نفس الحجم وعدد الأشجار الوسيط من النوافذ) — لا أشجار إضافية غير مختبرة.
  المقاييس المعروضة هي مقاييس الوصفة على بيانات لم تدخل ضبطها.
- صفقات الفريق: بدون تكرار، وزن ×3، ونقاط فترة القياس لا تدخل التدريب.
- القيمة المتوقعة بعد سبريد/انزلاق تقديري (ML_COST_PCT / ML_COST_CENTS).
يتدرّب مرة باليوم (MODE=train) ويحفظ النماذج في كاش GitHub والمقاييس النظيفة
في ml_metrics.json، والماسح يستخدمها. صدقًا: إشارة الاتجاه قصير المدى ضعيفة
بطبيعتها؛ الهدف قياس صادق وتحسين تدريجي، لا دقة سحرية.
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
LABELS = ["up"] + [f"tg{j}" for j in range(len(learn.TARGET_ATR))]  # tg = ثلاثي هدف/وقف/ولا واحد
SEEDS_UP, SEEDS_TG = 5, 3
VAL_DAYS = 40
HOLDOUT_DAYS = 20   # آخر أيام محجوبة للقياس النهائي فقط
WF_FOLDS, WF_VAL_DAYS, TUNE_DAYS = 3, 20, 15
TEAM_WEIGHT = 3.0
COST_PCT = float(os.environ.get("ML_COST_PCT") or learn.COST_PCT)
COST_CENTS = float(os.environ.get("ML_COST_CENTS") or learn.COST_CENTS)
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
    """يزيد الأشجار 20 بـ 20 ويوقّف لما يبطّل log loss يتحسّن على جزء الضبط (ثنائي أو ثلاثي)."""
    classes = sorted(set(np.asarray(ytr).tolist()) | set(np.asarray(yva).tolist()))
    m = _clf(params, seed, step)
    best, best_it, bad, it = 1e9, step, 0, 0
    while it < max_it:
        it += step
        m.set_params(max_iter=it)
        m.fit(Xtr, ytr, sample_weight=wtr)
        ll = logloss(np.searchsorted(classes, yva), _proba(m, Xva, classes))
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


# ---------- تقسيم زمني نظيف ومقاييس (قابلة للاختبار بدون sklearn) ----------
def split_days(days):
    """يرجع (نوافذ walk-forward, بداية المحجوب). كل نافذة: (بداية الضبط, بداية القياس, نهاية القياس)
    والتدريب قبل بداية الضبط، فلا تسريب من المستقبل لأي مرحلة."""
    days = sorted(days)
    if len(days) < 60:
        cut = days[int(len(days) * 0.8)] if days else None
        return [], cut
    hold = days[-HOLDOUT_DAYS]
    pre = [d for d in days if d < hold]
    folds = []
    for f in range(WF_FOLDS):
        val_end_i = len(pre) - f * WF_VAL_DAYS
        val_start_i = val_end_i - WF_VAL_DAYS
        tune_start_i = val_start_i - TUNE_DAYS
        if tune_start_i < 30:
            break
        folds.append((pre[tune_start_i], pre[val_start_i],
                      pre[val_end_i] if val_end_i < len(pre) else hold))
    return list(reversed(folds)), hold


def dedup_team(ix, team_ix):
    """يدمج نقاط الفريق مع عينة التدريب بدون تكرار؛ يرجع (كل النقاط, قناع نقاط الفريق)."""
    team_set = set(team_ix)
    all_ix = list(dict.fromkeys(list(ix) + [i for i in team_ix if i not in set(ix)]))
    return all_ix, np.array([i in team_set for i in all_ix])


def logloss(y, P):
    P = np.clip(np.asarray(P, float), 1e-9, 1)
    P = P / P.sum(1, keepdims=True)
    return round(float(-np.log(P[np.arange(len(y)), np.asarray(y)]).mean()), 4)


def brier(y, P):
    P = np.asarray(P, float)
    Y = np.eye(P.shape[1])[np.asarray(y)]
    return round(float(((P - Y) ** 2).sum(1).mean()), 4)


def calibration_bins(y_bin, p, bins=5):
    """متوسط الاحتمال المتوقع مقابل نسبة الحدوث الفعلية في كل شريحة."""
    out = []
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (p >= lo) & (p < lo + 1 / bins) if lo < 1 - 1 / bins else (p >= lo)
        if m.sum() >= 30:
            out.append({"p": round(float(p[m].mean()), 3), "actual": round(float(y_bin[m].mean()), 3),
                        "n": int(m.sum())})
    return out


def apply_temperature(P, temp):
    P = np.clip(np.asarray(P, float), 1e-9, 1)
    z = np.log(P) / max(temp, 0.05)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_temperature(y, P):
    best = min((logloss(y, apply_temperature(P, t)), t) for t in (0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5))
    return best[1]


def _proba(m, X, classes):
    """احتمالات بترتيب classes حتى لو غاب صنف من التدريب."""
    raw = m.predict_proba(X)
    if raw.ndim == 1:
        raw = np.stack([1 - raw, raw], 1)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(m.classes_):
        if c in classes:
            out[:, classes.index(c)] = raw[:, j]
    tot = out.sum(1, keepdims=True)
    return np.where(tot > 0, out / np.maximum(tot, 1e-9), 1.0 / len(classes))


def build(series, ctx, team_pts, log, cap=25000):
    """series: {t: (P, N)} · ctx: {"QQQ": P, "SOXX": P} · team_pts: {t: [NY time]}"""
    X, Y, D, W, T = [], {k: [] for k in LABELS}, [], [], []
    tids = {}
    today = datetime.now(NY).date()
    for t, (P, N) in series.items():
        tid = tids.setdefault(t, len(tids))
        Q, S = ctx.get("QQQ") if t != "QQQ" else None, ctx.get("SOXX") if t != "SOXX" else None
        _, y_up, d, ix = learn.dataset(P, Q, 5, S, N, want_ix=True, cap=cap)
        if len(ix) < 200:
            continue
        pos = {tt: i for i, tt in enumerate(P["t"])}
        team_ix = [pos[x] for x in team_pts.get(t, []) if x in pos and pos[x] + learn.H < len(P["t"]) and pos[x] >= 21]
        ix_all, is_team = dedup_team(ix, team_ix)   # بلا تكرار: نقطة الفريق صف واحد بوزن أعلى
        Xt = rows(P, Q, S, N, tid, ix_all)
        c = P["c"]
        Y["up"].append(np.array([1.0 if c[i + learn.H] > c[i] else 0.0 for i in ix_all]))
        for j, k in enumerate(learn.TARGET_ATR):
            Y[f"tg{j}"].append(learn.outcome_atr(P, ix_all, k).astype(float))
        dd = [P["t"][i][:10] for i in ix_all]
        age = np.array([(today - datetime.fromisoformat(x).date()).days for x in dd], float)
        w = 0.5 ** (age / HALF_LIFE) * np.where(is_team, TEAM_WEIGHT, 1.0)
        X.append(Xt)
        D += dd
        W.append(w)
        T += [t] * len(ix_all)
        log(f"🧠 {t}: {len(ix)} حالة من الأرشيف + {int(is_team.sum())} من صفقاتكم (بدون تكرار) · {len(set(dd))} يوم")
    if not X:
        return None
    return {"X": np.vstack(X), "Y": {k: np.concatenate(v) for k, v in Y.items()}, "D": np.array(D), "W": np.concatenate(W),
            "T": np.array(T), "tids": tids}


def _classes(lab):
    return [0.0, 1.0] if lab == "up" else [0.0, 1.0, 2.0]  # ثلاثي: ولا واحد/هدف/وقف


def _fit_ens(X, y, w, params, seeds, iters):
    out = []
    for sd, it in zip(range(seeds), iters):
        m = _clf(params, 11 + sd, int(it))
        m.fit(X, y, sample_weight=w)
        out.append(m)
    return out


def _ens_proba(models, X, classes):
    return np.mean([_proba(m, X, classes) for m in models], 0)


def _calibrate(lab, y_tune, P_tune):
    """معايرة على جزء الضبط فقط: isotonic للاتجاه، حرارة للثلاثي."""
    if lab == "up":
        return _iso(y_tune, P_tune[:, 1])
    return fit_temperature(np.searchsorted(_classes(lab), y_tune), P_tune)


def _apply_cal(lab, cal, P):
    if lab == "up":
        p1 = cal.predict(P[:, 1])
        return np.stack([1 - p1, p1], 1)
    return apply_temperature(P, cal)


def _label_metrics(lab, y, P):
    """مقاييس نظيفة على فترة قياس لم تدخل الضبط/المعايرة."""
    classes = _classes(lab)
    yi = np.searchsorted(classes, y)
    out = {"n": int(len(y)), "logloss": logloss(yi, P), "brier": brier(yi, P),
           "acc_all": round(100 * float((P.argmax(1) == yi).mean()))}
    if lab == "up":
        out["auc"] = _auc(y, P[:, 1])
        out["acc"] = _acc(y, P[:, 1])
        out["base"] = round(100 * float(y.mean()))
        out["calibration"] = calibration_bins(y, P[:, 1])
    else:
        out["base"] = [round(100 * float((y == c).mean())) for c in classes]
        out["calibration"] = calibration_bins((y == 1).astype(float), P[:, 1])
    return out


def train(series, ctx, team_pts, log, watched=(), old_cmp=None):
    t0 = time.time()
    B = build(series, ctx, team_pts, log)
    if B is None:
        log("🧠 ما فيه بيانات كفاية للتدريب")
        return None
    X, Y, D, W, T = B["X"], B["Y"], B["D"], B["W"], B["T"]
    days = sorted(set(D))
    folds, hold = split_days(days)
    if not folds:  # بيانات قليلة: نافذة واحدة محافظة
        cut = hold or days[int(len(days) * 0.8)]
        folds = [(days[int(len(days) * 0.6)], cut, days[-1])]
        hold = None
    log(f"🧠 المجموع {len(D):,} حالة من {len(B['tids'])} سهم · {len(folds)} نوافذ walk-forward"
        + (f" · محجوب للقياس من {hold}" if hold else ""))
    models, cals, metrics = {}, {}, {"labels": {}, "tickers": {}, "clean": {"folds": [], "holdout": {}, "holdout_from": hold}}
    P_BEST, fold_iters = {}, {}
    # 1) اختيار الحجم على جزء ضبط النافذة الأولى فقط
    tune0, val0, _ = folds[0]
    fit0, tu0 = D < tune0, (D >= tune0) & (D < val0)
    for lab in LABELS:
        y = Y[lab]
        if len(set(y[fit0].tolist())) < 2:
            continue
        best = None
        for g in GRID:
            _, it, ll = fit_es(X[fit0], y[fit0], W[fit0], X[tu0], y[tu0], g, 1)
            if best is None or ll < best[2]:
                best = (g, it, ll)
        P_BEST[lab] = best[0]
        log(f"🌳 {lab}: أفضل حجم {best[0]['max_leaf_nodes']} ورقة (ضبط {tune0}→{val0})")
    params = P_BEST.get("up") or GRID[1]
    # 2) walk-forward: تدريب قبل الضبط، معايرة على الضبط، قياس على النافذة
    fold_pred = {lab: [] for lab in LABELS}
    for fi, (tune_from, val_from, val_to) in enumerate(folds):
        fit_m = D < tune_from
        tu_m = (D >= tune_from) & (D < val_from)
        va_m = (D >= val_from) & (D < val_to) if val_to else D >= val_from
        fold_rec = {"tune_from": tune_from, "val_from": val_from, "val_to": val_to, "labels": {}}
        for lab in LABELS:
            if lab not in P_BEST:
                continue
            y, classes = Y[lab], _classes(lab)
            seeds = 2
            its, tune_ps, val_ps = [], [], []
            for sd in range(seeds):
                m, it, _ = fit_es(X[fit_m], y[fit_m], W[fit_m], X[tu_m], y[tu_m], P_BEST[lab], 11 + sd)
                # إعادة تدريب على (تدريب+ضبط) بنفس عدد الأشجار، معايرة من تنبؤات الضبط
                tune_ps.append(_proba(m, X[tu_m], classes))
                m2 = _clf(P_BEST[lab], 11 + sd, int(it))
                m2.fit(X[fit_m | tu_m], y[fit_m | tu_m], sample_weight=W[fit_m | tu_m])
                val_ps.append(_proba(m2, X[va_m], classes))
                its.append(it)
            fold_iters.setdefault(lab, []).append(int(np.median(its)))
            cal = _calibrate(lab, y[tu_m], np.mean(tune_ps, 0))
            Pv = _apply_cal(lab, cal, np.mean(val_ps, 0))
            fold_rec["labels"][lab] = _label_metrics(lab, y[va_m], Pv)
            fold_pred[lab].append((va_m, Pv, cal))
        metrics["clean"]["folds"].append(fold_rec)
        up_m = fold_rec["labels"].get("up") or {}
        log(f"📏 نافذة {fi + 1}: قياس {val_from}→{val_to} · اتجاه AUC {up_m.get('auc')} · logloss {up_m.get('logloss')}")
    # 3) قياس المحجوب بنفس الوصفة (تدريب قبل المحجوب فقط) — مرة واحدة
    if hold:
        pre = D < hold
        tune_from = folds[-1][0]
        for lab in LABELS:
            if lab not in P_BEST:
                continue
            y, classes = Y[lab], _classes(lab)
            it = int(np.median(fold_iters.get(lab) or [200]))
            seeds = SEEDS_UP if lab == "up" else SEEDS_TG
            ens = _fit_ens(X[pre], y[pre], W[pre], P_BEST[lab], seeds, [it] * seeds)
            cal = fold_pred[lab][-1][2] if fold_pred[lab] else _calibrate(lab, y[pre], _ens_proba(ens, X[pre], classes))
            P_h = _apply_cal(lab, cal, _ens_proba(ens, X[~pre], classes))
            metrics["clean"]["holdout"][lab] = _label_metrics(lab, y[~pre], P_h)
            metrics["labels"][lab] = {**metrics["clean"]["holdout"][lab], "trees": it,
                                      "leaves": P_BEST[lab]["max_leaf_nodes"], "clean": True}
            if lab == "up":
                for t in sorted(set(T[~pre])):
                    k = T[~pre] == t
                    if k.sum() >= 100:
                        metrics["tickers"][t] = {"acc": _acc(y[~pre][k], P_h[k, 1]),
                                                 "auc": _auc(y[~pre][k], P_h[k, 1]), "n": int(k.sum())}
        log(f"🔒 المحجوب من {hold}: اتجاه AUC {(metrics['clean']['holdout'].get('up') or {}).get('auc')}")
    # 4) النموذج المنشور: كل البيانات، نفس الحجم وعدد الأشجار الوسيط، معايرة آخر نافذة
    for lab in LABELS:
        if lab not in P_BEST:
            continue
        y = Y[lab]
        it = int(np.median(fold_iters.get(lab) or [200]))
        seeds = SEEDS_UP if lab == "up" else SEEDS_TG
        models[lab] = _fit_ens(X, y, W, P_BEST[lab], seeds, [it] * seeds)
        cals[lab] = fold_pred[lab][-1][2] if fold_pred[lab] else _calibrate(lab, y, _ens_proba(models[lab], X, _classes(lab)))
        if lab not in metrics["labels"]:
            last = metrics["clean"]["folds"][-1]["labels"].get(lab) or {}
            metrics["labels"][lab] = {**last, "trees": it, "leaves": P_BEST[lab]["max_leaf_nodes"], "clean": True}
        log(f"🧠 {lab}: {seeds} نماذج × {it} شجرة (وصفة مقاسة نظيفًا)")
    # 5) نموذج خاص لكل سهم: الاختيار بمقارنة log loss على نوافذ القياس فقط
    per = {}
    for t in watched:
        if "up" not in models or not fold_pred["up"]:
            continue
        own_ll, pool_ll, own_its = [], [], []
        for (tune_from, val_from, val_to), (va_m, Pv, _cal) in zip(folds, fold_pred["up"]):
            k_fit = (D < val_from) & (T == t)
            k_va = va_m & (T == t)
            if k_fit.sum() < 2000 or k_va.sum() < 300:
                continue
            tu_from = tune_from
            k_tr, k_tu = (D < tu_from) & (T == t), (D >= tu_from) & (D < val_from) & (T == t)
            if k_tr.sum() < 1000 or k_tu.sum() < 100:
                continue
            m, it, _ = fit_es(X[k_tr], Y["up"][k_tr], W[k_tr], X[k_tu], Y["up"][k_tu], params, 5)
            cal_o = _iso(Y["up"][k_tu], _proba(m, X[k_tu], [0.0, 1.0])[:, 1])
            m2 = _clf(params, 5, int(it))
            m2.fit(X[k_fit], Y["up"][k_fit], sample_weight=W[k_fit])
            p_o = cal_o.predict(_proba(m2, X[k_va], [0.0, 1.0])[:, 1])
            own_ll.append(_ll(Y["up"][k_va], p_o))
            pool_ll.append(_ll(Y["up"][k_va], Pv[T[va_m] == t, 1]))
            own_its.append(it)
        if not own_ll:
            continue
        own = float(np.mean(own_ll)) < float(np.mean(pool_ll)) - 0.002
        metrics["tickers"].setdefault(t, {})["own"] = own
        if own:
            k = T == t
            mf = _clf(params, 5, int(np.median(own_its)))
            mf.fit(X[k], Y["up"][k], sample_weight=W[k])
            # معايرة من آخر جزء ضبط زمنيًا للسهم
            tune_from = folds[-1][0]
            k_tu = (D >= tune_from) & (D < folds[-1][1]) & (T == t)
            per[t] = (mf, _iso(Y["up"][k_tu], _proba(mf, X[k_tu], [0.0, 1.0])[:, 1]) if k_tu.sum() > 50 else cals["up"])
        log(f"🎯 {t}: {'نموذج خاص له أدق' if own else 'النموذج العام أدق'} على نوافذ القياس")
    if old_cmp and hold:
        metrics["old"] = old_cmp(hold)
    # 6) أهم المؤشرات على آخر نافذة قياس (لا على المحجوب)
    top = []
    if "up" in models and fold_pred["up"]:
        va_m, Pv, _ = fold_pred["up"][-1]
        rs = np.random.default_rng(3)
        sub = np.where(va_m)[0]
        sub = rs.choice(sub, min(20000, len(sub)), replace=False)
        Xs, ys = X[sub], Y["up"][sub]
        base = _auc(ys, np.mean([_proba(m, Xs, [0.0, 1.0])[:, 1] for m in models["up"][:2]], 0)) or 0.5
        for k in range(X.shape[1]):
            Xp = Xs.copy()
            Xp[:, k] = rs.permutation(Xp[:, k])
            a = _auc(ys, np.mean([_proba(m, Xp, [0.0, 1.0])[:, 1] for m in models["up"][:2]], 0)) or 0.5
            top.append((NAMES[k], round(base - a, 4)))
        top.sort(key=lambda z: -z[1])
    med = np.median(X, 0).astype(np.float32)
    meta = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": int(len(D)), "days": len(days),
            "tids": B["tids"], "params": params, "params_by": P_BEST, "cut": hold, "top": top[:8],
            "med": med.tolist(), "names": NAMES, "version": 117,
            "cost_pct": COST_PCT, "cost_cents": COST_CENTS}
    obj = {"models": models, "cals": cals, "per": per, "meta": meta, "metrics": metrics}
    import joblib
    os.makedirs(DIR, exist_ok=True)
    joblib.dump(obj, FILE, compress=3)
    json.dump({"meta": {k: v for k, v in meta.items() if k != "med"}, "metrics": metrics},
              open(os.path.join(DIR, "metrics.json"), "w"), ensure_ascii=False)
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
    """احتمالات معايرة؛ يدعم النموذج القديم hit/stop كاحتياط."""
    if lab == "up" and t in o.get("per", {}):
        m, cal = o["per"][t]
        return cal.predict(_proba(m, X, [0.0, 1.0])[:, 1])
    ms = o["models"].get(lab)
    if ms:
        P = _ens_proba(ms, X, _classes(lab))
        P = _apply_cal(lab, o["cals"][lab], P)
        return P[:, 1] if lab == "up" else P
    return None


def predict(t, P, Q=None, S=None, N=None):
    o = load()
    if not o or len(P["c"]) < 40:
        return None
    tid = o["meta"]["tids"].get(t)
    if tid is None:
        tid = len(o["meta"]["tids"])
    i = len(P["c"]) - 1
    X = rows(P, Q, S, N, tid, [i])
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
    atr = float(P["atr"][-1]) if "atr" in P else None
    rows_ = []
    stop_c = price * learn.STOP_PCT
    for j, td in enumerate(learn.target_distances(price, atr)):
        P3 = _ens(o, f"tg{j}", X)
        if P3 is not None:  # ثلاثي جديد: [ولا واحد, هدف, وقف]
            pn, pt, ps = (float(v) for v in P3[0])
        else:  # احتياط نموذج قديم hit/stop بالسنت
            ph, ps_ = _ens(o, f"hit{learn.TARGETS[j]}", X), _ens(o, f"stop{learn.TARGETS[j]}", X)
            if ph is None or ps_ is None:
                continue
            pt, ps, pn = learn.normalize_tri(float(ph[0]), float(ps_[0]))
        ev = learn.expected_value(pt, ps, td["c"], stop_c, price, COST_PCT, COST_CENTS)
        rows_.append({"c": td["c"], "k": td["k"], "pct": td["pct"], "p": round(100 * pt),
                      "s": round(100 * ps), "n": round(100 * pn), **ev,
                      "acc": ((mt["labels"].get(f"tg{j}") or {}).get("acc_all"))})
    tg = None
    if rows_:
        b = max(rows_, key=lambda r: r["ev_net"])
        tg = {"rows": rows_, "best": b["c"] if b["ev_net"] > 0 else None,
              "best_k": b["k"] if b["ev_net"] > 0 else None, "px": round(price, 2),
              "sell": round(price + b["c"] / 100, 2), "stop": round(price * (1 - learn.STOP_PCT / 100), 2)}
    top = [[nm, round(v * 100, 2)] for nm, v in o["meta"]["top"][:5]]
    clean = mt.get("clean") or {}
    hold_up = (clean.get("holdout") or {}).get("up") or {}
    wf_aucs = [f["labels"]["up"]["auc"] for f in clean.get("folds", [])
               if (f.get("labels", {}).get("up") or {}).get("auc") is not None]
    clean_sum = {"holdout_auc": hold_up.get("auc"), "holdout_from": clean.get("holdout_from"),
                 "wf_auc": round(float(np.mean(wf_aucs)), 3) if wf_aucs else None,
                 "trained": o["meta"]["at"]} if clean else None
    return {"p": round(100 * p0), "drivers": drv, "acc": acc_t, "n": o["meta"]["n"], "days": o["meta"]["days"],
            "top": top, "tg": tg, "kind": "ml", "trained": o["meta"]["at"], "own": t in o.get("per", {}),
            "clean": clean_sum}
