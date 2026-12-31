"""التعلّم: نموذج أشجار قرار متعزّزة (Gradient Boosting) لكل سهم، يتعلم من أرشيف الشموع مع سياق السوق (QQQ)
وقطاع الرقائق (SOXX) والأخبار. وفيه كمان: تعلّم من صفقات الفريق، تعديل التنبيهات تلقائيًا، وتفاعل السهم مع الأخبار."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from indicators import ema

NY = ZoneInfo("America/New_York")
H = 30  # نتوقع بعد كم دقيقة
NAMES = ["فوق/تحت متوسط سعر اليوم", "بعده عن متوسط سعر اليوم", "الاتجاه القصير", "قوة الشراء (RSI)", "حركته آخر 5 دقائق", "حركته آخر 15 دقيقة",
         "حجم التداول مقارنة بالمعتاد", "مكانه في نطاق حركته", "أول ساعة من الجلسة", "آخر ساعة من الجلسة",
         "السوق (QQQ) فوق متوسطه", "حركة السوق آخر 15 دقيقة", "اتجاه السوق",
         "بعده عن أعلى اليوم", "بعده عن أدنى اليوم", "تغيّره عن إغلاق أمس", "قوة التذبذب (ATR)",
         "خبر جديد قريب", "إيجابية الخبر القريب",
         "قطاع الرقائق (SOXX) فوق متوسطه", "حركة قطاع الرقائق آخر 15 دقيقة", "اتجاه قطاع الرقائق",
         "قوته مقارنة بالسوق آخر 15 دقيقة", "قوته مقارنة بالسوق من بداية اليوم",
         "قوته مقارنة بالرقائق آخر 15 دقيقة", "قوته مقارنة بالرقائق من بداية اليوم"]

# إعدادات الأشجار
ROUNDS, DEPTH, LR, LAM, MIN_LEAF, NBINS = 160, 3, 0.08, 5.0, 40, 32


def _sess(t):
    return "09:30" <= t[11:16] < "16:00"


def prep(bars, ind):
    """أعمدة جاهزة للحساب السريع (ومعها أعلى/أدنى اليوم، إغلاق أمس، والتذبذب)."""
    c = np.array(ind["close"], float)
    e9, e21 = ema(ind["close"], 9), ema(ind["close"], 21)
    f = lambda a: np.array([np.nan if x is None else x for x in a], float)
    t = [b["t"] for b in bars]
    hi = np.array([b.get("high") or b.get("close") for b in bars], float)
    lo = np.array([b.get("low") or b.get("close") for b in bars], float)
    n = len(c)
    dh, dl, pc, atr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    day, mh, ml, last_close, prev_day_close, a = None, -np.inf, np.inf, np.nan, np.nan, np.nan
    for k in range(n):
        d = t[k][:10]
        if d != day:
            if day is not None:
                prev_day_close = last_close
            day, mh, ml = d, -np.inf, np.inf
        if _sess(t[k]):
            mh, ml = max(mh, hi[k]), min(ml, lo[k])
            last_close = c[k]
        dh[k] = mh if np.isfinite(mh) else np.nan
        dl[k] = ml if np.isfinite(ml) else np.nan
        pc[k] = prev_day_close
        tr = hi[k] - lo[k] if k == 0 else max(hi[k] - lo[k], abs(hi[k] - c[k - 1]), abs(lo[k] - c[k - 1]))
        a = tr if np.isnan(a) else a + (tr - a) / 14
        atr[k] = a
    return {"t": t, "c": c, "vw": f(ind["vwap"]), "rsi": f(ind["rsi"]), "e9": f(e9), "e21": f(e21),
            "v": np.array(ind["vol"], float), "va": f(ind["vol_avg"]), "up": f(ind["bb_up"]), "lo": f(ind["bb_lo"]),
            "dh": dh, "dl": dl, "pc": pc, "atr": atr, "h": hi, "l": lo}


def _q_index(q):
    return {t: i for i, t in enumerate(q["t"])} if q else {}


def _ctx(Q, qi, t):
    j = qi.get(t) if (Q is not None and qi) else None
    if j is not None and j >= 21 and not np.isnan(Q["vw"][j]) and not np.isnan(Q["e9"][j]):
        qc = Q["c"]
        return [1.0 if qc[j] >= Q["vw"][j] else -1.0, float(np.clip((qc[j] / qc[j - 15] - 1) * 100, -3, 3)),
                1.0 if Q["e9"][j] > Q["e21"][j] else -1.0]
    return [0.0, 0.0, 0.0]


def _news_f(N, t):
    """N: قائمة مرتبة [(وقت نيويورك "YYYY-MM-DD HH:MM", إيجابية -1..1)]."""
    if not N:
        return [0.0, 0.0]
    ts = t[:16]
    lo_, hi_ = 0, len(N)
    while lo_ < hi_:
        m = (lo_ + hi_) // 2
        if N[m][0] <= ts:
            lo_ = m + 1
        else:
            hi_ = m
    if lo_ == 0:
        return [0.0, 0.0]
    nt, sv = N[lo_ - 1]
    try:
        mins = (datetime.fromisoformat(ts) - datetime.fromisoformat(nt)).total_seconds() / 60
    except ValueError:
        return [0.0, 0.0]
    if mins < 0 or mins > 90:
        return [0.0, 0.0]
    fresh = 1 - mins / 90
    return [fresh, float(sv) * fresh]


def news_list(items):
    sv = {"pos": 1.0, "neg": -1.0}
    out = sorted((x["ny"], sv.get(x.get("sent"), 0.0)) for x in (items or []) if x.get("ny"))
    return out or None


def feats(P, i, Q=None, qi=None, S=None, si=None, N=None):
    c = P["c"]
    if i < 21:
        return None
    vw, r, e9, e21 = P["vw"][i], P["rsi"][i], P["e9"][i], P["e21"][i]
    if np.isnan(vw) or np.isnan(r) or np.isnan(e9) or np.isnan(e21):
        return None
    va = P["va"][i] if not np.isnan(P["va"][i]) and P["va"][i] > 0 else None
    bw = P["up"][i] - P["lo"][i]
    hm = P["t"][i][11:16]
    x = [1.0 if c[i] >= vw else -1.0, float(np.clip((c[i] / vw - 1) * 100, -3, 3)), 1.0 if e9 > e21 else -1.0,
         (r - 50) / 20, float(np.clip((c[i] / c[i - 5] - 1) * 100, -3, 3)), float(np.clip((c[i] / c[i - 15] - 1) * 100, -5, 5)),
         float(np.log((P["v"][i - 4:i + 1].mean() / va) if va else 1.0) if (va and P["v"][i - 4:i + 1].mean() > 0) else 0.0),
         float(np.clip(((c[i] - P["lo"][i]) / bw - 0.5) if bw and not np.isnan(bw) else 0.0, -1.5, 1.5)),
         1.0 if hm < "10:30" else 0.0, 1.0 if hm >= "15:00" else 0.0]
    x += _ctx(Q, qi, P["t"][i])
    dh, dl, pc, at = P["dh"][i], P["dl"][i], P["pc"][i], P["atr"][i]
    x += [float(np.clip((c[i] / dh - 1) * 100, -5, 0)) if dh and not np.isnan(dh) else 0.0,
          float(np.clip((c[i] / dl - 1) * 100, 0, 5)) if dl and not np.isnan(dl) else 0.0,
          float(np.clip((c[i] / pc - 1) * 100, -8, 8)) if pc and not np.isnan(pc) else 0.0,
          float(np.clip(at / c[i] * 100, 0, 1.5)) if at and not np.isnan(at) else 0.0]
    x += _news_f(N, P["t"][i])
    x += _ctx(S, si, P["t"][i])
    x += _rel(P, i, Q, qi) + _rel(P, i, S, si)
    return x


def _rel(P, i, Q, qi):
    """القوة النسبية: حركة السهم ناقص حركة السوق/القطاع (آخر 15 دقيقة ومن إغلاق أمس)."""
    j = qi.get(P["t"][i]) if (Q is not None and qi) else None
    if j is None or j < 15:
        return [0.0, 0.0]
    c, qc = P["c"], Q["c"]
    r15 = (c[i] / c[i - 15] - qc[j] / qc[j - 15]) * 100
    pc, qp = P["pc"][i], Q["pc"][j]
    rd = ((c[i] / pc - 1) - (qc[j] / qp - 1)) * 100 if (pc == pc and qp == qp and pc and qp) else 0.0
    return [float(np.clip(r15, -3, 3)), float(np.clip(rd, -6, 6))]


def dataset(P, Q=None, step=3, S=None, N=None, want_ix=False, cap=25000):
    step = max(step, len(P["t"]) // cap)  # أرشيف كبير (سنة) → نمشي بخطوات أوسع عشان التدريب يظل سريع
    qi, si = _q_index(Q), _q_index(S)
    X, y, d, ix = [], [], [], []
    t, c = P["t"], P["c"]
    for i in range(21, len(t) - H, step):
        if not _sess(t[i]) or t[i][11:16] > "15:30" or t[i + H][:10] != t[i][:10]:
            continue
        x = feats(P, i, Q, qi, S, si, N)
        if x is None:
            continue
        X.append(x)
        y.append(1.0 if c[i + H] > c[i] else 0.0)
        d.append(t[i][:10])
        ix.append(i)
    if want_ix:
        return np.array(X), np.array(y), d, ix
    return np.array(X), np.array(y), d


# ---------- الأشجار المتعزّزة ----------
def _edges(X):
    E = []
    for k in range(X.shape[1]):
        q = np.unique(np.quantile(X[:, k], np.linspace(0, 1, NBINS + 1)[1:-1]))
        E.append(q)
    return E


def _bin(X, E):
    return np.stack([np.searchsorted(E[k], X[:, k], side="left") for k in range(X.shape[1])], 1)


def _tree(B, E, g, h, rows, feats_ok):
    """يبني شجرة بعمق DEPTH. العقدة: [feature, threshold, left, right, value] أو ورقة [-1, 0, 0, 0, value]."""
    nodes = []

    def val(ix):
        return -g[ix].sum() / (h[ix].sum() + LAM)

    def grow(ix, depth):
        me = len(nodes)
        nodes.append([-1, 0.0, 0, 0, float(val(ix)), 0.0])
        if depth >= DEPTH or len(ix) < 2 * MIN_LEAF:
            return me
        G, Hs = g[ix].sum(), h[ix].sum()
        base = G * G / (Hs + LAM)
        best = (0.0, None, None)
        for k in feats_ok:
            nb = len(E[k]) + 1
            if nb < 2:
                continue
            b = B[ix, k]
            gs = np.bincount(b, g[ix], nb).cumsum()
            hs = np.bincount(b, h[ix], nb).cumsum()
            cnt = np.bincount(b, None, nb).cumsum()
            ok = (cnt[:-1] >= MIN_LEAF) & (len(ix) - cnt[:-1] >= MIN_LEAF)
            if not ok.any():
                continue
            gl, hl = gs[:-1], hs[:-1]
            gain = gl * gl / (hl + LAM) + (G - gl) ** 2 / (Hs - hl + LAM) - base
            gain[~ok] = -1
            j = int(gain.argmax())
            if gain[j] > best[0]:
                best = (float(gain[j]), k, j)
        if best[1] is None:
            return me
        k, j = best[1], best[2]
        left = ix[B[ix, k] <= j]
        right = ix[B[ix, k] > j]
        nodes[me][0], nodes[me][1], nodes[me][5] = k, float(E[k][j]), best[0]
        nodes[me][2] = grow(left, depth + 1)
        nodes[me][3] = grow(right, depth + 1)
        return me

    grow(rows, 0)
    return nodes


def _arr(T):
    if isinstance(T, dict):
        return T
    a = np.array(T, float)
    return {"f": a[:, 0].astype(int), "th": a[:, 1], "l": a[:, 2].astype(int), "r": a[:, 3].astype(int), "v": a[:, 4]}


def _apply(T, X, contrib=None, scale=1.0):
    """قيمة الشجرة لكل صف (ولو انعطى contrib يوزّع الفرق على المؤشرات اللي مرّ فيها)."""
    A = _arr(T)
    cur = np.zeros(len(X), int)
    rows = np.arange(len(X))
    for _ in range(DEPTH + 1):
        f = A["f"][cur]
        live = f >= 0
        if not live.any():
            break
        r = rows[live]
        c, ff = cur[live], f[live]
        nx = np.where(X[r, ff] <= A["th"][c], A["l"][c], A["r"][c])
        if contrib is not None:
            np.add.at(contrib, (r, ff), (A["v"][nx] - A["v"][c]) * scale)
        cur[live] = nx
    return A["v"][cur] * scale


def _boost(X, y, rounds=ROUNDS, Xv=None, yv=None, seed=7):
    rng = np.random.default_rng(seed)
    E = _edges(X)
    B = _bin(X, E)
    p0 = float(np.clip(y.mean(), 0.05, 0.95))
    b0 = float(np.log(p0 / (1 - p0)))
    F = np.full(len(y), b0)
    Fv = np.full(len(yv), b0) if yv is not None else None
    trees, best, best_r, hist = [], np.inf, 0, []
    nf = X.shape[1]
    for r in range(rounds):
        p = 1 / (1 + np.exp(-F))
        g, h = p - y, np.maximum(p * (1 - p), 1e-6)
        rows = np.where(rng.random(len(y)) < 0.8)[0]
        fo = sorted(rng.choice(nf, max(2, int(nf * 0.8)), replace=False).tolist())
        T = _tree(B, E, g, h, rows, fo)
        trees.append(T)
        F += LR * _apply(T, X)
        if Fv is not None:
            Fv += LR * _apply(T, Xv)
            pv = np.clip(1 / (1 + np.exp(-Fv)), 1e-6, 1 - 1e-6)
            ll = float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean())
            if ll < best - 1e-5:
                best, best_r = ll, r + 1
            elif r + 1 - best_r >= 25:
                break
    return b0, trees, best_r



# ---------- أهداف مرتبطة بالتذبذب: يوصل الهدف قبل الوقف؟ ----------
# القرار (v117): الهدف ما عاد سنتًا ثابتًا؛ صار مضاعفات من ATR الدقيقة (14)
# مقيّدة بين 0.08% و0.80% من السعر، عشان +30¢ على سهم 50 غيرها على سهم 500.
# الوقف يبقى −0.5% (حد مخاطرة المستخدم). العرض يحوّل الهدف لسنت فعلي (c)
# توافقًا مع الواجهة القديمة، مع k = مضاعف ATR.
TARGETS = (20, 30, 50)   # قديم: للتوافق فقط
TARGET_ATR = (0.75, 1.25, 2.0)
STOP_PCT = 0.5           # الوقف −0.5%
# تكلفة تقديرية ذهابًا وإيابًا (سبريد + انزلاق): الأكبر من سنتين أو 0.04% من السعر.
COST_PCT = 0.04
COST_CENTS = 2.0


def target_distances(price, atr):
    """مسافات الأهداف بالدولار لكل مضاعف ATR، مقيدة كنسبة من السعر."""
    a = atr if atr and atr == atr and atr > 0 else price * 0.0015
    out = []
    for k in TARGET_ATR:
        d = min(max(k * a, price * 0.0008), price * 0.008)
        out.append({"k": k, "dist": float(d), "c": int(round(d * 100)),
                    "pct": round(d / price * 100, 3) if price else None})
    return out


def cost_cents(price, cost_pct=None, cost_cents_floor=None):
    return max(COST_CENTS if cost_cents_floor is None else cost_cents_floor,
               price * (COST_PCT if cost_pct is None else cost_pct))


def expected_value(p_tgt, p_stop, tgt_c, stop_c, price, cost_pct=None, cost_floor=None):
    """القيمة المتوقعة بالسنت للسهم: خام وبعد التكاليف. نتيجة «ولا واحد» = 0 (محافظ)."""
    gross = p_tgt * tgt_c - p_stop * stop_c
    cost = cost_cents(price, cost_pct, cost_floor)
    return {"ev": round(gross, 1), "ev_net": round(gross - cost, 1), "cost": round(cost, 1)}


def normalize_tri(p_tgt, p_stop, p_none=None):
    """يحوّل احتمالات (ربما من نموذجين قديمين متناقضين) لثلاثية مجموعها 1."""
    pt, ps = max(float(p_tgt), 0.0), max(float(p_stop), 0.0)
    pn = max(1.0 - pt - ps, 0.0) if p_none is None else max(float(p_none), 0.0)
    tot = pt + ps + pn
    if tot <= 0:
        return 0.0, 0.0, 1.0
    return pt / tot, ps / tot, pn / tot


def _outcome(P, ix, dists):
    """لكل نقطة دخول: 1 هدف أول · 2 وقف أول (التعادل داخل الشمعة = وقف، محافظ) · 0 ولا واحد."""
    c, h, l, t = P["c"], P["h"], P["l"], P["t"]
    y = np.zeros(len(ix), int)
    for q, i in enumerate(ix):
        tg, sl = c[i] + dists[q], c[i] * (1 - STOP_PCT / 100)
        j1 = i + H
        while j1 > i and t[j1][:10] != t[i][:10]:
            j1 -= 1
        hh, ll = h[i + 1:j1 + 1], l[i + 1:j1 + 1]
        a = np.argmax(hh >= tg) if (hh >= tg).any() else None
        b = np.argmax(ll <= sl) if (ll <= sl).any() else None
        if a is not None and (b is None or a < b):
            y[q] = 1
        elif b is not None:
            y[q] = 2
    return y


def outcome_atr(P, ix, k):
    """نتيجة ثلاثية لهدف k×ATR عند كل نقطة دخول."""
    j = TARGET_ATR.index(k)
    dists = np.array([target_distances(P["c"][i], P["atr"][i] if "atr" in P else None)[j]["dist"]
                      for i in ix], float)
    return _outcome(P, ix, dists)


def _labels(P, ix, cents):
    """توافق قديم: (hit, stop) لهدف بالسنت."""
    y = _outcome(P, ix, np.full(len(ix), cents / 100.0))
    return (y == 1).astype(float), (y == 2).astype(float)


def _fit_bin(X, y, d):
    """ضبط عدد الأشجار على جزء وسط، وقياس الدقة على آخر جزء ما لمسه الضبط،
    ثم إعادة تدريب على الكل بنفس عدد الأشجار (وصفة مقاسة، لا أشجار إضافية)."""
    days = sorted(set(d))
    rounds, acc = 60, None
    if len(days) >= 10 and 0.02 < y.mean() < 0.98:
        d = np.array(d)
        tune_from, test_from = days[int(len(days) * 0.65)], days[int(len(days) * 0.85)]
        tr, tu, te = d < tune_from, (d >= tune_from) & (d < test_from), d >= test_from
        if tr.sum() > 200 and tu.sum() > 50:
            _, _, br = _boost(X[tr], y[tr], ROUNDS, X[tu], y[tu])
            rounds = max(br, 10)
            if te.sum() > 50:  # قياس نظيف: نموذج مدرّب قبل فترة القياس فقط
                b0, trees, _ = _boost(X[d < test_from], y[d < test_from], rounds)
                p = _score({"b0": b0, "trees": trees}, X[te])
                acc = round(100 * float(((p >= 0.5) == (y[te] == 1)).mean()))
    if not (0.005 < y.mean() < 0.995):
        return {"b0": float(np.log(max(y.mean(), 1e-3) / max(1 - y.mean(), 1e-3))), "trees": [], "acc": None, "base": round(100 * float(y.mean()))}
    b0, trees, _ = _boost(X, y, rounds)
    return {"b0": b0, "trees": trees, "acc": acc, "base": round(100 * float(y.mean()))}


def _train_targets(P, X, d, ix):
    """نموذج ثلاثي لكل هدف ATR: ثلاث مجموعات أشجار (هدف/وقف/ولا واحد) + softmax."""
    out = {}
    for k in TARGET_ATR:
        y = outcome_atr(P, ix, k)
        out[str(k)] = {"tri": [_fit_bin(X, (y == c).astype(float), d) for c in (1, 2, 0)],
                       "base": [round(100 * float((y == c).mean())) for c in (1, 2, 0)]}
    return out


def _tri_probs(models, X):
    ps = [np.clip(_score(m, X), 1e-6, 1 - 1e-6) for m in models]
    scores = np.array([np.log(q / (1 - q)) for q in ps])
    e = np.exp(scores - scores.max(0))
    return (e / e.sum(0)).T  # [هدف, وقف, ولا واحد] مجموعها 1


def predict_targets(M, x, price, atr=None):
    """احتمالات ثلاثية لكل هدف ATR + قيمة متوقعة بعد التكاليف؛ أفضل هدف بصافي EV."""
    tg = (M or {}).get("tg")
    if not tg or x is None or not price:
        return None
    X = np.array([x])
    rows = []
    stop_c = price * STOP_PCT
    for td in target_distances(price, atr):
        ent = tg.get(str(td["k"])) or tg.get(str(td["c"]))
        if not ent:
            continue
        if "tri" in ent:
            pt, ps, pn = _tri_probs(ent["tri"], X)[0]
            acc = ent["tri"][0].get("acc")
        else:  # نموذج قديم hit/stop: نطبّع لثلاثية
            pt, ps, pn = normalize_tri(float(_score(ent["hit"], X)[0]), float(_score(ent["stop"], X)[0]))
            acc = ent["hit"].get("acc")
        ev = expected_value(pt, ps, td["c"], stop_c, price)
        rows.append({"c": td["c"], "k": td["k"], "pct": td["pct"], "p": round(100 * pt),
                     "s": round(100 * ps), "n": round(100 * pn), **ev, "acc": acc})
    if not rows:
        return None
    best = max(rows, key=lambda r: r["ev_net"])
    return {"rows": rows, "best": best["c"] if best["ev_net"] > 0 else None,
            "best_k": best["k"] if best["ev_net"] > 0 else None, "px": round(price, 2),
            "sell": round(price + best["c"] / 100, 2), "stop": round(price * (1 - STOP_PCT / 100), 2)}


_CACHE = {}


def _score(M, X, contrib=None):
    F = np.full(len(X), M["b0"])
    k = id(M["trees"])
    if k not in _CACHE or _CACHE[k][0] is not M["trees"]:
        _CACHE[k] = (M["trees"], [_arr(T) for T in M["trees"]])
    for T in _CACHE[k][1]:
        F += _apply(T, X, contrib, LR)
    return 1 / (1 + np.exp(-F))


def train(P, Q=None, S=None, N=None):
    """ضبط على جزء وسط وقياس نظيف على آخر 15% من الأيام، ثم إعادة تدريب على الكل بنفس الوصفة."""
    X, y, d, ix = dataset(P, Q, S=S, N=N, want_ix=True)
    if len(y) < 300:
        return None
    days = sorted(set(d))
    acc, rounds = None, 60
    if len(days) >= 10:
        darr = np.array(d)
        tune_from, test_from = days[int(len(days) * 0.65)], days[int(len(days) * 0.85)]
        tr, tu, te = darr < tune_from, (darr >= tune_from) & (darr < test_from), darr >= test_from
        if tr.sum() > 200 and tu.sum() > 50:
            _, _, br = _boost(X[tr], y[tr], ROUNDS, X[tu], y[tu])
            rounds = max(br, 10)
            if te.sum() > 50:
                b0t, treest, _ = _boost(X[darr < test_from], y[darr < test_from], rounds)
                p = _score({"b0": b0t, "trees": treest}, X[te])
                conf = (p >= 0.58) | (p <= 0.42)
                if conf.sum() >= 20:
                    acc = {"hit": round(100 * float(((p[conf] >= 0.5) == (y[te][conf] == 1)).mean())), "n": int(conf.sum()),
                           "base": round(100 * float(y[te].mean())), "clean": True}
    b0, trees, _ = _boost(X, y, rounds)
    M = {"b0": b0, "trees": trees, "n": int(len(y)), "days": len(days), "acc": acc, "kind": "trees"}
    C = np.zeros_like(X)
    _score(M, X, C)
    imp = np.abs(C).mean(0)
    tot = imp.sum() or 1.0
    sign = []
    for k in range(X.shape[1]):
        sx = X[:, k].std()
        sign.append(1.0 if sx == 0 else float(np.sign(np.corrcoef(X[:, k], C[:, k])[0, 1]) or 1.0) if C[:, k].std() > 0 else 1.0)
    order = sorted(range(len(imp)), key=lambda k: -imp[k])
    M["top"] = [[NAMES[k], round(sign[k] * float(imp[k] / tot), 2)] for k in order[:5] if imp[k] > 0]
    try:
        M["tg"] = _train_targets(P, X, d, ix)
    except Exception:
        M["tg"] = None
    return M


def predict(M, P, Q=None, S=None, N=None):
    if not M or not M.get("trees"):
        return None
    x = feats(P, len(P["c"]) - 1, Q, _q_index(Q) if Q else None, S, _q_index(S) if S else None, N)
    if x is None:
        return None
    X = np.array([x])
    C = np.zeros_like(X)
    p = float(_score(M, X, C)[0])
    c = C[0]
    contrib = sorted(range(len(c)), key=lambda k: -abs(c[k]))
    drv = [[NAMES[k], "ok" if c[k] > 0 else "no"] for k in contrib[:4] if abs(c[k]) > 0.02]
    try:
        tgo = predict_targets(M, x, float(P["c"][-1]), float(P["atr"][-1]) if "atr" in P else None)
    except Exception:
        tgo = None
    return {"p": round(100 * p), "drivers": drv, "acc": M.get("acc"), "n": M["n"], "days": M["days"], "top": M["top"], "tg": tgo}


# ---------- التعلم من صفقات الفريق ----------
def _bucket(iso):
    try:
        t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(NY).strftime("%H:%M")
    except (ValueError, AttributeError):
        return None
    return "pre" if t < "09:30" else "open" if t < "10:30" else "mid" if t < "15:00" else "close" if t < "16:00" else "post"


BUCKET_AR = {"pre": "قبل الافتتاح", "open": "أول ساعة", "mid": "منتصف الجلسة", "close": "آخر ساعة", "post": "بعد الإغلاق"}


def _agg(rows):
    if not rows:
        return None
    w = [r for r in rows if (r.get("pnl_pct") or 0) > 0]
    l = [r for r in rows if (r.get("pnl_pct") or 0) <= 0]
    return {"n": len(rows), "win": round(100 * len(w) / len(rows)), "sar": round(sum(r.get("pnl_sar") or 0 for r in rows)),
            "avg_w": round(float(np.mean([r["pnl_pct"] for r in w])), 2) if w else None,
            "avg_l": round(float(np.mean([r["pnl_pct"] for r in l])), 2) if l else None}


def team(US, states, days=60):
    cut = (datetime.utcnow() - timedelta(days=days)).isoformat()
    out = {}
    allr = []
    for u in US:
        rows = [dict(r, who=u["id"]) for r in (states[u["id"]].get("closed") or []) if (r.get("exit_t") or "") >= cut and r.get("pnl_pct") is not None]
        allr += rows
        out[u["id"]] = _report(rows)
    out["_team"] = _report(allr)
    return out


def _report(rows):
    if not rows:
        return None
    g = lambda f: {k: _agg([r for r in rows if f(r) == k]) for k in {f(r) for r in rows} if k is not None}
    dur = lambda r: "أقل من 5 د" if (r.get("minutes") or 0) < 5 else "5–15 د" if r["minutes"] < 15 else "15–60 د" if r["minutes"] < 60 else "أكثر من ساعة"
    rep = {"all": _agg(rows), "bucket": g(lambda r: _bucket(r.get("entry_t"))), "sym": g(lambda r: r.get("sym")),
           "dur": g(dur), "adds": g(lambda r: "مع تعزيز" if r.get("adds") else "بدون تعزيز")}
    tips = []
    for name, grp, lab in (("bucket", rep["bucket"], BUCKET_AR), ("sym", rep["sym"], {}), ("dur", rep["dur"], {}), ("adds", rep["adds"], {})):
        ok = [(k, v) for k, v in grp.items() if v and v["n"] >= 4]
        if len(ok) < 2:
            continue
        best = max(ok, key=lambda kv: kv[1]["win"])
        worst = min(ok, key=lambda kv: kv[1]["win"])
        if best[1]["win"] - worst[1]["win"] >= 20:
            tips.append(f"✅ أفضل نتائجكم: {lab.get(best[0], best[0])} (فوز {best[1]['win']}% من {best[1]['n']})")
            tips.append(f"⚠️ أضعف نتائجكم: {lab.get(worst[0], worst[0])} (فوز {worst[1]['win']}% من {worst[1]['n']})")
    a = rep["all"]
    if a and a["avg_w"] is not None and a["avg_l"] is not None and abs(a["avg_l"]) > a["avg_w"] * 1.3:
        tips.append(f"⚠️ متوسط خسارتكم ({a['avg_l']}%) أكبر من متوسط ربحكم (+{a['avg_w']}%) — جرّبوا وقف أقرب أو خروج أسرع")
    rep["tips"] = tips
    return rep


# ---------- تعديل التنبيهات تلقائيًا ----------
def tune(perf, days=14, min_n=8):
    """لو إعداد على سهم فشل كثير مؤخرًا: نخففه (نطلب جودة أعلى). ولو نجح كثير: نعطيه دفعة بسيطة."""
    cut = (datetime.utcnow() - timedelta(days=days)).isoformat()
    g = {}
    for p in perf or []:
        if p.get("res") in ("win", "loss") and (p.get("at") or "") >= cut:
            g.setdefault(f"{p['sym']}|{p['key']}", []).append(p["res"] == "win")
    out = {}
    for k, v in g.items():
        if len(v) >= min_n:
            r = round(100 * sum(v) / len(v))
            if r < 40:
                out[k] = {"adj": -15, "rate": r, "n": len(v)}
            elif r >= 70:
                out[k] = {"adj": 5, "rate": r, "n": len(v)}
    return out


# ---------- تفاعل السهم مع الأخبار ----------
def news_ny(iso):
    try:
        return datetime.fromisoformat(iso).astimezone(NY).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return None


def news_react(items, bars):
    """لكل خبر محفوظ: حركة السهم بعده بـ 30 و60 دقيقة (من الأرشيف)."""
    if not bars:
        return
    ts = [b["t"] for b in bars]
    import bisect
    for x in items:
        if x.get("r60") is not None or not x.get("ny") or not _sess(x["ny"]):
            continue
        i = bisect.bisect_left(ts, x["ny"])
        if i >= len(ts) or ts[i][:10] != x["ny"][:10]:
            continue
        for h, k in ((30, "r30"), (60, "r60")):
            if i + h < len(ts) and ts[i + h][:10] == ts[i][:10]:
                x[k] = round((bars[i + h]["close"] / bars[i]["close"] - 1) * 100, 3)


def news_stats(items):
    g = {}
    for x in items:
        if x.get("r60") is None:
            continue
        g.setdefault(f"{x['cat']}|{x['sent']}", []).append(x["r60"])
    return {k: {"n": len(v), "up": round(100 * sum(r > 0 for r in v) / len(v)), "avg": round(float(np.mean(v)), 2)}
            for k, v in g.items() if len(v) >= 3}
