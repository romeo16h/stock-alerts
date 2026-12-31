"""تحليلات مبنية على تاريخ السهم (فريم الدقيقة، آخر أسبوعين تقريبًا).

كل الدوال تاخذ ind (من indicators.compute_scalp) و candles بعد ترتيبها.
"""
from datetime import datetime
from statistics import median

import strategies

HORIZON = 30          # دقائق بعد الإشارة
TARGETS = [0.15, 0.2, 0.3, 0.4, 0.5, 0.75]
STOPS = [0.3, 0.5, 0.75, 1.0]
BUCKETS = [("pre", "قبل الافتتاح", 4 * 60, 9 * 60 + 30), ("open", "أول الجلسة", 9 * 60 + 30, 11 * 60),
           ("mid", "منتصف الجلسة", 11 * 60, 14 * 60), ("close", "آخر الجلسة", 14 * 60, 16 * 60),
           ("post", "بعد الإغلاق", 16 * 60, 20 * 60)]


def bucket_of(t):
    """t نص 'YYYY-MM-DD HH:MM' بتوقيت نيويورك."""
    try:
        m = int(t[11:13]) * 60 + int(t[14:16])
    except Exception:
        return None
    for k, _, a, b in BUCKETS:
        if a <= m < b:
            return k
    return None


def bucket_name(k):
    return next((n for kk, n, _, _ in BUCKETS if kk == k), "")


def occurrences(ind, key, spacing=5):
    fn = strategies.BUY_SETUPS[key]
    out, last = [], -999
    n = len(ind["close"])
    for i in range(30, n - 1):
        if i - last < spacing or not fn(ind, i):
            continue
        last = i
        out.append(i)
    return out


def outcome(ind, i, tgt, stp, horizon=HORIZON):
    """يرجع (نتيجة: True/False/None, دقائق للهدف, عائد % عند الخروج)."""
    e = ind["close"][i]
    up, dn = e * (1 + tgt / 100), e * (1 - stp / 100)
    end = min(len(ind["close"]) - 1, i + horizon)
    for j in range(i + 1, end + 1):
        if ind.get("t") and ind["t"][j][:10] != ind["t"][i][:10]:
            end = j - 1
            break
        if ind["low"][j] <= dn:
            return False, None, -stp
        if ind["high"][j] >= up:
            return True, j - i, tgt
    if end <= i:
        return None, None, 0.0
    return None, None, (ind["close"][end] / e - 1) * 100


def excursions(ind, i, horizon=HORIZON):
    e = ind["close"][i]
    end = min(len(ind["close"]) - 1, i + horizon)
    if ind.get("t"):
        while end > i and ind["t"][end][:10] != ind["t"][i][:10]:
            end -= 1
    if end <= i:
        return None, None
    mfe = max(ind["high"][i + 1:end + 1]) / e * 100 - 100
    mae = 100 - min(ind["low"][i + 1:end + 1]) / e * 100
    return mfe, mae


def rate(ind, idxs, tgt, stp):
    w = l = 0
    mins = []
    for i in idxs:
        r, m, _ = outcome(ind, i, tgt, stp)
        if r is True:
            w += 1
            mins.append(m)
        elif r is False:
            l += 1
    n = w + l
    return {"n": n, "rate": round(w / n * 100) if n else None, "min_to_tgt": round(median(mins)) if mins else None}


def best_stop_target(ind, all_idxs):
    """أعلى عائد متوقع لكل صفقة على تاريخ السهم."""
    best = None
    for t in TARGETS:
        for s in STOPS:
            res = [outcome(ind, i, t, s)[2] for i in all_idxs]
            if len(res) < 8:
                continue
            ev = sum(res) / len(res)
            if best is None or ev > best["ev"]:
                best = {"target": t, "stop": s, "ev": round(ev, 3), "n": len(res)}
    return best


def levels(ind, lookback=5 * 16 * 60, width=15, tol=0.001):
    """مستويات دعم ومقاومة من القمم والقيعان اللي تكررت."""
    h, lo = ind["high"], ind["low"]
    n = len(h)
    start = 0 if lookback is None else max(0, n - lookback)
    pts = []
    for i in range(start + width, n - width):
        if h[i] == max(h[i - width:i + width + 1]):
            pts.append(h[i])
        if lo[i] == min(lo[i - width:i + width + 1]):
            pts.append(lo[i])
    pts.sort()
    clusters = []
    for p in pts:
        # يقارن بأول نقطة في المجموعة عشان ما تتمدد المجموعة بلا حد
        if clusters and p <= clusters[-1][0] * (1 + 2 * tol):
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [(sum(c) / len(c), len(c)) for c in clusters if len(c) >= 2]


def nearest_levels(lvls, price, within=1.0):
    above = [(p, k) for p, k in lvls if price < p <= price * (1 + within / 100)]
    below = [(p, k) for p, k in lvls if price * (1 - within / 100) <= p < price]
    res = min(above, key=lambda x: x[0]) if above else None
    sup = max(below, key=lambda x: x[0]) if below else None
    return res, sup


def setup_stats(ind, candles, tgt, stp):
    """كل الإحصائيات لكل إعداد — تنحسب كل 15 دقيقة."""
    out = {}
    all_idx = []
    for key in strategies.BUY_SETUPS:
        idx = occurrences(ind, key)
        all_idx += idx
        base = rate(ind, idx, tgt, stp)
        by_b = {}
        for k, _, _, _ in BUCKETS:
            sub = [i for i in idx if bucket_of(candles[i]["t"]) == k]
            r = rate(ind, sub, tgt, stp)
            if r["n"]:
                by_b[k] = {"n": r["n"], "rate": r["rate"]}
        ex = [excursions(ind, i) for i in idx]
        ex = [x for x in ex if x[0] is not None]
        out[key] = {**base, "buckets": by_b,
                    "mfe": round(median(x[0] for x in ex), 2) if ex else None,
                    "mae": round(median(x[1] for x in ex), 2) if ex else None}
    out["_best"] = best_stop_target(ind, sorted(set(all_idx)))
    return out


def add_odds(ind, drop_pct, tgt, stp, horizon=60, step=3):
    """لو السهم نزل drop_pct% بعد الدخول وعززت بنفس الكمية: كم مرة رجع لمتوسطك + الهدف قبل الوقف؟"""
    c, h, lo = ind["close"], ind["high"], ind["low"]
    n = len(c)
    w = l = 0
    for k in range(30, n - 2, step):
        e = c[k]
        add_px = e * (1 - drop_pct / 100)
        j = next((x for x in range(k + 1, min(n, k + HORIZON + 1))
                  if lo[x] <= add_px and (not ind.get("t") or ind["t"][x][:10] == ind["t"][k][:10])), None)
        if j is None:
            continue
        avg = (e + add_px) / 2
        up, dn = avg * (1 + tgt / 100), avg * (1 - stp / 100)
        res = None
        for x in range(j + 1, min(n, j + horizon + 1)):
            if ind.get("t") and ind["t"][x][:10] != ind["t"][j][:10]:
                break
            if lo[x] <= dn:
                res = False
                break
            if h[x] >= up:
                res = True
                break
        if res is True:
            w += 1
        elif res is False:
            l += 1
    nn = w + l
    return {"n": nn, "rate": round(w / nn * 100) if nn else None}


def user_setup_stats(closed, setup_hist, window_min=10):
    """فوز المستخدم على كل إعداد: نربط كل صفقة بآخر إعداد ظهر على السهم قبل دخوله بـ10 دقائق."""
    stats = {}
    for c in closed or []:
        sym, et = c.get("sym"), c.get("entry_t") or c.get("exit_t")
        if not sym or not et or c.get("manual"):
            continue
        try:
            t0 = datetime.fromisoformat(et.replace("Z", "+00:00"))
        except Exception:
            continue
        best = None
        for ts, key, *_ in setup_hist.get(sym, []):
            try:
                ti = datetime.fromisoformat(ts)
            except Exception:
                continue
            d = (t0 - ti).total_seconds() / 60
            if 0 <= d <= window_min and (best is None or ti > best[0]):
                best = (ti, key)
        if best:
            s = stats.setdefault(best[1], [0, 0])
            s[0] += 1
            s[1] += 1 if (c.get("pnl_sar") or 0) > 0 else 0
    return {k: {"n": v[0], "rate": round(v[1] / v[0] * 100)} for k, v in stats.items()}


def reach_odds(c1, up_pct, dn_pct, horizon=60, step=3, session_only=True):
    """من أي شمعة في آخر أسبوعين: كم مرة طلع السعر +up% قبل ما ينزل −dn% خلال horizon دقيقة."""
    if up_pct <= 0 or dn_pct <= 0:
        return None
    w = n = 0
    for i in range(0, len(c1) - horizon, step):
        if session_only and not ("09:30" <= c1[i]["t"][11:16] < "15:30"):
            continue
        e = c1[i]["close"]
        up, dn = e * (1 + up_pct / 100), e * (1 - dn_pct / 100)
        for j in range(i + 1, i + 1 + horizon):
            if c1[j]["t"][:10] != c1[i]["t"][:10]:
                break
            if c1[j]["low"] <= dn:
                n += 1
                break
            if c1[j]["high"] >= up:
                n += 1
                w += 1
                break
    return {"rate": round(100 * w / n), "n": n} if n >= 30 else None
