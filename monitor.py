"""إحصائيات غرفة المراقبة: الترند، التوقع، الرجوع للمتوسط، والحركة القوية — من شموع الدقيقة (آخر أسبوعين تقريبًا)."""
import statistics as st

from indicators import ema

SESSION = ("09:30", "16:00")


def _in_session(bar):
    return SESSION[0] <= bar["t"][11:16] < SESSION[1]


def _slope(vals, n=5):
    v = [x for x in vals[-n - 1:] if x is not None]
    return (v[-1] / v[0] - 1) * 100 if len(v) >= 2 and v[0] else 0.0


def trend(long, _unused, c1, ind):
    """حكم الترند على 3 أطر: الدقيقة، 5 دقائق، والأيام (الأيام من الأرشيف الطويل)."""
    c = ind["close"]
    i = len(c) - 1
    price = c[i]
    pts, R = 0, []
    e9, e21 = ema(c, 9), ema(c, 21)
    if e9[i] and e21[i]:
        up = e9[i] > e21[i]
        pts += 1 if up else -1
        R.append(["ok" if up else "no", "إطار الدقيقة: " + ("المتوسط السريع فوق البطيء" if up else "المتوسط السريع تحت البطيء")])
    c5 = [c1[j]["close"] for j in range(len(c1) - 1, max(0, len(c1) - 5 * 60), -5)][::-1]
    if len(c5) >= 25:
        a9, a21 = ema(c5, 9), ema(c5, 21)
        up5 = a9[-1] > a21[-1]
        s5 = _slope(a21, 6)
        pts += (1 if up5 else -1) + (1 if s5 > 0.05 else -1 if s5 < -0.05 else 0)
        R.append(["ok" if up5 else "no", f"إطار 5 دقائق: {'صاعد' if up5 else 'هابط'} (ميل {s5:+.2f}% آخر نص ساعة)"])
    vw = ind["vwap"][i]
    if vw:
        pts += 1 if price >= vw else -1
        R.append(["ok" if price >= vw else "no", f"السعر {'فوق' if price >= vw else 'تحت'} VWAP بـ {abs(price / vw - 1) * 100:.2f}%"])
    days = {}
    for b in long:
        if _in_session(b):
            days[b["t"][:10]] = b["close"]
    dc = list(days.values())
    if len(dc) >= 6:
        d5 = (price / dc[-6] - 1) * 100
        pts += 1 if d5 > 1 else -1 if d5 < -1 else 0
        R.append(["ok" if d5 > 1 else "no" if d5 < -1 else "warn", f"آخر 5 أيام: {d5:+.2f}%"])
    if len(dc) >= 21:
        d20 = (price / dc[-21] - 1) * 100
        pts += 1 if d20 > 3 else -1 if d20 < -3 else 0
        R.append(["ok" if d20 > 3 else "no" if d20 < -3 else "warn", f"آخر 20 يوم: {d20:+.2f}%"])
    lab = ("صاعد قوي" if pts >= 4 else "صاعد" if pts >= 2 else "هابط قوي" if pts <= -4 else "هابط" if pts <= -2 else "عرضي")
    return {"label": lab, "score": pts, "why": R}


def _state(ind, i):
    """وصف مختصر لوضع الشمعة عشان ندور وضع مشابه في التاريخ."""
    c, vw, r = ind["close"][i], ind["vwap"][i], ind["rsi"][i]
    if vw is None or r is None or i < 21:
        return None
    rb = 0 if r < 30 else 1 if r < 50 else 2 if r < 70 else 3
    mom = 1 if c > ind["close"][i - 5] else 0
    return (c >= vw, rb, mom)


def build_table(bars, ind, horizons=(15, 30, 60)):
    """جدول من كل التاريخ المحفوظ: لكل وضع → تغيّر السعر بعد 15/30/60 دقيقة."""
    H = max(horizons)
    tab = {}
    for j in range(25, len(bars) - H, 2):
        if not _in_session(bars[j]):
            continue
        k = _state(ind, j)
        if k is None:
            continue
        d = bars[j]["t"][:10]
        row = tab.setdefault(k, {h: [] for h in horizons})
        for h in horizons:
            if bars[j + h]["t"][:10] == d:
                row[h].append(round((bars[j + h]["close"] / bars[j]["close"] - 1) * 100, 3))
    return tab


def forecast(c1, ind, horizons=(15, 30, 60), table=None):
    """من كل مرة كان السهم في وضع مشابه (فوق/تحت VWAP + RSI + زخم آخر 5د): كم مرة كان أعلى بعد 15/30/60 دقيقة."""
    i = len(c1) - 1
    key = _state(ind, i)
    if key is None:
        return None
    H = max(horizons)
    res = {h: [] for h in horizons}
    if table is not None:
        res = {h: list((table.get(key) or {}).get(h, [])) for h in horizons}
    for j in (range(25, len(c1) - H, 2) if table is None else ()):
        if not _in_session(c1[j]) or _state(ind, j) != key:
            continue
        d = c1[j]["t"][:10]
        for h in horizons:
            if c1[j + h]["t"][:10] == d:
                res[h].append((c1[j + h]["close"] / c1[j]["close"] - 1) * 100)
    out = []
    for h in horizons:
        a = res[h]
        if len(a) >= 30:
            out.append({"h": h, "up": round(100 * sum(x > 0 for x in a) / len(a)), "med": round(st.median(a), 2), "n": len(a)})
    if not out:
        return None
    mid = next((o for o in out if o["h"] == 30), out[0])
    lab = "يميل للصعود" if mid["up"] >= 58 else "يميل للنزول" if mid["up"] <= 42 else "متعادل"
    return {"label": lab, "items": out}


def back_to_avg(c1, need_pct, horizons=(15, 30, 60)):
    """لو خسران need_pct%: من التاريخ، كم مرة طلع السهم هالنسبة (ونفس الوقت ما نزل نفسها زيادة) وخلال كم دقيقة."""
    if need_pct <= 0:
        return None
    H = 390
    hit, mins, worse, n = {h: 0 for h in horizons}, [], 0, 0
    day_hit = 0
    for j in range(25, len(c1) - 2, 3):
        b = c1[j]
        if not _in_session(b) or b["t"][11:16] > "15:00":
            continue
        e = b["close"]
        tgt, bad = e * (1 + need_pct / 100), e * (1 - need_pct / 100)
        n += 1
        got = None
        for k in range(j + 1, min(len(c1), j + 1 + H)):
            if c1[k]["t"][:10] != b["t"][:10]:
                break
            if got is None and c1[k]["low"] <= bad:
                worse += 1
                bad = -1  # نحسبها مرة وحدة
            if c1[k]["high"] >= tgt:
                got = k - j
                break
        if got is not None:
            day_hit += 1
            mins.append(got)
            for h in horizons:
                if got <= h:
                    hit[h] += 1
    if n < 40:
        return None
    return {"need": round(need_pct, 2), "n": n,
            "by": [{"h": h, "p": round(100 * hit[h] / n)} for h in horizons],
            "day": round(100 * day_hit / n),
            "med_min": round(st.median(mins)) if mins else None,
            "worse": round(100 * worse / n)}


def strong_move(c1, ind):
    """هل فيه حركة قوية الحين؟ مقارنة آخر 5 دقائق بالمعتاد + الحجم."""
    i = len(c1) - 1
    if i < 400:
        return None
    ch5 = (c1[i]["close"] / c1[i - 5]["close"] - 1) * 100
    hist = [abs(c1[j]["close"] / c1[j - 5]["close"] - 1) * 100 for j in range(i - 2000 if i > 2000 else 6, i - 5, 5) if _in_session(c1[j])]
    typ = st.median(hist) if hist else 0
    va = ind["vol_avg"][i - 1] or 0
    v5 = sum(c1[j]["volume"] for j in range(i - 4, i + 1)) / 5
    rv = v5 / va if va else 0
    mult = abs(ch5) / typ if typ else 0
    strong = mult >= 2.5 or (mult >= 1.5 and rv >= 2)
    atr = ind["atr"][i] or 0
    rng30 = atr * (30 ** 0.5)
    return {"ch5": round(ch5, 2), "mult": round(mult, 1), "rv": round(rv, 1), "strong": strong,
            "dir": "up" if ch5 > 0 else "dn", "rng30": round(rng30, 2)}


def recent_sessions(bars, n=60):
    """آخر n يوم تداول من السلسلة الطويلة."""
    ds = sorted({b["t"][:10] for b in bars})[-n:]
    if not ds:
        return bars
    first = ds[0]
    lo = next((i for i, b in enumerate(bars) if b["t"][:10] >= first), 0)
    return bars[lo:]


def analyze(c1, ind, price, avg, sup=None, res=None, long=None, table=None):
    long = long or c1
    out = {"trend": trend(long, None, c1, ind),
           "fc": forecast(c1, ind, table=table), "move": strong_move(c1, ind)}
    if price < avg:
        out["back"] = back_to_avg(recent_sessions(long, 60), (avg / price - 1) * 100)
    out["days"] = len({b["t"][:10] for b in long if _in_session(b)})
    out["sup"], out["res"] = sup, res
    return out


def _plus(t, mins):
    from datetime import datetime, timedelta
    return (datetime.strptime(t, "%Y-%m-%d %H:%M") + timedelta(minutes=mins)).strftime("%Y-%m-%d %H:%M")


def journal(log, acc, t, c1, fc, h=30, every=10):
    """التطبيق يراجع نفسه: يسجّل توقع الـ30 دقيقة كل 10 دقائق، وبعد 30 دقيقة يشوف هل صدق."""
    if not c1:
        return
    last = c1[-1]
    by_t = {b["t"]: b for b in c1[-400:]}
    keep = []
    for e in log:
        if e["s"] != t:
            keep.append(e)
            continue
        tgt = _plus(e["at"], h)
        if tgt in by_t:
            up = by_t[tgt]["close"] > e["px"]
            acc.setdefault(t, []).append([e["p"], 1 if up else 0, e["at"]])
            del acc[t][:-400]
        elif e["at"] >= _plus(last["t"], -24 * 60):
            keep.append(e)
    log[:] = keep
    if fc and _in_session(last) and last["t"][11:16] <= "15:30":
        mine = [e for e in log if e["s"] == t]
        if not mine or _plus(mine[-1]["at"], every) <= last["t"]:
            it = next((x for x in fc["items"] if x["h"] == h), None)
            if it:
                log.append({"s": t, "at": last["t"], "px": last["close"], "p": it["up"]})


def accuracy(rows):
    """دقة التوقعات الواثقة (فوق 58% أو تحت 42%)."""
    if not rows:
        return None
    conf = [(p, u) for p, u, _ in rows if p >= 58 or p <= 42]
    hit = sum(1 for p, u in conf if (p >= 58) == bool(u))
    return {"n": len(rows), "conf": len(conf), "hit": round(100 * hit / len(conf)) if conf else None,
            "since": rows[0][2][:10]}
