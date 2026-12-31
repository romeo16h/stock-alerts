"""بحث: نختبر إعدادات دخول مرشحة على شموع الدقيقة الحقيقية (آخر أسبوعين) قبل ما نضيفها للرادار.

قواعد صدق (v117): دخول بافتتاح الشمعة التالية، الوقف قبل الهدف بنفس الشمعة،
خصم سبريد/انزلاق تقديري، إشارات غير متداخلة، واختيار هدف/وقف على أول 60%
وقياسه على آخر 40% لم يلمسها الاختيار."""
import strategies

COST_PCT = 0.04


def _ok(*v):
    return all(x is not None for x in v)


def _valid(ind, i, lookback=1):
    return lookback <= i < len(ind["close"])


def lower_band_free(ind, i):
    """لمس الحد السفلي ورجع داخله و RSI يلف من تحت 35 — بدون شرط VWAP."""
    if not _valid(ind, i):
        return False
    c, lo, r, rp = ind["close"][i], ind["bb_lo"][i], ind["rsi"][i], ind["rsi"][i - 1]
    if not _ok(c, lo, r, rp, ind["bb_lo"][i - 1]):
        return False
    return ind["low"][i - 1] <= ind["bb_lo"][i - 1] and c > lo and rp < 35 and r > rp


def range_bounce(ind, i):
    """يوم تحت VWAP: لمس الحد السفلي خلال آخر 3 شموع، شمعة خضراء و RSI يلف من تحت 40."""
    if not _valid(ind, i, 2):
        return False
    c, o, r, rp, vw = ind["close"][i], ind["open"][i], ind["rsi"][i], ind["rsi"][i - 1], ind["vwap"][i]
    if not _ok(c, o, r, rp, vw) or any(ind["bb_lo"][i - k] is None for k in range(3)):
        return False
    touched = any(ind["low"][i - k] <= ind["bb_lo"][i - k] for k in range(3))
    return c < vw and touched and c > o and rp < 40 and r > rp


def vwap_reclaim(ind, i):
    """السعر يرجع فوق VWAP بحجم."""
    if not _valid(ind, i):
        return False
    c, cp, vw, vwp, va, v = ind["close"][i], ind["close"][i - 1], ind["vwap"][i], ind["vwap"][i - 1], ind["vol_avg"][i], ind["vol"][i]
    if not _ok(c, cp, vw, vwp, va):
        return False
    return cp < vwp and c > vw and v > 1.3 * va


def mid_reclaim_below(ind, i):
    """تحت VWAP: يقفل فوق منتصف البولينجر بعد ما كان تحته، و RSI فوق 50."""
    if not _valid(ind, i):
        return False
    c, cp, m, mp, r, vw = ind["close"][i], ind["close"][i - 1], ind["bb_mid"][i], ind["bb_mid"][i - 1], ind["rsi"][i], ind["vwap"][i]
    if not _ok(c, cp, m, mp, r, vw):
        return False
    return c < vw and cp < mp and c > m and r > 50


def any_bar(ind, i):
    return True


CANDS = {
    "pullback (الحالي)": lambda ind, i: bool(strategies.pullback(ind, i)),
    "lower_band (الحالي)": lambda ind, i: bool(strategies.lower_band(ind, i)),
    "breakout (الحالي)": lambda ind, i: bool(strategies.breakout(ind, i)),
    "avoid (الحالي)": lambda ind, i: bool(strategies.avoid(ind, i)),
    "حد سفلي بدون VWAP": lower_band_free,
    "ارتداد تحت VWAP": range_bounce,
    "رجوع فوق VWAP بحجم": vwap_reclaim,
    "رجوع فوق المنتصف تحت VWAP": mid_reclaim_below,
    "أي شمعة (مرجع)": any_bar,
}


def _outcome(c1, i, tg, sp, horizon):
    """(نتيجة True/False/None, عائد % صافي, دقائق) بدخول افتتاح الشمعة التالية."""
    if i + 1 >= len(c1) or c1[i + 1]["t"][:10] != c1[i]["t"][:10]:
        return None, 0.0, 0
    e = c1[i + 1]["open"]
    k = i + 1
    for j in range(i + 1, min(len(c1), i + 1 + horizon)):
        if c1[j]["t"][:10] != c1[i]["t"][:10]:
            break
        k = j
        if c1[j]["low"] <= e * (1 - sp / 100):
            return False, -sp - COST_PCT, j - i
        if c1[j]["high"] >= e * (1 + tg / 100):
            return True, tg - COST_PCT, j - i
    return None, (c1[k]["close"] / e - 1) * 100 - COST_PCT, k - i


def evaluate(ind, c1, tg, sp, horizon=30, gap=30):
    """لكل إعداد: كم مرة ظهر داخل الجلسة، ونسبة الهدف قبل الوقف، ومتوسط الربح الصافي."""
    out = {}
    for name, fn in CANDS.items():
        n = w = 0
        pnl = 0.0
        last = -999
        for i in range(30, len(c1) - horizon):
            if not ("09:30" <= c1[i]["t"][11:16] < "15:45"):
                continue
            if i - last < gap or not fn(ind, i):
                continue
            last = i
            res, ret, _ = _outcome(c1, i, tg, sp, horizon)
            n += 1
            w += bool(res)
            pnl += ret
        out[name] = {"n": n, "rate": round(100 * w / n) if n else None, "ev": round(pnl / n, 3) if n else None}
    return out


def grid(ind, c1, targets, stops, signal="setups", horizon=30, gap=30):
    """كل تركيبة هدف/وقف: ev_choose على أول 60% من الإشارات وev (نظيف) على آخر 40%.
    الاختيار يكون بـev_choose والاعتماد على ev النظيف، فلا اختيار وقياس على نفس البيانات."""
    sig = (lambda i: bool(strategies.scan(ind, i)) and strategies.scan(ind, i)[0] != "avoid") if signal == "setups" else (lambda i: True)
    entries, last = [], -999
    for i in range(30, len(c1) - horizon):
        if not ("09:30" <= c1[i]["t"][11:16] < "15:30") or i - last < gap or not sig(i):
            continue
        last = i
        entries.append(i)
    cut = int(len(entries) * 0.6)
    rows = []
    for tg in targets:
        for sp in stops:
            def agg(idxs):
                w = l = 0
                pnl, mins = 0.0, 0
                for i in idxs:
                    res, ret, m = _outcome(c1, i, tg, sp, horizon)
                    w += bool(res)
                    l += res is False
                    pnl += ret
                    mins += m
                n = len(idxs)
                return (round(pnl / n, 3) if n else None, w, l, round(mins / n) if n else 0)
            ev_c, _, _, _ = agg(entries[:cut])
            ev, w, l, mins = agg(entries[cut:])
            n = len(entries) - cut
            if n:
                rows.append({"tg": tg, "sp": sp, "n": n, "win": round(100 * w / n), "loss": round(100 * l / n),
                             "ev": ev, "ev_choose": ev_c, "min": mins, "clean": True})
    return rows
