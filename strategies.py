"""إعدادات السكالب على فريم الدقيقة — مبنية على مؤشراتك: بولينجر + VWAP + RSI + الحجم.

كل دالة تاخذ المؤشرات ورقم الشمعة i (آخر شمعة مكتملة)، وترجع سبب الإعداد أو None.
"""

NAMES = {
    "pullback": "ارتداد على منتصف البولينجر فوق VWAP",
    "lower_band": "ارتداد من الحد السفلي",
    "breakout": "اختراق الحد العلوي بحجم",
    "avoid": "تحت VWAP والنطاق يتوسع لتحت",
}


def _ok(*v):
    return all(x is not None for x in v)


def _valid(ind, i, lookback=1):
    return lookback <= i < len(ind["close"])


def pullback(ind, i):
    if not _valid(ind, i):
        return None
    c, mid, vw, r, rp = ind["close"][i], ind["bb_mid"][i], ind["vwap"][i], ind["rsi"][i], ind["rsi"][i - 1]
    lo_prev = ind["low"][i - 1]
    if not _ok(c, mid, vw, r, rp, ind["bb_mid"][i - 1]):
        return None
    touched = min(ind["low"][i], lo_prev) <= ind["bb_mid"][i - 1] * 1.0005
    if c > vw and touched and c > mid and 38 <= rp <= 55 and r > rp:
        return f"لمس منتصف البولينجر ورجع فوقه، RSI يلف لفوق ({r:.0f})"
    return None


def lower_band(ind, i):
    if not _valid(ind, i):
        return None
    c, lo, r, rp, vw = ind["close"][i], ind["bb_lo"][i], ind["rsi"][i], ind["rsi"][i - 1], ind["vwap"][i]
    if not _ok(c, lo, r, rp, vw, ind["bb_lo"][i - 1]):
        return None
    if ind["low"][i - 1] <= ind["bb_lo"][i - 1] and c > lo and rp < 32 and r > rp and c > vw * 0.995:
        return f"لمس الحد السفلي و RSI طالع من التشبع ({r:.0f})"
    return None


def breakout(ind, i):
    if not _valid(ind, i, 5):
        return None
    c, up, va, v = ind["close"][i], ind["bb_up"][i], ind["vol_avg"][i], ind["vol"][i]
    if not _ok(c, up, va, ind["bb_up"][i - 5], ind["bb_lo"][i - 5], ind["bb_lo"][i]):
        return None
    widening = (ind["bb_up"][i] - ind["bb_lo"][i]) > (ind["bb_up"][i - 5] - ind["bb_lo"][i - 5]) * 1.1
    if c > up and va and v > 1.8 * va and widening and c > ind["vwap"][i]:
        return f"إغلاق فوق الحد العلوي بحجم {v / va:.1f}× المتوسط"
    return None


def avoid(ind, i):
    if not _valid(ind, i, 5):
        return None
    c, vw, lo, lo5 = ind["close"][i], ind["vwap"][i], ind["bb_lo"][i], ind["bb_lo"][i - 5]
    if not _ok(c, vw, lo, lo5):
        return None
    if c < vw and lo < lo5 and c < ind["bb_mid"][i]:
        return "السعر تحت VWAP والحد السفلي ينزل"
    return None


BUY_SETUPS = {"pullback": pullback, "lower_band": lower_band, "breakout": breakout}


def scan(ind, i):
    """يرجع (key, reason) لأول إعداد شراء متحقق، أو ('avoid', reason)، أو None."""
    for k, fn in BUY_SETUPS.items():
        r = fn(ind, i)
        if r:
            return k, r
    r = avoid(ind, i)
    return ("avoid", r) if r else None


def exit_hint(ind, i):
    if not (0 <= i < len(ind["close"])):
        return None
    c, up, r = ind["close"][i], ind["bb_up"][i], ind["rsi"][i]
    if _ok(c, up, r) and (ind["high"][i] >= up or r >= 70):
        return "لمس الحد العلوي" if ind["high"][i] >= up else f"RSI فوق 70 ({r:.0f})"
    return None


def backtest(ind, key, target_pct, stop_pct, horizon=30):
    """نسبة نجاح الإعداد تاريخيًا: هل وصل الهدف قبل الوقف خلال horizon دقيقة؟"""
    fn = BUY_SETUPS[key]
    n = wins = 0
    last = -999
    for i in range(30, len(ind["close"]) - horizon):
        if i - last < 5 or not fn(ind, i):
            continue
        last = i
        entry = ind["close"][i]
        tgt, stp = entry * (1 + target_pct / 100), entry * (1 - stop_pct / 100)
        res = None
        for j in range(i + 1, i + 1 + horizon):
            if ind.get("t") and ind["t"][j][:10] != ind["t"][i][:10]:
                break
            if ind["low"][j] <= stp:
                res = False
                break
            if ind["high"][j] >= tgt:
                res = True
                break
        if res is not None:
            n += 1
            wins += res
    return {"n": n, "rate": round(wins / n * 100) if n else None}
