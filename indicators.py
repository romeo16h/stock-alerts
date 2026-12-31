"""مؤشرات فنية بدون مكتبات خارجية."""


def ema(values, period):
    out, k, prev = [], 2 / (period + 1), None
    for v in values:
        prev = v if prev is None else v * k + prev * (1 - k)
        out.append(prev)
    return out


def sma(values, period):
    out = []
    for i in range(len(values)):
        if i + 1 < period:
            out.append(None)
        else:
            out.append(sum(values[i + 1 - period:i + 1]) / period)
    return out


def rsi(closes, period=14):
    if period < 1:
        raise ValueError("period must be positive")
    if len(closes) <= period:
        return [None] * len(closes)
    out = [None] * period
    gains = [max(closes[i] - closes[i - 1], 0) for i in range(1, period + 1)]
    losses = [max(closes[i - 1] - closes[i], 0) for i in range(1, period + 1)]
    ag, al = sum(gains) / period, sum(losses) / period
    out.append(50 if al == 0 and ag == 0 else 100 if al == 0 else 100 - 100 / (1 + ag / al))
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(d, 0)) / period
        al = (al * (period - 1) + max(-d, 0)) / period
        out.append(50 if al == 0 and ag == 0 else 100 if al == 0 else 100 - 100 / (1 + ag / al))
    return out


def macd(closes, fast=12, slow=26, signal=9):
    f, s = ema(closes, fast), ema(closes, slow)
    line = [a - b for a, b in zip(f, s)]
    sig = ema(line, signal)
    hist = [a - b for a, b in zip(line, sig)]
    return line, sig, hist


def atr(highs, lows, closes, period=14):
    trs = []
    for i in range(len(closes)):
        if i == 0:
            trs.append(highs[i] - lows[i])
        else:
            trs.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    out, prev = [], None
    for i, tr in enumerate(trs):
        if i + 1 < period:
            out.append(None)
        elif i + 1 == period:
            prev = sum(trs[:period]) / period
            out.append(prev)
        else:
            prev = (prev * (period - 1) + tr) / period
            out.append(prev)
    return out


def compute(candles):
    """candles: list of dicts with open/high/low/close/volume (oldest first)."""
    c = [x["close"] for x in candles]
    h = [x["high"] for x in candles]
    l = [x["low"] for x in candles]
    line, sig, hist = macd(c)
    return {
        "close": c,
        "ema20": ema(c, 20),
        "ema50": ema(c, 50),
        "rsi": rsi(c),
        "macd": line,
        "macd_signal": sig,
        "macd_hist": hist,
        "atr": atr(h, l, c),
    }


def bollinger(values, period=20, mult=2.0):
    mid, up, lo = [], [], []
    for i in range(len(values)):
        if i + 1 < period:
            mid.append(None); up.append(None); lo.append(None)
            continue
        w = values[i + 1 - period:i + 1]
        m = sum(w) / period
        sd = (sum((x - m) ** 2 for x in w) / period) ** 0.5
        mid.append(m); up.append(m + mult * sd); lo.append(m - mult * sd)
    return mid, up, lo


def vwap(candles):
    """VWAP يومي: يبدأ من جديد مع كل يوم تداول."""
    out, day, pv, vv = [], None, 0.0, 0.0
    for x in candles:
        d = x["t"][:10]
        if d != day:
            day, pv, vv = d, 0.0, 0.0
        tp = (x["high"] + x["low"] + x["close"]) / 3
        v = x["volume"] or 0
        pv += tp * v
        vv += v
        out.append(pv / vv if vv else tp)
    return out


def compute_scalp(candles, bb_len=20, bb_mult=2.0, rsi_len=14):
    c = [x["close"] for x in candles]
    v = [x["volume"] for x in candles]
    mid, up, lo = bollinger(c, bb_len, bb_mult)
    return {
        "t": [x.get("t", "") for x in candles],
        "close": c, "open": [x["open"] for x in candles], "high": [x["high"] for x in candles], "low": [x["low"] for x in candles],
        "vol": v, "vol_avg": sma(v, 20),
        "bb_mid": mid, "bb_up": up, "bb_lo": lo,
        "vwap": vwap(candles), "rsi": rsi(c, rsi_len),
        "atr": atr([x["high"] for x in candles], [x["low"] for x in candles], c),
    }
