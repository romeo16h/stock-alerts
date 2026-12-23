"""التعلّم: نموذج يتعلم أوزان المؤشرات لكل سهم (مع سياق السوق والوقت)، تعلّم من صفقات الفريق،
تعديل التنبيهات تلقائيًا، وتفاعل السهم مع الأخبار."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from indicators import ema

NY = ZoneInfo("America/New_York")
H = 30  # نتوقع بعد كم دقيقة
NAMES = ["فوق/تحت متوسط سعر اليوم", "بعده عن متوسط سعر اليوم", "الاتجاه القصير", "قوة الشراء (RSI)", "حركته آخر 5 دقائق", "حركته آخر 15 دقيقة",
         "حجم التداول مقارنة بالمعتاد", "مكانه في نطاق حركته", "أول ساعة من الجلسة", "آخر ساعة من الجلسة",
         "السوق (QQQ) فوق متوسطه", "حركة السوق آخر 15 دقيقة", "اتجاه السوق"]


def _sess(t):
    return "09:30" <= t[11:16] < "16:00"


def prep(bars, ind):
    """أعمدة جاهزة للحساب السريع."""
    c = np.array(ind["close"], float)
    e9, e21 = ema(ind["close"], 9), ema(ind["close"], 21)
    f = lambda a: np.array([np.nan if x is None else x for x in a], float)
    return {"t": [b["t"] for b in bars], "c": c, "vw": f(ind["vwap"]), "rsi": f(ind["rsi"]), "e9": f(e9), "e21": f(e21),
            "v": np.array(ind["vol"], float), "va": f(ind["vol_avg"]), "up": f(ind["bb_up"]), "lo": f(ind["bb_lo"])}


def _q_index(q):
    return {t: i for i, t in enumerate(q["t"])} if q else {}


def feats(P, i, Q=None, qi=None):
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
    j = qi.get(P["t"][i]) if (Q is not None and qi) else None
    if j is not None and j >= 21 and not np.isnan(Q["vw"][j]) and not np.isnan(Q["e9"][j]):
        qc = Q["c"]
        x += [1.0 if qc[j] >= Q["vw"][j] else -1.0, float(np.clip((qc[j] / qc[j - 15] - 1) * 100, -3, 3)),
              1.0 if Q["e9"][j] > Q["e21"][j] else -1.0]
    else:
        x += [0.0, 0.0, 0.0]
    return x


def dataset(P, Q=None, step=3):
    qi = _q_index(Q)
    X, y, d = [], [], []
    t, c = P["t"], P["c"]
    for i in range(21, len(t) - H, step):
        if not _sess(t[i]) or t[i][11:16] > "15:30" or t[i + H][:10] != t[i][:10]:
            continue
        x = feats(P, i, Q, qi)
        if x is None:
            continue
        X.append(x)
        y.append(1.0 if c[i + H] > c[i] else 0.0)
        d.append(t[i][:10])
    return np.array(X), np.array(y), d


def _fit(X, y, l2=None, iters=400, lr=0.3):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    n = len(y)
    l2 = l2 if l2 is not None else max(5.0, 0.05 * n)  # تنظيم قوي عشان ما يحفظ الماضي حفظ
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return mu, sd, w, b


def train(P, Q=None):
    """يتدرب على الأرشيف: 80% أول للتدريب و20% آخر للاختبار، وبعدها يتدرب على الكل."""
    X, y, d = dataset(P, Q)
    if len(y) < 300:
        return None
    days = sorted(set(d))
    cut = days[int(len(days) * 0.8)] if len(days) >= 5 else None
    acc = None
    if cut:
        tr = np.array([x < cut for x in d])
        if tr.sum() > 200 and (~tr).sum() > 50:
            mu, sd, w, b = _fit(X[tr], y[tr])
            p = 1 / (1 + np.exp(-(((X[~tr] - mu) / sd) @ w + b)))
            conf = (p >= 0.58) | (p <= 0.42)
            if conf.sum() >= 20:
                acc = {"hit": round(100 * float(((p[conf] >= 0.5) == (y[~tr][conf] == 1)).mean())), "n": int(conf.sum()),
                       "base": round(100 * float(y[~tr].mean()))}
    mu, sd, w, b = _fit(X, y)
    imp = sorted(range(len(w)), key=lambda k: -abs(w[k]))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": b, "n": int(len(y)), "days": len(days),
            "acc": acc, "top": [[NAMES[k], round(float(w[k]), 2)] for k in imp[:5]]}


def predict(M, P, Q=None):
    if not M:
        return None
    x = feats(P, len(P["c"]) - 1, Q, _q_index(Q) if Q else None)
    if x is None:
        return None
    z = (np.array(x) - np.array(M["mu"])) / np.array(M["sd"])
    w = np.array(M["w"])
    p = float(1 / (1 + np.exp(-(z @ w + M["b"]))))
    contrib = sorted(range(len(w)), key=lambda k: -abs(w[k] * z[k]))
    drv = [[NAMES[k], "ok" if w[k] * z[k] > 0 else "no"] for k in contrib[:4] if abs(w[k] * z[k]) > 0.05]
    return {"p": round(100 * p), "drivers": drv, "acc": M.get("acc"), "n": M["n"], "days": M["days"], "top": M["top"]}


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
