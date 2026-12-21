"""تحليل إحصائي تاريخي على الشموع اليومية — احتمالات مبنية على تاريخ السهم."""
from datetime import datetime, timedelta
import math

DAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة"]
MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
             "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]


def _pct(a, b):
    return round(100.0 * a / b) if b else None


def _date(x):
    return datetime.strptime(x["t"][:10], "%Y-%m-%d")


def analyze(daily, move_pct=3.0, horizon=5, earnings_raw=None, years=5):
    d = daily[-(252 * years + 30):]
    if len(d) < 120:
        raise ValueError("تاريخ قليل")
    c = [x["close"] for x in d]
    n = len(c)
    r = [c[i] / c[i - 1] - 1 for i in range(1, n)]  # r[i-1] = عائد اليوم i
    out = {"days": n, "from": d[0]["t"][:10], "to": d[-1]["t"][:10]}

    # 1) احتمال الصعود
    def up_after(k):
        tot = up = 0
        for i in range(n - k):
            tot += 1
            up += c[i + k] > c[i]
        return {"rate": _pct(up, tot), "n": tot}
    out["up"] = {"1": up_after(1), "5": up_after(5), "21": up_after(21)}

    # 2) وضع مثل اليوم: سلسلة أيام نازلة/طالعة ورا بعض، أو حركة كبيرة اليوم
    sd = (sum(x * x for x in r) / len(r) - (sum(r) / len(r)) ** 2) ** 0.5
    last = r[-1]
    k, sign = 0, (1 if last > 0 else -1)
    for x in reversed(r):
        if (x > 0) == (sign > 0) and x != 0:
            k += 1
        else:
            break
    if abs(last) >= 2 * sd:
        label = f"{'قفز' if last > 0 else 'نزل'} {abs(last) * 100:.1f}% اليوم"
        match = lambda j: (r[j] > 0) == (last > 0) and abs(r[j]) >= 2 * sd
    else:
        k = min(k, 5)
        label = (f"{'طالع' if sign > 0 else 'نازل'} {k} {'أيام' if 3 <= k <= 10 else 'يوم'} ورا بعض"
                 if k >= 2 else f"{'طلع' if sign > 0 else 'نزل'} اليوم")

        def match(j):
            if j - k + 1 < 0:
                return False
            if any((r[j - q] > 0) != (sign > 0) or r[j - q] == 0 for q in range(k)):
                return False
            return j - k < 0 or (r[j - k] > 0) != (sign > 0)  # السلسلة بالضبط k
    nxt = [r[j + 1] for j in range(len(r) - 1) if match(j)]
    out["pattern"] = {"label": label, "n": len(nxt),
                      "up_rate": _pct(sum(1 for x in nxt if x > 0), len(nxt)) if nxt else None,
                      "avg_next": round(100 * sum(nxt) / len(nxt), 2) + 0.0 if nxt else None}

    # 3) نطاق الحركة
    m = move_pct / 100.0
    hit_up = hit_dn = tot = 0
    for i in range(n - horizon):
        hi = max(x["high"] for x in d[i + 1:i + 1 + horizon])
        lo = min(x["low"] for x in d[i + 1:i + 1 + horizon])
        tot += 1
        hit_up += hi >= c[i] * (1 + m)
        hit_dn += lo <= c[i] * (1 - m)
    out["range"] = {"sd": round(sd * 100, 2), "move": move_pct, "horizon": horizon,
                    "reach_up": _pct(hit_up, tot), "reach_dn": _pct(hit_dn, tot)}

    # 4) أكبر نزول من قمة خلال سنة
    peak, mdd = 0, 0.0
    for x in c[-252:]:
        peak = max(peak, x)
        mdd = min(mdd, x / peak - 1)
    out["max_dd"] = round(mdd * 100, 1)
    out["from_high"] = round((c[-1] / max(c[-252:]) - 1) * 100, 1)

    # 5) التوقيت: أيام الأسبوع + نفس الشهر في السنين اللي فاتت
    wd = {i: [0, 0] for i in range(5)}
    for i in range(1, n):
        w = _date(d[i]).weekday()
        if w < 5:
            wd[w][0] += 1
            wd[w][1] += r[i - 1] > 0
    rates = {w: _pct(v[1], v[0]) for w, v in wd.items() if v[0] >= 20}
    best = max(rates, key=rates.get) if rates else None
    out["weekday"] = {"best": DAYS_AR[best] if best is not None else None,
                      "best_rate": rates.get(best), "all": {DAYS_AR[w]: v for w, v in rates.items()}}
    today = _date(d[-1])
    mon = today.month
    yrs = []
    for y in sorted({_date(x).year for x in d}):
        if y == today.year and mon >= today.month:
            continue
        inm = [x for x in d if _date(x).year == y and _date(x).month == mon]
        before = [x for x in d if _date(x) < datetime(y, mon, 1)]
        if inm and before:
            yrs.append((y, inm[-1]["close"] / before[-1]["close"] - 1))
    out["month"] = {"name": MONTHS_AR[mon - 1], "years": len(yrs), "green": sum(1 for _, v in yrs if v > 0),
                    "avg": round(100 * sum(v for _, v in yrs) / len(yrs), 1) if yrs else None}

    # 6) الأرباح (تقديري): نرجع كل ربع سنة من آخر موعد معروف وناخذ أكبر حركة حوله
    out["earnings"] = None
    base = _parse_earn(earnings_raw)
    if base:
        while base > today:
            base -= timedelta(days=91)
        moves = []
        for q in range(8):
            tgt = base - timedelta(days=91 * q)
            idx = [i for i in range(1, n) if abs((_date(d[i]) - tgt).days) <= (2 if q == 0 else 6)]
            if not idx:
                continue
            i = max(idx, key=lambda j: abs(r[j - 1]))
            moves.append(r[i - 1])
        if len(moves) >= 3:
            out["earnings"] = {"n": len(moves), "avg_abs": round(100 * sum(abs(x) for x in moves) / len(moves), 1),
                               "up": sum(1 for x in moves if x > 0)}
    return out


def _parse_earn(raw):
    if not raw:
        return None
    txt = str(raw).replace(" AMC", "").replace(" BMO", "").strip()
    for f in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y"):
        try:
            return datetime.strptime(txt, f)
        except ValueError:
            pass
    return None


def text(t, price, s, when_line):
    u = s["up"]
    L = [f"📊 تحليل إحصائي {t} · {price:,.2f}$", f"آخر {s['days']:,} يوم تداول ({s['from'][:4]}–{s['to'][:4]})", "━━━━━━━━━━",
         "احتمال الصعود (تاريخيًا):",
         f"• يقفل أخضر بكرة: {u['1']['rate']}%",
         f"• أعلى بعد أسبوع: {u['5']['rate']}%",
         f"• أعلى بعد شهر: {u['21']['rate']}%"]
    p = s["pattern"]
    if p["n"] >= 10:
        L += ["", f"وضع مثل اليوم ({p['label']}):",
              f"• طلع اليوم اللي بعده {p['up_rate']}% من {p['n']} مرة",
              f"• متوسط الحركة بعدها {p['avg_next']:+.2f}%"]
    g = s["range"]
    L += ["", "نطاق الحركة:", f"• اليوم العادي ±{g['sd']}%",
          f"• يوصل +{g['move']:g}% خلال {g['horizon']} أيام: {g['reach_up']}%",
          f"• ينزل −{g['move']:g}% خلال {g['horizon']} أيام: {g['reach_dn']}%",
          f"• أكبر نزول من قمة خلال سنة: {s['max_dd']}% · بعده الحين عن القمة {s['from_high']}%"]
    w, m = s["weekday"], s["month"]
    L += ["", "التوقيت:"]
    if w["best"]:
        L.append(f"• أفضل يوم بالأسبوع: {w['best']} ({w['best_rate']}% أخضر)")
    if m["years"]:
        L.append(f"• {m['name']} تاريخيًا: أخضر {m['green']} من {m['years']} سنوات (متوسط {m['avg']:+.1f}%)")
    e = s["earnings"]
    if e:
        L += ["", "الأرباح (تقديري):", f"• حركة السهم بعد الإعلان ±{e['avg_abs']}% (آخر {e['n']})",
              f"• صعد بعد الإعلان {e['up']} من {e['n']}"]
    L += ["━━━━━━━━━━", "احتمالات من التاريخ وما تضمن المستقبل", when_line]
    return "\n".join(L)


def overnight(daily, c1=None, years=2):
    """دخول اليوم ولا انتظار افتتاح بكرة؟ فجوة الافتتاح تاريخيًا + حركة أول 30 دقيقة."""
    d = daily[-(252 * years + 2):]
    if len(d) < 60:
        return None
    gaps, gaps_up_day, gaps_dn_day = [], [], []
    for i in range(1, len(d) - 1):
        g = d[i + 1]["open"] / d[i]["close"] - 1
        gaps.append(g)
        (gaps_up_day if d[i]["close"] > d[i - 1]["close"] else gaps_dn_day).append(g)
    today_up = d[-1]["close"] > d[-2]["close"]
    same = gaps_up_day if today_up else gaps_dn_day
    pct = lambda xs, f: round(100 * sum(1 for x in xs if f(x)) / len(xs)) if xs else None
    avg = lambda xs: round(100 * sum(xs) / len(xs), 2) + 0.0 if xs else None
    out = {"n": len(gaps), "down": pct(gaps, lambda x: x < 0), "avg": avg(gaps),
           "abs": round(100 * sum(abs(x) for x in gaps) / len(gaps), 2),
           "big": pct(gaps, lambda x: abs(x) >= 0.02),
           "today": "up" if today_up else "down", "same_n": len(same),
           "same_down": pct(same, lambda x: x < 0), "same_avg": avg(same)}
    # أول 30 دقيقة بعد الافتتاح (من شموع الدقيقة): كم ينزل تحت سعر الافتتاح عادة
    if c1:
        days = sorted({x["t"][:10] for x in c1})
        dips, ends = [], []
        for dd in days:
            bars = [x for x in c1 if x["t"][:10] == dd and "09:30" <= x["t"][11:16] < "10:00"]
            if len(bars) >= 20:
                o = bars[0]["open"]
                dips.append(min(x["low"] for x in bars) / o - 1)
                ends.append(bars[-1]["close"] / o - 1)
        if dips:
            dips.sort()
            out["open30"] = {"days": len(dips), "dip_med": round(100 * dips[len(dips) // 2], 2),
                             "dip_03": pct(dips, lambda x: x <= -0.003), "end_up": pct(ends, lambda x: x > 0)}
    return out
