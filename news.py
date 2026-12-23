"""ملخص أخبار السهم بالقواعد (بدون ذكاء اصطناعي مدفوع): تصنيف، وسم إيجابي/سلبي، أهمية، وإزالة التكرار."""
import re
from datetime import datetime, timedelta, timezone

CATS = [  # (المفتاح، الاسم، الوزن، كلمات)
    ("analysts", "🏦 المحللين", 3, r"upgrade|downgrade|price target|\brating|overweight|underweight|outperform|underperform|initiat|top picks?|analyst|reiterat|\bneutral\b|buy rating|sell rating"),
    ("earnings", "💰 أرباح ونتائج", 3, r"earnings|revenue|\beps\b|quarter|\bq[1-4]\b|estimates?|guidance|outlook|results|forecast|profit|\bsales\b"),
    ("risk", "⚖️ تنظيمي ومخاطر", 3, r"probe|investigat|lawsuit|\bsue|\bsec\b|antitrust|\bban\b|banned|curbs?|export|tariff|sanction|\bfine[sd]?\b|recall|\bdoj\b|\bftc\b|regulat|veto|subpoena|fraud|hack|outage"),
    ("deals", "🤝 صفقات وشراكات", 2, r"acqui|\bdeal\b|merger|partner|stake|buyback|repurchase|invest|contract|agreement|order[s]? from|ipo|spin.?off|bid\b"),
    ("products", "🚀 منتجات وتقنية", 1, r"launch|unveil|product|release|chip|model|platform|roadmap|ai\b"),
    ("people", "👤 الإدارة", 1, r"\bceo\b|\bcfo\b|founder|succession|resign|appoint|steps down|insider|sells? shares|buys? shares"),
]
OTHER = ("market", "📊 السوق العام", 0.5)
POS = r"beat|beats|surge|soar|jump|rall(y|ies)|upgrade|raise[sd]?|record|gain|rise[sn]?|rising|strong|outperform|bullish|tops\b|higher|boost|win[s]?\b|approv|expand|optimis|rebound|climb"
NEG = r"miss(es)?\b|fall[s]?|fell|drop|plunge|slump|downgrade|\bcut[s]?\b|probe|lawsuit|\bban\b|curbs?|weak|warn|lower|bearish|declin|slide|tumble|risk|doubt|concern|fear|sell.?off|halt|delay|loss|slash|stumble|sink|crash|underperform|veto|sanction|off .{0,25}(picks?|list)|remove[sd]? from"
SRC = {"reuters": 1.5, "bloomberg": 1.5, "wsj": 1.5, "wall street journal": 1.5, "cnbc": 1.4, "barron": 1.4,
       "financial times": 1.5, "marketwatch": 1.2, "investing.com": 1.0, "yahoo": 1.0, "the information": 1.3,
       "benzinga": 0.8, "stocktwits": 0.8, "motley fool": 0.6, "zacks": 0.6, "seeking alpha": 0.7, "insidermonkey": 0.5}
STRONG = {"earnings", "analysts", "risk", "deals"}


def _src_w(s):
    s = (s or "").lower()
    return next((w for k, w in SRC.items() if k in s), 0.9)


def classify(title):
    tl = title.lower()
    for key, name, w, rx in CATS:
        if re.search(rx, tl):
            return key, name, w
    return OTHER


def sentiment(title):
    tl = title.lower()
    p, n = len(re.findall(POS, tl)), len(re.findall(NEG, tl))
    return "pos" if p > n else "neg" if n > p else "neu"


def _words(t):
    return set(w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3)


def parse(rows, tz):
    out = []
    for r in rows:
        title = (r.get("Title") or "").strip()
        if not title:
            continue
        try:
            dt = datetime.strptime((r.get("Date") or "").strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz)
        except ValueError:
            continue
        out.append({"title": title, "source": (r.get("Source") or "").strip(), "url": (r.get("Url") or "").strip(),
                    "dt": dt})
    return out


def summarize(items, ticker, company=None, now=None, hours=48):
    now = now or datetime.now(timezone.utc)
    recent = [x for x in items if now - x["dt"] <= timedelta(hours=hours)]
    if len(recent) < 5:
        hours = 24 * 7
        recent = [x for x in items if now - x["dt"] <= timedelta(hours=hours)]
    recent.sort(key=lambda x: x["dt"], reverse=True)
    names = {ticker.lower()} | ({company.split()[0].lower()} if company else set())
    kept, seen = [], []
    for x in recent:  # إزالة التكرار (عناوين متشابهة)
        ws = _words(x["title"])
        if any(len(ws & s) / max(1, len(ws | s)) > 0.55 for s in seen):
            continue
        seen.append(ws)
        key, cname, cw = classify(x["title"])
        sent = sentiment(x["title"])
        age_h = (now - x["dt"]).total_seconds() / 3600
        mention = 1 if any(n and n in x["title"].lower() for n in names) else 0
        imp = round(cw * _src_w(x["source"]) + mention + max(0, 2 - age_h / 12), 2)
        kept.append({"title": x["title"], "source": x["source"], "url": x["url"], "t": x["dt"].isoformat(),
                     "cat": key, "cat_ar": cname, "sent": sent, "imp": imp})
    pos = sum(1 for x in kept if x["sent"] == "pos")
    neg = sum(1 for x in kept if x["sent"] == "neg")
    neu = len(kept) - pos - neg
    wpos = sum(x["imp"] for x in kept if x["sent"] == "pos")
    wneg = sum(x["imp"] for x in kept if x["sent"] == "neg")
    mood = "pos" if wpos > wneg * 1.3 and pos >= 2 else "neg" if wneg > wpos * 1.3 and neg >= 2 else "mixed"
    by = {}
    for x in kept:
        by.setdefault(x["cat"], []).append(x)
    order = [c[0] for c in CATS] + ["market"]
    topic = max(by.items(), key=lambda kv: sum(x["imp"] for x in kv[1]))[0] if by else None
    groups = [{"cat": c, "name": by[c][0]["cat_ar"], "items": sorted(by[c], key=lambda x: -x["imp"])[:5]}
              for c in order if c in by]
    top = sorted(kept, key=lambda x: -x["imp"])[:5]
    return {"n": len(kept), "hours": hours, "pos": pos, "neg": neg, "neu": neu, "mood": mood,
            "topic": topic, "topic_ar": by[topic][0]["cat_ar"] if topic else None, "groups": groups, "top": top}


def flag(summary, now=None):
    """أقوى خبر خلال 24 ساعة (للحكم على الدخول/البيع): ('no'|'ok', نص) أو None."""
    if not summary:
        return None
    now = now or datetime.now(timezone.utc)
    best = None
    for x in summary["top"]:
        if x["cat"] not in STRONG or x["sent"] == "neu":
            continue
        if now - datetime.fromisoformat(x["t"]) > timedelta(hours=24) or x["imp"] < 3:
            continue
        if not best or x["imp"] > best["imp"]:
            best = x
    if not best:
        return None
    return ("ok" if best["sent"] == "pos" else "no",
            f"خبر {'إيجابي' if best['sent'] == 'pos' else 'سلبي'} ({best['cat_ar'].split(' ', 1)[-1]}): {best['title'][:90]}")


def text(t, s, when_line):
    mood = {"pos": "🟢 إيجابي", "neg": "🔴 سلبي", "mixed": "🟡 مختلط"}[s["mood"]]
    span = "آخر يومين" if s["hours"] == 48 else "آخر أسبوع" if s["hours"] >= 168 else f"آخر {s['hours']} ساعة"
    L = [f"📰 أخبار {t} · {span}",
         f"الجو العام: {mood} (إيجابي {s['pos']} · سلبي {s['neg']} · محايد {s['neu']})"]
    if s["topic_ar"]:
        L.append(f"أكثر موضوع: {s['topic_ar']}")
    L.append("━━━━━━━━━━")
    ic = {"pos": "🟢", "neg": "🔴", "neu": "⚪"}
    for x in s["top"]:
        L.append(f"{ic[x['sent']]} {x['title']}\n   {x['cat_ar']} · {x['source']}")
    L += ["━━━━━━━━━━", "الوسم بالكلمات وقد يخطئ · افتح التطبيق للروابط", when_line]
    return "\n".join(L)
