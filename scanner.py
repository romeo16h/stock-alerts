"""ماسح الأسهم: يسحب من Finviz Elite، يحلل، يرسل تنبيهات تيليجرام، وينشر data.json للوحة.

الأوضاع (MODE):
  loop   — يشتغل كل دقيقة خلال ساعات السوق الأمريكي (الافتراضي للجدولة)
  test   — دورة واحدة الحين حتى لو السوق مقفل، ويرسل ملخص على تيليجرام
  chatid — يرسل لك رقم المحادثة (Chat ID) على تيليجرام
"""
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import crypto_box
import history
import stats
import news
import monitor
import archive
import learn
import ml
import indicators
import strategies

ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
NY = ZoneInfo("America/New_York")
import numpy as np

FINVIZ_TOKEN = os.environ.get("FINVIZ_TOKEN", "")
TG_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")
GH_TOKEN = os.environ.get("GITHUB_TOKEN", "")
REPO = os.environ.get("GITHUB_REPOSITORY", "")
MODE = os.environ.get("MODE", "loop")
DEADLINE_MIN = int(os.environ.get("DEADLINE_MINUTES", "345"))
STATE_KEY = os.environ.get("STATE_KEY", "")
OFFLINE_DIR = os.environ.get("OFFLINE_DIR")  # للاختبار المحلي فقط

SECRETS = [s for s in (FINVIZ_TOKEN, TG_TOKEN, STATE_KEY, os.environ.get("WHATSAPP_APIKEY", "")) if s]


def log(msg):
    for s in SECRETS:
        msg = msg.replace(s, "***")
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


# ---------------- جلب البيانات ----------------
_last_req = [0.0]


def http_get(url, headers=None, data=None):
    wait = 0.6 - (time.time() - _last_req[0])  # احترام حد Finviz: 10 طلبات / 5 ثوانٍ
    if wait > 0 and "finviz" in url:
        time.sleep(wait)
    _last_req[0] = time.time()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "stock-alerts/1.0", **(headers or {})})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read().decode("utf-8-sig", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(5)
                continue
            raise RuntimeError(f"HTTP {e.code}") from None
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
                continue
            raise RuntimeError(type(e).__name__) from None


def finviz_csv(path, params):
    if OFFLINE_DIR:
        name = f"{path.replace('/', '_').split('.')[0]}_{params.get('t', 'all').replace(',', '_')}_{params.get('p', params.get('v', ''))}.csv"
        with open(os.path.join(OFFLINE_DIR, name), encoding="utf-8") as f:
            text = f.read()
    else:
        q = urllib.parse.urlencode({**params, "auth": FINVIZ_TOKEN})
        text = http_get(f"{CFG['finviz_base']}/{path}?{q}")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise RuntimeError(f"{path}: رد فاضي")
    return rows


def num(v):
    if v is None:
        return None
    v = str(v).strip().replace(",", "")
    if v in ("", "-", "N/A"):
        return None
    mult = 1
    if v.endswith("%"):
        v = v[:-1]
    elif v[-1:] in "KMBT":
        mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[v[-1]]
        v = v[:-1]
    try:
        return float(v) * mult
    except ValueError:
        return None


def mcap(v):
    # Finviz يصدّر القيمة السوقية بالملايين
    return v * 1e6 if v is not None and v < 1e8 else v


def pick(row, *names):
    norm = {k.strip().lower(): v for k, v in row.items() if k}
    for n in names:
        if n.lower() in norm:
            return norm[n.lower()]
    return None


def candles(ticker, tf):
    rows = finviz_csv("export/stock", {"t": ticker, "p": tf})
    out = []
    for r in rows:
        o, h, l, c = (num(pick(r, k)) for k in ("Open", "High", "Low", "Close"))
        if None in (o, h, l, c):
            continue
        out.append({"t": pick(r, "Date", "Datetime", "Time") or "", "open": o, "high": h, "low": l,
                    "close": c, "volume": num(pick(r, "Volume")) or 0})
    def key(x):
        # Finviz يكتب الساعة بنظام 24 ومعها AM/PM (مثل 13:00 PM) — نشيل اللاحقة ونقرأها 24 ساعة
        raw = x["t"].strip()
        stripped = raw[:-2].strip() if raw[-2:] in ("AM", "PM") else raw
        for cand in (stripped, raw):
            for f in ("%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y", "%Y-%m-%d"):
                try:
                    return datetime.strptime(cand, f)
                except ValueError:
                    pass
        for fmt_ in ("%m/%d/%Y %I:%M %p", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S",
                     "%m/%d/%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(x["t"].strip(), fmt_)
            except ValueError:
                pass
        return None
    keys = [key(x) for x in out]
    good = [(x, k) for x, k in zip(out, keys) if k]
    if len(good) >= len(out) * 0.95:  # لو سطر أو سطرين بصيغة غريبة نتجاهلهم
        out = [x for x, _ in good]
        for x, k in good:
            x["t"] = k.strftime("%Y-%m-%d %H:%M")
        out.sort(key=lambda x: x["t"])
    return out


def fundamentals(tickers):
    cols = ",".join(str(i) for i in range(0, 80))
    rows = finviz_csv("export.ashx", {"v": "152", "t": ",".join(tickers), "c": cols})
    out = {}
    for r in rows:
        t = (pick(r, "Ticker") or "").strip()
        if not t:
            continue
        price, chg = num(pick(r, "Price")), num(pick(r, "Change"))
        out[t] = {
            "company": pick(r, "Company"),
            "sector": pick(r, "Sector"),
            "market_cap": mcap(num(pick(r, "Market Cap"))),
            "pe": num(pick(r, "P/E")),
            "fpe": num(pick(r, "Forward P/E", "Fwd P/E")),
            "peg": num(pick(r, "PEG")),
            "eps_next_y": num(pick(r, "EPS Next Y", "EPS growth next year", "EPS next Y")),
            "target": num(pick(r, "Target Price")),
            "recom": num(pick(r, "Analyst Recom", "Recom")),
            "atr_d": num(pick(r, "Average True Range", "ATR (14)", "ATR")),
            "sma50_pct": num(pick(r, "50-Day Simple Moving Average", "SMA50")),
            "sma200_pct": num(pick(r, "200-Day Simple Moving Average", "SMA200")),
            "earnings": pick(r, "Earnings Date", "Earnings"),
            "prev_close": price / (1 + chg / 100) if price and chg is not None else None,
            "float_m": num(pick(r, "Shares Float")),           # بالملايين
            "shares_m": num(pick(r, "Shares Outstanding")),    # بالملايين
            "short_float": num(pick(r, "Short Float")),
            "avg_vol_k": num(pick(r, "Average Volume")),       # بالآلاف
            "beta": num(pick(r, "Beta")),
        }
        h52, l52 = num(pick(r, "52-Week High")), num(pick(r, "52-Week Low"))
        if price and h52 is not None and h52 > -100:
            out[t]["high52"] = round(price / (1 + h52 / 100), 2)
        if price and l52 is not None and l52 > -100:
            out[t]["low52"] = round(price / (1 + l52 / 100), 2)
    return out


# ---------------- التقييم ----------------
def clamp(x):
    return max(0, min(100, round(x)))


def fund_score(f, price):
    s, why = 50, []
    tgt = f.get("target")
    if tgt and price:
        up = (tgt / price - 1) * 100
        s += max(-20, min(20, up))
        why.append(f"هدف المحللين {'أعلى' if up >= 0 else 'أقل'} من السعر بـ {abs(up):.0f}%")
    if f.get("recom"):
        s += (3 - f["recom"]) * 7.5
    if f.get("fpe") and f.get("pe") and f["fpe"] < f["pe"]:
        s += 5
    peg = f.get("peg")
    if peg:
        s += 10 if peg < 1 else 3 if peg < 2 else -7 if peg > 3 else 0
    g = f.get("eps_next_y")
    if g is not None:
        s += 5 if g > 15 else -5 if g < 0 else 0
    return clamp(s), why


def tech_score(ind, i):
    s, why = 50, []
    c, vw, mid, r = ind["close"][i], ind["vwap"][i], ind["bb_mid"][i], ind["rsi"][i]
    if vw:
        s += 15 if c > vw else -15
        why.append("فوق VWAP" if c > vw else "تحت VWAP")
    if mid:
        s += 10 if c > mid else -10
    if r is not None:
        s += (r - 50) / 20 * 8 if 30 <= r <= 70 else (6 if r < 30 else -6)
    va = ind["vol_avg"][i]
    if va and ind["vol"][i] > 1.5 * va:
        s += 5
        why.append("حجم أعلى من المتوسط")
    return clamp(s), why


# ---------------- التنبيهات: تيليجرام + إشعارات التطبيق ----------------
ROUTE = {}  # uid -> إعدادات الحساب (عشان نعرف وين نرسل لكل واحد)


def register_states(US, states):
    for u in US:
        ROUTE[u["id"]] = states[u["id"]]["settings"]


def _route(uid):
    if uid not in ROUTE:
        u = next((x for x in users() if x["id"] == uid), None)
        ROUTE[uid] = load_state(u["file"])["settings"] if u else {}
    return ROUTE[uid]


def _tg_target(uid, S):
    c = str(S.get("telegram_chat_id") or "").strip()
    c = "" if c in ("0", "None") else c
    return c or (TG_CHAT if uid == users()[0]["id"] else "")


def vapid():
    """مفتاح إشعارات التطبيق (VAPID) — مشتق من كلمة سر الفريق، فما يحتاج سر جديد."""
    if not STATE_KEY:
        return None, None
    import base64
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives import hashes, serialization
    seed = HKDF(hashes.SHA256(), 32, salt=b"radar-vapid", info=b"vapid-p256").derive(STATE_KEY.encode())
    n = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
    priv = ec.derive_private_key(int.from_bytes(seed, "big") % (n - 1) + 1, ec.SECP256R1())
    pub = priv.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return priv, base64.urlsafe_b64encode(pub).decode().rstrip("=")


def push_send(subs, text):
    if not subs:
        return
    if OFFLINE_DIR:
        print(f"---- PUSH ×{len(subs)} ----\n" + text)
        return
    try:
        from pywebpush import webpush
        from py_vapid import Vapid01
    except ImportError:
        log("مكتبة الإشعارات غير مثبتة")
        return
    priv, _ = vapid()
    if not priv:
        return
    v = Vapid01(private_key=priv)
    lines = text.split("\n")
    body = json.dumps({"title": lines[0][:80], "body": "\n".join(lines[1:])[:400]}, ensure_ascii=False)
    for sub in subs:
        try:
            webpush(sub, body, vapid_private_key=v, vapid_claims={"sub": "mailto:radar@example.com"}, ttl=3600)
        except Exception as e:
            log(f"فشل إشعار التطبيق: {str(e)[:120]}")


ALERT_LOG = []  # كل تنبيه انرسل في هالدورة — ينحفظ في سجل التنبيهات 🔔


ALERT_SYM = [None]  # السهم اللي نرسل عنه الحين (عشان زر إيقاف تنبيهات السهم)


def deliver(uid, text):
    """يرسل للحساب حسب اختياره: تيليجرام، إشعار التطبيق، أو الاثنين."""
    S0 = _route(uid)
    if ALERT_SYM[0] and ALERT_SYM[0] in (S0.get("muted") or []):
        log(f"{ALERT_SYM[0]}: تنبيهاته موقفة عند {uid} — ما أرسلت")
        return
    ALERT_LOG.append({"u": uid, "t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "x": text[:900]})
    S = _route(uid)
    if S.get("notify_tg", True):
        c = _tg_target(uid, S)
        if c:
            _tg_raw(text, c)
    if S.get("notify_app"):
        push_send([x for x in (S.get("push_subs") or []) if isinstance(x, dict) and x.get("endpoint")], text)


def tg_send(text, chat=None):
    """chat: "user:<id>" = حساب (حسب اختياره)، بدون = المالك، رقم = محادثة تيليجرام مباشرة."""
    if chat is None or chat == TG_CHAT:
        return deliver(users()[0]["id"], text)
    if str(chat).startswith("user:"):
        return deliver(str(chat)[5:], text)
    return _tg_raw(text, chat)


def _tg_raw(text, chat):
    if not (TG_TOKEN and chat):
        log("تيليجرام غير مضبوط — تخطيت الإرسال")
        return
    if OFFLINE_DIR:
        print("---- TELEGRAM ----\n" + text)
        return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        http_get(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", data=data)
    except Exception as e:
        log(f"فشل إرسال تيليجرام: {e}")


def send_email(subject, body):
    """يرسل إيميل عن طريق SMTP (Gmail افتراضيًا) — الإعدادات من Secrets."""
    import smtplib
    from email.mime.text import MIMEText
    user, pw = os.environ.get("EMAIL_ADDRESS", ""), os.environ.get("EMAIL_APP_PASSWORD", "")
    to = os.environ.get("EMAIL_TO", "") or user
    host = os.environ.get("EMAIL_SMTP", "") or "smtp.gmail.com"
    if not (user and pw):
        log("الإيميل غير مضبوط — تخطيت الإرسال")
        return False
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    try:
        with smtplib.SMTP_SSL(host, 465, timeout=20) as s:
            s.login(user, pw)
            s.send_message(msg)
        log("أرسلت الإيميل")
        return True
    except Exception as e:
        log(f"فشل إرسال الإيميل ({type(e).__name__})")
        return False


def send_whatsapp(text):
    """واتساب عن طريق CallMeBot (مجاني للاستخدام الشخصي)."""
    phone, key = os.environ.get("WHATSAPP_PHONE", ""), os.environ.get("WHATSAPP_APIKEY", "")
    if not (phone and key):
        log("واتساب غير مضبوط — تخطيت الإرسال")
        return False
    q = urllib.parse.urlencode({"phone": phone, "text": text, "apikey": key})
    try:
        http_get(f"https://api.callmebot.com/whatsapp.php?{q}")
        log("أرسلت رسالة واتساب")
        return True
    except Exception as e:
        log(f"فشل إرسال واتساب ({e})")
        return False


def send_recovery():
    if not STATE_KEY:
        log("STATE_KEY مو موجود في Secrets")
        return
    text = ("🔑 طلب استرجاع كلمة سر الصفقات — رادار الأسهم\n\n"
            f"كلمة السر: {STATE_KEY}\n\n"
            "إذا ما طلبتها أنت، غيّرها من GitHub Secrets ومن إعدادات التطبيق. واحذف هالرسالة بعد ما تستخدمها.")
    _tg_raw(text, TG_CHAT)  # كلمة السر: تيليجرام فقط (ما تطلع كإشعار على شاشة القفل)
    send_whatsapp(text)
    log("انتهى طلب الاسترجاع")


def send_chat_id():
    txt = http_get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates")
    chats = {u["message"]["chat"]["id"] for u in json.loads(txt).get("result", []) if "message" in u}
    if not chats:
        log("ما لقيت رسائل. أرسل أي رسالة للبوت وشغّل الوضع مرة ثانية.")
        return
    for c in chats:
        tg_send(f"رقم المحادثة (Chat ID) حقك هو:\n{c}\nانسخه وحطه في GitHub Secrets باسم TELEGRAM_CHAT_ID", chat=c)
    log("أرسلت رقم المحادثة على تيليجرام.")


def bot_username():
    try:
        return json.loads(http_get(f"https://api.telegram.org/bot{TG_TOKEN}/getMe"))["result"]["username"]
    except Exception:
        return None


def run_tglink():
    """ربط تيليجرام الموظف: يدور على رسالة /start <الكود> ويحفظ رقم المحادثة لحسابه."""
    import re
    uid = str(os.environ.get("REQ_USER", "")).strip()
    code = str(os.environ.get("REQ_ID", "")).strip()
    US = users()
    u = next((x for x in US if x["id"] == uid), None)
    if not u or uid == US[0]["id"] or not re.fullmatch(r"(admin)?[a-z0-9]{6,20}", code):
        log("طلب ربط غير صالح")
        return
    chat, name = None, ""
    mine = str(load_state(u["file"])["settings"].get("telegram_chat_id") or "").strip()
    if code.startswith("admin") and mine:  # تحقق من المالك: الحساب مربوط — نرسل رسالة تجربة
        _tg_raw(f"✅ تيليجرام مربوط بحساب {u['name']} في رادار الأسهم\nهذي رسالة تجربة — من هنا بتوصلك تنبيهاتك.", mine)
        log(f"{uid}: مربوط من قبل — أرسلت رسالة تجربة")
        return
    for _ in range(6):  # ننتظر لين يضغط Start (حوالي دقيقة)
        try:
            res = json.loads(http_get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates")).get("result", [])
        except Exception:
            res = []
        for upd in res:
            m = upd.get("message") or {}
            if (m.get("text") or "").strip() in (f"/start {code}", f"/start {uid}-{code}"):
                chat = m["chat"]["id"]
                name = m["chat"].get("first_name") or ""
        if chat:
            break
        time.sleep(10)
    out = {"id": code, "at": datetime.now(timezone.utc).isoformat()}
    if code.startswith("admin"):
        out["force"] = True
    if chat:
        out["chat_id"] = str(chat)
        tg_send(f"✅ تم ربط تيليجرام بحساب {u['name']} في رادار الأسهم\nبتوصلك هنا تنبيهات صفقاتك وتنبيهات الأسعار والفرص.", chat=chat)
        log(f"تم ربط تيليجرام {uid}")
    else:
        out["error"] = "ما لقيت ضغطة Start — افتح البوت واضغط Start وجرّب مرة ثانية"
        log(f"ما لقيت رسالة الربط لـ {uid}")
    put_state_file(f"tglink_{uid}.json", out)


def auto_link(prev, out):
    """ربط تيليجرام تلقائي: أي "/start <الحساب>-<الكود>" وصل للبوت نربطه بالحساب بدون ما يضغط تأكيد."""
    import re
    done = set(prev.get("_tgh") or [])
    if not TG_TOKEN or OFFLINE_DIR:
        out["_tgh"] = list(done)
        return
    try:
        res = json.loads(http_get(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates")).get("result", [])
    except Exception:
        res = []
    US = users()
    for upd in res:
        uid_ = upd.get("update_id")
        m = upd.get("message") or {}
        mt = re.fullmatch(r"/start ([a-z0-9]+)-([a-z0-9]{6,20})", (m.get("text") or "").strip())
        if not mt or uid_ in done:
            continue
        done.add(uid_)
        uid, code = mt.groups()
        u = next((x for x in US if x["id"] == uid), None)
        if not u or uid == US[0]["id"]:
            continue
        put_state_file(f"tglink_{uid}.json", {"id": code, "chat_id": str(m["chat"]["id"]),
                                               "at": datetime.now(timezone.utc).isoformat()})
        _tg_raw(f"✅ تم ربط تيليجرام بحساب {u['name']} في رادار الأسهم\nافتح التطبيق مرة وحدة عشان يتفعّل.", m["chat"]["id"])
        log(f"ربط تلقائي لتيليجرام {uid}")
    out["_tgh"] = sorted(done)[-200:]


# ---------------- النشر للوحة ----------------
def load_previous():
    if OFFLINE_DIR or not (GH_TOKEN and REPO):
        return {}
    try:
        txt = http_get(f"https://api.github.com/repos/{REPO}/contents/data.json?ref=data",
                       headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github.raw"})
        return open_box(json.loads(txt), "ملف البيانات") or {}
    except Exception:
        return {}


DEFAULT_SETTINGS = {
    "capital_sar": 300000, "lots": [10, 30, 50, 100],
    "stop_pct": 0.5, "target_pct": 0.3,
    "time_stop_enabled": False, "time_stop_min": 5,
    "max_adds": 3, "add_spacing_pct": 0.3,
    "bb_len": 20, "bb_mult": 2.0, "rsi_len": 14,
    "min_quality": 60, "close_warn_min": 15, "opp_conf": 85,
}
USD_SAR = 3.75
CUR = {"owner": "SAR"}  # عملة رسائل المالك — يختارها من إعدادات التطبيق


def money(sar_amount, cur="SAR", signed=False):
    """مبلغ بالريال أو بالدولار حسب اختيار الحساب."""
    v = (sar_amount or 0) / (USD_SAR if cur == "USD" else 1)
    sign = ("+" if v >= 0 else "-") if signed else ("-" if v < 0 else "")
    num = f"{abs(v):,.0f}"
    return f"{sign}${num}" if cur == "USD" else f"{sign}{num} ريال"


def load_state(fname="state.json"):
    """مراكز وإعدادات حساب واحد — تكتبها اللوحة في فرع state."""
    st = None
    if OFFLINE_DIR:
        p = os.path.join(OFFLINE_DIR, fname)
        st = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    elif GH_TOKEN and REPO:
        try:
            st = json.loads(http_get(f"https://api.github.com/repos/{REPO}/contents/{fname}?ref=state",
                                     headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github.raw"}))
        except Exception:
            st = None
    st = open_box(st, f"ملف الصفقات ({fname})") if st else None
    st = st or {}
    st["settings"] = {**DEFAULT_SETTINGS, **(st.get("settings") or {})}
    st.setdefault("open", {})
    S = st["settings"]
    cost_usd = sum(e["px"] * e["qty"] for p in st["open"].values() for e in p.get("entries", []))
    cash_sar = S.get("cash_sar")
    S["_cash_usd"] = (cash_sar if cash_sar is not None else max(0, S["capital_sar"] - cost_usd * USD_SAR)) / USD_SAR
    S["_capital_usd"] = S["_cash_usd"] + cost_usd
    return st


def users():
    return CFG.get("users") or [{"id": "rami", "name": "", "file": "state.json"}]


def user_chat(u, st):
    """وجهة تنبيهات الحساب ("user:<id>") لو عنده قناة شغالة: تيليجرام أو إشعارات التطبيق."""
    S = st["settings"]
    ROUTE[u["id"]] = S
    tg = S.get("notify_tg", True) and _tg_target(u["id"], S)
    app = S.get("notify_app") and S.get("push_subs")
    return f"user:{u['id']}" if (tg or app) else None


def open_box(obj, what):
    """يفك تشفير الملف إذا كان مشفر."""
    if not crypto_box.is_enc(obj):
        return obj
    if not STATE_KEY:
        log(f"{what} مشفر و STATE_KEY مو موجود في Secrets")
        return None
    try:
        return crypto_box.decrypt(obj, STATE_KEY)
    except Exception:
        log(f"تعذر فك تشفير {what} — كلمة السر في Secrets تختلف عن اللي في التطبيق")
        return None


def publish(data):
    if STATE_KEY:
        data = crypto_box.encrypt(data, STATE_KEY)
    elif not OFFLINE_DIR and GH_TOKEN and REPO:
        log("STATE_KEY مو موجود — أوقفت نشر data.json عشان ما تطلع البيانات بدون تشفير")
        return
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if OFFLINE_DIR or not (GH_TOKEN and REPO):
        with open(os.path.join(ROOT, "data.json"), "w", encoding="utf-8") as f:
            f.write(body)
        return
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "data.json"), "w", encoding="utf-8") as f:
        f.write(body)
    url = f"https://x-access-token:{GH_TOKEN}@github.com/{REPO}.git"
    cmds = [["git", "init", "-q", "-b", "data"],
            ["git", "-c", "user.name=stock-bot", "-c", "user.email=bot@users.noreply.github.com",
             "add", "data.json"],
            ["git", "-c", "user.name=stock-bot", "-c", "user.email=bot@users.noreply.github.com",
             "commit", "-q", "-m", "update data"],
            ["git", "push", "-q", "-f", url, "data"]]
    for c in cmds:
        r = subprocess.run(c, cwd=d, capture_output=True, text=True)
        if r.returncode:
            log(f"فشل النشر: {c[1]}")
            return


# ---------------- الدورة ----------------
def session(now=None):
    """pre = قبل الافتتاح (4:00–9:30 نيويورك)، regular = الجلسة، post = بعد الإغلاق (16:00–20:00)، None = مقفل."""
    now = (now or datetime.now(timezone.utc)).astimezone(NY)
    if now.weekday() >= 5:
        return None
    t = now.hour * 60 + now.minute
    if 4 * 60 <= t < 9 * 60 + 30:
        return "pre"
    if 9 * 60 + 30 <= t < 16 * 60:
        return "regular"
    if 16 * 60 <= t < 20 * 60:
        return "post"
    return None


SESSION_AR = {"pre": "قبل الافتتاح", "regular": "الجلسة", "post": "بعد الإغلاق"}


def market_open(now=None):
    """أي وقت فيه تداول: قبل الافتتاح أو الجلسة أو بعد الإغلاق."""
    return session(now) is not None


def fmt(x, d=2):
    return "-" if x is None else f"{x:,.{d}f}"


def guard(sym, pos, price, ind, S, now, alerts, out_alerts, uid="rami", uname="", chat=None):
    """يراقب صفقتك المفتوحة ويرسل التنبيهات."""
    ent = pos.get("entries") or []
    if not ent:
        return None
    q = sum(e["qty"] for e in ent)
    avg = sum(e["px"] * e["qty"] for e in ent) / q
    last_px = ent[-1]["px"]
    pid = f"{uid}|{sym}|{ent[0]['t']}"
    pnl = (price / avg - 1) * 100
    stop_px, tgt_px = avg * (1 - S["stop_pct"] / 100), avg * (1 + S["target_pct"] / 100)
    t0 = datetime.fromisoformat(ent[0]["t"].replace("Z", "+00:00"))
    mins = (now - t0).total_seconds() / 60
    cur = CUR["owner"] if chat in (TG_CHAT, f"user:{users()[0]['id']}") else (S.get("currency") or "SAR")
    sar = lambda usd: money(usd * USD_SAR, cur)

    def fire(key, text):
        k = f"{pid}|{key}"
        if k in alerts:
            return
        alerts[k] = now.isoformat(timespec="seconds")
        out_alerts.append(key)
        if not chat:
            return
        tg_send((f"👤 {uname}\n" if uname else "") + text, chat=chat)

    usd = lambda x: f"{x:,.2f}$"
    pl = (price - avg) * q

    def msg(event, *extra):
        """نفس الترتيب لكل التنبيهات."""
        lines = [sym, f"({q:g} سهم)", f"متوسط {usd(avg)}", event, f"الان {usd(price)} ({pnl:+.2f}%)"]
        return "\n".join(lines + [x for x in extra if x] + [when()])

    pl_line = f"{'الربح التقريبي' if pl >= 0 else 'الخسارة التقريبية'} {money(abs(pl) * USD_SAR, cur)}"
    if pos.get("be_alert"):  # خيار من التطبيق: نبهني لما يرجع فوق متوسطي
        kb = f"{pid}|be_below"
        if price < avg:
            alerts.setdefault(kb, now.isoformat(timespec="seconds"))
        elif price > avg and kb in alerts:
            del alerts[kb]
            n = sum(1 for k in alerts if k.startswith(f"{pid}|be_up"))
            fire(f"be_up{n + 1}", msg("✅ رجع فوق متوسطك✅", pl_line))
    if price <= stop_px or pnl <= -0.8 * S["stop_pct"]:
        mo = month_back_odds(sym, price, avg, now)
        if mo and mo["rate"] < 40:  # الرجوع لمتوسطك غير متوقع هالشهر → تنبيه البيع
            mline = f"📉 رجوعه لمتوسطك هالشهر غير متوقع: {mo['rate']}% فقط (يحتاج +{mo['need']:.2f}% خلال {mo['days']} أيام)"
            if price <= stop_px:
                fire("stop", msg(f"🛑 وصل الوقف {usd(stop_px)}🛑", pl_line, mline))
            else:
                fire("near_stop", msg(f"⚠️ قرب الوقف {usd(stop_px)}⚠️", pl_line, mline))
        elif price <= stop_px:  # تحت الوقف لكن متوقع يرجع: تنبيه واحد للعلم بدون «بيع»
            fire("stop_hold", msg(f"📉 نزل تحت الوقف {usd(stop_px)}", pl_line,
                                  f"🟡 انتظر — {'متوقع يرجع لمتوسطك قبل نهاية الشهر (' + str(mo['rate']) + '%)' if mo else 'ما فيه دليل إنه ما راح يرجع لمتوسطك هالشهر'}"))
    if price >= tgt_px:
        fire("target", msg(f"🎯 وصل الهدف {usd(tgt_px)}🎯", pl_line))
    hint = strategies.exit_hint(ind, len(ind["close"]) - 1)
    if hint and pnl > 0:
        fire(f"exit_{len(ind['close']) // 5}", msg(f"💡 إشارة خروج: {hint}💡", pl_line))
    if S["time_stop_enabled"] and mins >= S["time_stop_min"] and pnl <= 0:
        fire("time", msg(f"⏱ مرت {mins:.0f} دقيقة والصفقة مو رابحة⏱", pl_line))
    n_adds = len(ent) - 1
    if n_adds < S["max_adds"] and price <= last_px * (1 - S["add_spacing_pct"] / 100):
        add_q = q
        new_avg = (avg * q + price * add_q) / (q + add_q)
        free = S["_cash_usd"]
        cash_note = "" if add_q * price <= free else f"⚠️ الكاش ما يكفي — المتاح تقريبًا {free / price:,.0f} سهم"
        loss_at_stop = (q + add_q) * new_avg * S["stop_pct"] / 100
        odds_line = ""
        if f"{pid}|add{n_adds + 1}" not in alerts:
            try:
                od = history.add_odds(ind, (avg - price) / avg * 100, S["target_pct"], S["stop_pct"])
                if od["rate"] is not None and od["n"] >= 5:
                    odds_line = f"📊 تاريخيًا رجع لمتوسطك + الهدف {od['rate']}% من {times_ar(od['n'])}"
            except Exception:
                pass
        fire(f"add{n_adds + 1}", msg(f"➕ نقطة تعزيز {n_adds + 1}/{S['max_adds']}➕", odds_line,
                                     f"التعزيز {add_q:g} سهم (المجموع {q + add_q:g})",
                                     f"المتوسط الجديد {usd(new_avg)}",
                                     f"الخسارة لو ضرب الوقف {sar(loss_at_stop)}", cash_note))
    ny = now.astimezone(NY)
    if ny.hour * 60 + ny.minute >= 16 * 60 - S["close_warn_min"] and session(now) == "regular":
        fire(f"close_{ny.date()}", msg(f"🔔 باقي {S['close_warn_min']} دقيقة على الإغلاق🔔", pl_line))
    return {"qty": q, "avg": round(avg, 4), "pnl_pct": round(pnl, 2), "pnl_sar": round((price - avg) * q * USD_SAR),
            "stop": round(stop_px, 2), "target": round(tgt_px, 2), "minutes": round(mins, 1), "adds": n_adds,
            "next_add": round(last_px * (1 - S["add_spacing_pct"] / 100), 2) if n_adds < S["max_adds"] else None}


EVENTS_SINCE = "2026-12-20T13:00:00"
RIYADH = ZoneInfo("Asia/Riyadh")


def when(iso=None):
    """التاريخ والوقت بتوقيت السعودية."""
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00")) if iso else datetime.now(timezone.utc)
    except Exception:
        d = datetime.now(timezone.utc)
    d = d.astimezone(RIYADH)
    h = d.hour % 12 or 12
    ses = session(d) if not iso else None
    tag = f" · {SESSION_AR[ses]}" if ses in ("pre", "post") else ""
    return f"🕒 {d:%d/%m/%Y} · {h}:{d:%M} {'ص' if d.hour < 12 else 'م'}{tag}"


def event_text(name, e):
    """نص التنبيه لكل عملية مسجلة في التطبيق."""
    T, f = e.get("type"), lambda x: fmt(x) if isinstance(x, (int, float)) else "-"
    c = CUR["owner"]
    if T == "buy":
        return f"👤 {name} اشترى {e['sym']}\n{e['qty']:g} سهم عند {f(e['px'])}$ · القيمة {money(e['px'] * e['qty'] * USD_SAR, c)}"
    if T == "add":
        return (f"👤 {name} عزّز {e['sym']}\n{e['qty']:g} سهم عند {f(e['px'])}$\n"
                f"المجموع {e.get('total', 0):g} سهم · المتوسط الجديد {f(e.get('avg'))}$")
    if T in ("sell", "manual"):
        pnl = e.get("pnl_sar") or 0
        tag = " (أضيفت يدويًا)" if T == "manual" else ""
        dur = f" · المدة {e.get('minutes', 0):.0f} دقيقة" if T == "sell" else f" · {e.get('day', '')}"
        return (f"{'🟢' if pnl >= 0 else '🔴'} 👤 {name} باع {e['sym']}{tag}\n{e['qty']:g} سهم · متوسط {f(e.get('avg'))}$ ← بيع {f(e.get('px'))}$\n"
                f"{'ربح' if pnl >= 0 else 'خسارة'} {e.get('pnl_pct', 0):+.2f}% ({money(pnl, c, True)}){dur}")
    if T == "watch_add":
        return f"📡 👤 {name} أضاف {e.get('sym', '')} لراداره\nتبي تضيفه لرادارك؟ افتح التطبيق وقرر"
    if T == "watch_del":
        return f"📡 👤 {name} حذف {e.get('sym', '')} من راداره\nتبي تحذفه من رادارك؟ افتح التطبيق وقرر"
    if T == "del_trade":
        pnl = e.get("pnl_sar") or 0
        return (f"🗑 👤 {name} حذف صفقة من السجل\n{e['sym']} · {e['qty']:g} سهم · {e.get('day', '')}\n"
                f"{'ربحها' if pnl >= 0 else 'خسارتها'} {money(abs(pnl), c)}")
    if T == "del_day":
        items = e.get("items") or []
        lines = "\n".join(f"• {x[0]} · {x[1]:g} سهم · {money(x[2], c, True)}" for x in items[:10])
        return f"🗑 👤 {name} حذف {len(items)} صفقات من يوم {e.get('day', '')}\n{lines}\nالصافي المحذوف {money(sum(x[2] for x in items), c, True)}"
    if T == "cash":
        fr = "—" if e.get("from") is None else money(e["from"], c)
        return f"💰 👤 {name} عدّل الكاش\nمن {fr} ← إلى {money(e.get('to', 0), c)}"
    return None


def team_watch(US, states, prev_seen):
    """يبلّغ المالك بكل عملية يسويها الموظف — بالتسلسل، حتى لو أضاف وحذف بسرعة."""
    seen = {}
    owner = US[0]["id"]
    for u in US:
        uid, st = u["id"], states[u["id"]]
        events = st.get("events") or []
        old = prev_seen.get(uid) or {}
        sent = set(old.get("ev_ids") or [])
        ids = [e.get("id") for e in events if e.get("id")]
        seen[uid] = {"ev_ids": (list(old.get("ev_ids") or []) + [i for i in ids if i not in sent])[-600:]}
        # إضافات الرادار لها متابعة خاصة (عشان ما تضيع لو سجلها ماسح قديم ما يعرفها)
        wa_old = set(old.get("wa_ids") or [])
        was = [e for e in events if e.get("type") in ("watch_add", "watch_del") and e.get("id") and (e.get("t") or "") >= "2026-12-21T21:00:00"]
        seen[uid]["wa_ids"] = (list(wa_old) + [e["id"] for e in was if e["id"] not in wa_old])[-200:]
        if uid == owner:
            continue
        for e in was:
            if e["id"] not in wa_old:
                tg_send(f"{event_text(u['name'], e)}\n{when(e.get('t'))}")
        first = "ev_ids" not in old  # أول مرة: يرسل بس العمليات الجديدة من بعد تفعيل السجل
        for e in events:
            if first and (e.get("t") or "") < EVENTS_SINCE:
                continue
            if e.get("id") and e["id"] not in sent and e.get("type") not in ("watch_add", "watch_del"):
                txt = event_text(u["name"], e)
                if txt:
                    tg_send(f"{txt}\n{when(e.get('t'))}")
    return seen


def times_ar(n, one="مرة", two="مرتين", few="مرات"):
    """صيغة العدد بالعربي: مرة، مرتين، 3–10 مرات، 11+ مرة."""
    if n == 1:
        return f"{one} واحدة" if one == "مرة" else f"{one} وحدة"
    if n == 2:
        return two
    return f"{n} {few}" if 3 <= n <= 10 else f"{n} {one}"


def earnings_next(raw, now=None):
    """Finviz يعطي تاريخ الأرباح — لو كان ماضي (آخر إعلان) نقدّر الجاي بعد ربع سنة."""
    if not raw:
        return None
    txt = str(raw).strip()
    dt = None
    for fmt_ in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y", "%b %d %Y"):
        try:
            dt = datetime.strptime(txt.replace(" AMC", "").replace(" BMO", ""), fmt_)
            break
        except ValueError:
            continue
    if not dt:
        return None
    up = txt.upper()
    if "AMC" in up or (("PM" in up) and dt.hour >= 12):
        when_ = "after"
    elif "BMO" in up or "AM" in up:
        when_ = "before"
    else:
        when_ = None
    today = (now or datetime.now(timezone.utc)).astimezone(NY).date()
    d, est = dt.date(), False
    while d < today:
        d += timedelta(days=91)
        est = True
    return {"date": d.isoformat(), "when": when_, "est": est, "days": (d - today).days}


def earnings_ar(e):
    if not e:
        return None
    y, m, dd = e["date"].split("-")
    w = {"after": " · بعد الإغلاق", "before": " · قبل الافتتاح"}.get(e["when"], "")
    left = f" (بعد {e['days']} يوم)" if e["days"] > 0 else " (اليوم)"
    return f"{dd}/{m}/{y}{w}{left}" + (" — تقديري" if e["est"] else "")


def prev_close_from(c1):
    """إغلاق الجلسة السابقة (آخر شمعة قبل 16:00 في يوم سابق)."""
    last_day = c1[-1]["t"][:10]
    for x in reversed(c1):
        if x["t"][:10] < last_day and x["t"][11:16] <= "16:00":
            return x["close"]
    return None


def vols_tail(ind, n=30):
    """أحجام آخر n دقيقة مكتملة (عدد الأسهم المتداولة)."""
    return [int(v) for v in ind["vol"][-(n + 1):-1]]


def market_snapshot():
    """ناسداك 100 عن طريق QQQ — Finviz ما يعطي المؤشر نفسه."""
    try:
        c = candles("QQQ", "i1")
    except Exception as e:
        log(f"QQQ: تعذر ({e})")
        return None
    if len(c) < 2:
        return None
    pc = prev_close_from(c)
    p = c[-1]["close"]
    return {"price": round(p, 2), "change_pct": round((p / pc - 1) * 100, 2) if pc else None,
            "spark": [round(x["close"], 2) for x in c[-60:]], "t": c[-1]["t"]}


def price_alerts(US, states, out, alerts, now):
    """تنبيهات الأسعار اللي يحطها كل حساب: ينزل تحت / يوصل سعر محدد — مرة وحدة."""
    # أسهم من برا الرادار: نجيب سعرها بس (بدون فرص)
    extra = []
    for u in US:
        for a in states[u["id"]].get("price_alerts") or []:
            t = str(a.get("sym") or "").upper()
            if t and not a.get("fired") and t not in out["tickers"] and t not in extra \
                    and len(t) <= 8 and all(ch.isalnum() or ch in ".-" for ch in t):
                extra.append(t)
    out["alert_px"] = {}
    for t in extra[:15]:
        try:
            c = candles(t, "i1")
            if not c:
                raise RuntimeError("فاضي")
            pc = prev_close_from(c)
            p = c[-1]["close"]
            out["alert_px"][t] = {"price": round(p, 2), "change_pct": round((p / pc - 1) * 100, 2) if pc else None}
        except Exception as e:
            log(f"{t}: تعذر سعر التنبيه ({e})")
            out["alert_px"][t] = {"invalid": True}
    for u in US:
        st = states[u["id"]]
        lst = st.get("price_alerts") or []
        if not lst:
            continue
        chat = user_chat(u, st)
        for a in lst:
            t, px, d, aid = a.get("sym"), a.get("px"), a.get("dir"), a.get("id")
            x = out["tickers"].get(t) or out["alert_px"].get(t) or {}
            price = x.get("price")
            if not (t and aid and isinstance(px, (int, float)) and d in ("above", "below") and price):
                continue
            k = f"pa|{u['id']}|{aid}"
            if k in alerts or a.get("fired"):
                continue
            ALERT_SYM[0] = t
            if (d == "below" and price <= px) or (d == "above" and price >= px):
                alerts[k] = now.isoformat(timespec="seconds")
                head = f"🔻 نزل تحت {fmt(px)}$" if d == "below" else f"🔺 وصل {fmt(px)}$"
                chg = x.get("change_pct")
                txt = "\n".join([f"🔔 تنبيه سعر {t}", head,
                                  f"الان {fmt(price)}$" + (f" ({chg:+.2f}% اليوم)" if chg is not None else ""), when()])
                if chat:
                    tg_send(txt, chat=chat)
                log(f"{t}: تنبيه سعر {d} {px} ({u['id']})")
    ALERT_SYM[0] = None


BASE_Q = {"pullback": 60, "lower_band": 55, "breakout": 55}


MAX_TICKERS = 15
WATCH = {"list": None}  # آخر قائمة أسهم قرأها الماسح من حساب المالك


def shared_watch():
    """قائمة الرادار المشتركة (watch.json في فرع state) — يعدّلها المالك والموظفين."""
    try:
        if OFFLINE_DIR:
            p = os.path.join(OFFLINE_DIR, "watch.json")
            raw = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
        elif GH_TOKEN and REPO:
            raw = json.loads(http_get(f"https://api.github.com/repos/{REPO}/contents/watch.json?ref=state",
                                      headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github.raw"}))
        else:
            raw = None
        w = open_box(raw, "قائمة الرادار") if raw else None
        return w.get("tickers") if isinstance(w, dict) else None
    except Exception:
        return None


def user_watch(st, shared):
    """رادار الحساب: كل حساب له قائمته (بعد التحديث)، وإلا القائمة المشتركة القديمة."""
    S = st["settings"]
    lst = S.get("tickers") if S.get("watch_v2") else None
    lst = lst or shared or S.get("tickers") or CFG["tickers"]
    clean = []
    for t in lst:
        t = str(t).strip().upper()
        if t and len(t) <= 8 and all(ch.isalnum() or ch in ".-" for ch in t) and t not in clean:
            clean.append(t)
    return clean[:MAX_TICKERS] or CFG["tickers"]


def watchlist(st):
    """قائمة الأسهم المراقبة: القائمة المشتركة، وإلا قائمة المالك، وإلا الافتراضية."""
    lst = shared_watch() or st["settings"].get("tickers")
    if not isinstance(lst, list) or not lst:
        lst = CFG["tickers"]
    clean = []
    for t in lst:
        t = str(t).strip().upper()
        if t and len(t) <= 8 and all(ch.isalnum() or ch in ".-" for ch in t) and t not in clean:
            clean.append(t)
    return clean[:MAX_TICKERS] or CFG["tickers"]


def resolve_perf(perf, t, c1, horizon=30):
    """سجل أداء التنبيهات: يتابع كل تنبيه فرصة — وصل الهدف أو ضرب الوقف أو انتهى وقته (30 دقيقة)."""
    idx = {x["t"]: n for n, x in enumerate(c1)}
    for p in perf:
        if p["sym"] != t or p["res"] is not None or p["bar"] not in idx:
            continue
        i, e = idx[p["bar"]], p["entry"]
        tgt, stp = e * (1 + p["tg"] / 100), e * (1 - p["sp"] / 100)
        hi = lo = e
        for j in range(i + 1, len(c1)):
            if c1[j]["t"][:10] != p["bar"][:10] or j - i > horizon:
                k = j - 1
                p.update(res="time", pnl=round((c1[k]["close"] / e - 1) * 100 - history.COST_PCT, 3), mins=k - i)
                break
            hi, lo = max(hi, c1[j]["high"]), min(lo, c1[j]["low"])
            if c1[j]["low"] <= stp:  # الوقف قبل الهدف بنفس الشمعة (محافظ) + تكلفة تنفيذ
                p.update(res="loss", pnl=round(-p["sp"] - history.COST_PCT, 3), mins=j - i)
                break
            if c1[j]["high"] >= tgt:
                p.update(res="win", pnl=round(p["tg"] - history.COST_PCT, 3), mins=j - i)
                break
        if p["res"]:  # أقصى صعود وأقصى نزول بعد التنبيه
            p["mfe"], p["mae"] = round((hi / e - 1) * 100, 3), round((lo / e - 1) * 100, 3)


def perf_summary(perf):
    done = [p for p in perf if p["res"]]

    def agg(items):
        n = len(items)
        if not n:
            return None
        return {"n": n, "win": sum(p["res"] == "win" for p in items), "loss": sum(p["res"] == "loss" for p in items),
                "time": sum(p["res"] == "time" for p in items),
                "ev": round(sum(p["pnl"] for p in items) / n, 3), "mins": round(sum(p["mins"] for p in items) / n)}
    by = lambda f: {k: agg([p for p in done if f(p) == k]) for k in sorted({f(p) for p in done})}
    first = min((p["at"] for p in perf), default=None)
    return {"since": first, "open": sum(1 for p in perf if not p["res"]), "all": agg(done),
            "by_setup": by(lambda p: p["key"]), "by_sym": by(lambda p: p["sym"]), "by_bucket": by(lambda p: p["bucket"]),
            "recent": [{k: p.get(k) for k in ("sym", "key", "at", "entry", "tg", "sp", "res", "pnl", "mins")} for p in perf[-40:]][::-1]}


GRID_T = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
GRID_S = [0.2, 0.3, 0.4, 0.5, 0.7, 1.0]


def suggest_tp(ind, c1, S):
    """أفضل هدف/وقف لهالسهم على تنبيهات الرادار في آخر أسبوعين (يتحدث بعد إغلاق كل يوم)."""
    import research
    rows = research.grid(ind, c1, GRID_T, GRID_S, "setups")
    cur = next((r for r in rows if r["tg"] == S["target_pct"] and r["sp"] == S["stop_pct"]), None)
    # الاختيار على جزء الاختيار والاعتماد على القياس النظيف اللاحق (لا تفاؤل اختيار)
    cand = [r for r in rows if r["n"] >= 15]
    pick = max(cand, key=lambda r: r.get("ev_choose", r["ev"])) if cand else None
    best = pick if pick and pick["ev"] > 0 else None
    return {"day": datetime.now(NY).date().isoformat(), "n": rows[0]["n"] if rows else 0,
            "best": best, "manual": cur, "top": sorted(rows, key=lambda r: -r["ev"])[:5]}


def tp_for(S, t, suggest):
    """الهدف والوقف المستخدمين: المقترح للسهم (تلقائي) أو أرقام الحساب (يدوي)."""
    b = (suggest.get(t) or {}).get("best")
    if S.get("tp_mode", "auto") == "auto" and b:
        return b["tg"], b["sp"]
    return S["target_pct"], S["stop_pct"]


ODDS_CACHE = {}
MON_TAB = {}   # t -> (اليوم, جدول التوقع من الأرشيف)
MODELS = {}    # t -> (اليوم, النموذج المتعلم)
LIVE = {}      # t -> أعمدة آخر شموع (لسياق السوق QQQ)
NEWS_N = {}    # t -> أوقات الأخبار للنموذج
CTX_T = ("QQQ", "SOXX")  # سياق السوق وقطاع الرقائق
LEARN_EV = []  # أحداث التعلّم الجديدة (تنضاف لسجل "وش تعلّم التطبيق")


def long_for(t, c1, S):
    """السلسلة الطويلة (الأرشيف + الحالي) وجدول التوقع — الجدول ينبني مرة باليوم."""
    try:
        long = archive.long_series(t, c1)
    except Exception as e:
        log(f"{t}: تعذر قراءة الأرشيف ({e})")
        long = c1
    day = c1[-1]["t"][:10] if c1 else ""
    tab = MON_TAB.get(t)
    if not tab or tab[0] != day:
        try:
            hist = [b for b in long if b["t"][:10] < day] or long
            ind_l = indicators.compute_scalp(hist, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
            tab = MON_TAB[t] = (day, monitor.build_table(hist, ind_l))
            if t not in CTX_T:
                cx = {}
                for k in CTX_T:
                    qh = [b for b in archive.long_series(k, []) if b["t"][:10] < day]
                    cx[k] = learn.prep(qh, indicators.compute_scalp(qh)) if len(qh) > 100 else None
                M = learn.train(learn.prep(hist, ind_l), cx["QQQ"], cx["SOXX"], NEWS_N.get(t))
                MODELS[t] = (day, M)
                if M:
                    log(f"{t}: تدرّب النموذج على {M['n']} حالة من {M['days']} يوم" + (f" · دقة الاختبار {M['acc']['hit']}%" if M.get("acc") else ""))
                    LEARN_EV.append({"s": t, "k": "model", "x": f"تدرّب على {M['n']} حالة من {M['days']} يوم"
                                     + (f" · دقته على أيام ما شافها {M['acc']['hit']}%" if M.get("acc") else "")
                                     + f" · أهم عامل: {M['top'][0][0]}"})
        except Exception as e:
            log(f"{t}: تعذر بناء جدول التوقع ({e})")
            tab = (day, None)
    return long, tab[1]


def model_now(t, c1, ind):
    c1 = c1[:-1] if len(c1) > 60 else c1  # آخر شمعة مكتملة فقط — لا بيانات نصف شمعة
    if ml.ready():  # النموذج المتقدم (يتدرّب كل يوم في تشغيلة مستقلة)
        try:
            lb = archive.long_series(t, c1)[-3000:]
            P = learn.prep(lb, indicators.compute_scalp(lb))
            r = ml.predict(t, P, LIVE.get("QQQ"), LIVE.get("SOXX"), NEWS_N.get(t))
            if r:
                return r
        except Exception as e:
            log(f"{t}: تعذر توقع النموذج المتقدم ({e})")
    M = (MODELS.get(t) or (None, None))[1]
    if not M:
        return None
    try:
        P = learn.prep(c1, indicators.compute_scalp(c1))
        return learn.predict(M, P, LIVE.get("QQQ"), LIVE.get("SOXX"), NEWS_N.get(t))
    except Exception as e:
        log(f"{t}: تعذر توقع النموذج ({e})")
        return None



MONTH_CACHE = {}


def _trading_days_left(now):
    """أيام التداول الباقية في الشهر الحالي (مع اليوم)."""
    ny = now.astimezone(NY).date()
    d, n = ny, 0
    while d.month == ny.month:
        if d.weekday() < 5:
            n += 1
        d += timedelta(days=1)
    return max(1, n)


def month_back_odds(t, price, avg, now):
    """تاريخيًا: لو السهم نازل عن متوسطك بهالنسبة، كم مرة رجع لها قبل نهاية الشهر؟ (من الشموع اليومية بالأرشيف)"""
    if not price or not avg or price >= avg:
        return None
    need = (avg / price - 1) * 100
    N = _trading_days_left(now)
    key = (t, round(need, 1), N, now.astimezone(NY).date().isoformat())
    if key in MONTH_CACHE:
        return MONTH_CACHE[key]
    try:
        bars = archive.bars(t)
    except Exception:
        bars = []
    days, order = {}, []
    for b in bars:
        hm = b["t"][11:16]
        if not ("09:30" <= hm < "16:00"):
            continue
        d = b["t"][:10]
        if d not in days:
            days[d] = [b["high"], b["close"]]
            order.append(d)
        else:
            days[d][0] = max(days[d][0], b["high"])
            days[d][1] = b["close"]
    H = [days[d][0] for d in order]
    C = [days[d][1] for d in order]
    hits = tot = 0
    for i in range(len(C) - N):
        tgt = C[i] * (1 + need / 100)
        tot += 1
        if max(H[i + 1:i + 1 + N]) >= tgt:
            hits += 1
    r = {"rate": round(100 * hits / tot), "n": tot, "days": N, "need": round(need, 2)} if tot >= 30 else None
    MONTH_CACHE[key] = r
    return r

def hold_view(t, pos, price, ind, c1, S, lv, f, now):
    """بيع أو انتظر؟ حكم للصفقة المفتوحة مع المبررات."""
    ent = pos.get("entries") or []
    q = sum(e["qty"] for e in ent)
    if not q or not price:
        return None
    avg = sum(e["px"] * e["qty"] for e in ent) / q
    tg_px, st_px = avg * (1 + S["target_pct"] / 100), avg * (1 - S["stop_pct"] / 100)
    pnl = (price / avg - 1) * 100
    sar_now = (price - avg) * q * USD_SAR
    sar_stop = (st_px - avg) * q * USD_SAR
    i = len(c1) - 1
    R, score = [], 0

    def add(k, txt, pts=0):
        nonlocal score
        R.append([k, txt])
        score += pts
    if price >= tg_px:
        return {"v": "sell_profit", "why": [["ok", f"وصل هدفك {fmt(tg_px)}$"]], "pnl": round(pnl, 2), "sar_now": round(sar_now)}
    # الحكم ما يعتمد على الوقف: نحكم على وضع السهم نفسه (لو ضرب الوقف ما يصير «بيع» تلقائي)
    vw = ind["vwap"][i]
    if vw:
        if price >= vw:
            add("ok", f"السعر فوق متوسط سعر اليوم (VWAP {fmt(vw)}$) — الاتجاه معك", 1)
        else:
            add("no", f"السعر تحت متوسط سعر اليوم (VWAP {fmt(vw)}$) — الاتجاه ضدك", -1)
    if strategies.avoid(ind, i - 1):
        add("no", "نطاق حركة السهم (بولينجر) ينزل — فيه ضغط بيع", -1)
    hint = strategies.exit_hint(ind, i - 1)
    rsi = ind["rsi"][i]
    if rsi is not None and rsi <= 30:
        add("ok", f"قوة الشراء ضعيفة جدًا (RSI {rsi:.0f}) — غالبًا يرتد", 1)
    sup, res_ = (lv or {}).get("sup"), (lv or {}).get("res")
    if sup and 0 <= (price / sup - 1) * 100 <= 0.3:
        add("ok", f"قريب من دعم {fmt(sup)}$", 1)
    if res_ and price < res_ < tg_px:
        add("warn", f"فيه مقاومة {fmt(res_)}$ قبل هدفك {fmt(tg_px)}$")
    # بدون وقف: هل يرجع لمتوسطك (لو خسران) أو يوصل هدفك (لو رابح) قبل ما ينزل زيادة بنفس مسافة الوقف؟
    goal = avg if price < avg else tg_px
    up, dn = max(0.05, (goal / price - 1) * 100), max(0.3, float(S["stop_pct"]))
    key = (t, round(up, 2), round(dn, 2))
    od = ODDS_CACHE.get(key)
    if od is None:
        od = ODDS_CACHE[key] = history.reach_odds(c1, up, dn)
    if od:
        what = f"يرجع لمتوسطك {fmt(avg)}$" if price < avg else f"يوصل هدفك {fmt(tg_px)}$"
        r_ = od["rate"]
        txt = (f"عشان {what} يحتاج يطلع {up:.2f}%. في {times_ar(od['n'])} مشابهة خلال ساعة: "
               + (f"ولا مرة طلع هالنسبة — كل المرات نزل {dn:.2f}% زيادة قبل" if r_ == 0 else
                  f"كل المرات طلع لها قبل ما ينزل {dn:.2f}%" if r_ == 100 else
                  f"طلع لها {r_}% من المرات، ونزل {dn:.2f}% زيادة قبلها {100 - r_}%"))
        if od["rate"] >= 60:
            add("ok", txt, 1)
        elif od["rate"] <= 40:
            add("no", txt, -1)
        else:
            add("warn", txt)
    nf = news.flag(news_summary(t, (f or {}).get("company"), ttl=900))
    if nf:
        add(nf[0], nf[1], 1 if nf[0] == "ok" else -1)
    ny = now.astimezone(NY)
    close_in = (ny.replace(hour=16, minute=0, second=0, microsecond=0) - ny).total_seconds() / 60
    near_close = session(now) == "regular" and 0 < close_in <= max(15, int(S.get("close_warn_min") or 15))
    if near_close:
        add("warn", f"باقي على الإغلاق {close_in:.0f} دقيقة")
    en = earnings_next(f.get("earnings"), now) if f else None
    if en and 0 <= en["days"] <= 1:
        add("warn", "الأرباح " + ("اليوم" if en["days"] == 0 else "بكرة") + " — حركة الافتتاح ممكن تكون كبيرة")
    if hint and pnl > 0:
        v = "sell_profit"
        R.insert(0, ["ok", f"إشارة خروج: {hint} وأنت رابح"])
    elif score <= -2:
        v = "sell_loss" if pnl < 0 else "sell_profit"
    elif near_close and pnl < 0 and score < 0:
        v = "close_risk"
    else:
        v = "wait"
    mo = month_back_odds(t, price, avg, now) if pnl < 0 else None
    if pnl < 0:
        if mo:
            mtxt = (f"يحتاج يطلع {mo['need']:.2f}% عشان يرجع لمتوسطك {fmt(avg)}$ — تاريخيًا رجع لها {mo['rate']}% من المرات "
                    f"خلال {mo['days']} أيام تداول (الباقي من الشهر) · من {times_ar(mo['n'])}")
            add("ok" if mo["rate"] >= 40 else "no", mtxt)
        # ما نقول «بيع بخسارة» إلا لو الرجوع لمتوسطك غير متوقع قبل نهاية الشهر
        if v in ("sell_loss", "close_risk") and (not mo or mo["rate"] >= 40):
            v = "wait"
            R.insert(0, ["ok", "ما ننصح بالبيع بخسارة: " + (f"متوقع يرجع لمتوسطك قبل نهاية الشهر ({mo['rate']}%)" if mo else "ما فيه بيانات كفاية تثبت إنه ما راح يرجع لمتوسطك هالشهر")])
    if sar_now < 0:
        add("warn", f"البيع الحين خسارته ≈ {money(sar_now, S.get('currency') or 'SAR')}")
    flip = None
    if v == "wait":
        lv_ = [(x, n) for x, n in ((vw, "VWAP"), (sup, "الدعم")) if x and x < price]
        if lv_:
            lvl, nm = max(lv_)
            flip = f"يصير الحكم «بيع» لو نزل تحت {fmt(lvl)}$ ({'متوسط سعر اليوم' if nm == 'VWAP' else 'الدعم'})"
    return {"v": v, "why": R, "flip": flip, "pnl": round(pnl, 2), "sar_now": round(sar_now), "sar_stop": round(sar_stop),
            "odds": od, "mo": mo, "tg": round(tg_px, 2), "st": round(st_px, 2)}


def pos_monitor(t, pos, uid, ch, c1, ind, S, alerts, peaks, pev, now):
    """رقابة الصفقة المفتوحة: حركة مفاجئة، كسر/رجوع VWAP، والوقف المتحرك — مع سجل لحظة بلحظة."""
    ent = pos.get("entries") or []
    if not ent or len(c1) < 4:
        return None
    q = sum(e["qty"] for e in ent)
    avg = sum(e["px"] * e["qty"] for e in ent) / q
    pid = f"{uid}|{t}|{ent[0]['t']}"
    price = c1[-1]["close"]
    pnl = (price / avg - 1) * 100
    ev = pev.setdefault(pid, [])
    b, pb = c1[-2], c1[-3]

    def event(key, text, send=True):
        if key in alerts:
            return
        alerts[key] = now.isoformat(timespec="seconds")
        ev.append({"t": now.isoformat(timespec="seconds"), "x": text})
        del ev[:-40]
        if send and ch:
            tg_send(f"{t} ({q:g} سهم)\n{text}\nالان {fmt(price)}$ ({pnl:+.2f}%)\n{when()}", chat=ch)

    try:
        ent_ny = datetime.fromisoformat(ent[0]["t"].replace("Z", "+00:00")).astimezone(NY).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        ent_ny = ""
    if b["t"][:16] > ent_ny:  # بس الشموع بعد الدخول (أوقات الشموع بتوقيت نيويورك)
        chg = (b["close"] / pb["close"] - 1) * 100
        va = ind["vol_avg"][-2]
        vr = b["volume"] / va if va else 0
        if chg <= -0.25 and vr >= 1.5:
            event(f"{pid}|drop|{b['t']}", f"⚠️ نزل {abs(chg):.2f}% في دقيقة وحدة، والبيع أكثر من المعتاد بـ {vr:.1f} مرة")
        elif chg >= 0.25 and vr >= 1.5:
            event(f"{pid}|pop|{b['t']}", f"🚀 طلع {chg:.2f}% في دقيقة وحدة، والشراء أكثر من المعتاد بـ {vr:.1f} مرة")
        vw, pvw = ind["vwap"][-2], ind["vwap"][-3]
        if vw and pvw:
            if pb["close"] >= pvw and b["close"] < vw:
                event(f"{pid}|vwdn|{b['t']}", f"📉 نزل تحت متوسط سعر اليوم (VWAP {fmt(vw)}$)")
            elif pb["close"] <= pvw and b["close"] > vw:
                event(f"{pid}|vwup|{b['t']}", f"📈 رجع فوق متوسط سعر اليوم (VWAP {fmt(vw)}$)", send=False)
    peak = max(peaks.get(pid, avg), price, b["high"])
    peaks[pid] = peak
    tr = {"on": bool(S.get("trail_on")), "start": float(S.get("trail_start_pct") or 0.3),
          "gap": float(S.get("trail_gap_pct") or 0.3), "peak": round(peak, 4), "stop": None}
    if tr["on"] and peak >= avg * (1 + tr["start"] / 100):
        tstop = max(avg, peak * (1 - tr["gap"] / 100))
        tr["stop"] = round(tstop, 4)
        lvl = int((tstop / avg - 1) * 1000)  # بوحدات 0.1%
        step = int((tstop / avg - 1) * 100 / 0.3)  # تنبيه كل 0.3% تقدّم (وأول تفعيل)
        event(f"{pid}|trail|s{step}", f"🔒 الوقف المتحرك صار {fmt(tstop)}$ ({(tstop / avg - 1) * 100:+.2f}% من متوسطك)")
        if price <= tstop:
            event(f"{pid}|trailhit|{lvl}", f"🛑 ضرب الوقف المتحرك {fmt(tstop)}$ — بيع واحفظ {'ربحك' if tstop > avg else 'رأس مالك'}")
    return tr


def fast_watch(state):
    """فحص سريع بين الدورات: بس الأسهم اللي عليها صفقة مفتوحة (حارس + رقابة)."""
    if not state:
        return
    US = users()
    states = {u["id"]: load_state(u["file"]) for u in US}
    register_states(US, states)
    alerts = state.setdefault("_alerts", {})
    peaks, pev = state.setdefault("_peaks", {}), state.setdefault("_pos_ev", {})
    suggest = state.get("suggest") or {}
    now = datetime.now(timezone.utc)
    syms = sorted({t for u in US for t in (states[u["id"]].get("open") or {})})
    for t in syms:
        ALERT_SYM[0] = t
        try:
            c1 = candles(t, "i1")
        except Exception:
            continue
        if len(c1) < 60:
            continue
        price = c1[-1]["close"]
        for u in US:
            us = states[u["id"]]
            if t not in (us.get("open") or {}):
                continue
            S0 = us["settings"]
            ind = indicators.compute_scalp(c1, int(S0["bb_len"]), float(S0["bb_mult"]), int(S0["rsi_len"]))
            ch = user_chat(u, us)
            tg_, sp_ = tp_for(S0, t, suggest)
            S_u = {**S0, "target_pct": tg_, "stop_pct": sp_}
            guard(t, us["open"][t], price, ind, S_u, now, alerts, [], u["id"], "", ch)
            pos_monitor(t, us["open"][t], u["id"], ch, c1, ind, S_u, alerts, peaks, pev, now)


def daily_report(US, states, perf, now):
    """تقرير التنبيهات اليومي بعد الإغلاق: لو دخلت كل تنبيه بنسبة من رأس مالك، وش كانت النتيجة؟"""
    day = now.astimezone(NY).date().isoformat()
    for u in US:
        st = states[u["id"]]
        ch = user_chat(u, st)
        S = st["settings"]
        if not ch or S.get("daily_report", True) is False:
            continue
        wl = set(user_watch(st, shared_watch()))
        items = [p for p in perf if p["res"] and datetime.fromisoformat(p["at"]).astimezone(NY).date().isoformat() == day and p["sym"] in wl]
        if not items:
            continue
        lot = float(S.get("report_lot") or 30)
        cap = (S.get("_capital_usd") or 0) * USD_SAR
        amt = cap * lot / 100
        cur = S.get("currency") or "SAR"
        tot = sum(amt * p["pnl"] / 100 for p in items)
        w = sum(p["res"] == "win" for p in items)
        l_ = sum(p["res"] == "loss" for p in items)
        by = {}
        for p in items:
            by[p["sym"]] = by.get(p["sym"], 0) + amt * p["pnl"] / 100
        best = max(by.items(), key=lambda kv: kv[1])
        worst = min(by.items(), key=lambda kv: kv[1])
        L = ["📋 تقرير التنبيهات اليوم", f"{len(items)} {'تنبيه' if len(items) == 1 or len(items) > 10 else 'تنبيهات'} · ✅ {w} · ❌ {l_} · ⏱ {len(items) - w - l_}",
             f"لو دخلت كلها بـ {lot:g}% من رأس مالك ({money(amt, cur)} للصفقة):",
             f"{'🟢' if tot >= 0 else '🔴'} الصافي ≈ {money(tot, cur, True)} (قبل العمولة)",
             f"أفضل سهم: {best[0]} {money(best[1], cur, True)}"]
        if worst[0] != best[0]:
            L.append(f"أسوأ سهم: {worst[0]} {money(worst[1], cur, True)}")
        L += ["التفاصيل في التطبيق ← 📈", when()]
        tg_send("\n".join(L), chat=ch)


HOLD_AR = {"sell_profit": "🟢 بيع بربح", "sell_loss": "🔴 بيع بخسارة", "close_risk": "⚠️ قرّب الإغلاق وأنت خسران",
           "wait": "🟡 انتظر"}


def cycle(prev, fund, test=False):
    now = datetime.now(timezone.utc)
    US = users()
    states = {u["id"]: load_state(u["file"]) for u in US}
    CUR["owner"] = states[US[0]["id"]]["settings"].get("currency") or "SAR"
    st = states[US[0]["id"]]  # إعدادات الرادار من حساب المالك
    S = st["settings"]
    all_open = {t for x in states.values() for t in x["open"]}
    register_states(US, states)
    chats = [c for c in (user_chat(u, states[u["id"]]) for u in US) if c]
    seen = team_watch(US, states, prev.get("_seen", {}))
    alerts = prev.get("_alerts", {})
    out = {"updated": now.isoformat(timespec="seconds"), "market_open": market_open(now), "session": session(now),
           "tickers": {}, "_alerts": alerts}
    bt_cache = prev.get("_bt", {})
    setup_hist = prev.get("_setup_hist", {})
    perf = prev.get("_perf", [])
    tune_ = learn.tune(perf)
    hold, mon, hold_last = {}, {}, dict(prev.get("_hold_last") or {})
    fc_log, fc_acc, fc_now = list(prev.get("_fc_log") or []), dict(prev.get("_fc_acc") or {}), {}
    peaks, pev, trail = dict(prev.get("_peaks") or {}), dict(prev.get("_pos_ev") or {}), {}
    suggest = dict(prev.get("suggest") or {})
    ny_now = now.astimezone(NY)
    after_close = ny_now.weekday() < 5 and ny_now.strftime("%H:%M") >= "16:05"
    summary = []
    shared = shared_watch()
    watch_by = {u["id"]: user_watch(states[u["id"]], shared) for u in US}
    watch = list(dict.fromkeys(t for u in US for t in watch_by[u["id"]]))[:40]  # كل أسهم الفريق
    WATCH["list"] = watch
    syms = list(dict.fromkeys(watch + sorted(all_open)))
    out["watch"] = watch_by[US[0]["id"]]
    out["watch_by"] = watch_by
    # أسئلة للمالك: موظف أضاف/حذف سهم — تبي تسوي نفسه؟
    own_w = set(watch_by[US[0]["id"]])
    dismissed = set(S.get("watch_dismissed") or [])
    wq = []
    for u in US[1:]:
        for e in states[u["id"]].get("events") or []:
            ty, sy = e.get("type"), e.get("sym")
            if ty not in ("watch_add", "watch_del") or not e.get("id") or e["id"] in dismissed:
                continue
            if (ty == "watch_add" and sy not in own_w) or (ty == "watch_del" and sy in own_w):
                wq.append({"id": e["id"], "uid": u["id"], "name": u["name"], "type": ty, "sym": sy, "t": e.get("t")})
    last = {}
    for q in wq:  # آخر عملية لكل سهم بس
        last[q["sym"]] = q
    out["watch_q"] = sorted(last.values(), key=lambda q: q["t"] or "")[-20:]
    for k_, v_ in (prev.get("_news_arch") or {}).items():  # أخبار الأرشيف للنموذج من أول دورة
        if k_ not in NEWS_N:
            NEWS_N[k_] = learn.news_list(v_)
    for k in CTX_T:  # سياق النموذج: السوق وقطاع الرقائق (يتأرشف حتى لو محد يراقبه)
        if k in syms:
            continue
        try:
            ck = candles(k, "i1")
            if len(ck) >= 60:
                archive.merge(k, ck)
                LIVE[k] = learn.prep(ck, indicators.compute_scalp(ck))
        except Exception as e:
            log(f"{k}: تعذر جلب سياق السوق ({e})")
    for t in syms:
        ALERT_SYM[0] = t
        old = prev.get("tickers", {}).get(t, {})
        try:
            c1 = candles(t, "i1")
        except Exception as e:
            log(f"{t}: تعذر جلب الأسعار ({e})")
            if old and not old.get("invalid"):
                out["tickers"][t] = {**old, "stale": True}
            else:
                out["tickers"][t] = {"invalid": True, "price": None, "status": "wait"}
            continue
        if len(c1) < 60:
            log(f"{t}: بيانات قليلة ({len(c1)} شمعة)")
            if not c1 and (not old or old.get("invalid")):
                out["tickers"][t] = {"invalid": True, "price": None, "status": "wait"}
            continue
        if test:
            log(f"{t}: آخر شمعة {c1[-1]['t']} · السعر {c1[-1]['close']}")
        resolve_perf(perf, t, c1)
        ind = indicators.compute_scalp(c1, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
        try:
            archive.merge(t, c1)
        except Exception as e:
            log(f"{t}: تعذر تحديث الأرشيف ({e})")
        long_t, tab_t = long_for(t, c1, S)
        if t in CTX_T:
            try:
                LIVE[t] = learn.prep(c1, ind)
            except Exception:
                pass
        md_t = model_now(t, c1, ind)
        try:
            fc_t = monitor.forecast(c1, ind, table=tab_t)
            if fc_t and md_t:
                fc_t["model"] = md_t
                for it_ in fc_t["items"]:
                    if it_["h"] == 30:
                        it_["up_table"], it_["up"] = it_["up"], md_t["p"]
                fc_t["label"] = "يميل للصعود" if md_t["p"] >= 58 else "يميل للنزول" if md_t["p"] <= 42 else "متعادل"
            monitor.journal(fc_log, fc_acc, t, c1, fc_t)
            fc_now[t] = {"fc": fc_t, "model": md_t, "acc": monitor.accuracy(fc_acc.get(t)), "days": archive.days(t) or None}
            fc_now[t]["mm"] = market_mode(t, learn.prep(c1, ind))
            try:
                fc_now[t]["trend"] = monitor.trend(long_t or c1, None, c1, ind)
                fc_now[t]["move"] = monitor.strong_move(c1, ind)
            except Exception:
                pass
        except Exception as e:
            log(f"{t}: تعذر سجل التوقع ({e})")
        sg = suggest.get(t)
        if t in watch and (not sg or (after_close and sg.get("day") != ny_now.date().isoformat())):
            try:
                suggest[t] = suggest_tp(ind, c1, S)
                b = suggest[t]["best"]
                log(f"{t}: هدف/وقف مقترح " + (f"{b['tg']}/{b['sp']} (متوسط {b['ev']:+.3f}%)" if b else "— ما فيه تركيبة رابحة"))
            except Exception as e:
                log(f"{t}: تعذر حساب الهدف/الوقف ({e})")
        i = len(c1) - 2  # آخر شمعة مكتملة
        price = c1[-1]["close"]
        f = fund.get(t, {})
        ts, tw = tech_score(ind, len(c1) - 1)
        fs, fw = fund_score(f, price)
        score = clamp(ts * CFG["weights"]["technical"] + fs * CFG["weights"]["fundamental"])

        # نسب النجاح التاريخية — تنحسب كل 15 دقيقة
        cfg = [S["target_pct"], S["stop_pct"], S["bb_len"], S["bb_mult"], len(c1) // 500]
        bt = bt_cache.get(t)
        if not bt or (time.time() - bt.get("_at", 0)) > 900 or bt.get("_cfg") != cfg:
            st_ = history.setup_stats(ind, c1, S["target_pct"], S["stop_pct"])
            bt = {k: v for k, v in st_.items()}
            bt["_levels"] = history.levels(ind)
            bt["_at"] = time.time()
            bt["_cfg"] = cfg
            bt_cache[t] = bt
        best = bt.get("_best")
        res_lvl, sup_lvl = history.nearest_levels(bt.get("_levels") or [], price)
        user_stats = history.user_setup_stats(states[US[0]["id"]].get("closed"), setup_hist)

        found = strategies.scan(ind, i)
        setup, status = None, "wait"
        if found:
            key, reason = found
            if key == "avoid":
                status = "avoid"
                setup = {"key": key, "name": strategies.NAMES[key], "reason": reason}
            else:
                hist_list = setup_hist.setdefault(t, [])
                if not hist_list or hist_list[-1][2] != c1[i]["t"]:
                    hist_list.append([now.isoformat(timespec="seconds"), key, c1[i]["t"]])
                    del hist_list[:-300]
                bk = history.bucket_of(c1[i]["t"])
                kb = bt[key].get("buckets", {}).get(bk) if bk else None
                q = BASE_Q[key]
                va = ind["vol_avg"][i]
                q += 10 if ind["close"][i] > ind["vwap"][i] else -10
                q += 10 if va and ind["vol"][i] > 1.2 * va else 0
                q -= 10 if session(now) in ("pre", "post") else 0  # سيولة أقل برا الجلسة
                rate = bt[key]["rate"]
                if rate is not None and bt[key]["n"] >= 5:
                    q += 10 if rate >= 60 else -10 if rate < 45 else 0
                if kb and kb["n"] >= 5 and rate is not None:  # وقته المفضل أو لا
                    q += 10 if kb["rate"] >= rate + 10 else -10 if kb["rate"] <= rate - 10 else 0
                us_ = user_stats.get(key)
                if us_ and us_["n"] >= 5:
                    q += 5 if us_["rate"] >= 70 else -5 if us_["rate"] < 45 else 0
                tn_ = tune_.get(f"{t}|{key}")
                if tn_:  # التطبيق يعدّل نفسه من نتائج تنبيهاته الأخيرة
                    q += tn_["adj"]
                    reason += (f" · 🧠 مخفّف: نجح {tn_['rate']}% بس من آخر {tn_['n']}" if tn_["adj"] < 0
                               else f" · 🧠 مدعوم: نجح {tn_['rate']}% من آخر {tn_['n']}")
                q = clamp(q)
                status = "buy" if q >= S["min_quality"] else "wait"
                # التأكيد: احتمال معايَر يوصل الهدف قبل الوقف >= حد المستخدم (افتراضي 85%)
                # وقيمة متوقعة موجبة بعد السبريد/الانزلاق؛ الاختيار بأعلى صافي EV لا أكبر هدف.
                # غياب النموذج/البيانات = لا تنبيه (fail-safe) وتظهر الفرصة «غير مؤكدة».
                minc = float(S.get("opp_conf") or 85)
                g_ = (md_t or {}).get("tg") or {}
                ok_rows = [r for r in (g_.get("rows") or [])
                           if r["p"] >= minc and r.get("ev_net", r.get("ev", 0)) > 0]
                conf_pick = max(ok_rows, key=lambda r: r.get("ev_net", r.get("ev", 0))) if ok_rows else None
                best_p = max([r["p"] for r in (g_.get("rows") or [])] or [None]) if g_ else None
                setup = {"key": key, "name": strategies.NAMES[key], "reason": reason, "quality": q,
                         "rate": rate, "n": bt[key]["n"], "conf": best_p, "conf_ok": bool(conf_pick), "conf_min": minc}
                k = f"{t}|setup|{c1[i]['t']}"
                # منع الإزعاج: نفس السهم+الإعداد لا يتكرر قبل انتهاء فترة التهدئة
                cooldown = float(CFG.get("alert_cooldown_minutes") or 30)
                recent = any(kk.startswith(f"{t}|setup|") and
                             (now - datetime.fromisoformat(vv)).total_seconds() < cooldown * 60
                             for kk, vv in alerts.items() if kk != k)
                if status == "buy" and k not in alerts and conf_pick and not recent:
                    alerts[k] = now.isoformat(timespec="seconds")
                    use_best = best and best["ev"] > 0 and best["n"] >= 15
                    dt_, ds_ = tp_for(S, t, suggest)
                    use_best = S.get("tp_mode", "auto") == "auto" and bool((suggest.get(t) or {}).get("best"))
                    e_ = c1[i]["close"]
                    perf.append({"sym": t, "key": key, "bar": c1[i]["t"], "at": now.isoformat(timespec="seconds"),
                                 "entry": round(e_, 4), "tg": dt_, "sp": ds_, "q": q,
                                 "bucket": history.bucket_of(c1[i]["t"]), "res": None})
                    idx = history.occurrences(ind, key)
                    r_disp = history.rate(ind, idx, dt_, ds_)
                    sub = [x for x in idx if history.bucket_of(c1[x]["t"]) == bk]
                    r_b = history.rate(ind, sub, dt_, ds_)
                    lines = [f"🟢 فرصة {t} · {fmt(price)}$", strategies.NAMES[key], "━━━━━━━━━━"]
                    if r_disp["rate"] is not None and r_disp["n"] >= 5:
                        lines.append(f"📊 نجح {r_disp['rate']}% من {times_ar(r_disp['n'])}")
                    elif r_disp["n"]:
                        lines.append(f"📊 عينة صغيرة: ظهر {times_ar(r_disp['n'])} بس")
                    if r_b["n"] >= 5 and r_disp["rate"] is not None:
                        tag = "وقته المفضل" if r_b["rate"] >= r_disp["rate"] + 5 else "وقت أضعف" if r_b["rate"] <= r_disp["rate"] - 5 else "وقت عادي"
                        lines.append(f"⏰ {tag} ({history.bucket_name(bk)}: {r_b['rate']}% من {times_ar(r_b['n'])})")
                    lines.append(f"✅ مؤكدة {conf_pick['p']}%: احتمال يوصل +{conf_pick['c']}¢ قبل الوقف"
                                 f" (وقف {conf_pick.get('s', '—')}% · صافي قيمة متوقعة {conf_pick.get('ev_net', conf_pick.get('ev')):+}¢ بعد التكاليف)")
                    lines.append(f"🟢 ادخل عند {fmt(price)}$")
                    lines.append(f"🎯 بيع عند {fmt(price + conf_pick['c'] / 100)}$ (+{conf_pick['c']}¢)")
                    lines.append(f"🛑 الوقف {fmt(price * (1 - learn.STOP_PCT / 100))}$ (−{learn.STOP_PCT}%)")
                    if r_disp["min_to_tgt"]:
                        lines.append(f"⏱ يوصل الهدف عادة خلال {r_disp['min_to_tgt']} دقيقة")
                    try:
                        mm_ = (fc_now.get(t) or {}).get("mm")
                        if mm_:
                            lines.append(f"{mm_['v']} · السوق {mm_['q']:+.2f}%" + (f" · الرقائق {mm_['x']:+.2f}%" if mm_['x'] is not None else ""))
                    except Exception:
                        pass

                    if res_lvl:
                        lines.append(f"🧱 مقاومة قريبة {fmt(res_lvl[0])}$ (لمسها {times_ar(res_lvl[1])})")
                    if us_ and us_["n"] >= 5:
                        lines.append(f"👤 فوزك أنت على هالإعداد {us_['rate']}% ({times_ar(us_['n'], 'صفقة', 'صفقتين', 'صفقات')})")
                    cap = S["_capital_usd"]
                    lots = " · ".join(f"{p}%={int(cap * p / 100 / price)}" for p in S["lots"])
                    lines += ["━━━━━━━━━━", f"الجودة {q} · الكميات: {lots}", when()]
                    for ch in [c for c in chats if t in watch_by.get(c[5:], [])]:  # بس اللي السهم في راداره
                        su_ = states[ch[5:]]
                        if su_["settings"].get("opp_mode") == "one" and su_.get("open"):
                            log(f"{t}: فرصة ما انرسلت لـ {ch[5:]} — نمط فرصة فرصة وعنده صفقة مفتوحة")
                            continue
                        tg_send("\n".join(lines), chat=ch)
                    log(f"{t}: فرصة {key} ({q})")

        g = {}
        for u in US:
            us = states[u["id"]]
            if t in us["open"]:
                ch = user_chat(u, us)
                tg_, sp_ = tp_for(us["settings"], t, suggest)
                S_u = {**us["settings"], "target_pct": tg_, "stop_pct": sp_}
                g[u["id"]] = guard(t, us["open"][t], price, ind, S_u, now, alerts, [], u["id"], "", ch)
                try:
                    tr_ = pos_monitor(t, us["open"][t], u["id"], ch, c1, ind, S_u, alerts, peaks, pev, now)
                    if tr_:
                        trail.setdefault(u["id"], {})[t] = tr_
                except Exception as e:
                    log(f"{t}: تعذرت رقابة الصفقة ({e})")
                try:
                    hv = hold_view(t, us["open"][t], price, ind, c1, S_u, {"res": res_lvl[0] if res_lvl else None, "sup": sup_lvl[0] if sup_lvl else None}, f, now)
                except Exception as e:
                    hv = None
                    log(f"{t}: تعذر حكم بيع/انتظر ({e})")
                try:
                    avg_ = sum(e["px"] * e["qty"] for e in us["open"][t]["entries"]) / sum(e["qty"] for e in us["open"][t]["entries"])
                    mon.setdefault(u["id"], {})[t] = {**monitor.analyze(c1, ind, price, avg_, sup_lvl[0] if sup_lvl else None, res_lvl[0] if res_lvl else None, long=long_t, table=tab_t),
                                                      "acc": monitor.accuracy(fc_acc.get(t)), "model": md_t}
                except Exception as e:
                    log(f"{t}: تعذرت إحصائيات المراقبة ({e})")
                if hv:
                    hold.setdefault(u["id"], {})[t] = hv
                    hk = f"{u['id']}|{t}|{us['open'][t]['entries'][0]['t']}"
                    last = hold_last.get(hk)
                    if last is not None and hv["v"] != last:
                        pev.setdefault(hk, []).append({"t": now.isoformat(timespec="seconds"), "x": f"الحكم صار {HOLD_AR[hv['v']]}"})
                    if hv["v"] != "wait" and last is not None and hv["v"] != last and ch:
                        why = "\n".join(("✓ " if k == "ok" else "✗ " if k == "no" else "! ") + x for k, x in hv["why"][:4])
                        tg_send(f"{t} · حكم الصفقة تغيّر\n{HOLD_AR[hv['v']]}\nالان {fmt(price)}$ ({hv['pnl']:+.2f}%)\n{why}\n{when()}", chat=ch)
                    hold_last[hk] = hv["v"]

        pc = f.get("prev_close")
        atr_d = f.get("atr_d")
        day = [x for x in c1 if x["t"][:10] == c1[-1]["t"][:10]]
        rng = None
        if atr_d and pc:
            lo, hi = pc - atr_d, pc + atr_d
            if day:
                lo, hi = min(lo, min(x["low"] for x in day)), max(hi, max(x["high"] for x in day))
            rng = {"low": round(lo, 2), "high": round(hi, 2)}
        va = ind["vol_avg"][-2]
        out["tickers"][t] = {
            "price": round(price, 2),
            "change_pct": round((price / pc - 1) * 100, 2) if pc else None,
            "company": f.get("company"), "status": status, "setup": setup, "guards": g,
            "score": score, "tech": ts, "fund": fs, "reasons": (tw + fw)[:5],
            "ind": {"vwap": round(ind["vwap"][-1], 2), "bb_up": round(ind["bb_up"][-1], 2),
                    "bb_mid": round(ind["bb_mid"][-1], 2), "bb_lo": round(ind["bb_lo"][-1], 2),
                    "rsi": round(ind["rsi"][-1], 1) if ind["rsi"][-1] else None,
                    "vol_ratio": round(ind["vol"][-2] / va, 2) if va else None},
            "backtest": {k: v for k, v in bt.items() if not k.startswith("_")},
            "best": best,
            "levels": {"res": [round(res_lvl[0], 2), res_lvl[1]] if res_lvl else None,
                       "sup": [round(sup_lvl[0], 2), sup_lvl[1]] if sup_lvl else None},
            "you": user_stats,
            "fundamental": {k: (round(f[k], 2) if isinstance(f.get(k), float) else f.get(k))
                            for k in ("pe", "fpe", "peg", "target", "recom", "eps_next_y", "market_cap", "earnings",
                                      "float_m", "shares_m", "short_float", "avg_vol_k", "beta", "high52", "low52")},
            "upside_pct": round((f["target"] / price - 1) * 100, 1) if f.get("target") else None,
            "earnings_next": earnings_next(f.get("earnings"), now),
            "vols": vols_tail(ind),
            "range": rng,
            "spark": [round(x, 2) for x in ind["close"][-60:]],
            "spark_vwap": [round(x, 2) for x in ind["vwap"][-60:]],
        }
        summary.append(f"{t}: {fmt(price)} — {setup['name'] if setup else 'لا إعداد'}")

    ALERT_SYM[0] = None
    price_alerts(US, states, out, alerts, now)
    try:
        news_alerts(watch_by, US, states, prev, out, now)
    except Exception as e:
        log(f"تنبيهات الأخبار: {e}")
        out.setdefault("_news_arch", prev.get("_news_arch") or {})
        out.setdefault("news_learn", prev.get("news_learn") or {})
    # صفقات الفريق المفتوحة — للمشاهدة في التطبيق (data.json مشفر بكلمة سر الفريق)
    team = []
    for u in US:
        for t, pos in (states[u["id"]].get("open") or {}).items():
            ent = pos.get("entries") or []
            if not ent:
                continue
            q = sum(e["qty"] for e in ent)
            avg = sum(e["px"] * e["qty"] for e in ent) / q if q else 0
            team.append({"uid": u["id"], "name": u["name"], "sym": t, "q": q, "avg": round(avg, 4),
                         "entry_t": ent[0]["t"], "adds": len(ent) - 1,
                         "price": (out["tickers"].get(t) or {}).get("price")})
    out["team"] = team
    # صفقات الفريق المقفلة (آخر 7 أيام) — لتبويب «كل صفقاتهم»
    cut_ = (now - timedelta(days=7)).isoformat()
    tc_ = []
    for u in US:
        for c in states[u["id"]].get("closed") or []:
            if (c.get("exit_t") or "") >= cut_:
                tc_.append({"uid": u["id"], "name": u["name"], "sym": c.get("sym"), "q": c.get("qty"), "avg": c.get("avg"),
                            "exit_px": c.get("exit_px"), "pnl_pct": c.get("pnl_pct"), "pnl_sar": c.get("pnl_sar"),
                            "entry_t": c.get("entry_t"), "exit_t": c.get("exit_t"), "minutes": c.get("minutes"), "adds": c.get("adds")})
    out["team_closed"] = sorted(tc_, key=lambda c: c.get("exit_t") or "", reverse=True)[:150]
    out["bot"] = prev.get("bot") or (bot_username() if TG_TOKEN and not OFFLINE_DIR else None)
    out["vapid"] = vapid()[1]
    auto_link(prev, out)
    mk = market_snapshot()
    out["market"] = {"QQQ": mk} if mk else prev.get("market")

    # تنظيف التنبيهات القديمة (أكثر من يومين)
    cutoff = now - timedelta(days=2)
    cutoff_pa = now - timedelta(days=60)  # تنبيهات الأسعار تنحفظ أطول عشان ما تتكرر
    out["_alerts"] = {k: v for k, v in alerts.items()
                      if datetime.fromisoformat(v) > (cutoff_pa if k.startswith("pa|") else cutoff)}
    out["_bt"] = bt_cache
    out["_setup_hist"] = setup_hist
    out["suggest"] = {k: v for k, v in suggest.items() if k in watch}
    out["hold"] = hold
    out["mon"] = mon
    out["_fc_log"], out["_fc_acc"] = fc_log, {k: v for k, v in fc_acc.items() if k in watch}
    out["fc"] = fc_now
    out["tune"] = tune_
    ptune = prev.get("tune") or {}
    lab_ = {"pullback": "ارتداد المنتصف", "lower_band": "الحد السفلي", "breakout": "اختراق"}
    for k, v in tune_.items():
        if (ptune.get(k) or {}).get("adj") != v["adj"]:
            s_, kk = k.split("|")
            LEARN_EV.append({"s": s_, "k": "tune", "x": (f"خفّف تنبيهات «{lab_.get(kk, kk)}» (يطلب جودة أعلى بـ15) لأنها نجحت {v['rate']}% بس من آخر {v['n']}"
                                                       if v["adj"] < 0 else f"دعم تنبيهات «{lab_.get(kk, kk)}» (+5 جودة) لأنها نجحت {v['rate']}% من آخر {v['n']}")})
    for k in ptune:
        if k not in tune_:
            s_, kk = k.split("|")
            LEARN_EV.append({"s": s_, "k": "tune", "x": f"رجّع تنبيهات «{lab_.get(kk, kk)}» لوضعها الطبيعي — أداها تحسّن"})
    llog = list(prev.get("learn_log") or [])
    for e in LEARN_EV:
        llog.append({"t": now.isoformat(timespec="seconds"), **e})
    LEARN_EV.clear()
    out["learn_log"] = llog[-80:]
    try:
        out["team_learn"] = learn.team(US, states)
    except Exception as e:
        log(f"تعذر تحليل صفقات الفريق ({e})")
    live_pids = {f"{u['id']}|{t}|{p['entries'][0]['t']}" for u in US for t, p in (states[u["id"]].get("open") or {}).items() if p.get("entries")}
    out["_peaks"] = {k: v for k, v in peaks.items() if k in live_pids}
    out["_pos_ev"] = {k: v for k, v in pev.items() if k in live_pids}
    out["pos_ev"], out["trail"] = out["_pos_ev"], trail
    # ملخص دوري لصفقاتك المفتوحة (اختياري)
    for u in US:
        us = states[u["id"]]
        n_ = int(us["settings"].get("pos_summary_min") or 0)
        ch = user_chat(u, us)
        if not n_ or not ch or session(now) != "regular" or not hold.get(u["id"]):
            continue
        k_ = f"{u['id']}|psum|{int(now.timestamp() // (n_ * 60))}"
        if k_ in alerts:
            continue
        alerts[k_] = now.isoformat(timespec="seconds")
        L = ["⏱ ملخص صفقاتك"]
        for t, hv in hold[u["id"]].items():
            px_ = (out["tickers"].get(t) or {}).get("price")
            dst = f" · الوقف يبعد {(px_ / hv['st'] - 1) * 100:.2f}%" if px_ and hv.get("st") else ""
            L.append(f"{t} {hv['pnl']:+.2f}% · {HOLD_AR[hv['v']]}{dst}")
        L.append(when())
        tg_send("\n".join(L), chat=ch)
    if after_close and prev.get("_report_day") != ny_now.date().isoformat():
        try:
            daily_report(US, states, perf, now)
        except Exception as e:
            log(f"التقرير اليومي: {e}")
        out["_report_day"] = ny_now.date().isoformat()
    else:
        out["_report_day"] = prev.get("_report_day")
    cut_log = (now - timedelta(hours=48)).isoformat()
    log_ = [x for x in (prev.get("alerts_log") or []) + ALERT_LOG if x["t"] >= cut_log]
    ALERT_LOG.clear()
    out["alerts_log"] = log_[-600:]
    out["_hold_last"] = {k: v for k, v in hold_last.items() if any(k.startswith(f"{u['id']}|{t}|") for u in US for t in states[u["id"]]["open"])}
    out["_perf"] = perf[-600:]
    cut14 = (now - timedelta(days=14)).isoformat()
    out["perf_items"] = [{k: p.get(k) for k in ("sym", "key", "at", "entry", "tg", "sp", "res", "pnl", "mins", "mfe", "mae", "bucket", "q")}
                         for p in perf[-300:] if p["at"] >= cut14]
    out["perf"] = perf_summary(perf[-600:])
    out["_seen"] = seen
    publish(out)
    if test:
        tg_send("✅ اختبار رادار الأسهم نجح\n\n" + "\n".join(summary or ["ما وصلت بيانات — راجع سجل التشغيل"]))
    return out


# ---------------- تحليل سهم عند الطلب ----------------
def put_state_file(fname, obj):
    """يكتب ملف (مشفر) في فرع state — نتيجة التحليل يقرأها التطبيق."""
    if STATE_KEY:
        obj = crypto_box.encrypt(obj, STATE_KEY)
    elif not OFFLINE_DIR and GH_TOKEN and REPO:
        log(f"STATE_KEY مو موجود — أوقفت حفظ {fname} عشان ما يطلع بدون تشفير")
        return
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if OFFLINE_DIR or not (GH_TOKEN and REPO):
        with open(os.path.join(ROOT, fname), "w", encoding="utf-8") as f:
            f.write(body)
        return
    import base64
    url = f"https://api.github.com/repos/{REPO}/contents/{fname}"
    h = {"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github+json"}
    for _ in range(3):
        sha = None
        try:
            sha = json.loads(http_get(url + "?ref=state", headers=h)).get("sha")
        except Exception:
            pass
        payload = {"message": "analysis", "branch": "state", "content": base64.b64encode(body.encode()).decode()}
        if sha:
            payload["sha"] = sha
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="PUT",
                                     headers={**h, "Content-Type": "application/json", "User-Agent": "stock-alerts/1.0"})
        try:
            urllib.request.urlopen(req, timeout=20).read()
            return
        except urllib.error.HTTPError as e:
            if e.code not in (409, 422):
                log(f"تعذر حفظ التحليل (HTTP {e.code})")
                return
            time.sleep(1)


def analyze(t, uid):
    """تحليل سهم واحد بنفس قواعد الرادار — يرجع النتيجة ونص تيليجرام."""
    US = users()
    u = next((x for x in US if x["id"] == uid), US[0])
    st = load_state(u["file"])
    S = st["settings"]
    now = datetime.now(timezone.utc)
    c1 = candles(t, "i1")
    if len(c1) < 60:
        raise RuntimeError("بيانات قليلة")
    try:
        f = fundamentals([t]).get(t, {})
    except Exception:
        f = {}
    ind = indicators.compute_scalp(c1, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
    i = len(c1) - 2
    price = c1[-1]["close"]
    ts, tw = tech_score(ind, len(c1) - 1)
    fs, fw = fund_score(f, price)
    score = clamp(ts * CFG["weights"]["technical"] + fs * CFG["weights"]["fundamental"])
    bt = history.setup_stats(ind, c1, S["target_pct"], S["stop_pct"])
    best = bt.get("_best")
    use_best = best and best["ev"] > 0 and best["n"] >= 15
    dt_, ds_ = (best["target"], best["stop"]) if use_best else (S["target_pct"], S["stop_pct"])
    res_lvl, sup_lvl = history.nearest_levels(history.levels(ind), price)
    found = strategies.scan(ind, i)
    status, setup, q = "wait", None, None
    if found:
        key, reason = found
        setup = {"key": key, "name": strategies.NAMES[key], "reason": reason}
        if key == "avoid":
            status = "avoid"
        else:
            q = BASE_Q[key]
            va = ind["vol_avg"][i]
            q += 10 if ind["close"][i] > ind["vwap"][i] else -10
            q += 10 if va and ind["vol"][i] > 1.2 * va else 0
            q -= 10 if session(now) in ("pre", "post") else 0
            r = bt[key]
            if r["rate"] is not None and r["n"] >= 5:
                q += 10 if r["rate"] >= 60 else -10 if r["rate"] < 45 else 0
            q = clamp(q)
            status = "buy" if q >= S["min_quality"] else "wait"
            setup.update({"quality": q, "rate": r["rate"], "n": r["n"]})
    pc = f.get("prev_close") or prev_close_from(c1)
    chg = (price / pc - 1) * 100 if pc else None
    va = ind["vol_avg"][-2]
    rsi = ind["rsi"][-1]
    en = earnings_next(f.get("earnings"), now)
    vols = vols_tail(ind)
    vr = ind["vol"][-2] / va if va else None
    upside = (f["target"] / price - 1) * 100 if f.get("target") else None
    icon = {"buy": "🟢 فرصة", "wait": "🟡 انتظر", "avoid": "🔴 تجنب"}[status]

    lines = [f"🔎 تحليل {t} · {fmt(price)}$" + (f" ({'+' if chg >= 0 else ''}{chg:.2f}%)" if chg is not None else "")]
    if f.get("company"):
        lines.append(f.get("company"))
    lines.append(icon + (f" ({q})" if q is not None else ""))
    lines.append(f"{setup['name']} — {setup['reason']}" if setup else "ما فيه إعداد واضح الحين")
    lines.append("━━━━━━━━━━")
    if setup and setup["key"] != "avoid":
        r = bt[setup["key"]]
        if r["rate"] is not None and r["n"] >= 5:
            lines.append(f"📊 نجح {r['rate']}% من {times_ar(r['n'])}")
        elif r["n"]:
            lines.append(f"📊 عينة صغيرة: ظهر {times_ar(r['n'])} بس")
        lines.append(f"🎯 هدف {fmt(price * (1 + dt_ / 100))}$ · 🛑 وقف {fmt(price * (1 - ds_ / 100))}$"
                     + (" (مقترحة للسهم)" if use_best else ""))
        if r.get("min_to_tgt"):
            lines.append(f"⏱ يوصل الهدف عادة خلال {r['min_to_tgt']} دقيقة")
    else:
        short = {"pullback": "ارتداد المنتصف", "lower_band": "الحد السفلي", "breakout": "اختراق"}
        rates = [f"{short[k]} {bt[k]['rate']}%" for k in ("pullback", "lower_band", "breakout")
                 if bt.get(k, {}).get("rate") is not None and bt[k]["n"] >= 5]
        if rates:
            lines.append("📊 نجاح الإعدادات عليه: " + " · ".join(rates))
    lines.append(f"📍 VWAP {fmt(ind['vwap'][-1])}$ · السعر {'فوقه' if price > ind['vwap'][-1] else 'تحته'}")
    if rsi:
        lines.append(f"📈 RSI {rsi:.0f}")
    if vr:
        lines.append(f"📊 حجم التداول {vr:.1f}× المعتاد · آخر دقيقة {vols[-1]:,} سهم")
    if res_lvl or sup_lvl:
        lines.append(f"🧱 مقاومة {fmt(res_lvl[0]) + '$' if res_lvl else '-'} · دعم {fmt(sup_lvl[0]) + '$' if sup_lvl else '-'}")
    if f.get("target"):
        lines.append(f"🏦 هدف المحللين {fmt(f['target'])}$ ({'+' if upside >= 0 else ''}{upside:.0f}%)")
    if en:
        lines.append(f"📅 الأرباح القادمة: {earnings_ar(en)}")
    lines += profile_lines(profile_of(f), price)
    lines.append(f"⭐ التقييم {score} (فني {ts} · مالي {fs})")
    lines += ["━━━━━━━━━━", when()]
    text = "\n".join(x for x in lines if x)

    result = {
        "ticker": t, "price": round(price, 2), "change_pct": round(chg, 2) if chg is not None else None,
        "company": f.get("company"), "status": status, "setup": setup, "score": score, "tech": ts, "fund": fs,
        "reasons": (tw + fw)[:5],
        "ind": {"vwap": round(ind["vwap"][-1], 2), "rsi": round(rsi, 1) if rsi else None,
                "vol_ratio": round(vr, 2) if vr else None,
                "bb_up": round(ind["bb_up"][-1], 2), "bb_mid": round(ind["bb_mid"][-1], 2), "bb_lo": round(ind["bb_lo"][-1], 2)},
        "target": round(price * (1 + dt_ / 100), 2), "stop": round(price * (1 - ds_ / 100), 2), "suggested": bool(use_best),
        "rates": {k: {"rate": bt[k]["rate"], "n": bt[k]["n"]} for k in ("pullback", "lower_band", "breakout") if k in bt},
        "levels": {"res": round(res_lvl[0], 2) if res_lvl else None, "sup": round(sup_lvl[0], 2) if sup_lvl else None},
        "analyst_target": f.get("target"), "upside_pct": round(upside, 1) if upside is not None else None,
        "profile": profile_of(f),
        "earnings_next": en, "vols": vols, "spark": [round(x, 2) for x in ind["close"][-60:]],
    }
    return result, text


NEWS_CACHE = {}


def news_summary(t, company=None, ttl=600):
    """ملخص أخبار السهم (مخزن 10 دقائق)."""
    c = NEWS_CACHE.get(t)
    if c and time.time() - c[0] < ttl:
        return c[1]
    try:
        items = news.parse(finviz_csv("news_export.ashx", {"v": "3", "t": t}), NY)
        s_ = news.summarize(items, t, company)
    except Exception as e:
        log(f"{t}: تعذر جلب الأخبار ({e})")
        s_ = None
    NEWS_CACHE[t] = (time.time(), s_)
    return s_


def news_alerts(watch_by, US, states, prev, out, now):
    """تنبيه خبر مهم: خبر قوي جديد (أرباح، محللين، تنظيمي، صفقات) عن سهم في رادارك."""
    seen = set(prev.get("_news_seen") or [])
    first = "_news_seen" not in prev
    if not first and time.time() - (prev.get("_news_at") or 0) < 600:
        out["_news_seen"], out["_news_at"] = sorted(seen)[-800:], prev.get("_news_at")
        out["_news_arch"], out["news_learn"] = prev.get("_news_arch") or {}, prev.get("news_learn") or {}
        return
    tick = list(dict.fromkeys(t for u in US for t in watch_by[u["id"]]))
    narch = {k: v for k, v in (prev.get("_news_arch") or {}).items() if k in tick}
    for t in tick:
        s_ = news_summary(t)
        if not s_:
            continue
        lst = narch.setdefault(t, [])
        have = {x["u"] for x in lst}
        for g in s_["groups"]:
            for x in g["items"]:
                if x["url"] not in have and x["cat"] != "market":
                    lst.append({"u": x["url"], "ny": learn.news_ny(x["t"]), "cat": x["cat"], "sent": x["sent"], "imp": x["imp"]})
                    have.add(x["url"])
        del lst[:-300]
        NEWS_N[t] = learn.news_list(lst)
        try:
            learn.news_react(lst, archive.bars(t))
        except Exception as e:
            log(f"{t}: تعذر حساب تفاعل الأخبار ({e})")
    nl = {t: learn.news_stats(v) for t, v in narch.items()}
    out["_news_arch"], out["news_learn"] = narch, nl
    for t in tick:
        s_ = news_summary(t)
        if not s_:
            continue
        for g in s_["groups"]:
            for x in g["items"]:
                if x["url"] in seen:
                    continue
                seen.add(x["url"])
                age = (now - datetime.fromisoformat(x["t"])).total_seconds() / 60
                if first or x["cat"] not in news.STRONG or x["imp"] < 4 or age > 90 or x["sent"] == "neu":
                    continue
                hs = (nl.get(t) or {}).get(f"{x['cat']}|{x['sent']}")
                txt = "\n".join([f"📰 خبر مهم · {t}",
                                  f"{'🟢 إيجابي' if x['sent'] == 'pos' else '🔴 سلبي'} · {x['cat_ar']}",
                                  x["title"], f"{x['source']} · قبل {age:.0f} دقيقة"]
                                 + ([f"🧠 تاريخيًا بعد خبر مثله: طلع {hs['up']}% من {hs['n']} مرة · متوسط {hs['avg']:+.2f}% خلال ساعة"] if hs and hs["n"] >= 5 else [])
                                 + [when()])
                ALERT_SYM[0] = t
                for u in US:
                    if t in watch_by[u["id"]] and states[u["id"]]["settings"].get("news_alerts", True):
                        ch = user_chat(u, states[u["id"]])
                        if ch:
                            tg_send(txt, chat=ch)
                ALERT_SYM[0] = None
                log(f"{t}: خبر مهم — {x['title'][:60]}")
    out["_news_seen"], out["_news_at"] = sorted(seen)[-800:], time.time()


def big(v):
    if v is None:
        return "-"
    for d, u in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= d:
            return f"{v / d:.2f}{u}"
    return f"{v:,.0f}"


def profile_lines(p, price):
    if not p:
        return []
    L = []
    if p.get("market_cap"):
        L.append(f"🏢 القيمة السوقية ${big(p['market_cap'])}" + (f" · الأسهم الحرة {big(p['float_m'] * 1e6)} سهم" if p.get("float_m") else ""))
    if p.get("high52") and p.get("low52"):
        L.append(f"📏 52 أسبوع: أعلى {fmt(p['high52'])}$ ({(price / p['high52'] - 1) * 100:+.1f}%) · أدنى {fmt(p['low52'])}$ ({(price / p['low52'] - 1) * 100:+.1f}%)")
    return L


def profile_of(f):
    """بيانات السهم الأساسية: القيمة السوقية، الأسهم الحرة، قمة وقاع 52 أسبوع."""
    if not f:
        return None
    return {k: f.get(k) for k in ("market_cap", "float_m", "shares_m", "short_float", "avg_vol_k", "beta", "high52", "low52", "sector")}


def analyze_stats(t, uid):
    US = users()
    u = next((x for x in US if x["id"] == uid), US[0])
    S = load_state(u["file"])["settings"]
    daily = candles(t, "d")
    try:
        f = fundamentals([t]).get(t, {})
    except Exception:
        f = {}
    mv = float(S.get("stat_move_pct") or 3)
    hz = int(S.get("stat_days") or 5)
    st = stats.analyze(daily, mv, hz, f.get("earnings"))
    price = daily[-1]["close"]
    res = {"kind": "stats", "ticker": t, "price": round(price, 2), "company": f.get("company"), "stats": st, "profile": profile_of(f)}
    return res, stats.text(t, price, st, when())


def analyze_entry(t, uid, px=None):
    """هل هو فرصة دخول بهالسعر؟ يجمع اللحظي + الإحصائي + المالي في درجة وحكم."""
    US = users()
    u = next((x for x in US if x["id"] == uid), US[0])
    st_ = load_state(u["file"])
    S = st_["settings"]
    live, _ = analyze(t, uid)
    cur = live["price"]
    px = px if px and px > 0 else cur
    try:
        daily = candles(t, "d")
        hs = stats.analyze(daily, float(S.get("stat_move_pct") or 3), int(S.get("stat_days") or 5))
    except Exception:
        daily, hs = None, None
    try:
        on = stats.overnight(daily, candles(t, "i1")) if daily else None
    except Exception:
        on = None
    iv = live["ind"]
    checks, score = [], 50

    def add(kind, txt, pts):
        nonlocal score
        score += pts
        checks.append([kind, txt])

    stp = live["setup"]
    if stp and stp["key"] == "avoid":
        add("no", f"إشارة تجنب: {stp['reason']}", -25)
    elif stp:
        r = live["rates"].get(stp["key"]) or {}
        if r.get("rate") is not None and r.get("n", 0) >= 5:
            pts = 15 if r["rate"] >= 60 else 8 if r["rate"] >= 50 else -5
            add("ok" if pts > 0 else "warn", f"{stp['name']} — نجح {r['rate']}% من {times_ar(r['n'])}", pts)
        else:
            add("ok", f"{stp['name']} (عينة صغيرة)", 5)
    else:
        add("warn", "ما فيه إعداد دخول واضح على شمعة الدقيقة الحين", -5)

    if iv.get("vwap"):
        if px >= iv["vwap"]:
            add("ok", f"السعر فوق VWAP ({fmt(iv['vwap'])}$)", 8)
        else:
            add("no", f"السعر تحت VWAP ({fmt(iv['vwap'])}$) — الاتجاه اليومي ضعيف", -8)
    vr = iv.get("vol_ratio")
    if vr is not None:
        if vr >= 1.2:
            add("ok", f"حجم التداول {vr:g}× المعتاد — فيه اهتمام", 5)
        elif vr < 0.5:
            add("warn", f"حجم التداول ضعيف ({vr:g}× المعتاد)", -5)
    rsi = iv.get("rsi")
    if rsi is not None:
        if rsi >= 75:
            add("warn", f"RSI مرتفع ({rsi:.0f}) — متشبع شراء", -6)
        elif rsi <= 30:
            add("ok", f"RSI منخفض ({rsi:.0f}) — متشبع بيع", 4)

    # الوقف والهدف نسبةً لسعر الدخول
    dt_ = (live["target"] / cur - 1) * 100
    ds_ = (1 - live["stop"] / cur) * 100
    tgt, stop_ = px * (1 + dt_ / 100), px * (1 - ds_ / 100)
    lv = live["levels"]
    sup, res_ = lv.get("sup"), lv.get("res")
    if sup and 0 <= (px / sup - 1) * 100 <= 0.3:
        add("ok", f"قريب من دعم {fmt(sup)}$ — المخاطرة صغيرة", 8)
    eff_tgt = tgt
    if res_ and px < res_ < tgt:
        eff_tgt = res_
        add("warn", f"مقاومة {fmt(res_)}$ قبل الهدف", -8)
    reward, risk = eff_tgt - px, px - stop_
    rr = reward / risk if risk > 0 else 0
    if rr >= 1.5:
        add("ok", f"العائد مقابل المخاطرة {rr:.1f} : 1", 6)
    elif rr < 1:
        add("no", f"العائد أقل من المخاطرة ({rr:.1f} : 1)", -8)

    if hs:
        p = hs["pattern"]
        if p["n"] >= 20 and p["up_rate"] is not None:
            if p["up_rate"] >= 58:
                add("ok", f"تاريخيًا بعد وضع مثل اليوم ({p['label']}) طلع {p['up_rate']}%", 8)
            elif p["up_rate"] <= 42:
                add("no", f"تاريخيًا بعد وضع مثل اليوم ({p['label']}) طلع {p['up_rate']}% بس", -8)
        if hs["up"]["5"]["rate"] and hs["up"]["5"]["rate"] >= 55:
            add("ok", f"أعلى بعد أسبوع {hs['up']['5']['rate']}% من الوقت تاريخيًا", 4)

    nf = news.flag(news_summary(t, live.get("company")))
    if nf:
        add(nf[0], nf[1], 6 if nf[0] == "ok" else -8)
    en = live.get("earnings_next")
    if en and 0 <= en["days"] <= 5:
        mv = f" — حركة متوقعة ±{hs['earnings']['avg_abs']}%" if hs and hs.get("earnings") else ""
        add("no", f"الأرباح بعد {en['days']} يوم{mv}", -10)
    elif en and en["days"] <= 10:
        add("warn", f"الأرباح بعد {en['days']} يوم", -4)
    if live["fund"] >= 70:
        add("ok", f"التقييم المالي قوي ({live['fund']})", 4)
    elif live["fund"] <= 30:
        add("warn", f"التقييم المالي ضعيف ({live['fund']})", -4)
    if px > cur * 1.002:
        add("warn", f"سعرك أعلى من السعر الحالي ({fmt(cur)}$)", -3)

    score = clamp(score)
    better = None
    if score < 70:
        cands = [x for x in (sup, iv.get("vwap"), iv.get("bb_mid")) if x and x < px]
        better = round(max(cands), 2) if cands else None
    verdict = "good" if score >= 70 else "wait" if score >= 50 else "no"
    # اليوم ولا بكرة؟
    tm = None
    if on:
        en_days = (live.get("earnings_next") or {}).get("days")
        cheaper = on["same_down"] if on["same_n"] >= 30 else on["down"]
        risk = on["abs"]
        reasons = []
        if en_days is not None and 0 <= en_days <= 1:
            pick = "today_no"
            reasons.append("الأرباح قريبة — الفجوة بكرة ممكن تكون كبيرة جدًا")
        elif verdict == "good" and cheaper is not None and cheaper < 55:
            pick = "today"
        elif cheaper is not None and cheaper >= 55:
            pick = "tomorrow"
        elif verdict == "no":
            pick = "tomorrow"
        else:
            pick = "either"
        tm = {"pick": pick, "cheaper": cheaper, "gap_abs": risk, "gap_avg": on["same_avg"] if on["same_n"] >= 30 else on["avg"],
              "big": on["big"], "today": on["today"], "same_n": on["same_n"], "open30": on.get("open30"), "notes": reasons}
    cap = S.get("_capital_usd") or 0
    lot = 30
    qty = int(cap * lot / 100 / px) if cap else None
    lo = sup if sup and sup < px and (px / sup - 1) < 0.01 else None
    res = {"kind": "entry", "ticker": t, "price": cur, "entry": round(px, 2), "company": live.get("company"), "profile": live.get("profile"),
           "score": score, "verdict": verdict, "checks": checks, "better": better, "timing": tm,
           "plan": {"target": round(eff_tgt, 2), "stop": round(stop_, 2), "rr": round(rr, 2),
                    "zone": [round(lo, 2), round(min(px, lo * 1.003), 2)] if lo else None, "lot": lot, "qty": qty}}
    head = {"good": "✅ فرصة دخول جيدة", "wait": "🟡 انتظر سعر أفضل", "no": "🔴 لا تدخل"}[verdict]
    icon = {"ok": "✓", "warn": "!", "no": "✗"}
    L = [f"🎯 فرصة دخول؟ {t} · {fmt(px)}$" + ("" if px == cur else f" (الحالي {fmt(cur)}$)"),
         f"{head} — الدرجة {score}/100", "━━━━━━━━━━"]
    L += [f"{icon[k]} {x}" for k, x in checks]
    L += ["━━━━━━━━━━", f"🎯 هدف {fmt(eff_tgt)}$ · 🛑 وقف {fmt(stop_)}$ · العائد/المخاطرة {rr:.1f}"]
    if better:
        L.append(f"💡 دخول أفضل قرب {fmt(better)}$")
    if tm:
        pk = {"today": "✅ الدخول اليوم أفضل", "tomorrow": "⏳ الانتظار لافتتاح بكرة أفضل تاريخيًا",
              "either": "⚖️ ما فيه فرق واضح بين اليوم وبكرة", "today_no": "⚠️ لا تدخل قبل الأرباح"}[tm["pick"]]
        L += ["━━━━━━━━━━", f"📅 اليوم ولا بكرة؟ {pk}",
              f"• بعد يوم {'أخضر' if tm['today'] == 'up' else 'أحمر'} مثل اليوم: فتح بكرة أرخص {tm['cheaper']}% من المرات (متوسط الفجوة {tm['gap_avg']:+.2f}%)",
              f"• الفجوة المعتادة ±{tm['gap_abs']}% · فجوة فوق 2%: {tm['big']}% من الأيام"]
        o3 = tm.get("open30")
        if o3:
            L.append(f"• أول 30 دقيقة: ينزل عادة {abs(o3['dip_med'])}% تحت الافتتاح · قفل أعلى من الافتتاح {o3['end_up']}% ({o3['days']} يوم)")
    if qty:
        L.append(f"📦 الكمية ({lot}% من رأس المال): {qty:,} سهم")
    L += ["مؤشرات مساعدة وليست توصية", when()]
    return res, "\n".join(L)


def run_replay():
    """تشخيص: يعيد يوم التداول الأخير شمعة شمعة ويقارن الفرص الفعلية بقرار الرادار (للسجل فقط)."""
    t = (os.environ.get("TICKER") or "NVDA").strip().upper()
    S = load_state(users()[0]["file"])["settings"]
    c1 = candles(t, "i1")
    ind = indicators.compute_scalp(c1, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
    day = c1[-1]["t"][:10]
    tg, sp = S["target_pct"], S["stop_pct"]
    bt = history.setup_stats(ind, c1, tg, sp)
    log(f"{t} {day}: هدف {tg}% وقف {sp}% · نجاح تاريخي: " + ", ".join(f"{k}={bt[k]['rate']}%/{bt[k]['n']}" for k in ("pullback", "lower_band", "breakout")))
    from collections import Counter
    said, opp_said, why = Counter(), Counter(), Counter()
    opps, flagged = [], []
    for i in range(30, len(c1) - 1):
        if c1[i]["t"][:10] != day or not ("09:30" <= c1[i]["t"][11:16] < "16:00"):
            continue
        f_ = strategies.scan(ind, i)
        k = f_[0] if f_ else "none"
        q = None
        if f_ and k != "avoid":
            q = BASE_Q[k] + (10 if ind["close"][i] > ind["vwap"][i] else -10)
            va = ind["vol_avg"][i]
            q += 10 if va and ind["vol"][i] > 1.2 * va else 0
            r = bt[k]
            if r["rate"] is not None and r["n"] >= 5:
                q += 10 if r["rate"] >= 60 else -10 if r["rate"] < 45 else 0
            k = f"{k}:{'buy' if q >= S['min_quality'] else 'wait'}"
        said[k] += 1
        if k.endswith(":buy"):
            flagged.append(c1[i]["t"][11:16])
        e = c1[i]["close"]
        win = None
        for j in range(i + 1, min(i + 31, len(c1))):
            if c1[j]["low"] <= e * (1 - sp / 100):
                win = False
                break
            if c1[j]["high"] >= e * (1 + tg / 100):
                win = True
                break
        if win:
            opps.append(i)
            opp_said[k] += 1
            c, vw, mid, rsi, rp = ind["close"][i], ind["vwap"][i], ind["bb_mid"][i], ind["rsi"][i], ind["rsi"][i - 1]
            if vw and c < vw:
                why["تحت VWAP"] += 1
            if rp is not None and not (38 <= rp <= 55):
                why["RSI برا 38-55"] += 1
            if rsi is not None and rp is not None and rsi <= rp:
                why["RSI ما لف لفوق"] += 1
            if mid and min(ind["low"][i], ind["low"][i - 1]) > ind["bb_mid"][i - 1] * 1.0005:
                why["ما لمس المنتصف"] += 1
    n = sum(said.values())
    log(f"شموع الجلسة {n} · قرار الرادار: " + ", ".join(f"{k}={v}" for k, v in said.most_common()))
    log(f"دخولات كانت بتنجح (هدف قبل وقف خلال 30د): {len(opps)} من {n} = {round(100 * len(opps) / max(n, 1))}%")
    log("وش قال الرادار عند هالدخولات: " + ", ".join(f"{k}={v}" for k, v in opp_said.most_common()))
    log("ليش ما انطبق الارتداد عندها: " + ", ".join(f"{k}={v}" for k, v in why.most_common()))
    log("أوقات تنبيهات الشراء: " + (", ".join(flagged[:40]) or "ولا وحدة"))
    lows = []
    for i in opps:
        tt = c1[i]["t"][11:16]
        if not lows or tt > lows[-1][0]:
            lows.append((tt, round(c1[i]["close"], 2)))
    log("عينة من الدخولات الناجحة: " + ", ".join(f"{a}@{b}" for a, b in lows[::max(1, len(lows) // 25)][:25]))
    hi = max(x["high"] for x in c1 if x["t"][:10] == day)
    lo = min(x["low"] for x in c1 if x["t"][:10] == day)
    log(f"مدى اليوم {lo:.2f}–{hi:.2f} ({(hi / lo - 1) * 100:.2f}%)")


def run_research():
    import research
    S = load_state(users()[0]["file"])["settings"]
    tg, sp = S["target_pct"], S["stop_pct"]
    if "/" in (os.environ.get("REQ_KIND") or ""):  # تجربة هدف/وقف مختلفين
        tg, sp = (float(x) for x in os.environ["REQ_KIND"].split("/")[:2])
    be = round(100 * sp / (tg + sp))
    log(f"هدف {tg}% · وقف {sp}% · نقطة التعادل {be}% نجاح")
    tot = {}
    for t in (os.environ.get("TICKER") or "NVDA,SPCX,ORCL").split(","):
        c1 = candles(t.strip(), "i1")
        ind = indicators.compute_scalp(c1, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
        r = research.evaluate(ind, c1, tg, sp)
        log(f"== {t} ({c1[0]['t'][:10]} → {c1[-1]['t'][:10]})")
        for k, v in r.items():
            log(f"   {k}: {v['n']} مرة · نجاح {v['rate']}% · متوسط {v['ev']:+.3f}%" if v["n"] else f"   {k}: 0")
            a = tot.setdefault(k, [0, 0.0, 0.0])
            a[0] += v["n"]
            a[1] += (v["rate"] or 0) * v["n"] / 100
            a[2] += (v["ev"] or 0) * v["n"]
    log("== المجموع")
    for k, (n, w, e) in tot.items():
        if n:
            log(f"   {k}: {n} مرة · نجاح {round(100 * w / n)}% · متوسط {e / n:+.3f}%")


def run_grid():
    import research
    S = load_state(users()[0]["file"])["settings"]
    T = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    P = [0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    for t in (os.environ.get("TICKER") or "NVDA,SPCX,ORCL").split(","):
        c1 = candles(t.strip(), "i1")
        ind = indicators.compute_scalp(c1, int(S["bb_len"]), float(S["bb_mult"]), int(S["rsi_len"]))
        for sig in ("setups", "any"):
            rows = research.grid(ind, c1, T, P, sig)
            rows.sort(key=lambda r: -r["ev"])
            cur = next((r for r in rows if r["tg"] == S["target_pct"] and r["sp"] == S["stop_pct"]), None)
            log(f"== {t} · {'تنبيهات الرادار' if sig == 'setups' else 'أي دخول'} ({rows[0]['n'] if rows else 0} صفقة)")
            for r in rows[:6]:
                log(f"   هدف {r['tg']} وقف {r['sp']}: نجاح {r['win']}% خسارة {r['loss']}% · متوسط {r['ev']:+.3f}% · {r['min']}د")
            if cur:
                rk = rows.index(cur) + 1
                log(f"   حاليًا {cur['tg']}/{cur['sp']}: نجاح {cur['win']}% خسارة {cur['loss']}% · متوسط {cur['ev']:+.3f}% · ترتيبه {rk}/{len(rows)}")
            log(f"   الأسوأ: هدف {rows[-1]['tg']} وقف {rows[-1]['sp']} · متوسط {rows[-1]['ev']:+.3f}%")



# ---------------- الباحث: أقوى فرصة في السوق من الشركات القوية ماليًا ----------------
SCOUT_FILTERS = "cap_largeover,fa_netmargin_pos,fa_roe_o15,fa_debteq_u1,fa_epsqoq_pos,sh_avgvol_o1000,sh_price_o10"


def read_box(fname):
    """يقرأ ملف مشفّر من فرع state."""
    try:
        if OFFLINE_DIR:
            p = os.path.join(OFFLINE_DIR, fname)
            raw = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
        else:
            raw = json.loads(http_get(f"https://api.github.com/repos/{REPO}/contents/{fname}?ref=state",
                                      headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github.raw"}))
        return open_box(raw, fname) if raw else None
    except Exception as e:
        log(f"تعذر قراءة {fname} ({e})")
        return None


SEMIS = {"NVDA", "AMD", "AVGO", "TSM", "MU", "INTC", "QCOM", "ARM", "SMCI", "MRVL", "ASML", "AMAT", "LRCX", "KLAC",
         "TXN", "ON", "NXPI", "ADI", "MCHP", "SOXL", "SOXX", "SMH"}


def _day_chg(P):
    try:
        c, pc = float(P["c"][-1]), float(P["pc"][-1])
        return round((c / pc - 1) * 100, 2) if pc == pc and pc > 0 else None
    except Exception:
        return None


def market_mode(t, P):
    """هل حركة السهم اليوم خاصة فيه، ولا السوق كله، ولا قطاع الرقائق؟"""
    s_, q_ = _day_chg(P), _day_chg(LIVE["QQQ"]) if LIVE.get("QQQ") else None
    semi = t in SEMIS
    x_ = _day_chg(LIVE["SOXX"]) if (semi and LIVE.get("SOXX")) else None
    if s_ is None or q_ is None:
        return None
    if abs(s_) < 0.3:
        v, k = "⚪ حركة عادية", "flat"
    else:
        up = s_ > 0
        w = "طالع" if up else "نازل"
        same = (lambda o: o is not None and (o >= 0.3 if up else o <= -0.3) and abs(s_ - o) < 0.7)
        if same(q_):
            v, k = f"🌐 السوق كله {w}", "mkt"
        elif semi and same(x_):
            v, k = f"💾 القطاع {w}", "sec"
        else:
            v, k = ("🟢 صعود خاص بالسهم" if up else "🔴 نزول خاص بالسهم"), "own"
    return {"v": v, "k": k, "up": s_ > 0, "s": s_, "q": q_, "x": x_}


def _read_box(fname):
    try:
        if OFFLINE_DIR:
            p = os.path.join(OFFLINE_DIR, fname)
            obj = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
        else:
            obj = json.loads(http_get(f"https://api.github.com/repos/{REPO}/contents/{fname}?ref=state",
                                      headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github.raw"}))
        return open_box(obj, fname) if obj else None
    except Exception:
        return None


def run_stmt():
    raw = os.environ.get("STMT") or ""
    try:
        tr = json.loads(raw)
        if isinstance(tr, str):
            tr = json.loads(tr)
    except Exception:
        log("الكشف: بيانات غير صالحة")
        return
    put_state_file("stmt_trades.json", {"trades": tr, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    log(f"✅ انحفظت {len(tr)} صفقة من الكشف (مشفّرة)")


def _team_points():
    """أوقات دخول صفقات الفريق (من التطبيق) والكشف — بتوقيت نيويورك."""
    pts = {}
    for u in users():
        st = load_state(u["file"])
        for c in st.get("closed") or []:
            try:
                ts = datetime.fromisoformat(str(c["entry_t"]).replace("Z", "+00:00")).astimezone(NY).strftime("%Y-%m-%d %H:%M")
                pts.setdefault(c["sym"], []).append(ts)
            except Exception:
                pass
    sm = _read_box("stmt_trades.json") or {}
    for x in sm.get("trades") or []:
        pts.setdefault(x["s"], []).append(x["t"])
    return pts


def run_train():
    months = int(os.environ.get("TRAIN_MONTHS") or 36)
    US = users()
    states = {u["id"]: load_state(u["file"]) for u in US}
    shared = shared_watch()
    watched = list(dict.fromkeys([t for u in US for t in user_watch(states[u["id"]], shared)]
                                 + [t for u in US for t in (states[u["id"]].get("open") or {})]))
    pts = _team_points()
    log(f"🧠 نقاط دخول من صفقاتكم: {sum(len(v) for v in pts.values())}")
    def prep_t(t):
        archive.load(t, months)
        b = archive.bars(t)
        archive.forget(t)
        if len(b) < 2000:
            return None
        return learn.prep(b, indicators.compute_scalp(b))
    ctx = {k: prep_t(k) for k in CTX_T}
    news = {}
    try:
        prev = json.load(open("data.json")) if os.path.exists("data.json") else {}
        news = {k: learn.news_list(v) for k, v in (prev.get("_news_arch") or {}).items()}
    except Exception:
        pass
    series = {}
    for t in list(dict.fromkeys(watched + list(CTX_T) + list(ml.POOL_EXTRA))):
        P = ctx.get(t) or prep_t(t)
        if P is not None:
            series[t] = (P, news.get(t))
    def old_cmp(cut):
        """مقارنة النموذج القديم على المحجوب نفسه: ضبط قبل المحجوب وقياس عليه فقط."""
        out = {}
        for t in watched:
            if t not in series:
                continue
            P = series[t][0]
            X, y, d = learn.dataset(P, ctx.get("QQQ"), 3, ctx.get("SOXX"), None)
            if len(y) < 500:
                continue
            d = np.array(d)
            days_ = sorted(set(d[d < cut]))
            if len(days_) < 20:
                continue
            tune_from = days_[int(len(days_) * 0.8)]
            tr, tu, va = d < tune_from, (d >= tune_from) & (d < cut), d >= cut
            if tr.sum() < 300 or tu.sum() < 100 or va.sum() < 100:
                continue
            _, _, br = learn._boost(X[tr], y[tr], learn.ROUNDS, X[tu], y[tu])
            b0, trees, _ = learn._boost(X[d < cut], y[d < cut], max(br, 10))
            p = learn._score({"b0": b0, "trees": trees}, X[va])
            out[t] = ml._acc(y[va], p)
        return out
    obj = ml.train(series, ctx, pts, log, watched=watched, old_cmp=old_cmp)
    if obj:
        mt = obj["metrics"]
        lines = ["🧠 <b>تدرّب النموذج المتقدم</b>",
                 f"📚 {obj['meta']['n']:,} حالة من {len(obj['meta']['tids'])} سهم · {obj['meta']['days']} يوم",
                 f"🌳 {obj['meta']['params']['max_leaf_nodes']} ورقة لكل شجرة"]
        up = (mt["labels"].get("up") or {}).get("acc") or {}
        clean = mt.get("clean") or {}
        hold_up = (clean.get("holdout") or {}).get("up") or {}
        if hold_up.get("auc") is not None:
            lines.append(f"🔒 قياس نظيف على آخر {ml.HOLDOUT_DAYS} يوم محجوبة: AUC {hold_up['auc']}"
                         + (f" · دقة الواثق {up.get('hit')}% ({up.get('n')})" if up else ""))
        wf = [f["labels"]["up"]["auc"] for f in clean.get("folds", [])
              if (f.get("labels", {}).get("up") or {}).get("auc") is not None]
        if wf:
            lines.append(f"📏 walk-forward: AUC متوسط {sum(wf) / len(wf):.3f} على {len(wf)} نوافذ")
        for t, a in (mt.get("old") or {}).items():
            new = (mt["tickers"].get(t) or {}).get("acc") or {}
            if a and new:
                lines.append(f"• {t}: القديم {a['hit']}% ← الجديد {new['hit']}%")
        try:
            put_state_file("ml_metrics.json", {"meta": {k: v for k, v in obj["meta"].items() if k != "med"}, "metrics": mt})
        except Exception as e:
            log(f"تعذر حفظ نتائج التدريب ({e})")
        owner = next((u for u in US if u["id"] == US[0]["id"]), None)
        if owner:
            try:
                deliver(owner["id"], "\n".join(lines))
            except Exception:
                pass

def run_backfill(months=36):
    import alpaca
    if not alpaca.ready():
        log("Alpaca: المفاتيح مو موجودة في GitHub Secrets (ALPACA_KEY_ID / ALPACA_SECRET_KEY)")
        return
    US = users()
    states = {u["id"]: load_state(u["file"]) for u in US}
    shared = shared_watch()
    syms = list(dict.fromkeys([t for u in US for t in user_watch(states[u["id"]], shared)]
                              + [t for u in US for t in (states[u["id"]].get("open") or {})] + list(CTX_T) + list(ml.POOL_EXTRA)))
    only = (os.environ.get("TICKER") or "").upper()
    if only:
        syms = [only]
    now_m = datetime.now(NY).strftime("%Y-%m")
    total = 0
    for t in syms:
        archive.load(t)
        have = archive.ARCH.get(t) or {}
        got = 0
        for m in archive._months_back(months + 1):
            if m == now_m:  # الشهر الحالي يعبّيه الماسح من Finviz
                continue
            if len(have.get(m) or []) >= 6000:  # الشهر كامل أصلاً
                continue
            y, mo = int(m[:4]), int(m[5:])
            end = f"{y + (mo == 12):04d}-{(mo % 12) + 1:02d}-01"
            try:
                b = alpaca.bars(t, f"{m}-01", (datetime.fromisoformat(end) - timedelta(days=1)).strftime("%Y-%m-%d"))
            except Exception as e:
                log(f"{t} {m}: تعذر من Alpaca ({type(e).__name__} {getattr(e, 'code', '')})")
                if getattr(e, "code", None) in (401, 403):
                    log("Alpaca رفض المفتاح — تأكد إنه مفتاح حساب Paper ومنسوخ كامل")
                    return
                continue
            if b:
                archive.merge(t, b + [b[-1]])  # merge يتجاهل آخر شمعة
                got += len(b)
        n_ = archive.save()
        total += got
        log(f"{t}: انضاف {got} شمعة من Alpaca · ملفات انحفظت {n_} · أيام الأرشيف الحين {archive.days(t)}")
    log(f"✅ خلصت التعبئة: {total} شمعة لـ {len(syms)} سهم")

def run_scout(uid):
    cols = ",".join(str(i) for i in range(0, 130))
    rows = finviz_csv("export.ashx", {"v": "152", "f": SCOUT_FILTERS, "c": cols, "o": "-relativevolume"})
    cands = []
    for r in rows:
        t = (pick(r, "Ticker") or "").strip()
        if not t:
            continue
        f = {"company": pick(r, "Company"), "sector": pick(r, "Sector"), "market_cap": mcap(num(pick(r, "Market Cap"))),
             "margin": num(pick(r, "Profit Margin")), "roe": num(pick(r, "Return on Equity", "ROE")),
             "de": num(pick(r, "Total Debt/Equity", "Debt/Eq")), "epsq": num(pick(r, "EPS Growth Quarter Over Quarter", "EPS Q/Q", "EPS growth quarter over quarter")),
             "price": num(pick(r, "Price")), "chg": num(pick(r, "Change")), "rv": num(pick(r, "Relative Volume", "Rel Volume")),
             "cr": num(pick(r, "Current Ratio")), "target": num(pick(r, "Target Price")), "recom": num(pick(r, "Analyst Recom", "Recom"))}
        fin = 0
        fin += min(25, (f["roe"] or 0) / 2)
        fin += min(20, (f["margin"] or 0) / 1.5)
        fin += 15 if f["de"] is not None and f["de"] < 0.3 else 8 if f["de"] is not None and f["de"] < 0.7 else 0
        fin += min(15, max(0, (f["epsq"] or 0) / 3))
        fin += 5 if (f["cr"] or 0) >= 1.5 else 0
        f["fin"] = round(min(100, fin * 100 / 80))
        pre = f["fin"] * 0.5 + min(30, (f["rv"] or 0) * 10) + max(-10, min(15, (f["chg"] or 0) * 4))
        cands.append((pre, t, f))
    cands.sort(reverse=True)
    log(f"الباحث: {len(rows)} شركة قوية ماليًا — أحلل أقوى {min(20, len(cands))}")
    try:
        u_ = next(x for x in users() if x["id"] == uid)
        S_ = load_state(u_["file"])["settings"]
    except Exception:
        S_ = dict(DEFAULT_SETTINGS)
    try:
        qc = candles("QQQ", "i1")
        Q = learn.prep(qc, indicators.compute_scalp(qc))
    except Exception:
        Q = None
    try:
        sc_ = candles("SOXX", "i1")
        Sx = learn.prep(sc_, indicators.compute_scalp(sc_))
    except Exception:
        Sx = None
    out = []
    for pre, t, f in cands[:20]:
        try:
            c1 = candles(t, "i1")
            if len(c1) < 300:
                continue
            ind = indicators.compute_scalp(c1)
            i = len(c1) - 1
            price = c1[-1]["close"]
            why, score = [], 0
            found = strategies.scan(ind, i)
            setup = None
            if found and found[0] != "avoid":
                key, reason = found
                setup = {"key": key, "name": strategies.NAMES[key], "reason": reason}
                score += 25
                why.append(["ok", f"إعداد دخول الحين: {strategies.NAMES[key]} — {reason}"])
            elif found:
                score -= 20
                why.append(["no", f"تجنّب الحين: {found[1]}"])
            tr = monitor.trend(c1, None, c1, ind)
            score += tr["score"] * 5
            why.append(["ok" if tr["score"] >= 2 else "no" if tr["score"] <= -2 else "warn", f"اتجاه السهم: {tr['label']}"])
            vw = ind["vwap"][i]
            if vw:
                why.append(["ok" if price >= vw else "no", f"السعر {'فوق' if price >= vw else 'تحت'} متوسط سعر اليوم (VWAP {fmt(vw)}$)"])
            md = None
            try:
                M = learn.train(learn.prep(c1, ind), Q, Sx)
                md = learn.predict(M, learn.prep(c1, ind), Q, Sx) if M else None
            except Exception:
                md = None
            if md:
                score += (md["p"] - 50) * 0.6
                why.append(["ok" if md["p"] >= 58 else "no" if md["p"] <= 42 else "warn", f"النموذج المتعلم: احتمال يطلع خلال 30 دقيقة {md['p']}%"])
            if f["rv"]:
                why.append(["ok" if f["rv"] >= 1.5 else "warn", (f"التداول اليوم أعلى من المعتاد بـ {f['rv']:.1f} مرة" if f["rv"] >= 1 else f"التداول اليوم أقل من المعتاد ({f['rv']:.1f} من المعتاد)")])
            if f["target"] and price:
                up = (f["target"] / price - 1) * 100
                why.append(["ok" if up > 10 else "warn", f"سعر المحللين المستهدف {fmt(f['target'])}$ ({up:+.0f}%)"])
            score += f["fin"] * 0.25
            # الهدف والوقف لو دخلت بالسعر الحين: أفضل تركيبة لهالسهم من آخر أسبوعين، وإلا أرقام حسابك
            plan = None
            try:
                sg_ = suggest_tp(ind, c1, S_)
                b_ = sg_.get("best")
                tg_p, sp_p = (b_["tg"], b_["sp"]) if b_ else (S_["target_pct"], S_["stop_pct"])
                od_ = history.reach_odds(c1, tg_p, sp_p)
                plan = {"entry": round(price, 2), "tg_pct": tg_p, "sp_pct": sp_p,
                        "tg": round(price * (1 + tg_p / 100), 2), "sp": round(price * (1 - sp_p / 100), 2),
                        "src": "best" if b_ else "settings", "odds": od_["rate"] if od_ else None, "n": od_["n"] if od_ else None}
                if od_:
                    score += 8 if od_["rate"] >= 60 else -8 if od_["rate"] < 45 else 0
                    why.append(["ok" if od_["rate"] >= 60 else "no" if od_["rate"] < 45 else "warn",
                                f"تاريخيًا وصل هدف +{tg_p}% قبل وقف −{sp_p}% في {od_['rate']}% من {od_['n']} مرة"])
            except Exception as e:
                log(f"الباحث: {t} تعذر حساب الهدف ({e})")
            q = clamp(35 + score)
            tags = []
            if (f["margin"] or 0) >= 20: tags.append("ربحية عالية")
            if (f["roe"] or 0) >= 25: tags.append("عائد قوي على الملكية")
            if f["de"] is not None and f["de"] < 0.3: tags.append("ديون قليلة")
            if (f["epsq"] or 0) >= 20: tags.append("أرباح تنمو")
            out.append({"sym": t, "company": f["company"], "sector": f["sector"], "price": round(price, 2),
                        "chg": f["chg"], "score": q, "setup": setup, "plan": plan, "analyst": f["target"], "trend": tr["label"], "model": md["p"] if md else None,
                        "fin": {"score": f["fin"], "margin": f["margin"], "roe": f["roe"], "de": f["de"], "epsq": f["epsq"],
                                "mcap": f["market_cap"], "cr": f["cr"]}, "tags": tags, "why": why})
        except Exception as e:
            log(f"الباحث: {t} تعذر ({e})")
    out.sort(key=lambda x: -x["score"])
    res = {"kind": "scout", "ticker": "SCOUT", "n": len(rows), "items": out[:5]}
    lines = [f"🧭 الباحث · أقوى الفرص من {len(rows)} شركة قوية ماليًا"]
    for k, x in enumerate(out[:5], 1):
        lines.append(f"{k}. {x['sym']} · {fmt(x['price'])}$ · فرصة {x['score']} · {x['trend']}" + (f" · {x['setup']['name']}" if x["setup"] else ""))
        if x.get("plan"):
            p_ = x["plan"]
            lines.append(f"   🎯 الهدف {fmt(p_['tg'])}$ (+{p_['tg_pct']}%) · 🛑 الوقف {fmt(p_['sp'])}$ (−{p_['sp_pct']}%)")
    lines.append(when())
    return res, "\n".join(lines)



def _pk(row, *keys):
    """يلقى العمود حتى لو اسمه مختلف شوي (Finviz يغيّر أسماء الأعمدة أحيانًا)."""
    norm = {"".join(ch for ch in k.lower() if ch.isalnum()): v for k, v in row.items() if k}
    for k in keys:
        kk = "".join(ch for ch in k.lower() if ch.isalnum())
        if kk in norm and norm[kk] not in (None, "", "-"):
            return norm[kk]
    return None


CONTRACT_WORDS = ("contract", "deal", "agreement", "award", "partnership", "partner", "order", "signs", "wins", "selected",
                  "acquire", "acquisition", "billion")


def run_compare(tks):
    rows = finviz_csv("export.ashx", {"v": "152", "t": ",".join(tks), "c": ",".join(str(i) for i in range(0, 160))})
    out = {}
    for r in rows:
        t = (_pk(r, "Ticker") or "").strip().upper()
        if t not in tks:
            continue
        N_ = lambda *k: num(_pk(r, *k))
        price = N_("Price")
        tgt = N_("Target Price")
        out[t] = {
            "company": _pk(r, "Company"), "sector": _pk(r, "Sector"), "industry": _pk(r, "Industry"),
            "price": price, "mcap": mcap(N_("Market Cap")),
            "ps": N_("P/S"), "pe": N_("P/E"), "fpe": N_("Forward P/E", "Fwd P/E"), "peg": N_("PEG"), "pfcf": N_("P/FCF", "P/Free Cash Flow"), "pb": N_("P/B"),
            "sales_qq": N_("Sales growth quarter over quarter", "Sales Q/Q", "Sales Growth Quarter Over Quarter"),
            "eps_qq": N_("EPS growth quarter over quarter", "EPS Q/Q", "EPS Growth Quarter Over Quarter"),
            "eps_ty": N_("EPS growth this year", "EPS This Y", "EPS Growth This Year"),
            "eps_ny": N_("EPS growth next year", "EPS Next Y", "EPS Growth Next Year"),
            "sales_5y": N_("Sales growth past 5 years", "Sales Past 5Y", "Sales Growth Past 5 Years"),
            "sales": N_("Sales", "Revenue"), "income": N_("Income", "Net Income"),
            "gm": N_("Gross Margin"), "om": N_("Operating Margin"), "pm": N_("Profit Margin", "Net Profit Margin"),
            "roe": N_("Return on Equity", "ROE"), "roa": N_("Return on Assets", "ROA"),
            "cur": N_("Current Ratio"), "de": N_("Total Debt/Equity", "Debt/Eq"), "lde": N_("LT Debt/Equity", "LT Debt/Eq"),
            "eps_sur": N_("EPS Surprise"), "rev_sur": N_("Revenue Surprise"),
            "earn": _pk(r, "Earnings Date", "Earnings"), "target": tgt, "recom": N_("Analyst Recom", "Recom"),
            "up": round((tgt / price - 1) * 100, 1) if tgt and price else None,
            "short": N_("Short Float"), "insider": N_("Insider Ownership", "Insider Own"), "inst": N_("Institutional Ownership", "Inst Own"),
        }
    missing = [t for t in tks if t not in out]
    if not out:
        raise RuntimeError("ما فيه بيانات")
    news_ = {}
    for t in out:
        try:
            items = news.parse(finviz_csv("news_export.ashx", {"v": "3", "t": t}), NY)
            items.sort(key=lambda x: x["dt"], reverse=True)
            con = [x for x in items if any(w in x["title"].lower() for w in CONTRACT_WORDS)][:6]
            news_[t] = {"contracts": [{"t": x["dt"].strftime("%Y-%m-%d"), "title": x["title"], "url": x["url"], "src": x["source"]} for x in con],
                        "latest": [{"t": x["dt"].strftime("%Y-%m-%d"), "title": x["title"], "url": x["url"], "src": x["source"]} for x in items[:5]]}
        except Exception:
            news_[t] = {"contracts": [], "latest": []}
    res = {"kind": "compare", "ticker": ",".join(tks), "tickers": [t for t in tks if t in out], "rows": out, "news": news_, "missing": missing}
    lines = [f"⚖️ <b>مقارنة {' · '.join(res['tickers'])}</b>"]
    for t, f in out.items():
        lines.append(f"• {t}: P/S {f['ps'] or '-'} · نمو المبيعات {f['sales_qq'] if f['sales_qq'] is not None else '-'}% · هامش التشغيل {f['om'] if f['om'] is not None else '-'}% · هدف المحللين {('%+.0f%%' % f['up']) if f['up'] is not None else '-'}")
    return res, "\n".join(lines)

def run_analyze():
    import re
    t = str(os.environ.get("TICKER", "")).strip().upper()
    uid = str(os.environ.get("REQ_USER", "")).strip()
    rid = str(os.environ.get("REQ_ID", "")).strip()[:40]
    US = users()
    if uid not in [x["id"] for x in US]:
        uid = US[0]["id"]
    fname = f"analysis_{uid}.json"
    kind = os.environ.get("REQ_KIND") or "live"
    if kind == "compare":
        tks = [x for x in dict.fromkeys(re.split(r"[,\s]+", t)) if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,7}", x)][:4]
        try:
            if len(tks) < 2:
                raise RuntimeError("اختار سهمين على الأقل")
            res, text = run_compare(tks)
        except Exception as e:
            log(f"مقارنة {t}: تعذرت ({e})")
            put_state_file(fname, {"id": rid, "ticker": t, "kind": "compare", "error": str(e) if "سهم" in str(e) else "ما لقيت بيانات لهالرموز في Finviz",
                                   "at": datetime.now(timezone.utc).isoformat()})
            return
        put_state_file(fname, {"id": rid, "at": datetime.now(timezone.utc).isoformat(), **res})
        log(f"مقارنة {t}: تمت · " + " · ".join(f"{k}: {sum(v is not None for v in r.values())}/{len(r)} حقل" + (f" (ناقص: {','.join(x for x, v in r.items() if v is None)})" if any(v is None for v in r.values()) else "") for k, r in res["rows"].items()))
        return
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,7}", t):
        put_state_file(fname, {"id": rid, "ticker": t, "error": "رمز غير صحيح", "at": datetime.now(timezone.utc).isoformat()})
        return
    kind = os.environ.get("REQ_KIND") or "live"
    try:
        px = float(os.environ.get("REQ_PX") or 0)
    except ValueError:
        px = 0
    try:
        if kind == "news":
            try:
                f_ = fundamentals([t]).get(t, {})
            except Exception:
                f_ = {}
            sm = news_summary(t, f_.get("company"))
            if not sm or not sm["n"]:
                raise RuntimeError("ما فيه أخبار")
            res = {"kind": "news", "ticker": t, "company": f_.get("company"), "news": sm, "profile": profile_of(f_)}
            text = news.text(t, sm, when())
        elif kind == "scout":
            res, text = run_scout(uid)
        elif kind == "stats":
            res, text = analyze_stats(t, uid)
        elif kind == "entry":
            res, text = analyze_entry(t, uid, px if 0 < px < 100000 else None)
        else:
            res, text = analyze(t, uid)
            try:  # نفس بيانات المقارنة (القوائم المالية والأرباح والعقود) لعرض التحليل بنفس التصميم
                cr, _ = run_compare([t])
                res["fin"], res["fin_news"] = cr["rows"].get(t), cr["news"].get(t)
            except Exception as e_:
                log(f"{t}: تعذر جلب البيانات المالية للتحليل ({e_})")
    except Exception as e:
        log(f"{t}: تعذر التحليل ({e})")
        put_state_file(fname, {"id": rid, "ticker": t, "error": "تعذر البحث — جرّب بعد شوي" if kind == "scout" else "ما لقيت بيانات لهالرمز في Finviz",
                               "at": datetime.now(timezone.utc).isoformat()})
        return
    put_state_file(fname, {"id": rid, "at": datetime.now(timezone.utc).isoformat(), **res})
    u = next(x for x in US if x["id"] == uid)
    chat = user_chat(u, load_state(u["file"]))
    if chat:  # المالك، أو الموظف اللي ربط تيليجرامه
        tg_send(text, chat=chat)
    log(f"{t}: تم التحليل ({kind}: {res.get('status') or res.get('verdict') or (res.get('news') or {}).get('mood') or str((res.get('stats') or {}).get('days')) + ' يوم'})")
    if res.get("timing"):
        tm_ = res["timing"]
        log(f"   اليوم/بكرة: {tm_['pick']} · أرخص بكرة {tm_['cheaper']}% · فجوة ±{tm_['gap_abs']}% · أول30د {tm_.get('open30')}")


def main():
    archive.setup(REPO, GH_TOKEN, STATE_KEY, OFFLINE_DIR, log, os.environ.get("HIST_DIR"))
    if MODE == "chatid":
        send_chat_id()
        return
    if MODE == "recover":
        send_recovery()
        return
    if MODE == "analyze":
        run_analyze()
        return
    if MODE == "backfill":  # تعبئة الأرشيف بـ 3 سنوات من شموع الدقيقة (Alpaca المجاني)
        run_backfill(int(os.environ.get("BACKFILL_MONTHS") or 36))
        return
    if MODE == "train":  # تدريب النموذج المتقدم (مرة باليوم قبل السوق)
        run_train()
        return
    if MODE == "stmt":  # يحفظ صفقات الكشف مشفّرة عشان النموذج يتعلم منها
        run_stmt()
        return
    if MODE == "newsprobe":  # فحص: هل Finviz يعطي الأخبار؟ (للسجل فقط، بدون المفتاح)
        t = (os.environ.get("TICKER") or "NVDA").upper()
        rows = finviz_csv("export.ashx", {"v": "152", "t": t, "c": ",".join(str(i) for i in range(0, 130))})
        if rows:
            log("أعمدة: " + " | ".join(f"{k}={v}" for k, v in rows[0].items() if any(w in k for w in ("52", "Float", "Outstanding", "Market", "High", "Low", "Volume", "Short", "Insider", "Inst", "Beta", "Dividend", "Sales"))))
        for path in (f"news_export.ashx?v=3&t={t}",):
            try:
                raw = http_get(f"https://elite.finviz.com/{path}&auth={FINVIZ_TOKEN}")
                lines = raw.splitlines()
                log(f"{path.split('?')[0]}: {len(lines)} سطر")
                for ln in lines[:6]:
                    log("   " + ln[:220])
            except Exception as e:
                log(f"{path.split('?')[0]}: خطأ {type(e).__name__} {getattr(e, 'code', '')}")
        return
    if MODE == "pushtest":  # إشعار تجربة على التطبيق فقط
        uid = os.environ.get("REQ_USER") or users()[0]["id"]
        S = _route(uid)
        subs = [x for x in (S.get("push_subs") or []) if isinstance(x, dict) and x.get("endpoint")]
        log(f"{uid}: إشعارات التطبيق {'مفعّلة' if S.get('notify_app') else 'مطفية'} · أجهزة مسجلة {len(subs)}")
        push_send(subs, f"🔔 تجربة إشعار رادار الأسهم\nإذا وصلك هذا، إشعارات التطبيق شغّالة ✅\n{when()}")
        return
    if MODE == "vapid":  # ينشر مفتاح الإشعارات العام (مو سر) عشان التطبيق يقدر يفعّلها
        pub = vapid()[1]
        if pub:
            import base64
            url = f"https://api.github.com/repos/{REPO}/contents/vapid.json"
            h = {"Authorization": f"Bearer {GH_TOKEN}", "Accept": "application/vnd.github+json"}
            sha = None
            try:
                sha = json.loads(http_get(url + "?ref=state", headers=h)).get("sha")
            except Exception:
                pass
            body = {"message": "vapid", "branch": "state", "content": base64.b64encode(json.dumps({"vapid": pub}).encode()).decode()}
            if sha:
                body["sha"] = sha
            urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), method="PUT",
                                   headers={**h, "Content-Type": "application/json", "User-Agent": "stock-alerts/1.0"}), timeout=20).read()
            log("نشرت مفتاح الإشعارات")
        return
    if MODE == "grid":
        run_grid()
        return
    if MODE == "research":
        run_research()
        return
    if MODE == "replay":
        run_replay()
        return
    if MODE == "tglink":
        run_tglink()
        return
    if MODE == "chat":  # الشات انشال — أي حدث قديم يُتجاهل
        log("وضع chat ما عاد موجود — تجاهل")
        return
    if MODE == "presence":
        uid = os.environ.get("PRESENCE_USER", "")
        u = next((x for x in users() if x["id"] == uid), None)
        if u and uid != users()[0]["id"]:
            how = {"home": "📱 من الشاشة الرئيسية", "web": "🌐 من المتصفح"}.get(os.environ.get("REQ_KIND", ""), "")
            tg_send(f"🟢 {u['name']} فتح التطبيق" + (f"\n{how}" if how else "") + f"\n{when()}")
        return
    if MODE == "notify":
        # برا وقت السوق: يشيك على صفقات الموظفين بس ويرسل التنبيهات
        if market_open():
            log("السوق مفتوح — الماسح الأساسي يتكفل")
            return
        prev = load_previous()
        US = users()
        states = {u["id"]: load_state(u["file"]) for u in US}
        CUR["owner"] = states[US[0]["id"]]["settings"].get("currency") or "SAR"
        before = json.dumps(prev.get("_seen", {}), sort_keys=True)
        prev["_seen"] = team_watch(US, states, prev.get("_seen", {}))
        if prev.get("tickers") and json.dumps(prev["_seen"], sort_keys=True) != before:
            publish(prev)
        log("انتهى فحص صفقات الفريق")
        return
    if not FINVIZ_TOKEN and not OFFLINE_DIR:
        log("مفتاح FINVIZ_TOKEN مو موجود في Secrets")
        sys.exit(1)

    state = load_previous()
    fund, fund_at, fund_for = {}, 0.0, []

    def refresh_fund():
        nonlocal fund, fund_at, fund_for
        lst = WATCH["list"] or CFG["tickers"]
        fund_for = list(lst)
        try:
            fund = fundamentals(lst)
            fund_at = time.time()
        except Exception as e:
            log(f"تعذر جلب البيانات المالية ({e})")

    if MODE == "test":
        refresh_fund()
        cycle(state, fund, test=True)
        log("انتهى الاختبار")
        return

    deadline = time.time() + DEADLINE_MIN * 60
    arch_saved = time.time() - 3000  # أول حفظ بعد 10 دقائق
    while time.time() < deadline:
        if time.time() - arch_saved > 3600:
            n_ = archive.save()
            arch_saved = time.time()
            if n_:
                log(f"الأرشيف: حفظت {n_} ملف")
        now = datetime.now(timezone.utc)
        if not market_open(now):
            ny = now.astimezone(NY)
            if ny.weekday() < 5 and ny.hour * 60 + ny.minute < 4 * 60:
                time.sleep(30)
                continue
            log("انتهى وقت التداول الممتد — إنهاء")
            break
        start = time.time()
        if time.time() - fund_at > CFG["fundamentals_refresh_minutes"] * 60 \
                or (WATCH["list"] and WATCH["list"] != fund_for):
            refresh_fund()
        try:
            state = cycle(state, fund)
        except Exception as e:
            log(f"خطأ في الدورة: {e}")
        # فحص سريع كل 20 ثانية للأسهم اللي عليها صفقة مفتوحة
        for k in (1, 2):
            wait = start + 20 * k - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                fast_watch(state)
                ALERT_SYM[0] = None
            except Exception as e:
                log(f"خطأ في الفحص السريع: {e}")
        time.sleep(max(3, CFG["loop_seconds"] - (time.time() - start)))
    try:
        n_ = archive.save()
        log(f"الأرشيف: حفظت {n_} ملف قبل الإنهاء")
    except Exception as e:
        log(f"تعذر حفظ الأرشيف ({e})")


if __name__ == "__main__":
    main()
