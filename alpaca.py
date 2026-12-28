"""شموع تاريخية مجانية من Alpaca (باقة Basic) لتعبئة الأرشيف. المفاتيح من GitHub Secrets فقط."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
BASE = "https://data.alpaca.markets/v2/stocks"
KEY = os.environ.get("ALPACA_KEY_ID", "")
SEC = os.environ.get("ALPACA_SECRET_KEY", "")


def ready():
    return bool(KEY and SEC)


def _get(url):
    req = urllib.request.Request(url, headers={"APCA-API-KEY-ID": KEY, "APCA-API-SECRET-KEY": SEC, "Accept": "application/json"})
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(20 * (k + 1))
                continue
            raise
    raise RuntimeError("Alpaca: كثرة طلبات")


def bars(sym, start, end, regular=True):
    """شموع دقيقة بتوقيت نيويورك بنفس شكل شموع Finviz. start/end: 'YYYY-MM-DD'."""
    out, tok = [], None
    while True:
        q = {"timeframe": "1Min", "start": start + "T00:00:00Z", "end": end + "T23:59:59Z", "limit": 10000,
             "adjustment": "split", "feed": "sip", "sort": "asc"}
        if tok:
            q["page_token"] = tok
        d = _get(f"{BASE}/{urllib.parse.quote(sym)}/bars?" + urllib.parse.urlencode(q))
        for b in d.get("bars") or []:
            t = datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(NY).strftime("%Y-%m-%d %H:%M")
            if regular and not ("09:30" <= t[11:16] < "16:00"):
                continue
            out.append({"t": t, "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"], "volume": int(b.get("v") or 0)})
        tok = d.get("next_page_token")
        if not tok:
            return out
        time.sleep(0.35)
