"""قاعدة بيانات الشموع: نحفظ شموع الدقيقة من Finviz في فرع history (ملف مشفّر لكل سهم لكل شهر)
عشان التحليل يتعلم من تاريخ أطول من الأسبوعين اللي يعطيها Finviz."""
import base64
import gzip
import json
import os
import time
import urllib.error
import urllib.request

import crypto_box

BRANCH = "history"
MONTHS = 13          # كم شهر نحمّل للتحليل
P = 10000            # دقة الأسعار (4 خانات)

ARCH = {}            # t -> {month: [bars]}
DIRTY = set()        # (t, month)
LOADED = set()
_ctx = {"repo": None, "token": None, "key": None, "offline": None, "log": print, "branch_ok": False, "git": None}


def setup(repo, token, key, offline_dir, log, gitdir=None):
    """gitdir: نسخة محلية من فرع history (للتدريب والتعبئة) بدل ما نقرأ ملف ملف من GitHub."""
    _ctx.update(repo=repo, token=token, key=key, offline=offline_dir, log=log, git=gitdir if gitdir and os.path.isdir(gitdir) else None)


def _h():
    return {"Authorization": f"Bearer {_ctx['token']}", "Accept": "application/vnd.github+json", "User-Agent": "stock-alerts/1.0"}


def _req(url, method="GET", body=None, accept=None):
    h = _h()
    if accept:
        h["Accept"] = accept
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=h), timeout=30) as r:
        return r.read()


def _path(t, m):
    return f"bars/{t}/{m}.json"


def _local(t, m):
    d = os.path.join(_ctx["offline"] or "/tmp", "history", "bars", t)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{m}.json")


def _enc(bars):
    t0 = None
    cols = {"t": [], "o": [], "h": [], "l": [], "c": [], "v": []}
    for b in bars:
        cols["t"].append(b["t"])
        for k, kk in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
            cols[k].append(round(b[kk] * P))
        cols["v"].append(int(b["volume"] or 0))
    z = base64.b64encode(gzip.compress(json.dumps(cols, separators=(",", ":")).encode(), 6)).decode()
    obj = {"z": z}
    return crypto_box.encrypt(obj, _ctx["key"]) if _ctx["key"] else obj


def _dec(obj):
    if crypto_box.is_enc(obj):
        obj = crypto_box.decrypt(obj, _ctx["key"])
    cols = json.loads(gzip.decompress(base64.b64decode(obj["z"])))
    return [{"t": t, "open": o / P, "high": h / P, "low": l / P, "close": c / P, "volume": v}
            for t, o, h, l, c, v in zip(cols["t"], cols["o"], cols["h"], cols["l"], cols["c"], cols["v"])]


def _months_back(n):
    y, m = time.gmtime().tm_year, time.gmtime().tm_mon
    out = []
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        m -= 1
        if not m:
            y, m = y - 1, 12
    return out


def _read(t, m):
    if _ctx["git"]:
        p = os.path.join(_ctx["git"], _path(t, m))
        return _dec(json.load(open(p))) if os.path.exists(p) else []
    if _ctx["offline"] or not (_ctx["repo"] and _ctx["token"]):
        p = _local(t, m)
        return _dec(json.load(open(p))) if os.path.exists(p) else []
    url = f"https://api.github.com/repos/{_ctx['repo']}/contents/{_path(t, m)}?ref={BRANCH}"
    try:
        return _dec(json.loads(_req(url, accept="application/vnd.github.raw")))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise


def load(t, months=None):
    """يحمّل أرشيف السهم (مرة وحدة لكل تشغيلة)."""
    if t in LOADED:
        return
    LOADED.add(t)
    d = ARCH.setdefault(t, {})
    for m in _months_back(months or MONTHS):
        try:
            bars = _read(t, m)
        except Exception as e:
            _ctx["log"](f"{t}: تعذر قراءة الأرشيف {m} ({e})")
            bars = []
        if bars:
            have = {b["t"]: b for b in d.get(m, [])}
            have.update({b["t"]: b for b in bars if b["t"] not in have})
            d[m] = sorted(have.values(), key=lambda b: b["t"])


def merge(t, c1):
    """يضيف الشموع الجديدة للأرشيف (ما عدا آخر شمعة لأنها ما قفلت)."""
    load(t)
    d = ARCH.setdefault(t, {})
    by = {}
    for b in c1[:-1]:
        by.setdefault(b["t"][:7], []).append(b)
    for m, bars in by.items():
        cur = d.get(m) or []
        last = cur[-1]["t"] if cur else ""
        idx = {x["t"] for x in cur} if cur and bars[0]["t"] <= last else None
        new = [b for b in bars if (b["t"] > last) or (idx is not None and b["t"] not in idx)]
        if new:
            d[m] = sorted(cur + [dict(b) for b in new], key=lambda b: b["t"])
            DIRTY.add((t, m))


def bars(t, upto=None):
    """كل الشموع المحفوظة للسهم بالترتيب (قبل وقت upto لو انعطى)."""
    d = ARCH.get(t) or {}
    out = [b for m in sorted(d) for b in d[m]]
    return [b for b in out if b["t"] < upto] if upto else out


def long_series(t, c1):
    """الأرشيف + شموع Finviz الحالية بدون تكرار."""
    if not c1:
        return bars(t)
    return bars(t, c1[0]["t"]) + c1


def days(t):
    return len({b["t"][:10] for b in bars(t)})


def _ensure_branch():
    if _ctx["branch_ok"]:
        return
    base = f"https://api.github.com/repos/{_ctx['repo']}"
    try:
        _req(f"{base}/git/ref/heads/{BRANCH}")
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        sha = json.loads(_req(f"{base}/git/ref/heads/main"))["object"]["sha"]
        _req(f"{base}/git/refs", "POST", {"ref": f"refs/heads/{BRANCH}", "sha": sha})
    _ctx["branch_ok"] = True


def save():
    """يرفع الملفات اللي تغيّرت. يرجع عددها."""
    if not _ctx["key"] and not _ctx["offline"]:
        _ctx["log"]("STATE_KEY مو موجود — أوقفت حفظ الأرشيف عشان ما يطلع بدون تشفير")
        return 0
    n = 0
    for t, m in sorted(DIRTY):
        body = _enc(ARCH[t][m])
        if _ctx["git"]:
            fp = os.path.join(_ctx["git"], _path(t, m))
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            json.dump(body, open(fp, "w"), separators=(",", ":"))
            n += 1
            continue
        if _ctx["offline"] or not (_ctx["repo"] and _ctx["token"]):
            json.dump(body, open(_local(t, m), "w"))
            n += 1
            continue
        try:
            _ensure_branch()
            url = f"https://api.github.com/repos/{_ctx['repo']}/contents/{_path(t, m)}"
            for _ in range(3):
                sha = None
                try:
                    sha = json.loads(_req(url + f"?ref={BRANCH}")).get("sha")
                except urllib.error.HTTPError:
                    pass
                payload = {"message": f"bars {t} {m}", "branch": BRANCH,
                           "content": base64.b64encode(json.dumps(body, separators=(",", ":")).encode()).decode()}
                if sha:
                    payload["sha"] = sha
                try:
                    _req(url, "PUT", payload)
                    n += 1
                    break
                except urllib.error.HTTPError as e:
                    if e.code not in (409, 422):
                        raise
                    time.sleep(1)
        except Exception as e:
            _ctx["log"](f"{t}: تعذر حفظ الأرشيف {m} ({e})")
            continue
    DIRTY.clear()
    return n


def forget(t):
    """يفضّي ذاكرة سهم بعد ما نخلص منه (للتدريب على سنوات)."""
    ARCH.pop(t, None)
    LOADED.discard(t)
