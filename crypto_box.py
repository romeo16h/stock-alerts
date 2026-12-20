"""تشفير ملفات الصفقات — نفس الصيغة اللي تستخدمها اللوحة (Web Crypto).

PBKDF2-SHA256 (200,000 دورة) لاشتقاق المفتاح من كلمة السر، ثم AES-256-GCM.
الصيغة: {"enc": 1, "salt": b64, "iv": b64, "ct": b64}
"""
import base64
import json
import os

ITER = 200_000


def _key(password, salt):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(password.encode("utf-8"))


def is_enc(obj):
    return isinstance(obj, dict) and obj.get("enc") == 1 and "ct" in obj


def encrypt(obj, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    ct = AESGCM(_key(password, salt)).encrypt(iv, json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), None)
    b = lambda x: base64.b64encode(x).decode()
    return {"enc": 1, "salt": b(salt), "iv": b(iv), "ct": b(ct)}


def decrypt(obj, password):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    d = lambda k: base64.b64decode(obj[k])
    raw = AESGCM(_key(password, d("salt"))).decrypt(d("iv"), d("ct"), None)
    return json.loads(raw.decode("utf-8"))
