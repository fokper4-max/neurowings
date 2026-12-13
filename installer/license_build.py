"""Запись только открытого ключа издателя во временную папку PyInstaller."""
import base64
import os
from pathlib import Path
import re

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def prepare_issuer(workpath):
    value = os.environ.get("NEUROWINGS_LICENSE_PUBLIC_KEY", "").strip()
    key = b""
    if value:
        if not re.fullmatch(r"NWPK2\.[A-Za-z0-9_-]{43}", value):
            raise ValueError("Ожидается открытый ключ NWPK2 из команды public.")
        encoded = value.split(".")[1]
        key = base64.urlsafe_b64decode(encoded + "=")
        if base64.urlsafe_b64encode(key).decode("ascii").rstrip("=") != encoded:
            raise ValueError("Открытый ключ NWPK2 повреждён.")
        Ed25519PublicKey.from_public_bytes(key)
    else:
        print("WARNING: NEUROWINGS_LICENSE_PUBLIC_KEY is empty. Building Free without activation.")
    module = Path(workpath) / "_nw_license_issuer.py"
    module.write_text(f"PUBLIC_KEY = {key!r}\n", encoding="ascii")
