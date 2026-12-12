"""Локальный ключ Lab для проверок в папке временного пользователя."""

import os
from pathlib import Path
from unittest.mock import patch

from neurowings.core.licensing import LicenseManager, sign_license_key


def activate_test_lab(case, home, *, expires=None):
    case.enterContext(patch.object(Path, "home", return_value=home))
    secret = os.urandom(32).hex()
    case.enterContext(patch.dict(os.environ, {"NEUROWINGS_LICENSE_SECRET": secret}))
    key = sign_license_key({"v": 1, "tier": "lab", "owner": "Тест", "id": "NWK-smoke",
                            "issued": "2020-01-01", "expires": expires}, secret)
    case.assertTrue(LicenseManager().activate_key(key)[0])
