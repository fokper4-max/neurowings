"""Офлайн-тарифы и локальный учёт ИИ. Базовый режим всегда бесплатен.

На Free можно открыть скан с парным .tps, в том числе с 19 точками.
При просмотре исходный .tps сохраняется без изменений. Тариф Lab открывает
импорт и экспорт 19-точечных форматов и научные расчёты CVA и Махаланобиса.

В сборку для пользователей включается только открытый ключ Ed25519.
Старые ключи HMAC работают в локальном режиме без ключа издателя.
Локальный счётчик не защищает от удаления или ручной правки файла.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import sys
import tempfile
import threading
from datetime import date
from pathlib import Path
from typing import Any, Dict, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

_LOCAL_MODE = not getattr(sys, "frozen", False)
if not _LOCAL_MODE:
    # Модуль формирует PyInstaller. Настройки компьютера не меняют издателя.
    from _nw_license_issuer import PUBLIC_KEY as _ISSUER_PUBLIC_KEY
else:
    _ISSUER_PUBLIC_KEY = b""

TIER_FREE = "free"
TIER_PRO = "pro"
TIER_LAB = "lab"
TIER_AI_MONTHLY_QUOTA = {"free": 15, "pro": 300, "lab": 1000}
TIER_NAMES_RU = {"free": "Базовый (Free)", "pro": "Матковод (Pro)",
                 "lab": "Лаборатория / НИИ (Lab)"}
FEATURE_TIERS = {
    **dict.fromkeys(("basic_8pt_recognition", "tps_aek_io", "excel_export",
                    "single_pdf_passport", "graphs_basic", "offline_interpretation",
                    "ai_basic"), TIER_FREE),
    **dict.fromkeys(("batch_pdf_book", "apiary_db", "breeding_passport_360",
                    "scutum_caliper", "drone_mode"), TIER_PRO),
    **dict.fromkeys(("landmarks_19", "landmarks_19pt", "mahalanobis_cva", "identifly_drawwing_io",
                    "batch_cli_pro"), TIER_LAB),
}
_RANK = {TIER_FREE: 0, TIER_PRO: 1, TIER_LAB: 2}
_LOCK = threading.RLock()


def _today(value=None):
    if value is None:
        return date.today()
    return date.fromisoformat(value) if isinstance(value, str) else value


def _secret(value):
    value = os.environ.get("NEUROWINGS_LICENSE_SECRET", "") if value is None else value
    return value.encode("utf-8") if isinstance(value, str) else value


def _canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _validate_payload(payload, version=1):
    if not isinstance(payload, dict) or set(payload) != {"v", "tier", "owner", "issued", "expires", "id"}:
        raise ValueError("Неверные поля ключа")
    if type(payload["v"]) is not int or payload["v"] != version or payload["tier"] not in (TIER_PRO, TIER_LAB):
        raise ValueError("Неверная версия или тариф")
    for field in ("owner", "id"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise ValueError("Не заполнен владелец или номер ключа")
    if not payload["id"].startswith("NWK-") or len(payload["id"]) <= 4:
        raise ValueError("Неверный номер ключа")
    for field in ("issued", "expires"):
        value = payload[field]
        if field == "expires" and value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("Неверная дата")
        date.fromisoformat(value)
    if payload["expires"] is not None and payload["expires"] < payload["issued"]:
        raise ValueError("Срок закончился до выдачи ключа")


def sign_license_key(payload: Dict[str, Any], secret=None) -> str:
    """Подписать полный payload. Без секрета выдача ключа запрещена."""
    signing_secret = _secret(secret)
    if not signing_secret:
        raise ValueError("Не задан секрет подписи: NEUROWINGS_LICENSE_SECRET")
    _validate_payload(payload)
    encoded = base64.urlsafe_b64encode(_canonical(payload)).decode("ascii").rstrip("=")
    message = "NWLIC1." + encoded
    signature = hmac.new(signing_secret, message.encode("ascii"), hashlib.sha256).hexdigest()[:24]
    return message + "." + signature


def verify_license_key(key: str, secret=None, today=None) -> Dict[str, Any]:
    """Проверить версию, подпись и срок без записи на диск или запроса к сети."""
    result = {"valid": False, "active": False, "tier": TIER_FREE,
              "owner": "", "expires": None, "expired": False, "reason": "invalid_key"}
    try:
        prefix, encoded, signature = key.strip().split(".")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", encoded):
            return result
        message = (prefix + "." + encoded).encode("ascii")
        if prefix == "NWLIC2":
            if not _ISSUER_PUBLIC_KEY:
                return dict(result, reason="missing_public_key")
            if not re.fullmatch(r"[A-Za-z0-9_-]{86}", signature):
                return result
            signed = base64.urlsafe_b64decode(signature + "==")
            if base64.urlsafe_b64encode(signed).decode("ascii").rstrip("=") != signature:
                return result
            Ed25519PublicKey.from_public_bytes(_ISSUER_PUBLIC_KEY).verify(signed, message)
            version = 2
        elif prefix == "NWLIC1":
            # В сборке с ключом издателя нельзя подменить подпись через окружение.
            if _ISSUER_PUBLIC_KEY or not _LOCAL_MODE:
                return dict(result, reason="legacy_key")
            signing_secret = _secret(secret)
            if not signing_secret:
                return dict(result, reason="missing_signing_secret")
            if not re.fullmatch(r"[0-9a-f]{24}", signature):
                return result
            expected = hmac.new(signing_secret, message, hashlib.sha256).hexdigest()[:24]
            if not hmac.compare_digest(expected, signature):
                return dict(result, reason="invalid_signature")
            version = 1
        else:
            return result
        raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        payload = json.loads(raw)
        _validate_payload(payload, version)
        if _canonical(payload) != raw:
            return result
        result.update(owner=payload["owner"], expires=payload["expires"])
        current = _today(today).isoformat()
        if payload["expires"] is not None and payload["expires"] < current:
            return dict(result, expired=True, reason="expired")
        if payload["issued"] > current:
            return dict(result, reason="not_yet_valid")
        return dict(result, valid=True, active=True, tier=payload["tier"], reason="ok")
    except InvalidSignature:
        return dict(result, reason="invalid_signature")
    except (ValueError, TypeError, AttributeError, UnicodeError):
        return result


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, delete=False) as stream:
            name = stream.name
            json.dump(value, stream, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


class Tps19LicenseError(PermissionError):
    """Запись TPS с 19 точками требует действующего тарифа Lab."""


def require_tps19_write_access():
    allowed, message = LicenseManager().check_feature("landmarks_19")
    if not allowed:
        raise Tps19LicenseError(message)


class LicenseManager:
    """Хранилище одного приложения. Потоки синхронизированы внутри процесса.

    Для нескольких процессов нужен внешний единый сервис учёта квот.
    Чтение статуса никогда не переписывает файлы.
    """
    def __init__(self, license_path=None, usage_path=None, secret=None):
        self.license_path = Path(license_path).expanduser() if license_path is not None else Path.home() / ".neurowings_license.json"
        self.usage_path = Path(usage_path).expanduser() if usage_path is not None else Path.home() / ".neurowings_usage.json"
        if self.license_path.resolve() == self.usage_path.resolve():
            raise ValueError("Для ключа и квот нужны разные файлы")
        self.secret = secret

    def activation_prefix(self):
        if _ISSUER_PUBLIC_KEY:
            return "NWLIC2"
        return "NWLIC1" if _LOCAL_MODE and _secret(self.secret) else ""

    @staticmethod
    def activation_error(reason):
        messages = {
            "missing_public_key": "Для этого ключа нужна сборка с поддержкой активации. Обратитесь к издателю.",
            "missing_signing_secret": "Этот ключ для локальной версии. Запросите у издателя ключ NWLIC2 и подходящую сборку.",
            "legacy_key": "Для этой версии нужен новый ключ NWLIC2. Обратитесь к издателю за заменой.",
            "expired": "Срок ключа закончился.",
            "not_yet_valid": "Срок ключа ещё не начался.",
        }
        return messages.get(reason, "Не удалось проверить ключ. Скопируйте его целиком и попробуйте снова.")

    def _license_status(self, today=None):
        key = _read_json(self.license_path).get("key")
        if not key:
            return {"tier": TIER_FREE, "active": False, "owner": "", "expires": None, "reason": "no_key"}
        return verify_license_key(key, self.secret, today)

    @staticmethod
    def _month(month_key=None):
        month = month_key if month_key is not None else date.today().strftime("%Y-%m")
        if not isinstance(month, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
            raise ValueError("Месяц нужен в формате YYYY-MM")
        return month

    def _used(self, month):
        used = _read_json(self.usage_path).get(month, 0)
        return used if type(used) is int and used >= 0 else 0

    def get_status(self, today=None) -> Dict[str, Any]:
        with _LOCK:
            status = self._license_status(today)
            tier = status["tier"]
            used = self._used(_today(today).strftime("%Y-%m"))
            limit = TIER_AI_MONTHLY_QUOTA[tier]
            return dict(status, tier_ru=TIER_NAMES_RU[tier], ai_quota_limit=limit,
                        ai_used_month=used, ai_remaining=max(0, limit - used))

    def activate_key(self, key: str, today=None) -> Tuple[bool, str, Dict[str, Any]]:
        with _LOCK:
            status = verify_license_key(key, self.secret, today)
            if not status["valid"]:
                return False, self.activation_error(status["reason"]), self.get_status(today)
            try:
                _atomic_json(self.license_path, {"key": key.strip()})
            except OSError:
                return False, "Не удалось сохранить ключ. Проверьте доступ к папке.", self.get_status(today)
            return True, "Тариф активирован.", self.get_status(today)

    def clear_key(self) -> None:
        with _LOCK:
            self.license_path.unlink(missing_ok=True)

    def check_feature(self, feature_key: str) -> Tuple[bool, str]:
        required = FEATURE_TIERS.get(feature_key)
        if required is None:
            return False, "Неизвестная функция. Базовый режим остаётся бесплатным."
        if _RANK[self._license_status()["tier"]] >= _RANK[required]:
            return True, "Доступно."
        message = f"Нужен тариф {TIER_NAMES_RU[required]}. Базовый режим остаётся бесплатным."
        if feature_key in ("landmarks_19", "landmarks_19pt", "identifly_drawwing_io", "mahalanobis_cva"):
            message += " На Free можно открыть скан с готовым .tps на 19 точек."
        return False, message

    def check_ai_quota(self, month_key=None) -> Tuple[bool, int, int, str]:
        with _LOCK:
            used = self._used(self._month(month_key))
            limit = TIER_AI_MONTHLY_QUOTA[self._license_status()["tier"]]
            allowed = used < limit
            message = "Запрос ИИ доступен." if allowed else "Лимит ИИ за месяц исчерпан. Базовый режим остаётся бесплатным."
            return allowed, used, limit, message

    def consume_ai_quota(self, count: int = 1, month_key=None) -> Tuple[bool, int, int]:
        if type(count) is not int or count <= 0:
            raise ValueError("Число запросов должно быть целым и больше нуля")
        with _LOCK:
            month = self._month(month_key)
            _, used, limit, _ = self.check_ai_quota(month)
            if used + count > limit:
                return False, used, limit
            usage = _read_json(self.usage_path)
            usage[month] = used + count
            try:
                _atomic_json(self.usage_path, usage)
            except OSError:
                return False, used, limit
            return True, used + count, limit
