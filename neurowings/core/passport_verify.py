"""Токены проверки PDF-паспортов NeuroWings и матрицы для QR-кодов."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
from datetime import date, datetime
from typing import TYPE_CHECKING, Optional

import numpy as np

from .calculations import P4_STYLE_BALANCED, normalize_p4_style
from .constants import APP_VERSION, TERGITE_COLOR_OPTIONS

if TYPE_CHECKING:
    from .colony_analysis import ColonyAnalysisResult


_TOKEN_PATTERN = re.compile(r"([A-Za-z0-9_-]+)\.([0-9a-f]{12})(?:\.([0-9a-f]{24}))?")
_DASHES = str.maketrans({0x2013: "-", 0x2014: "-"})


def _compact_text(value: str, limit: int) -> str:
    return " ".join(str(value or "").translate(_DASHES).split())[:limit].rstrip()


def _tergite_code(value: str) -> str:
    value = " ".join(str(value or "").translate(_DASHES).split())
    for stored, label in TERGITE_COLOR_OPTIONS:
        code = stored.partition(" - ")[0]
        if value == label or (code and value.startswith(f"{code} - ")):
            return code
    return _compact_text(value, 16)


def _canonical_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def build_passport_payload(
    res: ColonyAnalysisResult,
    sample_name: str,
    passport_date: date | str | None = None,
    *,
    queen_number: str = "",
    tergite_color: str = "",
    p4_style: str | None = None,
    mating_mode: str | None = None,
    apiary: str = "",
    caste: str | None = None,
    drone_verdict: str | None = None,
) -> dict:
    """Собрать данные v1. ID зависит от канонического JSON без самого поля id."""
    if passport_date is None:
        passport_date = date.today()
    elif isinstance(passport_date, str):
        passport_date = date.fromisoformat(passport_date)
    elif isinstance(passport_date, datetime):
        passport_date = passport_date.date()
    day = passport_date.isoformat()
    caste = caste or getattr(res, "caste", None)
    drone_result = getattr(res, "drone_result", None)
    stats = drone_result or res
    is_drone = caste == "drone" or bool(drone_verdict) or drone_result is not None

    payload = {
        "v": 1,
        "ver": str(APP_VERSION),
        "dt": day,
        "fam": _compact_text(sample_name, 64),
        "br": res.eval_breed or "Hybrid",
        "sc": 0 if is_drone else int(res.total_score),
        "mx": 0 if is_drone else int(res.max_possible_score),
        "n": int(res.assessment_count),
        "ci": [round(float(stats.ci.mean), 3), round(float(stats.ci.std), 3)],
        "dsa": [round(float(stats.dsa.mean), 2), round(float(stats.dsa.std), 2)],
        "hi": [round(float(stats.hi.mean), 3), round(float(stats.hi.std), 3)],
    }
    if is_drone:
        verdict_title = drone_verdict or getattr(drone_result, "verdict_title", None) or "Нет данных"
        payload["cat"] = _compact_text(f"Трутни: {verdict_title}", 64)
    for field, value in (("qn", _compact_text(queen_number, 24)),
                         ("tg", _tergite_code(tergite_color)),
                         ("ap", _compact_text(apiary, 32))):
        if value:
            payload[field] = value
    style = normalize_p4_style(p4_style)
    if style != P4_STYLE_BALANCED:
        payload["p4"] = style
    if mating_mode is None:
        # Готовый результат анализа хранит режим в заголовке заключения.
        mating_mode = getattr(res, "mating_mode", None)
        if mating_mode is None and res.verdict_title.endswith(" (режим: свободноспаренная матка)"):
            mating_mode = "free_mated"
    if mating_mode == "free_mated":
        payload["mm"] = "free"
    if res.breed_score_mode == "threshold_90":
        payload["sm"] = "t90"

    suffix = hashlib.sha256(_canonical_bytes(payload)).hexdigest()[:8].upper()
    payload["id"] = f"NW-{day.replace('-', '')}-{suffix}"
    return payload


def _encode_bytes(canonical: bytes, signing_key: str) -> str:
    encoded = base64.urlsafe_b64encode(canonical).decode("ascii").rstrip("=")
    checksum = hashlib.sha256(canonical).hexdigest()[:12]
    token = f"{encoded}.{checksum}"
    if signing_key:
        signature = hmac.new(signing_key.encode("utf-8"), canonical, hashlib.sha256).hexdigest()[:24]
        token = f"{token}.{signature}"
    return token


def encode_passport_token(payload: dict, signing_key: str = "") -> str:
    """Записать канонический JSON, контрольную сумму и, при наличии ключа, подпись."""
    return _encode_bytes(_canonical_bytes(payload), signing_key)


def decode_and_verify_passport_token(token: str, signing_key: str = "") -> dict:
    """Вернуть данные v1. При ошибке формата, контрольной суммы или подписи поднять ValueError."""
    match = _TOKEN_PATTERN.fullmatch(token)
    if not match:
        raise ValueError("Неверный формат токена паспорта")
    encoded = match[1]
    try:
        canonical = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    except ValueError as exc:
        raise ValueError("Неверные данные токена паспорта") from exc
    if not hmac.compare_digest(token, _encode_bytes(canonical, signing_key)):
        raise ValueError("Не совпадает контрольная сумма или подпись паспорта")
    try:
        payload = json.loads(canonical.decode("utf-8"))
    except ValueError as exc:
        raise ValueError("Неверный JSON токена паспорта") from exc
    if not isinstance(payload, dict) or type(payload.get("v")) is not int or payload["v"] != 1:
        raise ValueError("Неизвестная версия токена паспорта")
    if canonical != _canonical_bytes(payload):
        raise ValueError("Данные токена паспорта записаны не в каноническом виде")
    return payload


decode_passport_token = decode_and_verify_passport_token


def build_passport_verify_url(token: str, base_url: str = "https://pchelovodam.ru/verify") -> str:
    return f"{base_url.rstrip('/')}?t={token}"


def create_passport_qr_bundle(
    res: ColonyAnalysisResult,
    sample_name: str,
    passport_date: date | str | None = None,
    *,
    signing_key: str | None = None,
    base_url: str = "https://pchelovodam.ru/verify",
    caste: str | None = None,
    drone_verdict: str | None = None,
    **payload_options,
) -> dict:
    payload = build_passport_payload(
        res, sample_name, passport_date, caste=caste, drone_verdict=drone_verdict, **payload_options
    )
    if signing_key is None:
        signing_key = os.getenv("NEUROWINGS_PASSPORT_SIGNING_KEY", "")
    token = encode_passport_token(payload, signing_key)
    return {
        "passport_id": payload["id"],
        "token": token,
        "url": build_passport_verify_url(token, base_url),
        "payload": payload,
    }


def make_qr_matrix(url: str) -> Optional[np.ndarray]:
    """Вернуть пиксели QR-кода (0 - чёрный, 255 - белый), если установлен qrcode."""
    try:
        import qrcode
    except ImportError:
        return None

    def render(mask):
        qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M,
                           box_size=1, border=4, mask_pattern=mask)
        qr.add_data(url)
        qr.make(fit=True)
        return np.where(qr.get_matrix(), np.uint8(0), np.uint8(255))

    # Дата и подпись меняют рисунок. Некоторые корректные QR не распознаются
    # декодером. При смене маски сохраняем URL и уровень коррекции.
    original = render(None)
    try:
        import cv2
    except ImportError:
        return original
    try:
        reader = cv2.QRCodeDetector()
        readable = None
        for mask in (None, *range(8)):
            matrix = original if mask is None else render(mask)
            if mask is not None and np.array_equal(matrix, original):
                continue
            pixels = matrix.repeat(8, axis=0).repeat(8, axis=1)
            if reader.detectAndDecode(pixels)[0] != url:
                continue
            if readable is None:
                readable = matrix
            # При чтении PDF вокруг QR остаётся белое поле. Из-за округления
            # страницы ширина поля может отличаться на пиксель с каждой стороны.
            if all(reader.detectAndDecode(np.pad(pixels, pad, constant_values=255))[0] == url
                   for pad in (40, 41)):
                return matrix
        if readable is not None:
            return readable
    except (cv2.error, UnicodeDecodeError):
        pass
    # Отказ локального декодера не должен блокировать экспорт паспорта.
    return original
