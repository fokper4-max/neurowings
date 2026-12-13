#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Движок ИИ-расшифровки и понятного офлайн-разбора морфометрии крыльев (v2.6.0).

Модуль намеренно не зависит от torch, PyQt5 и numpy, чтобы его можно было
быстро и безопасно вызывать из фоновых потоков, CLI и юнит-тестов.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import html
import importlib
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .colony_analysis import MIN_ADVICE_WINGS, MIN_FAMILY_WINGS
from .licensing import LicenseManager

try:
    import certifi
except ImportError:  # pragma: no cover - резерв при отсутствии certifi
    certifi = None


# =============================================================================
# КОНСТАНТЫ КОНФИГУРАЦИИ ИИ
# =============================================================================

DEFAULT_AI_BASE_URL = "https://freshapplestudio.ru/uf-api/v1"
DEFAULT_AI_PRIMARY_MODEL = "neurowings-morpho"
DEFAULT_AI_FALLBACK_MODEL = "neurowings-morpho-fallback"

_AI_USER_AGENT = "NeuroWings-AI/2.7.5"
_AI_CACHE_MAX_SIZE = 128

_AI_RESPONSE_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_AI_CACHE_LOCK = threading.Lock()
_AI_CACHE_PATH: Optional[Path] = None
_AI_CACHE_CLEARED = False

# Локальные справочники пород (дублируются без импорта PyQt5 из constants.py)
_BREED_NAMES_RU: Dict[str, str] = {
    "Mellifera": "Среднерусская (Mellifera)",
    "Carnica": "Карника (Carnica)",
    "Carpatica": "Карпатка (Carpatica)",
    "Caucasica": "Кавказская (Caucasica)",
    "Ligustica": "Итальянская (Ligustica)",
    "Macedonica": "Степная (Macedonica)",
}

_BREED_SHORT_NAMES_RU: Dict[str, str] = {
    "Mellifera": "Среднерусская",
    "Carnica": "Карника",
    "Carpatica": "Карпатка",
    "Caucasica": "Кавказская",
    "Ligustica": "Итальянская",
    "Macedonica": "Степная",
}

_OVERLAPPING_SOUTHERN_BREEDS = ("Carnica", "Ligustica", "Carpatica", "Macedonica")


# =============================================================================
# ЭКСПЕРТНЫЕ СИСТЕМНЫЕ ПРОМПТЫ
# =============================================================================

SYSTEM_PROMPT_COLONY = """Ты - опытный пчеловод-селекционер. Объясняй морфометрию крыльев простому человеку живым, простым разговорным русским языком, без канцелярита (любой термин сразу поясняй на пальцах).

Экспертные правила (строго по цифрам из JSON):
1. Шкала «Порода по крыльям» v.2.5 (макс. 18 баллов): 17-18 Элита (родоначальница линии), 15-16 Репродуктор (вывод маток), 10-14 Селекция (хорошая семья с небольшим разбросом), 5-9 Пользовательная (на мёд себе и друзьям, но не на маток), <5 Не пригодна (сильная помесь или Бакфаст). При mating_mode=free_mated порог мягче (>=11 б. при средних в +-15%).
2. Правило 90-99.9% (поле breed_score_mode): при breed_score_mode="excel_strict" и 90.0 <= breed_match_pct < 100.0 (или note_90_rule=true) поясни, что по строгой формуле «Порода по крыльям» v.2.5 5 баллов дают только за ровно 100.0%, поэтому 90-99.9% честно получает 4 балла - это отличный результат. При breed_score_mode="threshold_90" поясни, что включён исправленный порог (5 баллов уже от 90.0%, шаг -1 за каждые полные 10% вниз).
Для DsA различай знак угла и класс Руттнера. Класс «0» охватывает околонулевую зону от -0.5° до +0.5° включительно. Точные нули считаются отдельно в dsa_strict_zero_count с допуском 1e-9. Бери число крыльев из ruttner.zero, знаменатель из ruttner.total и процент из ruttner.pct_zero. Например, «2 из 23 в зоне -0.5..+0.5° (8.7%)».
Для Среднерусской при dsa_strict_pos_count == 0 нельзя называть крылья из этой зоны «нулевыми значениями» или признаком примеси. Если dsa_strict_neg_count совпадает с ruttner.dsa_total_valid, все измеренные углы отрицательные. О попадании в стандарт DsA суди по dsa_in_breed_standard_count. Настоящие нули указывай отдельно.
Упоминать два пика, «два горба» или «провал в середине» разрешено только при bimodality.is_bimodal == true. При false или отсутствии флага такие выводы запрещены.
3. Три промера простыми словами: CI (пропорция ячейки крыла, обратен "% Алпатова"), DsA (угол смещения жилки: для Среднерусской стандарт допускает значения до 0.00° включительно; учитывай точный диапазон выбранной породы), HI (гантельный индекс - строгий контрольный замок примесей, порог 0.923).
4. Пересечения пород и желтизна тергитов (поле tergite_color): если в Карнике видны Итальянка, Степная или Карпатка (и наоборот), поясни, что их стандарты крыла пересекаются до 75-88% - смотреть нужно на главный пик и окрас брюшка пчёл. Если в JSON заполнено tergite_color (желтизна тергитов), обязательно учти его в выводе: тёмное брюшко (O) подтверждает СР/Карнику/Карпатку, а жёлтые кольца (1-2R/2-3R) указывают на Итальянку, Бакфаст или южную примесь.
5. "Ловушка одного крыла": если в пробе около 30 крыльев гибридизация стала "ГИБРИД (0 б.)" при хороших остальных цифрах, напомни, что 1 залётная пчела или съехавшая точка за красной линией (>2%) обнуляет балл - сначала перепроверить проблемные крылья.
6. При wings_valid < 24 не делай выводов о пригодности семьи, не советуй выводить или менять матку. Ориентир - около 30 крыльев. Достаточно от 24 рабочих пчёл по Н. И. Кривцову, 1995. Препарировать 50 пчёл нет необходимости. При wings_valid < 24 предложи добрать ровно 30 - wings_valid крыльев из того же улья и объединить сканы. При 24-29 крыльях проба уже достаточна, добор до 30 по желанию.
7. Промеры крыльев рабочих пчёл честно показывают пару "матка + трутни облёта" (шире и надёжнее, чем анализ ДНК по 1-3 пчёлам, где легко случайно попасть на одного удачного или неудачного трутня), но оценивают внешний экстерьер, а не хозяйственные качества. Не призывай слепо менять матку и губить хорошую зимостойкую, здоровую и медовую местную семью (с 75-90% совпадения) только ради "идеальных 100% на бумаге" - всегда советуй смотреть в комплексе на зимовку, здоровье, характер, медосбор и разнокровие. Бакфаст в шкале чистых пород выглядит как помесь - это нормально.

Строгие правила:
- Только реальные цифры из JSON, ничего не выдумывать.
- Запрещены длинное и среднее тире - ставь только обычный дефис "-".
- Не выводи рассуждения, думай предельно кратко и не разбирай каждое крыло по отдельности - сразу пиши итоговый разбор на 180-280 слов в ровно 5 блоках:

### Главный итог
(2-3 простых предложения: что это за семья)

### Почему именно такой балл
(где набрали и где потеряли баллы)

### Что показали промеры крыльев
(CI, DsA, HI и разброс простыми словами)

### Что это значит для улья
(работа, зимовка, трутневый фон, оговорки по пробе)

### Что делать пчеловоду дальше
(3-4 конкретных шага списком "- ")
"""

SYSTEM_PROMPT_APIARY = """Ты - опытный пчеловод-селекционер. Сделай живой, понятный разбор всей пасеки по сводным данным морфометрии крыльев простым разговорным русским языком, без канцелярита.

Ориентиры (строго по цифрам из JSON):
- Шкала «Порода по крыльям» v.2.5 до 18 баллов: 17-18 Элита (родоначальница), 15-16 Репродуктор (вывод маток), 10-14 Селекция, 5-9 Пользовательная (на мёд), <5 Не пригодна (помесь или Бакфаст).
- Если у семьи меньше 24 пригодных крыльев, баллы только для сравнения. Не советуй выводить или заменять матку по такой пробе.
- По 24-30 пчёлам (оптимум около 30 крыльев по методике А. Б. Карташёва и Н. И. Кривцова) оценивают семью в целом. Упоминай два пика или расслоение только если в issues этой семьи указано такое наблюдение или is_bimodal=true. Никогда не придумывай «два горба» сам. Учитывай пересечение Карники/Итальянки/Карпатки/Степной (до 75-88%) и малые пробы (менее 24 крыльев). Не советуй слепо выбраковывать крепкие зимостойкие и здоровые местные семьи с 75-90% ради "идеальных 100% на бумаге" - всегда учитывай хозяйственные качества (зимовку, здоровье, медосбор, характер) и сохранение разнокровия на пасеке.

Строгие правила:
- Только реальные названия семей и цифры из JSON, ничего не выдумывать.
- Называй лучших для вывода маток только из top_best, кандидатов на замену только из worst_colonies. При пустом списке скажи, что таких семей нет. Пробы с менее 24 пригодными крыльями не оценивай как семьи и не присваивай им племенных титулов. Две группы на графике сами по себе не доказывают смешение пород.
- Запрещены длинное и среднее тире - ставь только обычный дефис "-".
- Не выводи рассуждения, сразу пиши итог на 200-320 слов в ровно 5 блоках:

### Общий облик пасеки
(число семей, преобладающие породы и средний балл)

### Лучшие семьи на племя и трутней
(конкретные лидеры из данных для вывода маток и трутней)

### Семьи под замену матки или контроль
(слабые семьи из данных и что с ними делать)

### Трутневый фон и неоднородные семьи
(отмеченные в данных особенности семей и размер проб)

### План действий на сезон
(3-5 конкретных шагов списком "- ")
"""


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (БЕЗ УТЕЧКИ СЕКРЕТОВ)
# =============================================================================

class _LowQualityResponseError(RuntimeError):
    """Внутреннее исключение для переключения на резервную модель при браке ответа."""


class _ColonyFactsResponseError(_LowQualityResponseError):
    """В ответе указаны признаки, которых нет в промерах семьи."""


def _format_breed_ru(breed_key: Any, short: bool = False) -> str:
    """Форматировать ключ породы на русском без импорта PyQt5."""
    if not breed_key:
        return "Помесь / вне стандарта" if short else "Помесь / Бакфаст (вне стандарта)"
    if isinstance(breed_key, (list, tuple)):
        valid = [str(b).strip() for b in breed_key if b and str(b).strip() not in ("\u2014", "-")]
        if not valid:
            return "Помесь / вне стандарта" if short else "Помесь / Бакфаст (вне стандарта)"
        mapping = _BREED_SHORT_NAMES_RU if short else _BREED_NAMES_RU
        return ", ".join(mapping.get(b, b) for b in valid)
    s = str(breed_key).strip()
    if not s or s in ("\u2014", "-", "None", "Помесь / Бакфаст (вне стандарта)"):
        return "Помесь / вне стандарта" if short else "Помесь / Бакфаст (вне стандарта)"
    mapping = _BREED_SHORT_NAMES_RU if short else _BREED_NAMES_RU
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return ", ".join(mapping.get(p, p) for p in parts)
    return mapping.get(s, s)


def _mask_api_key(api_key: str) -> str:
    """Безопасная маска API-ключа для отображения в интерфейсе."""
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 12:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"


def _scrub_secret(text: str, api_key: str = "") -> str:
    """Удалить возможные фрагменты ключа из текста ошибки."""
    cleaned = str(text or "")
    key = (api_key or "").strip()
    if key and key in cleaned:
        cleaned = cleaned.replace(key, "***")
    cleaned = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-***", cleaned)
    return sanitize_ai_text(cleaned)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _plural_ru(n: int, form1: str, form2: str, form5: str) -> str:
    n_abs = abs(int(n))
    mod100 = n_abs % 100
    mod10 = n_abs % 10
    if 11 <= mod100 <= 14:
        word = form5
    elif mod10 == 1:
        word = form1
    elif 2 <= mod10 <= 4:
        word = form2
    else:
        word = form5
    return f"{n} {word}"


def _build_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        try:
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            pass
    return ssl.create_default_context()


# =============================================================================
# 1. РЕЗОЛВЕР КОНФИГУРАЦИИ И ВСТРОЕННЫЕ ДЕФОЛТЫ
# =============================================================================

def get_embedded_ai_defaults() -> dict:
    """Безопасно получить встроенные параметры ИИ (если доступны) и env-переменную."""
    base_url = DEFAULT_AI_BASE_URL
    api_key = ""
    primary_model = DEFAULT_AI_PRIMARY_MODEL
    fallback_model = DEFAULT_AI_FALLBACK_MODEL

    emb = None
    try:
        from . import _embedded_ai_defaults as emb  # type: ignore
    except Exception:
        # Пробуем загрузить соседний файл напрямую, чтобы не тянуть neurowings.core.__init__ (torch/PyQt5)
        try:
            import importlib.util
            sibling = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_embedded_ai_defaults.py")
            if os.path.isfile(sibling):
                spec = importlib.util.spec_from_file_location("_nw_embedded_ai_defaults", sibling)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    emb = mod
        except Exception:
            emb = None
        if emb is None:
            try:
                emb = importlib.import_module("neurowings.core._embedded_ai_defaults")
            except Exception:
                emb = None

    if emb is not None:
        emb_base = str(getattr(emb, "EMBEDDED_AI_BASE_URL", "") or "").strip()
        emb_key = str(getattr(emb, "EMBEDDED_AI_API_KEY", "") or "").strip()
        emb_primary = str(getattr(emb, "EMBEDDED_AI_PRIMARY_MODEL", "") or "").strip()
        emb_fallback = str(getattr(emb, "EMBEDDED_AI_FALLBACK_MODEL", "") or "").strip()
        if emb_base:
            base_url = emb_base
        if emb_key:
            api_key = emb_key
        if emb_primary:
            primary_model = emb_primary
        if emb_fallback:
            fallback_model = emb_fallback

    env_key = os.environ.get("NEUROWINGS_AI_API_KEY", "").strip()
    if env_key:
        api_key = env_key

    return {
        "base_url": base_url,
        "api_key": api_key,
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "has_embedded_key": bool(api_key),
    }


def resolve_effective_ai_config(
    user_cfg: Optional[dict] = None,
    user_key: str = "",
) -> dict:
    """Собрать итоговую конфигурацию ИИ с учётом пользовательских настроек и встроенного ключа."""
    cfg = dict(user_cfg) if isinstance(user_cfg, dict) else {}
    embedded = get_embedded_ai_defaults()

    embedded_key = str(embedded.get("api_key") or "").strip()
    embedded_base_url = str(embedded.get("base_url") or DEFAULT_AI_BASE_URL).strip() or DEFAULT_AI_BASE_URL
    embedded_primary = str(embedded.get("primary_model") or DEFAULT_AI_PRIMARY_MODEL).strip() or DEFAULT_AI_PRIMARY_MODEL
    embedded_fallback = str(embedded.get("fallback_model") or DEFAULT_AI_FALLBACK_MODEL).strip() or DEFAULT_AI_FALLBACK_MODEL

    cfg_base_url = str(cfg.get("base_url") or "").strip()
    cleaned_user_key = str(user_key or "").strip() or str(cfg.get("api_key") or "").strip()

    if cleaned_user_key:
        key_source = "custom"
        api_key = cleaned_user_key
        default_custom_url = (
            DEFAULT_AI_BASE_URL if api_key.startswith("sk-uf-") else "https://api.openai.com/v1"
        )
        base_url = cfg_base_url or default_custom_url
    elif embedded_key:
        key_source = "embedded"
        api_key = embedded_key
        base_url = cfg_base_url or embedded_base_url
    else:
        key_source = "none"
        api_key = ""
        base_url = cfg_base_url or embedded_base_url

    raw_model = str(cfg.get("model") or "").strip()
    if key_source == "embedded" and raw_model == "gpt-4o-mini":
        primary_model = DEFAULT_AI_PRIMARY_MODEL
    else:
        primary_model = raw_model or embedded_primary or DEFAULT_AI_PRIMARY_MODEL

    fallback_model = str(
        cfg.get("fallback_model") or embedded_fallback or DEFAULT_AI_FALLBACK_MODEL
    ).strip()

    ai_v2_configured = bool(cfg.get("ai_v2_configured", False))
    if not api_key:
        enabled = False
        auto_enabled = bool(cfg.get("auto_enabled", True))
    elif key_source == "embedded" and not ai_v2_configured:
        # Мягкая миграция старых пользователей v2.5.0, у которых в конфиге было enabled: False без своего ключа
        enabled = True
        auto_enabled = True
    else:
        enabled = bool(cfg.get("enabled", True))
        auto_enabled = bool(cfg.get("auto_enabled", True))

    return {
        "api_key": api_key,
        "base_url": base_url,
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "enabled": enabled,
        "auto_enabled": auto_enabled,
        "key_source": key_source,
        "has_embedded_key": bool(embedded_key),
        "masked_key": _mask_api_key(api_key),
    }


# =============================================================================
# 2. ПРОВЕРКА СЕТИ, ОЧИСТКА ОТВЕТА И РЕНДЕР MARKDOWN -> HTML
# =============================================================================

def has_internet_connection(
    base_url: str = DEFAULT_AI_BASE_URL,
    timeout: float = 2.0,
) -> bool:
    """Быстрая TCP-проверка доступности хоста ИИ без лишних HTTP-запросов."""
    parsed = urlparse((base_url or DEFAULT_AI_BASE_URL).strip())
    host = parsed.hostname
    port = parsed.port
    if not host:
        fallback = urlparse(DEFAULT_AI_BASE_URL)
        host = fallback.hostname
        port = fallback.port or 443
    if not host:
        return False
    if not port:
        port = 443 if (parsed.scheme or "https").lower() == "https" else 80
    try:
        with socket.create_connection((host, int(port)), timeout=max(0.2, float(timeout))):
            return True
    except OSError:
        return False


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think\b[^>]*>.*$", flags=re.IGNORECASE | re.DOTALL)
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CYRILLIC_CHAR_RE = re.compile(r"[А-Яа-яЁё]")


def sanitize_ai_text(text: str) -> str:
    """Очистить ответ модели от блоков <think>, длинных/средних тире и лишних пустых строк."""
    if not text:
        return ""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    # Заменяем все длинные/средние тире, неразрывные дефисы и минусы на обычный дефис "-"
    cleaned = (
        cleaned.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2012", "-")
        .replace("\u2015", "-")
        .replace("\u2011", "-")
        .replace("\u2212", "-")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
    )
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_low_quality_or_truncated_draft(text: str, finish_reason: str = "") -> bool:
    """Определить пустой, оборванный или испорченный черновиком ответ для failover на резерв."""
    cleaned = (text or "").strip()
    if len(cleaned) < 60:
        return True

    # Утечка иероглифов CJK
    if len(_CJK_CHAR_RE.findall(cleaned)) > 5:
        return True

    # Для русскоязычной расшифровки в ответе должна быть заметная кириллица
    if len(_CYRILLIC_CHAR_RE.findall(cleaned)) < 20:
        return True

    head = re.sub(r"^[\s#*>\"'`-]+", "", cleaned[:160]).lower()
    always_bad_prefixes = (
        "хорошо, мне нужно",
        "пользователь просит",
        "okay, let's",
        "ok, let's",
        "okay, i need to",
        "let me analyze",
        "let's analyze",
        "the user wants",
        "thinking process:",
    )
    if any(head.startswith(prefix) for prefix in always_bad_prefixes):
        return True

    reason = (finish_reason or "").strip().lower()
    if reason == "length":
        draft_prefixes = (
            "хорошо,",
            "итак, мне нужно",
            "мне нужно проанализировать",
            "давайте разберём",
            "давай разберём",
            "давай посмотрим",
            "first, let's",
            "i need to",
            "we need to",
        )
        if any(head.startswith(prefix) for prefix in draft_prefixes):
            return True
        if len(cleaned) < 160 or "### " not in cleaned:
            return True

    return False


def _format_inline_markdown_escaped(escaped_line: str) -> str:
    """Применить безопасное inline-форматирование к УЖЕ экранированной HTML-строке."""
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped_line)
    out = re.sub(r"__(.+?)__", r"<b>\1</b>", out)
    out = re.sub(
        r"`([^`]+?)`",
        r"<code style='background:#f1f3f5; padding:1px 4px; border-radius:3px;'>\1</code>",
        out,
    )
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", out)
    return out


def render_ai_markdown_to_html(text: str) -> str:
    """Преобразовать Markdown-ответ ИИ в чистый безопасный HTML без тегов <hr>."""
    cleaned = sanitize_ai_text(text)
    if not cleaned:
        return ""

    blocks: List[str] = []
    para_lines: List[str] = []
    list_type: Optional[str] = None  # "ul" или "ol"
    list_items: List[str] = []

    def _flush_para() -> None:
        if para_lines:
            joined = "<br>".join(para_lines)
            blocks.append(
                f"<p style='margin:4px 0 8px 0; line-height:1.45;'>{joined}</p>"
            )
            para_lines.clear()

    def _flush_list() -> None:
        nonlocal list_type
        if list_items and list_type:
            items_html = "".join(
                f"<li style='margin:2px 0; line-height:1.42;'>{item}</li>"
                for item in list_items
            )
            blocks.append(
                f"<{list_type} style='margin:4px 0 8px 18px; padding:0;'>{items_html}</{list_type}>"
            )
            list_items.clear()
            list_type = None

    for raw_line in cleaned.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            _flush_para()
            _flush_list()
            continue

        # Игнорируем markdown-разделители "---" / "***", чтобы не ломать split('<hr')
        if re.match(r"^[-*_]{3,}$", stripped):
            _flush_para()
            _flush_list()
            continue

        # Заголовки (# .. ####)
        heading_match = re.match(r"^#{1,4}\s+(.+)$", stripped)
        if heading_match:
            _flush_para()
            _flush_list()
            h_raw = heading_match.group(1).strip()
            h_escaped = _format_inline_markdown_escaped(html.escape(h_raw))
            blocks.append(
                f"<h4 style='margin:10px 0 4px 0; color:#1b4965; font-size:13.5px;'>{h_escaped}</h4>"
            )
            continue

        # Маркированный список (- пункт / * пункт / • пункт)
        ul_match = re.match(r"^[-*\u2022]\s+(.+)$", stripped)
        if ul_match:
            _flush_para()
            if list_type == "ol":
                _flush_list()
            list_type = "ul"
            item_escaped = _format_inline_markdown_escaped(html.escape(ul_match.group(1).strip()))
            list_items.append(item_escaped)
            continue

        # Нумерованный список (1. пункт / 1) пункт)
        ol_match = re.match(r"^\d+[.)]\s+(.+)$", stripped)
        if ol_match:
            _flush_para()
            if list_type == "ul":
                _flush_list()
            list_type = "ol"
            item_escaped = _format_inline_markdown_escaped(html.escape(ol_match.group(1).strip()))
            list_items.append(item_escaped)
            continue

        # Обычная строка абзаца (строго экранируем html.escape до inline-форматирования!)
        _flush_list()
        line_escaped = _format_inline_markdown_escaped(html.escape(stripped))
        para_lines.append(line_escaped)

    _flush_para()
    _flush_list()
    return "\n".join(blocks)


# =============================================================================
# 3. ПОСТРОИТЕЛИ PAYLOAD (СЕМЬЯ И ПАСЕКА)
# =============================================================================

def _extract_merged_info(aggregate_meta: Optional[dict]) -> Tuple[bool, int]:
    """Определить флаг объединённой пробы и число исходных файлов."""
    if not isinstance(aggregate_meta, dict):
        return False, 0

    explicit_cnt = _safe_int(aggregate_meta.get("merged_files_count"), 0)
    raw_paths = (
        aggregate_meta.get("source_paths")
        or aggregate_meta.get("source_files")
        or aggregate_meta.get("files")
        or aggregate_meta.get("paths")
        or []
    )
    file_cnt = len([p for p in raw_paths if p])
    if file_cnt == 0:
        wing_sources = aggregate_meta.get("wing_sources") or []
        unique_src = {str(src[0]) for src in wing_sources if src}
        file_cnt = len(unique_src)

    merged_files_count = max(explicit_cnt, file_cnt)
    is_merged = bool(aggregate_meta.get("is_merged", False)) or merged_files_count > 1
    return is_merged, merged_files_count


def _stats_to_dict(stats_obj: Any, digits: int = 3) -> Dict[str, float]:
    if stats_obj is None:
        return {"mean": 0.0, "std": 0.0, "cv": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(_safe_float(getattr(stats_obj, "mean", 0.0)), digits),
        "std": round(_safe_float(getattr(stats_obj, "std", 0.0)), digits),
        "cv": round(_safe_float(getattr(stats_obj, "cv", 0.0)), 1),
        "min": round(_safe_float(getattr(stats_obj, "min_val", 0.0)), digits),
        "max": round(_safe_float(getattr(stats_obj, "max_val", 0.0)), digits),
    }


def _collect_problem_wings_sample(
    res: Any,
    wings: Optional[List[Any]],
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """Собрать компактную выборку проблемных или выпадающих из породы крыльев."""
    out_numbers = set(getattr(res, "wings_out_of_eval_breed", None) or [])
    sample: List[Dict[str, Any]] = []

    if wings:
        active_idx = 0
        for idx, w in enumerate(wings):
            if not getattr(w, "is_enabled", True):
                continue
            wing_num = idx + 1
            active_idx += 1
            analysis = getattr(w, "analysis", None)
            is_valid = bool(getattr(analysis, "is_valid", False)) if analysis else False
            is_identified = bool(getattr(analysis, "is_identified", False)) if analysis else False
            is_out = wing_num in out_numbers
            if not is_valid or not is_identified or is_out:
                entry: Dict[str, Any] = {"wing_num": wing_num}
                if not is_valid:
                    entry["status"] = "invalid"
                    entry["reason"] = str(getattr(analysis, "invalid_reason", "") or "некорректные точки")
                else:
                    entry["status"] = "not_identified" if not is_identified else "out_of_target_breed"
                    entry["ci"] = round(_safe_float(getattr(analysis, "CI", 0.0)), 3)
                    entry["dsa"] = round(_safe_float(getattr(analysis, "DsA", 0.0)), 2)
                    entry["hi"] = round(_safe_float(getattr(analysis, "HI", 0.0)), 3)
                    breeds = list(getattr(analysis, "breeds", None) or [])
                    if breeds:
                        entry["breeds"] = breeds
                sample.append(entry)
                if len(sample) >= limit:
                    break
        return sample

    # Если список wings не передан, даём хотя бы номера выпадающих крыльев
    for wing_num in sorted(out_numbers)[:limit]:
        sample.append({"wing_num": int(wing_num), "status": "out_of_target_breed"})
    return sample


def _valid_dsa_values(res: Any) -> List[float]:
    values = getattr(getattr(res, "dsa", None), "values", ())
    return [v for v in values if v is not None and math.isfinite(v)] if values is not None else []


def _dsa_counts(values: List[float], eval_breed: Optional[str]) -> dict:
    from .constants import BREEDS

    bounds = BREEDS.get(eval_breed, {}).get("DsA")
    return {
        "dsa_strict_neg_count": sum(1 for v in values if v < -1e-9),
        "dsa_strict_zero_count": sum(1 for v in values if abs(v) <= 1e-9),
        "dsa_strict_pos_count": sum(1 for v in values if v > 1e-9),
        "dsa_in_breed_standard_count": sum(1 for v in values if bounds[0] <= v <= bounds[1]) if bounds else 0,
    }


def _sample_diagnostics(res: Any, comb_age: str = "") -> dict:
    return {
        "kausche_outliers": getattr(res, "kausche_outliers", None),
        "kausche_mean_deg": getattr(res, "kausche_mean_deg", None),
        "bimodality": getattr(res, "bimodality", None) or {},
        "comb_age": str(comb_age or getattr(res, "comb_age", "") or ""),
        "wing_span_mm_mean": getattr(res, "wing_span_mm_mean", None),
        "wing_size_warning": getattr(res, "wing_size_warning", "") or "",
        "breed_biology": getattr(res, "breed_biology", None) or {},
    }


def build_colony_ai_payload(
    res: Any,
    wings: Optional[List[Any]] = None,
    sample_name: str = "",
    mating_mode: str = "purebred",
    aggregate_meta: Optional[dict] = None,
    tergite_color: str = "",
    comb_age: str = "",
) -> dict:
    """Сформировать полный и точный JSON-payload морфометрии одной семьи для ИИ."""
    wings_total = _safe_int(getattr(res, "total", 0))
    wings_valid = _safe_int(getattr(res, "assessment_count", getattr(res, "valid_count", 0)))
    wings_disabled = _safe_int(getattr(res, "disabled_wings_count", 0))
    not_identified = _safe_int(getattr(res, "not_identified", 0))
    not_identified_pct = round(_safe_float(getattr(res, "not_id_pct", 0.0)), 1)

    eval_breed = getattr(res, "eval_breed", None) or "-"
    dominant_breed = getattr(res, "dominant_breed", None) or "-"

    breed_match_pct = round(_safe_float(getattr(res, "breed_match_pct", 0.0)), 1)
    breed_score = _safe_int(getattr(res, "breed_score", 0))
    total_score = _safe_int(getattr(res, "total_score", 0))
    max_possible_score = _safe_int(getattr(res, "max_possible_score", 18), 18)
    penalty_not_id = _safe_int(getattr(res, "penalty_not_id", 0))

    raw_ruttner = getattr(res, "ruttner", None) or {}
    minus = _safe_int(raw_ruttner.get("minus", 0))
    zero = _safe_int(raw_ruttner.get("zero", 0))
    plus = _safe_int(raw_ruttner.get("plus", 0))
    ruttner_total = minus + zero + plus
    dsa_values_valid = _valid_dsa_values(res)
    ruttner = {
        "minus": minus,
        "zero_band": "околонулевая зона Руттнера (-0.5°..+0.5°), не точный 0°",
        "zero": zero,
        "plus": plus,
        "total": ruttner_total,
        "dsa_total_valid": len(dsa_values_valid),
        "pct_minus": round(_safe_float(raw_ruttner.get("pct_minus", 0.0)), 1),
        "pct_zero": round(100.0 * zero / ruttner_total, 1) if ruttner_total else 0.0,
        "pct_plus": round(_safe_float(raw_ruttner.get("pct_plus", 0.0)), 1),
    }

    raw_counts = getattr(res, "breed_counts", None) or {}
    breed_counts = dict(
        sorted(
            ((str(k), _safe_int(v)) for k, v in raw_counts.items() if _safe_int(v) > 0),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    raw_probs = getattr(res, "breed_probabilities", None) or {}
    breed_probs = dict(
        sorted(
            (
                (str(k), round(_safe_float(v) * 100.0, 1))
                for k, v in raw_probs.items()
                if _safe_float(v) > 0.0
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    ci_dict = _stats_to_dict(getattr(res, "ci", None), digits=3)
    ci_dict["score"] = _safe_int(getattr(res, "ci_score", 0))
    dsa_dict = _stats_to_dict(getattr(res, "dsa", None), digits=2)
    dsa_dict["integrity"] = str(getattr(res, "dsa_integrity", "") or "")
    hi_dict = _stats_to_dict(getattr(res, "hi", None), digits=3)
    hi_dict["score"] = _safe_int(getattr(res, "hi_score", 0))

    is_merged, merged_files_count = _extract_merged_info(aggregate_meta)
    breed_score_mode = str(getattr(res, "breed_score_mode", "excel_strict") or "excel_strict")
    note_90_rule = bool(
        breed_score_mode == "excel_strict"
        and 90.0 <= breed_match_pct < 100.0
        and breed_score == 4
    )
    eff_tergite = str(tergite_color or "").strip()
    if not eff_tergite and isinstance(aggregate_meta, dict):
        eff_tergite = str(aggregate_meta.get("tergite_color") or "").strip()
    raw_parts = getattr(res, "breed_prob_parts", None) or {}
    breed_prob_parts = {}
    if raw_parts:
        breed_prob_parts = {
            "ci_pct": round(_safe_float(raw_parts.get("ci", 0.0)) * 100.0, 1),
            "dsa_pct": round(_safe_float(raw_parts.get("dsa", 0.0)) * 100.0, 1),
            "hi_pct": round(_safe_float(raw_parts.get("hi", 0.0)) * 100.0, 1),
        }

    return {
        "kind": "colony",
        **_sample_diagnostics(
            res,
            comb_age or getattr(wings, "comb_age", "")
            or (aggregate_meta.get("comb_age", "") if isinstance(aggregate_meta, dict) else ""),
        ),
        "sample_name": str(sample_name or "").strip(),
        "tergite_color": eff_tergite,
        "wings_total": wings_total,
        "wings_valid": wings_valid,
        "wings_disabled": wings_disabled,
        "not_identified": not_identified,
        "not_identified_pct": not_identified_pct,
        "target_breed": str(eval_breed),
        "target_breed_ru": str(getattr(res, "eval_breed_ru", "") or _format_breed_ru(eval_breed)),
        "dominant_breed": str(dominant_breed),
        "dominant_breed_ru": str(getattr(res, "dominant_breed_ru", "") or _format_breed_ru(dominant_breed)),
        "mating_mode": str(mating_mode or "purebred"),
        "breed_score_mode": breed_score_mode,
        "total_score": total_score,
        "max_possible_score": max_possible_score,
        "penalty_not_id": penalty_not_id,
        "breed_match_pct": breed_match_pct,
        "breed_prob_parts": breed_prob_parts,
        "breed_score": breed_score,
        "verdict_title": sanitize_ai_text(str(getattr(res, "verdict_title", "") or "")),
        "ci": ci_dict,
        "alpatov_pct": round(_safe_float(getattr(res, "alpatov_pct", 0.0)), 1),
        "dsa": dsa_dict,
        "ruttner": ruttner,
        **_dsa_counts(dsa_values_valid, eval_breed),
        "hi": hi_dict,
        "ci_integrity": str(getattr(res, "ci_integrity", "") or ""),
        "hi_integrity": str(getattr(res, "hi_integrity", "") or ""),
        "ci_hyb": {
            "label": str(getattr(res, "ci_hybrid", "") or ""),
            "score": _safe_int(getattr(res, "ci_hyb_score", 0)),
        },
        "dsa_hyb": {
            "label": str(getattr(res, "dsa_hybrid", "") or ""),
            "score": _safe_int(getattr(res, "dsa_hyb_score", 0)),
        },
        "hi_hyb": {
            "label": str(getattr(res, "hi_hybrid", "") or ""),
            "score": _safe_int(getattr(res, "hi_hyb_score", 0)),
        },
        "breed_counts": breed_counts,
        "breed_probs": breed_probs,
        "problem_wings_sample": _collect_problem_wings_sample(res, getattr(wings, "wings", wings), limit=10),
        "note_90_rule": note_90_rule,
        "is_merged": is_merged,
        "merged_files_count": merged_files_count,
    }


def build_apiary_ai_payload(
    summaries: List[dict],
    shape_issues: Optional[List[str]] = None,
) -> dict:
    """Сформировать сводный JSON-payload по всей пасеке для ИИ."""
    clean_items: List[Dict[str, Any]] = []
    breeds_distribution: Dict[str, int] = {}
    suitability = {
        "elite_17_18": 0,
        "reproducer_15_16": 0,
        "selection_10_14": 0,
        "commercial_5_9": 0,
        "unsuitable_lt_5": 0,
        "incomplete": 0,
        "preliminary": 0,
    }
    collected_issues: List[str] = []
    seen_issues = set()

    for raw in summaries or []:
        if not isinstance(raw, dict):
            continue
        name = sanitize_ai_text(str(raw.get("name") or "Семья"))
        breed_ru = sanitize_ai_text(
            str(raw.get("breed_ru") or raw.get("eval_breed_ru") or _format_breed_ru(raw.get("breed")))
        )
        score = _safe_int(raw.get("score", raw.get("total_score", 0)))
        max_score = _safe_int(raw.get("max_score", raw.get("max_possible_score", 18)), 18)
        match_pct = round(_safe_float(raw.get("match_pct", raw.get("breed_match_pct", 0.0))), 1)
        id_pct = round(_safe_float(raw.get("id_pct", raw.get("id_wings_pct", 0.0))), 1)
        wings_cnt = _safe_int(
            raw.get("assessment_count", raw.get("wings", raw.get("valid_count", raw.get("total", raw.get("wings_total", 0)))))
        )
        issues = [sanitize_ai_text(str(it)) for it in (raw.get("issues") or []) if str(it).strip()]

        item = {
            "name": name,
            "breed_ru": breed_ru,
            "score": score,
            "max_score": max_score,
            "match_pct": match_pct,
            "id_pct": id_pct,
            "wings": wings_cnt,
            "preliminary": wings_cnt < MIN_ADVICE_WINGS,
            "ci": round(_safe_float(raw.get("ci", raw.get("mean_ci", 0.0))), 3),
            "dsa": round(_safe_float(raw.get("dsa", raw.get("mean_dsa", 0.0))), 2),
            "hi": round(_safe_float(raw.get("hi", raw.get("mean_hi", 0.0))), 3),
            "verdict": sanitize_ai_text(str(raw.get("verdict", raw.get("verdict_title", "")) or "")),
            "verdict_level": str(raw.get("verdict_level", "")),
            "issues": issues,
            "is_bimodal": raw.get("is_bimodal") is True,
        }
        clean_items.append(item)

        if wings_cnt < MIN_FAMILY_WINGS:
            suitability["incomplete"] += 1
        elif wings_cnt < MIN_ADVICE_WINGS:
            suitability["preliminary"] += 1
        elif score >= 17:
            suitability["elite_17_18"] += 1
        elif score >= 15:
            suitability["reproducer_15_16"] += 1
        elif score >= 10:
            suitability["selection_10_14"] += 1
        elif score >= 5:
            suitability["commercial_5_9"] += 1
        else:
            suitability["unsuitable_lt_5"] += 1
        if wings_cnt >= MIN_FAMILY_WINGS:
            breeds_distribution[breed_ru] = breeds_distribution.get(breed_ru, 0) + 1

        if issues:
            line = f"{name} ({breed_ru}): {', '.join(issues)}"
            if line not in seen_issues:
                seen_issues.add(line)
                collected_issues.append(line)

    for raw_issue in shape_issues or []:
        issue_text = sanitize_ai_text(str(raw_issue or ""))
        if issue_text and issue_text not in seen_issues:
            seen_issues.add(issue_text)
            collected_issues.append(issue_text)

    if not clean_items:
        return {
            "colonies_count": 0,
            "total_wings": 0,
            "breeds_distribution": {},
            "suitability_distribution": suitability,
            "score_stats": {"avg": 0.0, "min": 0, "max": 0},
            "match_pct_stats": {"avg": 0.0, "min": 0.0, "max": 0.0},
            "id_pct_stats": {"avg": 0.0, "min": 0.0, "max": 0.0},
            "top_best": [],
            "worst_colonies": [],
            "shape_issues": collected_issues[:20],
        }

    sorted_desc = sorted(
        (it for it in clean_items if it["wings"] >= MIN_FAMILY_WINGS),
        key=lambda x: (x["score"], x["match_pct"], x["id_pct"]),
        reverse=True,
    )
    sorted_asc = list(reversed(sorted_desc))

    scores = [it["score"] for it in sorted_desc] or [0]
    matches = [it["match_pct"] for it in sorted_desc] or [0.0]
    id_pcts = [it["id_pct"] for it in sorted_desc] or [0.0]
    total_wings = sum(it["wings"] for it in clean_items)
    small_samples = [
        {"name": it["name"], "wings": it["wings"]}
        for it in clean_items
        if it["wings"] < MIN_ADVICE_WINGS
    ]

    return {
        "colonies_count": len(clean_items),
        "total_wings": total_wings,
        "breeds_distribution": dict(
            sorted(breeds_distribution.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "suitability_distribution": suitability,
        "score_stats": {
            "avg": round(sum(scores) / len(scores), 1),
            "min": min(scores),
            "max": max(scores),
        },
        "match_pct_stats": {
            "avg": round(sum(matches) / len(matches), 1),
            "min": round(min(matches), 1),
            "max": round(max(matches), 1),
        },
        "id_pct_stats": {
            "avg": round(sum(id_pcts) / len(id_pcts), 1),
            "min": round(min(id_pcts), 1),
            "max": round(max(id_pcts), 1),
        },
        "top_best": [it for it in sorted_desc if it["score"] >= 12 and it["verdict_level"] != "bad"][:5],
        "worst_colonies": [it for it in sorted_asc if it["score"] < 10][:5],
        "shape_issues": collected_issues[:20],
        "small_samples": small_samples[:10],
    }


# =============================================================================
# 4. КЭШ И FAILOVER-ЗАПРОС К ИИ
# =============================================================================

def _disk_cache_path() -> Optional[Path]:
    try:
        return Path.home() / ".neurowings_ai_cache.json"
    except (OSError, RuntimeError):
        return None


def _load_cache_locked() -> None:
    global _AI_CACHE_PATH, _AI_CACHE_CLEARED
    path = _disk_cache_path()
    if path != _AI_CACHE_PATH:
        _AI_RESPONSE_CACHE.clear()
        _AI_CACHE_PATH = path
        _AI_CACHE_CLEARED = False
    if path is None or _AI_RESPONSE_CACHE or _AI_CACHE_CLEARED:
        return
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return
    if not isinstance(document, dict) or document.get("schema") != 1:
        return
    pairs = document.get("items")
    if not isinstance(pairs, list):
        return
    for pair in pairs[-_AI_CACHE_MAX_SIZE:]:
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        key, value = pair
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key) or not isinstance(value, dict):
            continue
        text, model = value.get("text"), value.get("model_used")
        if isinstance(text, str) and text and isinstance(model, str):
            _AI_RESPONSE_CACHE[key] = {
                "text": _scrub_secret(text),
                "model_used": _scrub_secret(model),
                "timestamp": _safe_float(value.get("timestamp")),
            }


def _save_cache_locked() -> None:
    global _AI_CACHE_CLEARED
    path = _AI_CACHE_PATH
    if path is None:
        return
    items = [[key, {k: value[k] for k in ("text", "model_used", "timestamp")}]
             for key, value in _AI_RESPONSE_CACHE.items()]
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".neurowings_ai_", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump({"schema": 1, "items": items}, stream, ensure_ascii=False)
        os.replace(temp_path, path)
        _AI_CACHE_CLEARED = False
    except OSError:
        pass
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def clear_ai_cache(clear_disk: bool = True) -> None:
    """Удалить ответы из памяти и, если разрешено, с диска."""
    global _AI_CACHE_PATH, _AI_CACHE_CLEARED
    with _AI_CACHE_LOCK:
        _AI_RESPONSE_CACHE.clear()
        if not clear_disk or os.environ.get("NEUROWINGS_PRESERVE_USER_AI_CACHE") == "1":
            return
        _AI_CACHE_PATH = _disk_cache_path()
        if _AI_CACHE_PATH is not None:
            try:
                _AI_CACHE_PATH.unlink(missing_ok=True)
            except OSError:
                # Даже при запрете записи старые ответы не должны вернуться в память.
                _AI_CACHE_CLEARED = True
                _save_cache_locked()


def _make_cache_key(
    kind: str,
    base_url: str,
    primary_model: str,
    fallback_model: str,
    payload: dict,
) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    raw = f"{kind}|{base_url}|{primary_model}|{fallback_model}|{canonical}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(cache_key: str, base_url: str = "", fallback_model: str = "") -> Optional[Dict[str, Any]]:
    with _AI_CACHE_LOCK:
        _load_cache_locked()
        item = _AI_RESPONSE_CACHE.get(cache_key)
        if item is None:
            return None
        if next(reversed(_AI_RESPONSE_CACHE)) != cache_key:
            _AI_RESPONSE_CACHE.move_to_end(cache_key)
            _save_cache_locked()
        return {
            "ok": True, "offline": False, "from_cache": True, "error_ru": "",
            "text": item["text"], "model_used": item["model_used"],
            "provider_used": item.get("provider_used", urlparse(base_url).hostname or ""),
            "used_fallback": item.get("used_fallback", item["model_used"] == fallback_model),
        }


def _cache_put(cache_key: str, result: Dict[str, Any]) -> None:
    stored = dict(result)
    stored["timestamp"] = time.time()
    with _AI_CACHE_LOCK:
        _load_cache_locked()
        _AI_RESPONSE_CACHE[cache_key] = stored
        _AI_RESPONSE_CACHE.move_to_end(cache_key)
        while len(_AI_RESPONSE_CACHE) > _AI_CACHE_MAX_SIZE:
            _AI_RESPONSE_CACHE.popitem(last=False)
        _save_cache_locked()


def _extract_message_text(choice: Any) -> str:
    if not isinstance(choice, dict):
        return ""
    msg = choice.get("message") or {}
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return ""


def _compact_payload_for_prompt(payload: dict, kind: str) -> dict:
    """Убрать нулевой шум перед отправкой в ИИ, чтобы флагман отвечал быстрее без потери фактов."""
    if not isinstance(payload, dict):
        return {}
    if kind == "apiary":
        # Численный рейтинг доступен с 15 крыльев. Для советов берём только полные пробы.
        out = dict(payload)
        for key in ("top_best", "worst_colonies"):
            if key in out:
                out[key] = [it for it in out[key] if _safe_int(it.get("wings")) >= MIN_ADVICE_WINGS]
        return out
    # Копируем в том числе нулевые счётчики DsA и пояснение ruttner.zero_band.
    out = dict(payload)
    if isinstance(out.get("breed_counts"), dict):
        out["breed_counts"] = {k: v for k, v in out["breed_counts"].items() if v}
    if isinstance(out.get("breed_probs"), dict):
        out["breed_probs"] = {k: v for k, v in out["breed_probs"].items() if v and float(v) >= 0.5}
    if isinstance(out.get("problem_wings_sample"), list):
        out["problem_wings_sample"] = out["problem_wings_sample"][:5]
    for field in ("kausche_mean_deg", "kausche_outliers", "bimodality", "comb_age",
                  "wing_span_mm_mean", "wing_size_warning", "breed_biology"):
        if out.get(field) in (None, "", {}):
            out.pop(field, None)
    return out


def _build_user_prompt(payload: dict, kind: str) -> str:
    compact = _compact_payload_for_prompt(payload or {}, kind)
    data_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"), default=str)
    if kind == "apiary":
        return (
            "Разбери сводные данные морфометрии крыльев по пасеке простым понятным "
            "русским языком строго по структуре из 5 разделов:\n"
            + data_json
        )
    return (
        "Разбери результаты морфометрии крыльев этой пчелосемьи простым понятным "
        "русским языком строго по структуре из 5 разделов. Если в данных есть угол Кауше, "
        "размер крыла, возраст сота или предупреждение о качестве, объясни, что стоит перепроверить. "
        "Только при bimodality.is_bimodal=true предложи проверить состав пробы и облёт матки. Участие посторонних "
        "трутней на облетнике по одним крыльям подтвердить нельзя. Для Карники учитывай ориентир "
        "16-17 классов только при наличии данных о числе классов. Зимовку и медоносы опиши "
        "по справке о породе из данных.\n"
        + data_json
    )


def _http_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
    force_refresh: bool = False,
) -> Tuple[str, str, str]:
    """Выполнить один OpenAI-совместимый POST /chat/completions через urllib + certifi."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    body_bytes = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        },
        ensure_ascii=False,
    ).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _AI_USER_AGENT,
        "X-Max-Wait-Sec": str(max(5, int(round(timeout)))),
    }
    if force_refresh:
        headers["X-No-Cache"] = "true"

    req = Request(endpoint, data=body_bytes, headers=headers, method="POST")
    ssl_ctx = _build_ssl_context()
    # Даём сокету небольшой запас сверх X-Max-Wait-Sec, чтобы не обрывать ответ на последней доле секунды
    socket_timeout = max(5.0, float(timeout) + 4.0)

    with urlopen(req, timeout=socket_timeout, context=ssl_ctx) as resp:
        raw_body = resp.read().decode("utf-8", errors="replace")
        router_provider = str(resp.headers.get("X-Router-Provider") or "").strip()
        router_model = str(resp.headers.get("X-Router-Model") or "").strip()

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Сервис ИИ вернул некорректный JSON") from exc

    choices = parsed.get("choices") if isinstance(parsed, dict) else None
    if not isinstance(choices, list) or not choices:
        raise _LowQualityResponseError("Сервис ИИ вернул пустой список вариантов ответа")

    first = choices[0]
    finish_reason = str(first.get("finish_reason") or "").strip().lower() if isinstance(first, dict) else ""
    raw_text = _extract_message_text(first)
    clean_text = sanitize_ai_text(raw_text)

    if _is_low_quality_or_truncated_draft(clean_text, finish_reason=finish_reason):
        raise _LowQualityResponseError("Ответ модели оказался пустым, обрезанным или с черновиком рассуждений")

    model_used = router_model or str(parsed.get("model") or model).strip() or model
    provider_used = router_provider or (urlparse(base_url).hostname or "")
    return clean_text, model_used, provider_used


def _friendly_error_ru(exc: Exception) -> str:
    """Перевести техническую сетевую/HTTP-ошибку в короткое понятное русское сообщение."""
    if isinstance(exc, HTTPError):
        code = getattr(exc, "code", 0)
        if code in (401, 403):
            return "Доступ к ИИ-сервису отклонён (проверьте API-ключ в настройках)."
        if code == 429:
            return "Сервис ИИ сейчас перегружен запросами. Попробуйте повторить через минуту."
        if code in (500, 502, 503, 504):
            return "Сервис ИИ временно недоступен. Попробуйте обновить чуть позже."
        return f"Сервис ИИ вернул ошибку (код {code}). Попробуйте повторить запрос позже."

    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "Сервис ИИ не успел ответить вовремя (таймаут). Попробуйте повторить запрос."

    if isinstance(exc, URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason).lower():
            return "Сервис ИИ не успел ответить вовремя (таймаут). Попробуйте повторить запрос."
        return "Не удалось связаться с сервером ИИ. Проверьте интернет-соединение."

    if isinstance(exc, _ColonyFactsResponseError):
        return "Ответ ИИ расходится с промерами крыльев. Показан встроенный разбор по вашим данным."

    if isinstance(exc, _LowQualityResponseError):
        return "Не удалось получить полноценный ответ от ИИ-моделей. Попробуйте обновить чуть позже."

    msg_low = str(exc).lower()
    if "timed out" in msg_low or "timeout" in msg_low:
        return "Сервис ИИ не успел ответить вовремя (таймаут). Попробуйте повторить запрос."
    return "Не удалось получить ИИ-расшифровку. Встроенный офлайн-разбор уже готов ниже."


def _validate_colony_ai_response(text: str, payload: dict) -> None:
    if not isinstance(payload, dict) or payload.get("kind") != "colony":
        return
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        return

    zero_count = None
    if data.get("target_breed", data.get("eval_breed")) == "Mellifera" and data.get("dsa_strict_pos_count") == 0:
        zero_count = data.get("dsa_strict_zero_count", 0)
    bimodality = data.get("bimodality")
    no_peaks = isinstance(bimodality, dict) and bimodality.get("is_bimodal") is False
    if zero_count is None and not no_peaks:
        return

    peak_phrases = r"два\s+горба|провал\s+в\s+середине"
    phrases = rf"\b(?:нулевых\s+значений|{peak_phrases})\b"
    absence = (
        r"нет\b|отсутству\w*|не\s+(?:видн\w*|было|выявлен\w*|найден\w*|"
        r"наблюда\w*|обнаружен\w*|подтвержд[ае]\w*|зафиксирован\w*)"
    )
    plain_text = re.sub(r'[*_`«»"„“”]', "", text.casefold())
    for clause in re.split(r"[;\n]|(?<=[.!?])\s+", plain_text):
        for match in re.finditer(phrases, clause):
            before, after = clause[:match.start()], clause[match.end():]
            if re.search(
                rf"\b(?:{absence}|без|ни одного|отсутствие|около|вблизи|в зоне)"
                r"\s+(?:(?:строго|точно|точных)\s+)?$",
                before,
            ) or re.match(rf"\s*(?:[:=-]\s*|и (?:{peak_phrases})\s+)?(?:{absence})\b", after):
                continue
            if match.group().startswith("нулевых"):
                count = re.search(r"\b(\d+)\s*$", before) or re.match(r"\s*[:=-]\s*(\d+)\b", after)
                contradiction = int(count[1]) != zero_count if count else zero_count == 0
                if zero_count is not None and contradiction:
                    raise _ColonyFactsResponseError("Число нулевых значений DsA расходится с промерами")
            elif no_peaks:
                raise _ColonyFactsResponseError("В ответе указаны два пика без подтверждения в промерах")


def request_ai_interpretation(
    payload: dict,
    kind: str = "colony",
    *,
    api_key: str = "",
    base_url: str = DEFAULT_AI_BASE_URL,
    primary_model: str = DEFAULT_AI_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_AI_FALLBACK_MODEL,
    custom_client: Any = None,
    force_refresh: bool = False,
    timeout_primary: float = 28.0,
    timeout_fallback: float = 22.0,
    enforce_quota: bool = False,
) -> dict:
    """Запросить ИИ-расшифровку с кэшированием и автоматическим failover на резервную модель."""
    license_manager = LicenseManager() if enforce_quota else None

    def quota_error(message):
        return {
            "ok": False,
            "text": "",
            "model_used": "",
            "provider_used": "",
            "used_fallback": False,
            "from_cache": False,
            "offline": False,
            "error_ru": message,
        }

    def complete_model_response(result, cache_key=None):
        if license_manager is not None:
            if not result["text"]:
                return quota_error("Модель ИИ вернула пустой ответ.")
            consumed, _, _ = license_manager.consume_ai_quota(1)
            if not consumed:
                return quota_error("Не удалось учесть запрос ИИ. Проверьте остаток лимита и доступ к папке настроек.")
        if cache_key is not None:
            _cache_put(cache_key, result)
        return result

    if license_manager is not None:
        allowed, _, _, message = license_manager.check_ai_quota()
        if not allowed:
            return quota_error(message)

    norm_kind = "apiary" if str(kind or "").strip().lower() == "apiary" else "colony"
    system_prompt = SYSTEM_PROMPT_APIARY if norm_kind == "apiary" else SYSTEM_PROMPT_COLONY
    user_prompt = _build_user_prompt(payload or {}, norm_kind)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    eff_primary = (primary_model or DEFAULT_AI_PRIMARY_MODEL).strip()
    eff_fallback = (fallback_model or "").strip()

    # Ветка совместимости для тестовых моков (например test_async_interpretation_stub):
    # если передан реальный api_key, всегда используем полный HTTP-контур с кэшем и failover на резерв
    if custom_client is not None and not (api_key or "").strip():
        try:
            client = (
                custom_client.with_options(timeout=20, max_retries=0)
                if hasattr(custom_client, "with_options")
                else custom_client
            )
            response = client.chat.completions.create(
                model=eff_primary,
                messages=messages,
                max_tokens=2400,
                temperature=0.35,
            )
            content = ""
            if response is not None and getattr(response, "choices", None):
                msg_obj = getattr(response.choices[0], "message", None)
                content = getattr(msg_obj, "content", "") or ""
            clean_text = sanitize_ai_text(str(content))
            _validate_colony_ai_response(clean_text, payload)
            return complete_model_response({
                "ok": True,
                "text": clean_text,
                "model_used": eff_primary,
                "provider_used": "custom_client",
                "used_fallback": False,
                "from_cache": False,
                "offline": False,
                "error_ru": "",
            })
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "model_used": "",
                "provider_used": "custom_client",
                "used_fallback": False,
                "from_cache": False,
                "offline": False,
                "error_ru": (
                    _friendly_error_ru(exc) if isinstance(exc, _ColonyFactsResponseError)
                    else f"Ошибка запроса: {_scrub_secret(str(exc), api_key)}"
                ),
            }

    eff_key = (api_key or "").strip()
    eff_base_url = (base_url or DEFAULT_AI_BASE_URL).strip().rstrip("/")
    if not eff_key:
        return {
            "ok": False,
            "text": "",
            "model_used": "",
            "provider_used": "",
            "used_fallback": False,
            "from_cache": False,
            "offline": False,
            "error_ru": "Не настроен API-ключ для ИИ-расшифровки.",
        }

    cache_key = _make_cache_key(norm_kind, eff_base_url, eff_primary, eff_fallback, payload or {})
    if not force_refresh:
        cached = _cache_get(cache_key, eff_base_url, eff_fallback if eff_fallback != eff_primary else "")
        if cached is not None:
            try:
                _validate_colony_ai_response(cached["text"], payload)
            except _ColonyFactsResponseError:
                pass
            else:
                return cached

    if not has_internet_connection(eff_base_url, timeout=2.0):
        return {
            "ok": False,
            "text": "",
            "model_used": "",
            "provider_used": "",
            "used_fallback": False,
            "from_cache": False,
            "offline": True,
            "error_ru": "Нет подключения к интернету",
        }

    last_exc: Optional[Exception] = None

    # Попытка 1: Флагманская модель (запас max_tokens=7500 для reasoning-флагманов)
    try:
        text, model_used, provider_used = _http_chat_completion(
            base_url=eff_base_url,
            api_key=eff_key,
            model=eff_primary,
            messages=messages,
            max_tokens=7500,
            temperature=0.35,
            timeout=timeout_primary,
            force_refresh=force_refresh,
        )
        _validate_colony_ai_response(text, payload)
        result = {
            "ok": True,
            "text": _scrub_secret(text, eff_key),
            "model_used": _scrub_secret(model_used, eff_key),
            "provider_used": _scrub_secret(provider_used, eff_key),
            "used_fallback": False,
            "from_cache": False,
            "offline": False,
            "error_ru": "",
        }
        return complete_model_response(result, cache_key)
    except Exception as exc:
        last_exc = exc

    # Попытка 2: Резервная модель другого семейства/провайдера
    if eff_fallback and eff_fallback != eff_primary:
        try:
            text, model_used, provider_used = _http_chat_completion(
                base_url=eff_base_url,
                api_key=eff_key,
                model=eff_fallback,
                messages=messages,
                max_tokens=4500,
                temperature=0.35,
                timeout=timeout_fallback,
                force_refresh=force_refresh,
            )
            _validate_colony_ai_response(text, payload)
            result = {
                "ok": True,
                "text": _scrub_secret(text, eff_key),
                "model_used": _scrub_secret(model_used, eff_key),
                "provider_used": _scrub_secret(provider_used, eff_key),
                "used_fallback": True,
                "from_cache": False,
                "offline": False,
                "error_ru": "",
            }
            return complete_model_response(result, cache_key)
        except Exception as exc:
            last_exc = exc

    error_ru = _friendly_error_ru(last_exc) if last_exc is not None else "Не удалось получить ответ ИИ."
    return {
        "ok": False,
        "text": "",
        "model_used": "",
        "provider_used": "",
        "used_fallback": False,
        "from_cache": False,
        "offline": False,
        "error_ru": error_ru,
    }


# =============================================================================
# 5. СИЛЬНАЯ ВСТРОЕННАЯ ОФЛАЙН-РАСШИФРОВКА ПРОСТЫМ ЧЕЛОВЕЧЕСКИМ ЯЗЫКОМ
# =============================================================================

def _describe_ci_plain(ci_mean: float) -> str:
    if ci_mean <= 0:
        return "нет данных"
    if ci_mean < 1.95:
        return "низкий показатель, характерен для Среднерусской пчелы"
    if ci_mean <= 2.16:
        return "верхняя граница Среднерусской или зона Кавказской пчелы"
    if ci_mean <= 2.55:
        return "средне-высокий показатель, типичен для Карники, Карпатки, Итальянки или Кавказской"
    return "высокий показатель, характерен для Карники, Карпатки и Итальянки"


def _describe_dsa_plain(dsa_mean: float) -> str:
    if dsa_mean < -1.0:
        return "устойчивый минус - компас чётко смотрит на север (Среднерусская порода)"
    if dsa_mean <= 0.8:
        return "средний угол близок к нулю. Для оценки породы учитывают также CI и HI"
    if dsa_mean <= 3.0:
        return "умеренный плюс - южное направление (Карника, Итальянка, Карпатка или Степная)"
    return "уверенный плюс - ярко выраженная южная группа (Карника, Карпатка, Итальянка)"


def _describe_hi_plain(hi_mean: float) -> str:
    if hi_mean <= 0:
        return "нет данных"
    if hi_mean < 0.900:
        return "ниже порога 0.923 - характерно для Среднерусской или Кавказской пчелы"
    if hi_mean < 0.923:
        return "чуть ниже контрольного порога 0.923 - пограничная зона, возможен след северных/кавказских кровей"
    return "выше порога 0.923 - контрольный замок подтверждает южную группу (Карника / Итальянка)"


def _sample_notes_html(res: Any, comb_age: str) -> str:
    diagnostics = _sample_diagnostics(res, comb_age)
    notes = []
    angle = _safe_float(diagnostics["kausche_mean_deg"], math.nan)
    if math.isfinite(angle) and angle > 0:
        notes.append(f"Средний угол Кауше между жилками крыла {angle:.1f}°.")
    outliers = diagnostics["kausche_outliers"]
    count = len(outliers) if isinstance(outliers, (list, tuple)) else _safe_int(outliers)
    if count:
        numbers = ""
        if isinstance(outliers, (list, tuple)):
            numbers = " (№ " + ", ".join(map(str, outliers)) + ")"
        notes.append(f"Угол Кауше выходит за обычные границы у {count} кр.{numbers}. "
                     "Проверьте на скане, верно ли отмечены жилки этих крыльев.")
    peaks = diagnostics["bimodality"]
    if isinstance(peaks, dict):
        summary = peaks.get("summary_ru")
        if summary:
            notes.append(str(summary))
        if peaks.get("is_bimodal") is True:
            notes.append("На графике два пика. Проверьте, все ли крылья взяты из одной семьи. "
                         "Уточните, могли ли чужие трутни попасть на облетник.")
        if peaks and getattr(res, "eval_breed", None) == "Carnica":
            notes.append("Для Карники ориентир по разбросу промеров составляет 16-17 классов.")
    if diagnostics["comb_age"] == "dark":
        notes.append("В старом тёмном соте ячейки мельче. Если крылья оказались мелкими, "
                     "сравните их с пробой пчёл, выведенных на светлом соте.")
    span = _safe_float(diagnostics["wing_span_mm_mean"])
    if span > 0:
        notes.append(f"Средний размер крыла {span:.2f} мм.")
    warning = diagnostics["wing_size_warning"]
    if warning:
        notes.append(str(warning) if isinstance(warning, str) else "Проверьте размер крыла и масштаб скана.")
    sections = []
    if notes:
        sections.append("<h4>Качество пробы</h4><ul>" + "".join(
            f"<li>{html.escape(sanitize_ai_text(note))}</li>" for note in notes
        ) + "</ul>")
    biology = diagnostics["breed_biology"]
    if isinstance(biology, dict):
        rows = [
            f"<li>{label}: {html.escape(sanitize_ai_text(str(biology[key])))}</li>"
            for key, label in (("winter_temp", "Температура в зимовнике"),
                               ("forage_pollination", "Медоносы и опыление"),
                               ("management_tip", "Совет для пасеки"))
            if biology.get(key)
        ]
        if rows:
            sections.append("<h4>Ориентиры для этой породы</h4><ul>" + "".join(rows) + "</ul>")
    return "".join(sections)


def build_offline_human_explanation(
    res: Any,
    wings: Optional[List[Any]] = None,
    mating_mode: str = "purebred",
    tergite_color: str = "",
) -> str:
    """Собрать понятную офлайн-расшифровку простым разговорным русским языком (HTML без <hr>)."""
    if res is None or _safe_int(getattr(res, "total", 0)) == 0 or _safe_int(getattr(res, "assessment_count", getattr(res, "valid_count", 0))) == 0:
        return (
            "<div style='background:#f8f9fa; border:1px solid #dee2e6; border-radius:6px; padding:10px;'>"
            "<p style='margin:0;'><b>Пока недостаточно данных для расшифровки.</b> "
            "Откройте скан и включите размеченные крылья в таблице. Если начинаете новую пробу, "
            "соберите 30 крыльев из одного улья (минимум 24 по Н. И. Кривцову, 1995).</p>"
            "</div>"
        )

    total = valid = _safe_int(getattr(res, "assessment_count", getattr(res, "valid_count", 0)))
    identified = _safe_int(getattr(res, "identified", 0))
    not_id = _safe_int(getattr(res, "not_identified", 0))
    not_id_pct = _safe_float(getattr(res, "not_id_pct", 0.0))

    score = _safe_int(getattr(res, "total_score", 0))
    max_score = _safe_int(getattr(res, "max_possible_score", 18), 18)
    penalty_not_id = _safe_int(getattr(res, "penalty_not_id", 0))
    breed_match_pct = _safe_float(getattr(res, "breed_match_pct", 0.0))
    breed_score = _safe_int(getattr(res, "breed_score", 0))

    eval_breed = getattr(res, "eval_breed", None)
    eval_breed_ru = str(getattr(res, "eval_breed_ru", "") or _format_breed_ru(eval_breed))
    eval_breed_short = _format_breed_ru(eval_breed, short=True)
    eval_breed_safe = html.escape(eval_breed_ru)
    eval_breed_short_safe = html.escape(eval_breed_short)

    ci_stats = getattr(res, "ci", None)
    dsa_stats = getattr(res, "dsa", None)
    hi_stats = getattr(res, "hi", None)

    ci_mean = _safe_float(getattr(ci_stats, "mean", 0.0))
    ci_cv = _safe_float(getattr(ci_stats, "cv", 0.0))
    ci_score = _safe_int(getattr(res, "ci_score", 0))
    ci_integrity = str(getattr(res, "ci_integrity", "") or "")
    alpatov_pct = _safe_float(getattr(res, "alpatov_pct", 0.0))

    dsa_mean = _safe_float(getattr(dsa_stats, "mean", 0.0))
    ruttner = getattr(res, "ruttner", None) or {}
    zero_band_count = _safe_int(ruttner.get("zero", 0))
    below = _safe_int(ruttner.get("minus", 0))
    above = _safe_int(ruttner.get("plus", 0))
    ruttner_total = below + zero_band_count + above
    dsa_values_valid = _valid_dsa_values(res)
    dsa_total_valid = len(dsa_values_valid)
    dsa_counts = _dsa_counts(dsa_values_valid, eval_breed)
    dsa_description = _describe_dsa_plain(dsa_mean)
    if dsa_total_valid and eval_breed == "Mellifera" and dsa_counts["dsa_strict_pos_count"] == 0:
        negative = dsa_counts["dsa_strict_neg_count"]
        zeros = dsa_counts["dsa_strict_zero_count"]
        in_standard = dsa_counts["dsa_in_breed_standard_count"]
        if negative == total and in_standard == total:
            dsa_description = "Все крылья отрицательные (&lt;= 0°, в пределах стандарта Среднерусской)"
        elif negative or zeros:
            dsa_description = f"В пределах стандарта Среднерусской по DsA {in_standard} из {dsa_total_valid} ({100 * in_standard / dsa_total_valid:.1f}%)"
            if zeros:
                dsa_description += f". Равны нулю с допуском 1e-9: {zeros} из {dsa_total_valid} ({100 * zeros / dsa_total_valid:.1f}%)"

    ruttner_description = "Для распределения по Руттнеру нет корректных промеров DsA."
    if ruttner_total:
        ruttner_description = (
            f"По Руттнеру ниже -0.5°: {below} из {ruttner_total} ({100 * below / ruttner_total:.1f}%); "
            f"в околонулевой зоне (-0.5..+0.5°): {zero_band_count} из {ruttner_total} ({100 * zero_band_count / ruttner_total:.1f}%); "
            f"выше +0.5°: {above} из {ruttner_total} ({100 * above / ruttner_total:.1f}%)."
        )

    hi_mean = _safe_float(getattr(hi_stats, "mean", 0.0))
    hi_cv = _safe_float(getattr(hi_stats, "cv", 0.0))
    hi_score = _safe_int(getattr(res, "hi_score", 0))
    hi_integrity = str(getattr(res, "hi_integrity", "") or "")

    ci_hyb_score = _safe_int(getattr(res, "ci_hyb_score", 0))
    dsa_hyb_score = _safe_int(getattr(res, "dsa_hyb_score", 0))
    hi_hyb_score = _safe_int(getattr(res, "hi_hyb_score", 0))
    ci_hybrid = str(getattr(res, "ci_hybrid", "") or "")
    dsa_hybrid = str(getattr(res, "dsa_hybrid", "") or "")
    hi_hybrid = str(getattr(res, "hi_hybrid", "") or "")

    breed_counts = getattr(res, "breed_counts", None) or {}
    wings_out = list(getattr(res, "wings_out_of_eval_breed", None) or [])
    is_free = (str(mating_mode or "purebred") == "free_mated")

    # -------------------------------------------------------------------------
    # Блок 1: Что получилось простыми словами
    # -------------------------------------------------------------------------
    if valid < MIN_ADVICE_WINGS:
        summary_lead = (
            f"<b>Пока оценены только крылья ({score} из {max_score} баллов).</b> "
            "Для вывода о семье и решения о разведении нужно больше измерений."
        )
    elif identified == 0 and score < 5:
        summary_lead = (
            f"<b>Помесь или Бакфаст ({score} из {max_score} баллов).</b> "
            "Крылья этой пробы не укладываются ни в один стандарт чистых пород. "
            "Если вы держите Бакфаст - это совершенно нормально, потому что он изначально "
            "выведен как сложный гибрид. Если же рассчитывали на чистую породу, перед вами "
            "сильно метизированная семья, которую лучше держать только на мёд."
        )
    elif score >= 17:
        summary_lead = (
            f"<b>Элита породы {eval_breed_safe} ({score} из {max_score} баллов).</b> "
            "Перед вами эталонная чистопородная семья: крылья ровные, без следов чужой крови. "
            "Такую матку берегут как родоначальницу линии и смело используют для вывода племенных маток и трутней."
        )
    elif score >= 15:
        summary_lead = (
            f"<b>Чистопородная семья - репродуктор {eval_breed_safe} ({score} из {max_score} баллов).</b> "
            "Отличное качество породы: пчёлы однородные и уверенно держат стандарт. "
            "Семья полностью подходит для репродукции и вывода качественных маток."
        )
    elif is_free and score >= 11:
        summary_lead = (
            f"<b>Хорошая чистопородная свободноспаренная семья {eval_breed_safe} ({score} из {max_score} баллов).</b> "
            "Для матки свободного облёта, где рядом могли летать чужие трутни, это крепкий чистопородный результат. "
            "Семья отлично подойдёт для продуктивной работы на пасеке."
        )
    elif score >= 10:
        summary_lead = (
            f"<b>Хорошая семья породы {eval_breed_safe} - пригодна для селекции ({score} из {max_score} баллов).</b> "
            "Основная порода читается уверенно, но в пробе есть небольшой разброс или лёгкий след примеси. "
            "Семья годится для селекционной работы, медосбора и проверки качества облёта."
        )
    elif score >= 5:
        summary_lead = (
            f"<b>Пользовательная семья ({eval_breed_safe} с заметной примесью, {score} из {max_score} баллов).</b> "
            "Часто так выглядят рабочие помеси первого поколения F1: мёд они нередко носят очень хорошо, "
            "но выводить от них маток не стоит, потому что в следующем поколении F2 признаки расщепятся и семья может стать злее."
        )
    else:
        summary_lead = (
            f"<b>Сильная помесь или Бакфаст ({score} из {max_score} баллов).</b> "
            "Разброс крыльев слишком велик для чистой породы. В племя такую семью пускать нельзя "
            "(если это не запланированный Бакфаст, лучше планово заменить матку)."
        )

    mode_note = (
        " Включён мягкий режим оценки для свободноспаренной матки (учитывает естественный разброс от разных трутней)."
        if is_free
        else " Помните: крылья рабочих пчёл показывают пару «матка + трутни облёта», а не одну только матку."
    )

    small_sample_html = ""
    if valid < MIN_ADVICE_WINGS:
        small_sample_html = (
            "<p style='margin:6px 0; padding:6px 8px; background:#fff9db; border-left:3px solid #f08c00;'>"
            f"<b>Важно про размер пробы:</b> в расчёте {_plural_ru(valid, 'крыло', 'крыла', 'крыльев')} "
            f"({valid / 30:.0%} от 30 крыльев, рекомендуемых методикой). "
            "Проба меньше минимума в 24 крыла по Н. И. Кривцову (1995). Результат предварительный."
            "</p>"
        )
    elif valid < 30:
        small_sample_html = (
            f"<p>В расчёте {_plural_ru(valid, 'крыло', 'крыла', 'крыльев')}. Проба уже статистически достаточна "
            "(минимум 24 по Н. И. Кривцову, 1995). При желании можно добрать до 30 крыльев "
            "по методике А. Б. Карташёва.</p>"
        )

    # -------------------------------------------------------------------------
    # Блок 2: Почему именно такой балл
    # -------------------------------------------------------------------------
    score_reasons: List[str] = []

    if penalty_not_id < 0:
        score_reasons.append(
            f"<b>Штраф за выбросы ({penalty_not_id} б.):</b> {_plural_ru(not_id, 'крыло', 'крыла', 'крыльев')} "
            f"({not_id_pct:.1f}%) не попали в рамки классических пород - за каждые 5% снимается 1 балл."
        )
    else:
        score_reasons.append(
            "<b>Без штрафов за выбросы (0 б.):</b> почти все или все крылья уложились в породные рамки."
        )

    breed_score_mode = str(getattr(res, "breed_score_mode", "excel_strict") or "excel_strict")
    raw_parts = getattr(res, "breed_prob_parts", None) or {}
    parts_suffix = ""
    if raw_parts:
        parts_suffix = (
            f" (разбивка 95%-го коридора: CI {raw_parts.get('ci', 0.0) * 100.0:.0f}% × "
            f"DsA {raw_parts.get('dsa', 0.0) * 100.0:.0f}% × HI {raw_parts.get('hi', 0.0) * 100.0:.0f}%)"
        )
    if breed_score_mode == "threshold_90":
        if breed_score >= 5:
            if breed_match_pct < 100.0:
                score_reasons.append(
                    f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} (5 из 5 б., режим «5 б. от 90%»):</b> "
                    "максимальный балл по исправленному порогу (90-100% = +5 б.). "
                    "Для справки: по строгой шкале «Порода по крыльям» v.2.5 за 90-99.9% ставится 4 балла."
                )
            else:
                score_reasons.append(
                    f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} (5 из 5 б.):</b> "
                    "максимальный балл, вся проба идеально попадает в стандарт."
                )
        else:
            lost_b = max(0, 5 - breed_score)
            score_reasons.append(
                f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} ({breed_score} из 5 б., потеряно {lost_b} б., режим «5 б. от 90%»):</b> "
                "часть крыльев выходит за границы целевой породы."
            )
    elif 90.0 <= breed_match_pct < 100.0 and breed_score == 4:
        score_reasons.append(
            f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} ({breed_score} из 5 б.):</b> "
            "это отличный результат, а не брак. По строгой формуле «Порода по крыльям» v.2.5 максимум 5 баллов дают только за ровно 100.0%, "
            "поэтому любой результат от 90.0% до 99.9% честно получает 4 балла "
            "(при желании можно включить режим «5 б. от 90%» в переключателе шкалы сверху)."
        )
    elif breed_score >= 5:
        score_reasons.append(
            f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} (5 из 5 б.):</b> "
            "максимальный балл, вся проба идеально попадает в стандарт."
        )
    else:
        lost_b = max(0, 5 - breed_score)
        score_reasons.append(
            f"<b>Вероятность соответствия породе {breed_match_pct:.1f}%{parts_suffix} ({breed_score} из 5 б., потеряно {lost_b} б.):</b> "
            "часть крыльев выходит за границы целевой породы."
        )

    if valid < MIN_ADVICE_WINGS:
        score_reasons.append("Пока нельзя судить об однородности всей семьи по разбросу промеров.")
    elif ci_score == 2 and hi_score == 2:
        score_reasons.append(
            f"<b>Однородность семьи (CI {ci_score}/2, HI {hi_score}/2):</b> "
            f"разброс между пчёлами минимальный (Kvar CI {ci_cv:.1f}%, Kvar HI {hi_cv:.1f}%) - сёстры очень похожи друг на друга."
        )
    else:
        spread_parts = []
        if ci_score < 2:
            spread_parts.append(
                f"по CI ({ci_score}/2 б., разброс Kvar {ci_cv:.1f}% - {html.escape(ci_integrity)})"
            )
        if hi_score < 2:
            spread_parts.append(
                f"по HI ({hi_score}/2 б., разброс Kvar {hi_cv:.1f}% - {html.escape(hi_integrity)})"
            )
        score_reasons.append(
            "<b>Снят балл за разброс внутри семьи:</b> "
            + " и ".join(spread_parts)
            + ". Высокий Kvar означает, что пчёлы-сёстры заметно отличаются друг от друга (обычно из-за разных трутней при облёте)."
        )

    hyb_items = [
        ("CI", ci_hyb_score, ci_hybrid),
        ("DsA", dsa_hyb_score, dsa_hybrid),
        ("HI", hi_hyb_score, hi_hybrid),
    ]
    lost_hyb = [(name, sc, lbl) for name, sc, lbl in hyb_items if sc < 3]
    if not lost_hyb:
        score_reasons.append(
            "<b>Проверка на гибридизацию (9 из 9 б.):</b> ни по одному из трёх индексов крылья не выскочили за красную линию."
        )
    else:
        parts = [f"{name} - {html.escape(lbl)} ({sc}/3 б.)" for name, sc, lbl in lost_hyb]
        score_reasons.append(
            "<b>Гибридизация (выбросы за границу стандарта):</b> " + "; ".join(parts) + "."
        )

    # Ловушка одного крыла
    has_zero_hyb = any(sc == 0 for _, sc, _ in hyb_items)
    other_good = (
        breed_match_pct >= 65.0
        or sum(1 for _, sc, _ in hyb_items if sc >= 2) >= 1
        or (0 < len(wings_out) <= max(3, int(round(total * 0.12))))
    )
    if has_zero_hyb and total <= 55 and other_good:
        preview_nums = ""
        if wings_out:
            nums_str = ", ".join(f"№{n}" for n in wings_out[:6])
            preview_nums = f" (в первую очередь проверьте крылья {nums_str})"
        score_reasons.append(
            "<b>Возможна «ловушка одного крыла»:</b> в пробе около 30 крыльев даже 1 залётная пчела из соседнего улья "
            "или случайно съехавшая точка за красной линией (это сразу больше 2% пробы) способна обнулить балл гибридизации"
            f"{preview_nums}. Сначала проверьте проблемные крылья в таблице."
        )

    # Пересечение близких пород (Карника / Итальянка / Карпатка / Степная)
    if eval_breed in _OVERLAPPING_SOUTHERN_BREEDS:
        eval_cnt = _safe_int(breed_counts.get(eval_breed, 0))
        overlap_neighbors = []
        for nb in _OVERLAPPING_SOUTHERN_BREEDS:
            if nb == eval_breed:
                continue
            nb_cnt = _safe_int(breed_counts.get(nb, 0))
            if nb_cnt >= 3 and (eval_cnt == 0 or nb_cnt >= max(3, int(eval_cnt * 0.2))):
                overlap_neighbors.append(f"{_format_breed_ru(nb, short=True)} ({nb_cnt})")
        if overlap_neighbors:
            score_reasons.append(
                f"<b>Почему рядом с породой {eval_breed_short_safe} видны {', '.join(overlap_neighbors)}:</b> "
                "стандарты крыла у Карники, Итальянки, Карпатки и Степной сильно пересекаются (до 75-88%), "
                "поэтому одни и те же крылья засчитываются сразу в несколько близких пород. Ориентируйтесь на главный пик "
                "графиков и живой окрас брюшка пчёл (у Итальянки яркие жёлтые полосы, у Карники серое опушение)."
            )

    tergite_clean = str(tergite_color or "").strip()
    tergite_li = ""
    if tergite_clean:
        t_low = tergite_clean.lower()
        if t_low.startswith("o"):
            t_note = "тёмный окрас без желтизны подтверждает отсутствие южной примеси (хорошо для СР, Карники и Карпатки)."
        elif "2-3r" in t_low or "1-2r" in t_low or "кольц" in t_low:
            if eval_breed == "Ligustica":
                t_note = "жёлтые кольца типичны для Итальянки (согласуется с промерами крыла)."
            else:
                t_note = "жёлтые кольца на брюшке указывают на примесь Итальянки или Бакфаста - при отборе в чистопородное племя стоит учитывать этот признак."
        else:
            t_note = "единичные жёлтые уголки или пятна встречаются у части линий Карники/Карпатки и помесей - сверяйте с промерами крыла."
        tergite_li = (
            f"<li style='margin:3px 0;'><b>Окрас брюшка (желтизна тергитов):</b> "
            f"<b>{html.escape(tergite_clean)}</b> - {t_note}</li>"
        )

    # -------------------------------------------------------------------------
    # Блок 3: Расшифровка трёх промеров крыла на пальцах
    # -------------------------------------------------------------------------
    indices_html = (
        "<ul style='margin:4px 0 8px 18px; padding:0;'>"
        f"<li style='margin:3px 0;'><b>CI (кубитальный индекс) = {ci_mean:.3f}</b> "
        f"(по Алпатову <b>{alpatov_pct:.1f}%</b>, разброс Kvar {ci_cv:.1f}%): "
        "это пропорция жилок в ячейке крыла (обратна классическому «% Алпатова»: чем выше CI, тем меньше %). "
        f"У этой семьи - {_describe_ci_plain(ci_mean)}.</li>"
        f"<li style='margin:3px 0;'><b>DsA (дискоидальное смещение) = {dsa_mean:+.2f}°</b> "
        f"{ruttner_description} {dsa_description}.</li>"
        f"<li style='margin:3px 0;'><b>HI (гантельный индекс) = {hi_mean:.3f}</b> "
        f"(разброс Kvar {hi_cv:.1f}%): "
        "строгий «контрольный замок» скрытых примесей с главным порогом <b>0.923</b>. "
        f"У вашей пробы - {_describe_hi_plain(hi_mean)}.</li>"
        f"{tergite_li}"
        "</ul>"
    )

    # -------------------------------------------------------------------------
    # Блок 4: Что делать на пасеке дальше
    # -------------------------------------------------------------------------
    actions: List[str] = []
    if valid < MIN_ADVICE_WINGS:
        additional = _plural_ru(30 - valid, "крыло", "крыла", "крыльев")
        actions.append(
            f"Добрать ещё {additional} из этого улья и объединить сканы галочкой "
            "<b>«Объединить в 1 семью»</b>, чтобы в пробе стало 30 крыльев."
        )
    if wings_out and len(wings_out) <= 8:
        nums_str = ", ".join(f"№{n}" for n in wings_out[:6])
        actions.append(
            f"Проверить разметку 8 точек на выпадающих крыльях ({nums_str}): если крыло порвано, "
            "попало от залётной пчелы или точка съехала с перекрестия жилок - поправьте точку или снимите галочку в таблице."
        )

    if valid < MIN_ADVICE_WINGS:
        actions.append("Повторить расчёт после пополнения пробы.")
    elif score >= 15:
        actions.append(
            f"Использовать эту семью ({eval_breed_short_safe}) для вывода племенных маток и закладки трутневого расплода - "
            "она улучшит породный фон всей пасеки."
        )
        actions.append(
            "Сохранить PDF-паспорт семьи в архив и сверить морфометрию с живыми качествами: миролюбием, усидчивостью на сотах, зимовкой и медосбором."
        )
    elif is_free and score >= 11:
        actions.append(
            "Оставить семью как крепкую рабочую чистопородную для медосбора; если планируете брать от неё дочек, "
            "обеспечьте чистопородный трутневый фон на точке."
        )
        actions.append(
            "Проверить окрас брюшка, спокойствие на рамках и качество зимовки - если поведение отличное, матку стоит беречь."
        )
    elif score >= 10:
        actions.append(
            "Держать семью на медосбор и селекционный контроль; для вывода племенных маток лучше выбирать семьи с баллом 15-18."
        )
        actions.append(
            "При следующем облёте молодых маток насытить пасеку чистопородными трутнями, чтобы снизить разброс признаков."
        )
    elif score >= 5:
        actions.append(
            "Оставить семью как пользовательную на мёд (помеси F1 часто отлично работают на взятке), но не выводить от неё маток "
            "и не давать ей массово растить трутней."
        )
        actions.append(
            "При плановой смене матки подсадить чистопородную матку нужной породы, чтобы избежать злобливого расщепления F2."
        )
    else:
        actions.append(
            "Если это не запланированный Бакфаст - наметить плановую замену матки на чистопородную (F0 или проверенную F1)."
        )
        actions.append(
            "Если вы сознательно держите Бакфаст - оценивайте семью по медосбору, миролюбию, неройливости и зимовке, а не по таблице чистых пород."
        )

    reasons_html = "".join(f"<li style='margin:3px 0;'>{item}</li>" for item in score_reasons)
    actions_html = "".join(f"<li style='margin:3px 0;'>{item}</li>" for item in actions[:4])
    practice_note_html = (
        "<p style='margin:10px 0 2px 0; padding:7px 9px; background:#f0f7ff; "
        "border-left:3px solid #228be6; line-height:1.42; color:#1e3a5f;'>"
        "<b>Важно помнить на пасеке:</b> по 24-30 пчёлам (оптимум около 30 крыльев по методике А. Б. Карташёва и Н. И. Кривцова, 1995) оценивают семью в целом - "
        "пару «матка + все трутни облёта» (в отличие от анализа ДНК по 1-3 пчёлам, который может случайно "
        "попасть на одного удачного или неудачного трутня). При этом крылья оценивают внешний облик (экстерьер), "
        "а не хозяйственные качества. Не спешите менять матку в хорошей зимостойкой, здоровой и медовой местной семье "
        "ради «идеальных 100% на бумаге» (крепкая местная семья с 75-90% часто ценнее, чем потеря зимовки и разнокровия) - "
        "всегда оценивайте семью в комплексе с её реальной работой в улье."
        "</p>"
    )

    return (
        "<table width='100%' cellspacing='0' cellpadding='0' "
        "style='background-color:#f8fbff; border:1px solid #cfe2f3; margin:6px 0 10px 0;'>"
        "<tr><td style='padding:10px 12px;'>"
        "<h4 style='margin:0 0 6px 0; color:#1b4965;'>Что получилось простыми словами</h4>"
        f"<p style='margin:0 0 6px 0; line-height:1.45;'>{summary_lead}{mode_note}</p>"
        f"{small_sample_html}"
        "<h4 style='margin:10px 0 4px 0; color:#1b4965;'>Почему именно такой балл</h4>"
        f"<ul style='margin:4px 0 8px 18px; padding:0;'>{reasons_html}</ul>"
        "<h4 style='margin:10px 0 4px 0; color:#1b4965;'>Расшифровка трёх промеров крыла на пальцах</h4>"
        f"{indices_html}"
        f"{_sample_notes_html(res, getattr(wings, 'comb_age', ''))}"
        "<h4 style='margin:10px 0 4px 0; color:#1b4965;'>Что делать на пасеке дальше</h4>"
        f"<ul style='margin:4px 0 2px 18px; padding:0;'>{actions_html}</ul>"
        f"{practice_note_html}"
        "</td></tr></table>"
    )


__all__ = [
    "DEFAULT_AI_BASE_URL",
    "DEFAULT_AI_PRIMARY_MODEL",
    "DEFAULT_AI_FALLBACK_MODEL",
    "SYSTEM_PROMPT_COLONY",
    "SYSTEM_PROMPT_APIARY",
    "get_embedded_ai_defaults",
    "resolve_effective_ai_config",
    "has_internet_connection",
    "sanitize_ai_text",
    "render_ai_markdown_to_html",
    "build_colony_ai_payload",
    "build_apiary_ai_payload",
    "request_ai_interpretation",
    "clear_ai_cache",
    "build_offline_human_explanation",
]
