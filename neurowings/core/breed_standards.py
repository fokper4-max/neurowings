#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Справочник эталонов пород пчёл (просмотр, редактирование, добавление и сброс).

Хранит пользовательские изменения в ~/.neurowings_breeds.json и обновляет словари
BREEDS / BREED_NAMES_RU / BREED_SHORT_NAMES_RU / BREED_COLORS_HEX на месте (in-place),
чтобы все модули расчёта, графиков, PDF и ИИ мгновенно подхватывали актуальные эталоны.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import constants as _const

# Неизменяемый заводской снимок эталонов «Порода по крыльям» v.2.5 в. 2.5 (для сброса и проверок)
DEFAULT_BREEDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    k: {idx: (float(bounds[0]), float(bounds[1])) for idx, bounds in ranges.items()}
    for k, ranges in _const.BREEDS.items()
}
DEFAULT_BREED_ORDER: Tuple[str, ...] = tuple(DEFAULT_BREEDS.keys())
DEFAULT_BREED_KEYS = frozenset(DEFAULT_BREED_ORDER)
DEFAULT_BREED_NAMES_RU: Dict[str, str] = dict(_const.BREED_NAMES_RU)
DEFAULT_BREED_SHORT_NAMES_RU: Dict[str, str] = dict(_const.BREED_SHORT_NAMES_RU)
DEFAULT_BREED_COLORS_HEX: Dict[str, str] = dict(_const.BREED_COLORS_HEX)

CUSTOM_BREED_PALETTE: Tuple[str, ...] = (
    "#d6336c",
    "#0b7285",
    "#5c940d",
    "#ae3ec9",
    "#e8590c",
    "#364fc7",
    "#087f5b",
    "#a61e4d",
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SLUG_CLEAN_RE = re.compile(r"[^A-Za-z0-9_]+")

# Полный актуальный реестр записей (включая временно отключённые встроенные породы)
_CURRENT_ENTRIES: Optional[List[Dict[str, Any]]] = None


def get_breed_standards_path() -> Path:
    """Путь к пользовательскому файлу эталонов пород."""
    return Path.home() / ".neurowings_breeds.json"


def _make_default_entry(key: str) -> Dict[str, Any]:
    r = DEFAULT_BREEDS[key]
    return {
        "key": key,
        "name_ru": DEFAULT_BREED_NAMES_RU.get(key, key),
        "short_ru": DEFAULT_BREED_SHORT_NAMES_RU.get(key, key),
        "color": DEFAULT_BREED_COLORS_HEX.get(key, "#1971c2"),
        "ci": [float(r["CI"][0]), float(r["CI"][1])],
        "dsa": [float(r["DsA"][0]), float(r["DsA"][1])],
        "hi": [float(r["HI"][0]), float(r["HI"][1])],
        "enabled": True,
        "builtin": True,
    }


def get_default_breed_entries() -> List[Dict[str, Any]]:
    """Вернуть свежую копию заводских эталонов «Порода по крыльям» v.2.5 в. 2.5."""
    return [_make_default_entry(k) for k in DEFAULT_BREED_ORDER]


def _normalize_color(color: Any, fallback_idx: int = 0) -> str:
    s = str(color or "").strip()
    if _HEX_COLOR_RE.match(s):
        return s.lower()
    return CUSTOM_BREED_PALETTE[fallback_idx % len(CUSTOM_BREED_PALETTE)]


def _generate_unique_key(name: str, existing_keys: set) -> str:
    """Сгенерировать безопасный уникальный идентификатор породы."""
    translit_map = {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
        "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
        "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
        "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
        "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    }
    raw = str(name or "").strip().lower()
    trans = "".join(translit_map.get(ch, ch) for ch in raw)
    slug = _SLUG_CLEAN_RE.sub("_", trans).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"custom_{slug}" if slug else "custom_breed"
    base = slug[:32].title().replace("_", "")
    if not base:
        base = "CustomBreed"
    cand = base
    n = 2
    while cand in existing_keys:
        cand = f"{base}_{n}"
        n += 1
    return cand


def validate_breed_entry(entry: Dict[str, Any]) -> Tuple[bool, str]:
    """Проверить корректность записи эталона породы."""
    if not isinstance(entry, dict):
        return False, "Неверный формат записи породы."
    name_ru = str(entry.get("name_ru") or entry.get("short_ru") or "").strip()
    if not name_ru:
        return False, "Укажите название породы."

    for field_key, label in (("ci", "CI"), ("dsa", "DsA"), ("hi", "HI")):
        bounds = entry.get(field_key)
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            return False, f"Для породы «{name_ru}» неверно задан диапазон {label}."
        try:
            lo = float(bounds[0])
            hi = float(bounds[1])
        except (TypeError, ValueError):
            return False, f"Для породы «{name_ru}» границы {label} должны быть числами."
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return False, f"Для породы «{name_ru}» границы {label} должны быть конечными числами."
        if lo >= hi:
            return False, f"Для породы «{name_ru}» нижняя граница {label} ({lo}) должна быть меньше верхней ({hi})."
        if field_key in ("ci", "hi") and lo <= 0:
            return False, f"Для породы «{name_ru}» нижняя граница {label} должна быть больше 0."

    return True, ""


def _sanitize_entries(raw_entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Нормализовать список записей эталонов (проверить ключи, цвета и числа)."""
    out: List[Dict[str, Any]] = []
    seen_keys: set = set()

    for idx, raw in enumerate(raw_entries or []):
        if not isinstance(raw, dict):
            continue
        ok, err = validate_breed_entry(raw)
        if not ok:
            raise ValueError(err)

        raw_key = str(raw.get("key") or "").strip()
        short_ru = str(raw.get("short_ru") or "").strip()
        name_ru = str(raw.get("name_ru") or "").strip()
        if not name_ru and short_ru:
            name_ru = short_ru
        if not short_ru:
            # Берём часть до скобки, если есть «Карника (Carnica)»
            short_ru = name_ru.split("(")[0].strip() or name_ru

        if not raw_key or raw_key in seen_keys:
            raw_key = _generate_unique_key(short_ru or name_ru, seen_keys)
        seen_keys.add(raw_key)

        is_builtin = bool(raw.get("builtin", raw_key in DEFAULT_BREED_KEYS))
        if raw_key in DEFAULT_BREED_KEYS:
            is_builtin = True

        out.append({
            "key": raw_key,
            "name_ru": name_ru,
            "short_ru": short_ru,
            "color": _normalize_color(raw.get("color"), fallback_idx=idx),
            "ci": [round(float(raw["ci"][0]), 4), round(float(raw["ci"][1]), 4)],
            "dsa": [round(float(raw["dsa"][0]), 4), round(float(raw["dsa"][1]), 4)],
            "hi": [round(float(raw["hi"][0]), 4), round(float(raw["hi"][1]), 4)],
            "enabled": bool(raw.get("enabled", True)),
            "builtin": is_builtin,
        })

    if not any(e["enabled"] for e in out):
        raise ValueError("Должна быть включена хотя бы одна порода в справочнике.")

    return out


def _sync_runtime_dicts(entries: List[Dict[str, Any]]) -> None:
    """Обновить глобальные словари пород в constants.py (и ai_interpreter) на месте."""
    global _CURRENT_ENTRIES
    _CURRENT_ENTRIES = copy.deepcopy(entries)

    new_breeds: Dict[str, Dict[str, Tuple[float, float]]] = {}
    new_names_ru: Dict[str, str] = {}
    new_short_ru: Dict[str, str] = {}
    new_colors: Dict[str, str] = {}

    for e in entries:
        key = e["key"]
        if e["enabled"]:
            new_breeds[key] = {
                "CI": (float(e["ci"][0]), float(e["ci"][1])),
                "DsA": (float(e["dsa"][0]), float(e["dsa"][1])),
                "HI": (float(e["hi"][0]), float(e["hi"][1])),
            }
            new_names_ru[key] = e["name_ru"]
            new_short_ru[key] = e["short_ru"]
            new_colors[key] = e["color"]

    # Обновляем словари на месте (in-place), чтобы ссылки во всех модулях остались актуальными
    _const.BREEDS.clear()
    _const.BREEDS.update(new_breeds)

    _const.BREED_NAMES_RU.clear()
    _const.BREED_NAMES_RU.update(new_names_ru)

    _const.BREED_SHORT_NAMES_RU.clear()
    _const.BREED_SHORT_NAMES_RU.update(new_short_ru)

    _const.BREED_COLORS_HEX.clear()
    _const.BREED_COLORS_HEX.update(new_colors)

    # Синхронизируем локальные словари названий в ai_interpreter, если модуль уже загружен
    try:
        from . import ai_interpreter as _ai
        _ai._BREED_NAMES_RU.clear()
        _ai._BREED_NAMES_RU.update(DEFAULT_BREED_NAMES_RU)
        _ai._BREED_NAMES_RU.update(new_names_ru)
        _ai._BREED_SHORT_NAMES_RU.clear()
        _ai._BREED_SHORT_NAMES_RU.update(DEFAULT_BREED_SHORT_NAMES_RU)
        _ai._BREED_SHORT_NAMES_RU.update(new_short_ru)
    except Exception:
        pass


def get_all_breed_entries() -> List[Dict[str, Any]]:
    """Вернуть текущий список всех записей эталонов (включая отключённые встроенные)."""
    if _CURRENT_ENTRIES is None:
        return get_default_breed_entries()
    return copy.deepcopy(_CURRENT_ENTRIES)


def has_custom_breed_standards() -> bool:
    """Проверить, отличаются ли текущие эталоны от заводских стандартов «Порода по крыльям» v.2.5 в. 2.5."""
    cur = get_all_breed_entries()
    defaults = get_default_breed_entries()
    if len(cur) != len(defaults):
        return True
    for c, d in zip(cur, defaults):
        if (
            c["key"] != d["key"]
            or c["enabled"] != d["enabled"]
            or c["name_ru"] != d["name_ru"]
            or c["short_ru"] != d["short_ru"]
            or c["color"].lower() != d["color"].lower()
            or any(abs(a - b) > 1e-6 for a, b in zip(c["ci"], d["ci"]))
            or any(abs(a - b) > 1e-6 for a, b in zip(c["dsa"], d["dsa"]))
            or any(abs(a - b) > 1e-6 for a, b in zip(c["hi"], d["hi"]))
        ):
            return True
    return False


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".breeds_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def apply_breed_entries(
    entries: List[Dict[str, Any]],
    *,
    save: bool = True,
) -> List[Dict[str, Any]]:
    """Провалидировать, применить к расчётам и (опционально) сохранить эталоны на диск."""
    clean = _sanitize_entries(entries)
    _sync_runtime_dicts(clean)
    if save:
        _atomic_write_json(
            get_breed_standards_path(),
            {"version": 1, "breeds": clean},
        )
    return copy.deepcopy(clean)


def reset_breed_standards_to_defaults(*, save: bool = True) -> List[Dict[str, Any]]:
    """Сбросить справочник пород к заводским эталонам «Порода по крыльям» v.2.5 в. 2.5."""
    defaults = get_default_breed_entries()
    _sync_runtime_dicts(defaults)
    if save:
        p = get_breed_standards_path()
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass
    return defaults


def load_custom_breed_standards() -> List[Dict[str, Any]]:
    """Загрузить пользовательские эталоны из ~/.neurowings_breeds.json (при отсутствии - заводские)."""
    p = get_breed_standards_path()
    if not p.exists():
        defaults = get_default_breed_entries()
        _sync_runtime_dicts(defaults)
        return defaults
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        entries = raw.get("breeds") if isinstance(raw, dict) else raw
        if isinstance(entries, list) and entries:
            clean = _sanitize_entries(entries)
            _sync_runtime_dicts(clean)
            return clean
    except Exception:
        pass
    defaults = get_default_breed_entries()
    _sync_runtime_dicts(defaults)
    return defaults


def get_active_primary_breeds() -> List[str]:
    """Вернуть список основных пород для расчёта идентифицированных крыльев и графиков.

    Когда справочник в заводском состоянии - ровно 4 классические породы «Порода по крыльям» v.2.5 (1:1 с Excel).
    Если пользователь добавил свою породу или отключил какую-то классическую -
    учитываются все активные классические + все активные пользовательские породы.
    """
    active_classic = [b for b in _const.CLASSIC_BREEDS if b in _const.BREEDS]
    custom_active = [b for b in _const.BREEDS if b not in DEFAULT_BREED_KEYS]
    pool = active_classic + custom_active
    return pool if pool else list(_const.BREEDS.keys())


def explain_wing_out_of_standard(
    ci: float,
    dsa: float,
    hi: float,
    preferred_breed: Optional[str] = None,
) -> Dict[str, Any]:
    """Понятно объяснить, почему крыло не попало в эталон и на сколько оно отклонилось.

    Например, для крыла с CI=3.282, DsA=0.712, HI=0.922 при эталоне Карники HI>=0.923
    вернёт missed_indices=['HI'] и короткую строку «Карника: HI 0.922 < 0.923 (-0.001)».
    """
    if not _const.BREEDS:
        return {
            "breed_key": "",
            "breed_short_ru": "",
            "missed_indices": [],
            "short_reason": "-",
            "detail_tooltip": "Справочник эталонов пород пуст.",
        }

    vals = {"CI": float(ci), "DsA": float(dsa), "HI": float(hi)}

    def _eval_breed(b_key: str) -> Tuple[int, float, List[Tuple[str, str, float, float, float]]]:
        ranges = _const.BREEDS[b_key]
        misses: List[Tuple[str, str, float, float, float]] = []
        norm_err = 0.0
        for idx_name in ("CI", "DsA", "HI"):
            lo, hi_b = ranges[idx_name]
            span = max(hi_b - lo, 1e-6)
            v = vals[idx_name]
            if v < lo:
                delta = v - lo  # отрицательное число
                misses.append((idx_name, "low", v, lo, delta))
                norm_err += abs(delta) / span
            elif v > hi_b:
                delta = v - hi_b  # положительное число
                misses.append((idx_name, "high", v, hi_b, delta))
                norm_err += abs(delta) / span
        return len(misses), norm_err, misses

    # Сначала сравниваем с целевой/основной породой семьи, если она задана и в BREEDS,
    # но если другая порода значительно ближе (меньше промахов или вдвое меньше отклонение), берём её.
    best_key = None
    best_tuple = None
    for b_key in _const.BREEDS:
        ev = _eval_breed(b_key)
        score_key = (ev[0], ev[1])
        if best_tuple is None or score_key < best_tuple[0]:
            best_key = b_key
            best_tuple = (score_key, ev)

    if preferred_breed and preferred_breed in _const.BREEDS:
        pref_ev = _eval_breed(preferred_breed)
        pref_score = (pref_ev[0], pref_ev[1])
        if best_tuple is None or pref_ev[0] <= best_tuple[1][0] and pref_ev[1] <= best_tuple[1][1] * 1.5 + 0.05:
            best_key = preferred_breed
            best_tuple = (pref_score, pref_ev)

    assert best_key is not None and best_tuple is not None
    misses = best_tuple[1][2]
    ranges = _const.BREEDS[best_key]
    short_ru = _const.BREED_SHORT_NAMES_RU.get(best_key, best_key)
    full_ru = _const.BREED_NAMES_RU.get(best_key, best_key)

    def _fmt_val(idx_name: str, v: float) -> str:
        if idx_name == "DsA":
            return f"{v:+.2f}°"
        return f"{v:.3f}"

    def _fmt_delta(idx_name: str, d: float) -> str:
        if idx_name == "DsA":
            return f"{d:+.2f}°"
        return f"{d:+.3f}"

    short_parts = []
    missed_indices = []
    for idx_name, direction, v, bound, delta in misses:
        missed_indices.append(idx_name)
        op = "<" if direction == "low" else ">"
        short_parts.append(f"{idx_name} {_fmt_val(idx_name, v)} {op} {_fmt_val(idx_name, bound)} ({_fmt_delta(idx_name, delta)})")

    if short_parts:
        short_reason = f"вне {short_ru}: " + ", ".join(short_parts)
    else:
        short_reason = short_ru

    tip_lines = [f"Ближайший эталон: {full_ru}"]
    for idx_name in ("CI", "DsA", "HI"):
        lo, hi_b = ranges[idx_name]
        v = vals[idx_name]
        rng_txt = f"{_fmt_val(idx_name, lo)}..{_fmt_val(idx_name, hi_b)}"
        if v < lo:
            tip_lines.append(
                f"• {idx_name}: {_fmt_val(idx_name, v)} (норма {rng_txt} - ниже на {_fmt_val(idx_name, lo - v)})"
            )
        elif v > hi_b:
            tip_lines.append(
                f"• {idx_name}: {_fmt_val(idx_name, v)} (норма {rng_txt} - выше на {_fmt_val(idx_name, v - hi_b)})"
            )
        else:
            tip_lines.append(f"• {idx_name}: {_fmt_val(idx_name, v)} (норма {rng_txt} - в норме)")

    return {
        "breed_key": best_key,
        "breed_short_ru": short_ru,
        "missed_indices": missed_indices,
        "short_reason": short_reason,
        "detail_tooltip": "\n".join(tip_lines),
    }


# Немецкий строгий стандарт Среднерусской (Mellifera) из CBeeWing / nordbiene.de
CBEEWING_MELLIFERA_BOUNDS: Dict[str, List[float]] = {
    "ci": [1.00, 1.90],
    "dsa": [-12.00, 0.00],
    "hi": [0.600, 0.923],
}


def get_cbeewing_preset_entries(base_entries: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """
    Вернуть список эталонов с немецкими строгими границами Среднерусской (Mellifera)
    из программы CBeeWing (nordbiene.de: CI 1.00..1.90, DsA -12..0, HI 0.600..0.923).
    Остальные породы сохраняются.
    """
    entries = copy.deepcopy(base_entries) if base_entries else get_default_breed_entries()
    for e in entries:
        if e.get("key") == "Mellifera":
            e["ci"] = list(CBEEWING_MELLIFERA_BOUNDS["ci"])
            e["dsa"] = list(CBEEWING_MELLIFERA_BOUNDS["dsa"])
            e["hi"] = list(CBEEWING_MELLIFERA_BOUNDS["hi"])
            e["enabled"] = True
            break
    return entries


__all__ = [
    "DEFAULT_BREEDS",
    "DEFAULT_BREED_ORDER",
    "DEFAULT_BREED_KEYS",
    "DEFAULT_BREED_NAMES_RU",
    "DEFAULT_BREED_SHORT_NAMES_RU",
    "DEFAULT_BREED_COLORS_HEX",
    "CUSTOM_BREED_PALETTE",
    "CBEEWING_MELLIFERA_BOUNDS",
    "get_breed_standards_path",
    "get_default_breed_entries",
    "get_cbeewing_preset_entries",
    "get_all_breed_entries",
    "validate_breed_entry",
    "apply_breed_entries",
    "reset_breed_standards_to_defaults",
    "load_custom_breed_standards",
    "has_custom_breed_standards",
    "get_active_primary_breeds",
    "explain_wing_out_of_standard",
]
