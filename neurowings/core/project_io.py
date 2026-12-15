"""Состояние проекта, привязанное к контрольным суммам скана и разметки TPS."""

import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Dict, List, Union

from .constants import ALLOWED_IMAGE_EXTENSIONS
from .data_models import BBox, Wing, WingPoint
from .landmarks19 import tps_image_names


FAMILY_FIELDS = ("queen_number", "tergite_color", "apiary", "notes", "comb_age")
_POINT_FIELDS = ("points", "points_yolo", "points_stage1", "points_stage2", "points_gt", "points_19")
_MERGED_CACHE_LIMIT = 512
_MERGED_CACHE_LOCK = Lock()
_MERGED_CACHE_READS: Dict[Path, Dict[str, None]] = {}


def make_merged_paths_key(paths: List[Union[str, Path]]) -> str:
    """Получить ключ объединённой семьи независимо от порядка файлов."""
    normalized = sorted(os.path.normcase(str(Path(path).expanduser().resolve())) for path in paths)
    return hashlib.sha256(json.dumps(normalized).encode("utf-8")).hexdigest()


def _read_calc_prefs(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Неверный формат файла настроек")
    return data


def _family_meta(meta: Dict[str, str]) -> Dict[str, str]:
    return {name: str(meta.get(name) or "") for name in FAMILY_FIELDS}


def _sample_measurements(data: dict) -> dict:
    width = data.get("scutum_width_mm")
    counts = data.get("hamuli_counts")
    flags = data.get("extra_venation_flags")
    return {
        "scutum_width_mm": float(width) if type(width) in (float, int) and 0 < width <= sys.float_info.max else None,
        "hamuli_counts": [n for n in counts if type(n) is int and 1 <= n <= 60] if isinstance(counts, list) else [],
        "extra_venation_flags": flags if isinstance(flags, list) and all(type(flag) is bool for flag in flags) else [],
    }


def _restore_sample_metadata(image, data: dict) -> None:
    for name, value in {**_family_meta(data), **_sample_measurements(data)}.items():
        setattr(image, name, value)


def load_merged_meta_cache(paths_key: str) -> Dict[str, str]:
    """Прочитать поля объединённой семьи из настроек."""
    with _MERGED_CACHE_LOCK:
        try:
            path = Path.home() / ".neurowings_calc_prefs.json"
            cache = _read_calc_prefs(path).get("merged_family_meta")
        except (OSError, ValueError):
            return _family_meta({})
        meta = cache.get(paths_key) if isinstance(cache, dict) else None
        if not isinstance(meta, dict):
            return _family_meta({})

        # Учитываем чтение при следующем сохранении, чтобы открытие не меняло файл.
        recent = _MERGED_CACHE_READS.setdefault(path, {})
        recent.pop(paths_key, None)
        recent[paths_key] = None
        if len(recent) > _MERGED_CACHE_LIMIT:
            del recent[next(iter(recent))]
        return _family_meta(meta)


def save_merged_meta_cache(paths_key: str, meta: Dict[str, str]) -> bool:
    """Сохранить поля объединённой семьи вместе с текущими настройками."""
    with _MERGED_CACHE_LOCK:
        try:
            path = Path.home() / ".neurowings_calc_prefs.json"
            prefs = _read_calc_prefs(path)
            cache = prefs.get("merged_family_meta")
            cache = cache if isinstance(cache, dict) else {}
            for key in _MERGED_CACHE_READS.get(path, {}):
                if key in cache:
                    value = cache.pop(key)
                    cache[key] = value
            cache.pop(paths_key, None)
            cache[paths_key] = _family_meta(meta)
            for key in list(cache)[:-_MERGED_CACHE_LIMIT]:
                del cache[key]
            prefs["merged_family_meta"] = cache
            data = json.dumps(prefs, ensure_ascii=False, indent=2).encode("utf-8")
            _write_atomic(path, data)
        except (OSError, ValueError):
            return False
        _MERGED_CACHE_READS.pop(path, None)
        return True


def files_fingerprint(paths) -> str:
    """SHA-256 файла либо последовательности контрольных сумм всех его источников."""
    digests = []
    for path in paths:
        with Path(path).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            digests.append(digest.digest())
    if not digests:
        raise ValueError("Для контрольной суммы нужен хотя бы один файл.")
    if len(digests) == 1:
        return digests[0].hex()
    return hashlib.sha256(b"".join(digests)).hexdigest()


def tps_fingerprint(tps):
    try:
        return files_fingerprint([tps])
    except FileNotFoundError:
        return None


def _scan_stamp(path):
    if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return None
    try:
        info = path.stat()
    except FileNotFoundError:
        return None  # Проба без файла изображения.
    return path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def remember_scan_version(image):
    """Запомнить версию файла при открытии и после поворота в программе."""
    image._opened_scan = _scan_stamp(image.path)


def scan_unchanged(image):
    original = getattr(image, "_opened_scan", None)
    return original is None or original == _scan_stamp(image.path)


def _scan_digest(image, source=None):
    """Читать большой скан один раз за открытие, пока файл не менялся."""
    path = Path(source or image.path)
    stamp = _scan_stamp(path)
    if stamp is None:
        return None
    cached = getattr(image, "_scan_digest_record", None)
    if cached is None or cached[0] != stamp:
        cached = (stamp, files_fingerprint([path]))
        image._scan_digest_record = cached
    return cached[1]


def _scan_matches(image, data):
    # Ранние проекты сохраняли только имя и размеры изображения.
    if image.path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return True
    for axis in ("width", "height"):
        size = getattr(image, axis)
        if size and data.get(axis) and data[axis] != size:
            return False
    return "image_sha256" not in data or data["image_sha256"] == _scan_digest(image)


def _read_project_data(path):
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Файл проекта слишком большой")
    return json.loads(path.read_text("utf-8"))


def _sibling_scans(tps):
    return [path for path in tps.parent.iterdir()
            if path.stem.casefold() == tps.stem.casefold()
            and path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS and path.is_file()]


def tps_reserved_by_sibling(img_path: Path, tps: Path) -> bool:
    """Проверить владельца TPS, в том числе до создания файла проекта."""
    if img_path == tps:
        return False
    try:
        names = tps_image_names(tps)
    except FileNotFoundError:
        names = None
    except (OSError, UnicodeError):
        return True
    if names:
        if names - {img_path.name.casefold(), img_path.stem.casefold()}:
            return True
        if img_path.name.casefold() in names:
            return False

    try:
        data = _read_project_data(tps.with_suffix(".nw.json"))
        owner = data.get("image") if isinstance(data, dict) else None
        if isinstance(owner, str) and Path(owner).name == owner and (img_path.parent / owner).is_file():
            return owner.casefold() != img_path.name.casefold()
    except (OSError, ValueError):
        pass
    # Без расширения в IMAGE одноимённые сканы различить невозможно.
    return names is not None and any(p.name.casefold() != img_path.name.casefold() for p in _sibling_scans(tps))


def neighboring_tps_path(img_path):
    for suffix in (".tps", ".TPS", ".Tps"):
        candidate = img_path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return img_path.with_suffix(".tps")


def find_image_for_tps(tps):
    return next((path for path in _sibling_scans(tps) if not tps_reserved_by_sibling(path, tps)), None)


def _project_paths(image, tps):
    tps = Path(tps)
    standard = tps.with_suffix(".nw.json")
    if image.path == tps or image.path.stem != tps.stem:
        return (standard,)
    return (tps.with_name(image.path.name + ".nw.json"), standard)


def _project_destination(image, tps):
    paths = _project_paths(image, tps)
    if len(paths) == 2 and tps_reserved_by_sibling(image.path, Path(tps)):
        paths = paths[:1]
    for path in paths:
        if path.exists():
            data = _read_project_data(path)
            if isinstance(data, dict) and data.get("image") == image.path.name and "source_sha256" not in data:
                return path, True
    for path in reversed(paths):
        if not path.exists():
            return path, False
    raise FileExistsError(f"Файл {paths[0].name} относится к другой пробе. Замеры доступны в этом сеансе.")


def project_path_for_write(image, tps):
    return _project_destination(image, tps)[0]


def verified_project(image, tps, *, fingerprint=None):
    for path in _project_paths(image, tps):
        if not path.exists():
            continue
        data = _read_project_data(path)
        if not isinstance(data, dict) or data.get("schema") != 1 or data.get("image") != image.path.name:
            continue
        if fingerprint is None and not tps_reserved_by_sibling(image.path, Path(tps)):
            fingerprint = tps_fingerprint(tps)
        if "tps_sha256" in data and data["tps_sha256"] == fingerprint:
            if not _scan_matches(image, data):
                image.tps_load_warning = (
                    f"Скан «{image.path.name}» изменился. Прежние точки и замеры не загружены. "
                    "Верните исходный скан или выполните новое распознавание."
                )
                return None
            return data
    return None


def load_imported_measurements(image, source, fingerprint):
    if image.measurement_source is not None and image.measurement_source != (source, fingerprint):
        _restore_sample_metadata(image, {})
    image.measurement_source = (source, fingerprint)
    path = source.with_name(source.name + ".nw.json")
    if path.exists():
        data = _read_project_data(path)
        if (isinstance(data, dict) and data.get("schema") == 1 and data.get("image") == source.name
                and fingerprint and data.get("source_sha256") == fingerprint):
            _restore_sample_metadata(image, data)


def save_imported_measurements(image):
    from .landmarks19 import drawwing_source_paths

    source, fingerprint = image.measurement_source
    if not fingerprint:
        return False
    try:
        current = files_fingerprint(drawwing_source_paths(source))
    except FileNotFoundError:
        return False
    if current != fingerprint:
        return False
    path = source.with_name(source.name + ".nw.json")
    exists = path.exists()
    if exists:
        data = _read_project_data(path)
        if not isinstance(data, dict) or data.get("image") != source.name or "source_sha256" not in data:
            raise FileExistsError(f"Файл {path.name} относится к другой пробе. Замеры доступны в этом сеансе.")
    payload = {"schema": 1, "image": source.name, "source_sha256": fingerprint}
    payload.update(_family_meta(vars(image)))
    payload.update(_sample_measurements(vars(image)))
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    _write_atomic(path, data, create_only=not exists)
    return True


def project_owns_tps(image, tps):
    try:
        data = verified_project(image, tps)
    except (OSError, ValueError):
        return False
    return bool(data and data.get("tps_sha256")
                and data.get("tps_origin", "neurowings") == "neurowings"
                and isinstance(data.get("wings"), list))


def _wing_record(wing):
    record = asdict(wing)
    # Только старым крыльям, у которых ещё не меняли стиль, нужно своё исключение.
    if wing.p4_raw_sources:
        record.pop("p4_raw_sources")
    if len(wing.points_19) != 19:
        record.pop("points_19")
    # Удалённая точка в памяти хранится как NaN. В строгом JSON ей соответствует null.
    for name in _POINT_FIELDS:
        for point in record.get(name, ()):
            for axis in ("x", "y"):
                if not math.isfinite(point[axis]):
                    point[axis] = None
    if wing.p4_balanced_anchor is not None:
        record["p4_balanced_anchor"] = [v if math.isfinite(v) else None for v in wing.p4_balanced_anchor]
    return record


def save_project(image, tps, *, external=False, image_source=None):
    if image_source is None and not scan_unchanged(image):
        raise OSError("Скан изменился на диске. Откройте его заново.")
    fingerprint = None if tps_reserved_by_sibling(image.path, Path(tps)) else tps_fingerprint(tps)
    if external and (fingerprint is None or fingerprint != image.external_tps_fingerprint):
        return False
    path, exists = _project_destination(image, tps)
    scan_digest = _scan_digest(image, image_source)

    payload = {
        "schema": 1,
        "image": image.path.name,
        "width": image.width,
        "height": image.height,
        "landmark_mode": image.landmark_mode,
        "tps_sha256": fingerprint,
        "is_mirrored": image.is_mirrored,
        "rounding_offsets": image.rounding_offsets,
        "tps_preserve_precision": image.tps_preserve_precision,
        "tps_origin": "external" if external else "neurowings",
    }
    if scan_digest:
        payload["image_sha256"] = scan_digest
    payload.update({name: str(getattr(image, name, "") or "") for name in FAMILY_FIELDS})
    payload.update(_sample_measurements(vars(image)))
    if external:
        payload["disabled_tps_rows"] = [
            wing.external_tps_row for wing in image.wings
            if not wing.is_enabled and wing.external_tps_row is not None
        ]
    else:
        if image.landmark_mode == 19:
            payload["tps19_format"] = image.tps19_format
            payload["tps_decimal_sep"] = image.tps_decimal_sep
        payload["p4_raw_sources"] = True
        payload["wings"] = [_wing_record(wing) for wing in image.wings]

    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=float).encode("utf-8")
    try:
        _write_atomic(path, data, create_only=not exists)
    except FileExistsError:
        # Другой экземпляр успел занять стандартное имя. Проверяем владельца снова.
        path, exists = _project_destination(image, tps)
        _write_atomic(path, data, create_only=not exists)
    return True


def _write_atomic(path: Path, data: bytes, *, create_only=False) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if create_only:
            try:
                os.link(temp, path)
                return
            except FileExistsError:
                raise
            except OSError:
                # На носителе без жёстких ссылок резервируем свободное имя перед заменой.
                with path.open("xb"):
                    pass
        try:
            os.replace(temp, path)
        except OSError:
            if create_only:
                path.unlink(missing_ok=True)
            raise
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_project(image, tps, *, fingerprint=None):
    data = verified_project(image, tps, fingerprint=fingerprint)
    if data is None:
        return False
    if data.get("tps_origin", "neurowings") != "neurowings":
        disabled_rows = set(data.get("disabled_tps_rows", []))
        for wing in image.wings:
            wing.is_enabled = wing.external_tps_row not in disabled_rows
        _restore_sample_metadata(image, data)
        return False

    version = data.get("project_format")
    raw_sources = data.get("p4_raw_sources") is True or (isinstance(version, int) and version >= 2)
    wings = []
    for value in data["wings"]:
        wing = Wing()
        for name in _POINT_FIELDS:
            points = value.get(name, [])
            if len(points) not in (0, 19 if name == "points_19" else 8):
                raise ValueError("Неверное число точек в файле проекта")
            for point in points:
                for axis in ("x", "y"):
                    if point[axis] is None:
                        point[axis] = math.nan
            setattr(wing, name, [WingPoint(**point) for point in points])
        y_origin = value.get("y_origin")
        if y_origin in ("top", "bottom"):
            wing.y_origin = y_origin
        elif wing.points_19 and data.get("height"):
            wing.y_origin = "top"
        wing.point_sources = value.get("point_sources", ["manual"] * 8)
        if len(wing.point_sources) > 3 and wing.point_sources[3] in ("yolo", "stage1"):
            wing.p4_raw_sources = value.get("p4_raw_sources", raw_sources) is True
        wing.tps19_block = value.get("tps19_block")
        wing.is_enabled = bool(value.get("is_enabled", True))
        wing.bbox = BBox(**value["bbox"]) if value.get("bbox") else None
        anchor = value.get("p4_balanced_anchor")
        if isinstance(anchor, (list, tuple)) and len(anchor) == 2:
            wing.p4_balanced_anchor = tuple(math.nan if v is None else float(v) for v in anchor)
        if value.get("p4_style_applied"):
            wing.p4_style_applied = str(value["p4_style_applied"])
        wing.template_points_pending = list(value.get("template_points_pending", []))
        wing.is_mirrored = bool(value.get("is_mirrored", False))
        if value.get("recovery_method") in ("mirror", "padding"):
            wing.recovery_method = value["recovery_method"]
        wings.append(wing)
    landmark_mode = data.get("landmark_mode")
    if landmark_mode is None:
        # Ранние проекты сохраняли наборы точек, но не режим скана.
        landmark_mode = 19 if wings and all(wing.points_19 for wing in wings) else 8
    if landmark_mode not in (8, 19):
        raise ValueError("Неверный режим разметки в файле проекта")
    if landmark_mode == 19 and "tps19_format" not in data:
        # У старого проекта привязка к блокам есть только в прочитанном TPS.
        exported = [wing for wing in wings if wing.is_enabled and not wing.template_points_pending]
        if len(exported) == len(image.wings):
            for wing, source in zip(exported, image.wings):
                wing.tps19_block = source.tps19_block
    image.wings = wings
    image.landmark_mode = landmark_mode
    if "tps19_format" in data:
        image.tps19_format = data["tps19_format"]
    if landmark_mode == 19 and data.get("tps_decimal_sep") in (".", ","):
        image.tps_decimal_sep = data["tps_decimal_sep"]
    image.is_mirrored = bool(data.get("is_mirrored", False))
    offsets = data.get("rounding_offsets")
    if isinstance(offsets, list) and len(offsets) == 2 and all(v in (0, 1) for v in offsets):
        image.rounding_offsets = tuple(offsets)
    image.tps_preserve_precision = bool(data.get("tps_preserve_precision", False))
    if not image.width or not image.height:
        image.width, image.height = data["width"], data["height"]
    _restore_sample_metadata(image, data)
    image.analyze_all_wings()
    return True
