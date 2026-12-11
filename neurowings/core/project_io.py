"""Состояние проекта, привязанное к контрольной сумме разметки TPS."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from .data_models import BBox, Wing, WingPoint


FAMILY_FIELDS = ("queen_number", "tergite_color", "apiary", "notes")


def tps_fingerprint(tps):
    path = Path(tps)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def verified_project(image, tps, *, fingerprint=None):
    path = Path(tps).with_suffix(".nw.json")
    if not path.exists():
        return None
    if path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Файл проекта слишком большой")
    data = json.loads(path.read_text("utf-8"))
    if not isinstance(data, dict):
        return None
    if fingerprint is None:
        fingerprint = tps_fingerprint(tps)
    if (data.get("schema") == 1 and data.get("image") == image.path.name
            and "tps_sha256" in data and data["tps_sha256"] == fingerprint):
        return data
    return None


def project_owns_tps(image, tps):
    try:
        data = verified_project(image, tps)
    except (OSError, ValueError):
        return False
    return bool(data and data.get("tps_sha256")
                and data.get("tps_origin", "neurowings") == "neurowings"
                and isinstance(data.get("wings"), list))


def save_project(image, tps, *, external=False):
    path = Path(tps).with_suffix(".nw.json")
    fingerprint = tps_fingerprint(tps)
    if external and (fingerprint is None or fingerprint != image.external_tps_fingerprint):
        return False

    payload = {
        "schema": 1,
        "image": image.path.name,
        "width": image.width,
        "height": image.height,
        "tps_sha256": fingerprint,
        "is_mirrored": image.is_mirrored,
        "rounding_offsets": image.rounding_offsets,
        "tps_preserve_precision": image.tps_preserve_precision,
        "tps_origin": "external" if external else "neurowings",
    }
    payload.update({name: str(getattr(image, name, "") or "") for name in FAMILY_FIELDS})
    if external:
        payload["disabled_tps_rows"] = [
            wing.external_tps_row for wing in image.wings
            if not wing.is_enabled and wing.external_tps_row is not None
        ]
    else:
        payload["wings"] = [asdict(wing) for wing in image.wings]

    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=float).encode("utf-8")
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return True


def load_project(image, tps, *, fingerprint=None):
    data = verified_project(image, tps, fingerprint=fingerprint)
    if data is None:
        return False
    if data.get("tps_origin", "neurowings") != "neurowings":
        disabled_rows = set(data.get("disabled_tps_rows", []))
        for wing in image.wings:
            wing.is_enabled = wing.external_tps_row not in disabled_rows
        for name in FAMILY_FIELDS:
            setattr(image, name, str(data.get(name) or ""))
        return False

    wings = []
    for value in data["wings"]:
        wing = Wing()
        for name in ("points", "points_yolo", "points_stage1", "points_stage2", "points_gt"):
            points = value.get(name, [])
            if len(points) not in (0, 8):
                raise ValueError("Неверное число точек в файле проекта")
            setattr(wing, name, [WingPoint(**point) for point in points])
        wing.point_sources = value.get("point_sources", ["manual"] * 8)
        wing.is_enabled = bool(value.get("is_enabled", True))
        wing.bbox = BBox(**value["bbox"]) if value.get("bbox") else None
        anchor = value.get("p4_balanced_anchor")
        if isinstance(anchor, (list, tuple)) and len(anchor) == 2:
            wing.p4_balanced_anchor = (float(anchor[0]), float(anchor[1]))
        if value.get("p4_style_applied"):
            wing.p4_style_applied = str(value["p4_style_applied"])
        wing.template_points_pending = list(value.get("template_points_pending", []))
        wing.is_mirrored = bool(value.get("is_mirrored", False))
        wings.append(wing)
    image.wings = wings
    image.is_mirrored = bool(data.get("is_mirrored", False))
    offsets = data.get("rounding_offsets")
    if isinstance(offsets, list) and len(offsets) == 2 and all(v in (0, 1) for v in offsets):
        image.rounding_offsets = tuple(offsets)
    image.tps_preserve_precision = bool(data.get("tps_preserve_precision", False))
    if not image.width or not image.height:
        image.width, image.height = data["width"], data["height"]
    for name in FAMILY_FIELDS:
        setattr(image, name, str(data.get(name) or ""))
    return True
