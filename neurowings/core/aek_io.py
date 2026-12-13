#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Импорт и экспорт нативного формата AEK ("Порода пчел 1.0.2").

Особенности формата AEK:
- Первые 8 строк - заголовок:
  L1: путь к изображению
  L2: DPI (по умолчанию 300)
  L3..L4: размеры viewport
  L5: число точек на крыло (8)
  L6: 0
  L7..L8: позиция прокрутки
- Начиная с 9-й строки идут пары координат "<x> <y>" (8 строк на каждое крыло).
- В нативном AEK ось Y направлена вниз (прямые экранные пиксели).
- В части файлов (например, сконвертированных из TPS) Y может быть отрицательным
  (y_aek = y_img - H), при этом ось Y по-прежнему направлена вниз.
- Расчет индексов CI/DsA/HI выполняется на точных субпиксельных координатах
  (x_aek, -y_aek) без округления до целых пикселей для совпадения до 0.0001
  с программой "Порода пчел 1.0.2".
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .calculations import (
    calculate_dsa_excel,
    calculate_indices,
    check_wing_orientation,
    dist,
    get_problem_points,
    identify_breed,
)
from .constants import ALLOWED_IMAGE_EXTENSIONS, BBOX_MARGIN, NUM_POINTS
from .data_models import BBox, ImageData, Wing, WingAnalysis, WingPoint
from .image_io import image_size
from .project_io import _write_atomic, tps_fingerprint

DEFAULT_AEK_DPI = 300


def _decode_aek_bytes(raw: bytes) -> str:
    """Декодировать содержимое AEK (utf-8-sig, при ошибке - cp1251)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1251")


def _parse_dpi(raw_value: str) -> int:
    """Извлечь DPI из 2-й строки заголовка AEK (по умолчанию 300)."""
    token = raw_value.strip().replace(",", ".")
    if not token:
        return DEFAULT_AEK_DPI
    try:
        parsed = int(round(float(token)))
        return parsed if parsed > 0 else DEFAULT_AEK_DPI
    except ValueError:
        return DEFAULT_AEK_DPI


def _format_aek_coord(value: float) -> str:
    """Отформатировать координату в нативном стиле 'Порода пчел 1.0.2' (%.6g, точка)."""
    val = 0.0 if value == 0.0 else float(value)
    return f"{val:.6g}"


def _analyze_aek_wing(pts_raw: List[Tuple[float, float]]) -> WingAnalysis:
    """
    Вычислить WingAnalysis напрямую по субпиксельным координатам (x_aek, -y_aek)
    без округления, с той же геометрической валидацией и классификацией пород,
    что в Wing.analyze().
    """
    pts_calc = [(float(x), -float(y)) for x, y in pts_raw]

    reason = ""
    if len(pts_calc) != NUM_POINTS or not all(
        math.isfinite(x) and math.isfinite(y) for x, y in pts_calc
    ):
        reason = "Не все 8 точек расставлены на крыле"
    elif any(
        math.hypot(x - u, y - v) < 1e-6
        for i, (x, y) in enumerate(pts_calc)
        for u, v in pts_calc[i + 1 :]
    ):
        reason = "Совпавшие точки (проверьте разметку 8 точек)"
    elif (
        max(
            abs(
                (x - pts_calc[0][0]) * (v - pts_calc[0][1])
                - (y - pts_calc[0][1]) * (u - pts_calc[0][0])
            )
            for x, y in pts_calc[1:]
            for u, v in pts_calc[1:]
        )
        < 1e-6
    ):
        reason = "Вырожденная геометрия (точки лежат на одной прямой)"
    elif (
        dist(pts_calc[0], pts_calc[1]) < 1.0
        or dist(pts_calc[2], pts_calc[3]) < 1.0
        or dist(pts_calc[5], pts_calc[6]) < 0.5
    ):
        reason = "Слишком короткий отрезок жилки (точки стоят вплотную друг к другу)"

    if reason:
        return WingAnalysis(
            is_valid=False,
            invalid_reason=reason,
            problem_points=list(range(NUM_POINTS)),
        )

    indices = calculate_indices(pts_calc)
    breeds, index_valid = identify_breed(indices["CI"], indices["DsA"], indices["HI"])
    problem_points = get_problem_points(index_valid)
    _, projection = calculate_dsa_excel(pts_calc)
    orient = check_wing_orientation(pts_calc)

    return WingAnalysis(
        is_valid=True,
        invalid_reason="",
        CI=indices["CI"],
        DsA=indices["DsA"],
        HI=indices["HI"],
        breeds=breeds,
        index_valid=index_valid,
        problem_points=problem_points,
        is_identified=len(breeds) > 0,
        projection=projection,
        orientation_warning=str(orient.get("warning", "")),
    )


def parse_aek_file(aek_path: Union[Path, str]) -> Dict[str, Any]:
    """
    Разобрать файл AEK формата "Порода пчел 1.0.2".

    Возвращает словарь:
        {
            "image_path": str,
            "dpi": int,
            "wings_raw": List[List[Tuple[float, float]]],
            "has_negative_y": bool,
            "header": List[str],
        }
    """
    path = Path(aek_path)
    if not path.exists():
        raise FileNotFoundError(f"AEK: файл не найден: {path}")

    text = _decode_aek_bytes(path.read_bytes())
    lines = text.splitlines()

    if len(lines) < 8:
        raise ValueError(
            f"AEK: поврежденный заголовок - ожидается минимум 8 строк, получено {len(lines)}"
        )

    header = lines[:8]
    image_path_str = header[0].strip()
    dpi = _parse_dpi(header[1])

    coords: List[Tuple[float, float]] = []
    for line_no, raw_line in enumerate(lines[8:], start=9):
        stripped = raw_line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        if len(fields) != 2:
            raise ValueError(
                f"AEK: поврежденная строка координат #{line_no}: {stripped!r}"
            )
        try:
            x = float(fields[0].replace(",", "."))
            y = float(fields[1].replace(",", "."))
        except ValueError as exc:
            raise ValueError(
                f"AEK: некорректные числа в строке #{line_no}: {stripped!r}"
            ) from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(
                f"AEK: недопустимые (NaN/Inf) координаты в строке #{line_no}"
            )
        coords.append((x, y))

    full_wings = len(coords) // NUM_POINTS
    if full_wings == 0:
        raise ValueError(
            f"AEK: не найдено ни одного полного крыла "
            f"(нужно минимум {NUM_POINTS} точек, найдено {len(coords)})"
        )

    wings_raw: List[List[Tuple[float, float]]] = [
        coords[i * NUM_POINTS : (i + 1) * NUM_POINTS]
        for i in range(full_wings)
    ]
    has_negative_y = any(y < 0.0 for wing_pts in wings_raw for _, y in wing_pts)

    return {
        "image_path": image_path_str,
        "dpi": dpi,
        "wings_raw": wings_raw,
        "has_negative_y": has_negative_y,
        "header": header,
    }


def load_aek_into_image(aek_path: Union[Path, str], img_data: ImageData) -> int:
    """
    Загрузить разметку из файла AEK в объект ImageData с точным расчетом
    морфометрических индексов без округления координат.

    Возвращает количество загруженных крыльев.
    """
    parsed = parse_aek_file(aek_path)
    wings_raw: List[List[Tuple[float, float]]] = parsed["wings_raw"]
    has_negative_y: bool = parsed["has_negative_y"]

    # Если размеры изображения еще не заполнены, но img_data.path - реальная картинка, подтянем размер
    if img_data.height <= 0 and img_data.path:
        try:
            img_path = Path(img_data.path)
            if img_path.is_file() and img_path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                w_det, h_det = image_size(img_path)
                if img_data.width <= 0:
                    img_data.width = int(w_det)
                img_data.height = int(h_det)
        except Exception:
            pass

    min_all_y = min(y for wing_pts in wings_raw for _, y in wing_pts)

    if has_negative_y:
        if img_data.height > 0:
            # y_img = img_data.height + y_aek; если min_y все равно < 0 (multi-scan),
            # применяем параллельный сдвиг без сплющивания геометрии крыла
            y_offset = max(float(img_data.height), -min_all_y)
        else:
            # Импорт без картинки: параллельный сдвиг (индексы CI/DsA/HI инвариантны к сдвигу Y)
            y_offset = -min_all_y + 100.0
    else:
        y_offset = 0.0

    pad = float(BBOX_MARGIN)
    loaded_wings: List[Wing] = []

    for pts_raw in wings_raw:
        img_coords = [(float(x), float(y) + y_offset) for x, y in pts_raw]
        wing_points = [WingPoint(x, y) for x, y in img_coords]
        wing_points_gt = [WingPoint(x, y) for x, y in img_coords]

        xs = [x for x, _ in img_coords]
        ys = [y for _, y in img_coords]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        x1 = max(0.0, min_x - pad) if min_x >= 0.0 else (min_x - pad)
        y1 = max(0.0, min_y - pad) if min_y >= 0.0 else (min_y - pad)
        bbox = BBox(x1=x1, y1=y1, x2=max_x + pad, y2=max_y + pad)

        analysis = _analyze_aek_wing(pts_raw)

        loaded_wings.append(
            Wing(
                points=wing_points,
                points_gt=wing_points_gt,
                point_sources=["gt"] * NUM_POINTS,
                bbox=bbox,
                is_enabled=True,
                analysis=analysis,
            )
        )

    img_data.wings = loaded_wings
    img_data.landmark_mode = NUM_POINTS
    img_data.tps19_format = None
    img_data.tps_decimal_sep = ","
    img_data.is_processed = True
    img_data.is_modified = False
    img_data.source_format = "aek"
    img_data.analysis_results = {}
    return len(loaded_wings)


def save_aek_from_wings(
    wings: List[Wing],
    image_path_str: str,
    width: int,
    height: int,
    aek_path: Union[Path, str],
    *,
    overwrite_sha256: Optional[str] = None,
) -> Path:
    """
    Сохранить список крыльев в нативный файл AEK формата "Порода пчел 1.0.2".

    Использует атомарную запись (mkstemp + fsync + os.replace),
    переносы строк CRLF и кодировку cp1251 с fallback в utf-8.
    """
    path = Path(aek_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    l1 = str(image_path_str or "").replace("\\", "/")
    h_eff = max(int(height or 0), 1000)
    w_eff = max(int(width or 0), 1000)
    l3 = str(max(1000, int(round(h_eff * 5.85))))
    l4 = str(max(1000, int(round(w_eff * 3.2))))

    lines: List[str] = [
        l1,
        str(DEFAULT_AEK_DPI),
        l3,
        l4,
        str(NUM_POINTS),
        "0",
        "0",
        "0",
    ]

    for wing in wings or []:
        if not wing.is_enabled or wing.template_points_pending:
            continue
        pts = wing.get_active_points()
        if len(pts) != NUM_POINTS:
            continue
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
            continue
        for x, y in pts:
            lines.append(f"{_format_aek_coord(x)} {_format_aek_coord(y)}")

    if len(lines) == 8:
        raise ValueError("Нет полных крыльев для экспорта в .aek.")
    text = "\r\n".join(lines) + "\r\n"
    try:
        payload = text.encode("cp1251")
    except UnicodeEncodeError:
        payload = text.encode("utf-8")

    if overwrite_sha256 is not None:
        if path.is_symlink() or tps_fingerprint(path) != overwrite_sha256:
            raise OSError("Файл изменился. Выберите его заново.")
        # Не заменяем старые резервные копии при повторном экспорте.
        original = path.read_bytes()
        backup = path.with_name(path.name + ".bak")
        index = 1
        while backup.exists() or backup.is_symlink():
            index += 1
            backup = path.with_name(f"{path.name}.{index}.bak")
        _write_atomic(backup, original, create_only=True)
        if tps_fingerprint(path) != overwrite_sha256:
            raise OSError("Файл изменился во время экспорта. Выберите его заново.")
    _write_atomic(path, payload, create_only=overwrite_sha256 is None)
    return path


def save_aek_from_image(img_data: ImageData, aek_path: Union[Path, str], *,
                        overwrite_sha256: Optional[str] = None) -> Path:
    """Сохранить разметку ImageData в файл AEK формата 'Порода пчел 1.0.2'."""
    image_path_str = str(img_data.path) if img_data.path else ""
    width = int(getattr(img_data, "width", 0) or 0)
    height = int(getattr(img_data, "height", 0) or 0)

    if (width <= 0 or height <= 0) and img_data.path:
        try:
            img_path = Path(img_data.path)
            if img_path.is_file() and img_path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                w_det, h_det = image_size(img_path)
                if width <= 0:
                    width = int(w_det)
                if height <= 0:
                    height = int(h_det)
        except Exception:
            pass

    return save_aek_from_wings(
        wings=list(img_data.wings or []),
        image_path_str=image_path_str,
        width=width,
        height=height,
        aek_path=Path(aek_path),
        overwrite_sha256=overwrite_sha256,
    )
