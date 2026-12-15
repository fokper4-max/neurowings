"""Нумерация распознанных крыльев по рядам скана."""
from __future__ import annotations

from math import cos, hypot, isfinite, radians, sin, tan
from statistics import median
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    from .data_models import Wing


def _valid_points(wing: Wing) -> list[tuple[float, float]]:
    return [
        (float(x), float(y))
        for x, y in wing.get_active_points()
        if isfinite(x) and isfinite(y) and (x, y) != (0, 0)
    ]


def _safe_center(wing: Wing) -> Optional[Tuple[float, float]]:
    cx, cy = wing.get_center()
    if isfinite(cx) and isfinite(cy):
        return (float(cx), float(cy))
    pts = _valid_points(wing)
    if pts:
        return (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
    return None


def _span_xy(wing: Wing) -> Tuple[float, float]:
    pts = _valid_points(wing)
    if pts:
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w > 0 or h > 0:
            return (w, h)
    if wing.bbox:
        bx1, by1, bx2, by2 = wing.bbox.x1, wing.bbox.y1, wing.bbox.x2, wing.bbox.y2
        if all(map(isfinite, (bx1, by1, bx2, by2))):
            return (abs(bx2 - bx1), abs(by2 - by1))
    return (0.0, 0.0)


def _estimate_row_slope(
    centers: list[tuple[float, float]],
    height: float,
    med_width: float,
) -> float:
    """Оценить общий наклон рядов в диапазоне [-30..+30] градусов по консенсусу пар."""
    n = len(centers)
    if n < 2 or height <= 0:
        return 0.0
    min_dx = 0.5 * med_width if med_width > 0 else 0.0
    # Кандидаты углов: сетка от -30 до +30 градусов с шагом 1 градус.
    angles = list(range(-30, 31))
    best_deg = 0
    best_score = -1.0
    band = 0.55 * height
    for deg in angles:
        rad = radians(deg)
        c, s = cos(rad), sin(rad)
        # Повёрнутые координаты: rx вдоль ряда, ry поперёк ряда.
        rot = [(x * c + y * s, -x * s + y * c) for x, y in centers]
        score = 0.0
        for i in range(n):
            rxi, ryi = rot[i]
            for j in range(i + 1, n):
                drx = abs(rot[j][0] - rxi)
                if drx <= min_dx:
                    continue
                dry = abs(rot[j][1] - ryi)
                if dry < band:
                    # Мягкое взвешивание: чем точнее лежат на одной линии, тем выше вклад.
                    score += 1.0 - (dry / band) * 0.5
        if score > best_score + 1e-9 or (
            abs(score - best_score) <= 1e-9 and abs(deg) < abs(best_deg)
        ):
            best_score = score
            best_deg = deg
    if best_score <= 0.0:
        return 0.0
    # Локальное уточнение угла вокруг best_deg с шагом 0.25 градуса.
    fine_deg = float(best_deg)
    for step in range(-4, 5):
        deg = best_deg + step * 0.25
        rad = radians(deg)
        c, s = cos(rad), sin(rad)
        rot = [(x * c + y * s, -x * s + y * c) for x, y in centers]
        score = 0.0
        for i in range(n):
            rxi, ryi = rot[i]
            for j in range(i + 1, n):
                drx = abs(rot[j][0] - rxi)
                if drx <= min_dx:
                    continue
                dry = abs(rot[j][1] - ryi)
                if dry < band:
                    score += 1.0 - (dry / band) * 0.5
        if score > best_score + 1e-9 or (
            abs(score - best_score) <= 1e-9 and abs(deg) < abs(fine_deg)
        ):
            best_score = score
            fine_deg = deg
    return tan(radians(fine_deg))


def sort_wings_by_rows(wings: list[Wing]) -> list[Wing]:
    """Упорядочить список на месте и вернуть его. Координаты крыльев не меняются."""
    if len(wings) < 2:
        return wings

    valid: list[tuple[tuple[float, float], int, Wing]] = []
    invalid: list[Wing] = []
    for orig_idx, wing in enumerate(wings):
        center = _safe_center(wing)
        if center is None:
            invalid.append(wing)
        else:
            valid.append((center, orig_idx, wing))

    if len(valid) < 2:
        wings[:] = [w for _, _, w in valid] + invalid
        return wings

    by_x = sorted(valid, key=lambda item: (item[0][0], item[0][1], item[1]))
    centers = [center for center, _, _ in by_x]
    spans = [_span_xy(wing) for _, _, wing in by_x]
    widths = [w for w, _ in spans if w > 0 and isfinite(w)]
    heights = [h for _, h in spans if h > 0 and isfinite(h)]
    med_width = median(widths) if widths else 0.0
    if heights:
        height = median(heights)
    else:
        # Если остались только центры, оценим масштаб по расстоянию до соседа.
        height = 0.4 * median(
            min(hypot(x - u, y - v) for j, (u, v) in enumerate(centers) if j != i)
            for i, (x, y) in enumerate(centers)
        )

    slope = _estimate_row_slope(centers, height, med_width)
    cos_a = 1.0 / hypot(1.0, slope)
    # Проецируем по нормали к оценённой линии ряда.
    projected = sorted(((y - slope * x) * cos_a, i) for i, (x, y) in enumerate(centers))
    rows: list[list[int]] = [[]]
    first_y = previous_y = projected[0][0]
    for y, i in projected:
        # Два крыла в одном горизонтальном ряду не стоят строго друг под другом по X.
        same_column = med_width > 0 and any(
            abs(centers[i][0] - centers[k][0]) < 0.45 * med_width for k in rows[-1]
        )
        # Ограничиваем и промежуток до соседа, и общий разброс ряда.
        if rows[-1] and (same_column or y - previous_y > height or y - first_y > 2 * height):
            rows.append([])
            first_y = y
        rows[-1].append(i)
        previous_y = y

    wings[:] = [by_x[i][2] for row in rows for i in sorted(row)] + invalid
    return wings
