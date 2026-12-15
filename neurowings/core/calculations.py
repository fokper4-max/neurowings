#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Расчёт морфометрических индексов (правильно как в NeuroWings_v1_8_1 + Excel)

Проверено на 58 WD.tps (первые 8 точек):
  CI=1.896427073094
  HI=0.751669046973
  DsA=-0.728874236276   <- ПРАВИЛЬНО (как в 58.xlsm)

ВАЖНО:
- calculate_dsa_excel() возвращает (DsA, proj), где proj = (x,y) - проекция P3 на линию P1-P2.
- Это именно тот формат, который UI использует для отрисовки "дискоидального" (линия P3->proj).
"""

from __future__ import annotations

from bisect import bisect_left
from itertools import combinations
from typing import List, Tuple, Dict, Optional
import numpy as np
import math
import logging

from .constants import BREEDS, INDEX_POINTS

logger = logging.getLogger("NeuroWings")

Point = Tuple[float, float]

KAUSCHE_IDEAL_DEG = 151.0
KAUSCHE_MIN_DEG = 145.0
KAUSCHE_MAX_DEG = 157.0


def measure_kausche_angle(points: List[Point]) -> Optional[float]:
    """Измерить угол P5-P6-P7 или вернуть None, если отрезки непригодны."""
    if len(points) != 8:
        return None
    try:
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
            return None
        (x5, y5), (x6, y6), (x7, y7) = [(float(x), float(y)) for x, y in points[4:7]]
    except (TypeError, ValueError, OverflowError):
        return None

    ax, ay = x5 - x6, y5 - y6
    bx, by = x7 - x6, y7 - y6
    length_a, length_b = math.hypot(ax, ay), math.hypot(bx, by)
    if not (1e-9 < length_a < math.inf and 1e-9 < length_b < math.inf):
        return None

    ax, ay = ax / length_a, ay / length_a
    bx, by = bx / length_b, by / length_b
    return math.degrees(math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by))


def calculate_kausche_angle(points: List[Point]) -> float:
    """Вычислить угол в градусах с прежним значением 0.0 при ошибке."""
    return measure_kausche_angle(points) or 0.0


def is_kausche_outlier(angle_deg: float, allow_zero: bool = False) -> bool:
    """Проверить, выходит ли измеренный угол Кауше за пределы нормы."""
    return (
        math.isfinite(angle_deg)
        and (angle_deg > 0.0 or (allow_zero and angle_deg == 0.0))
        and not (KAUSCHE_MIN_DEG <= angle_deg <= KAUSCHE_MAX_DEG)
    )


def dist(p1: Point, p2: Point) -> float:
    """Вычислить евклидово расстояние между двумя точками"""
    if p1 is None or p2 is None:
        logger.warning("Попытка вычислить расстояние для None точки")
        return 0.0
    try:
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    except (TypeError, IndexError) as e:
        logger.error(f"Ошибка при вычислении расстояния: {e}")
        return 0.0


def project_point_to_line(p: Point, a: Point, b: Point) -> Point:
    """Проекция точки p на прямую через a->b"""
    if p is None or a is None or b is None:
        logger.warning("Попытка проекции с None точкой")
        return (0.0, 0.0)

    try:
        ax, ay = a
        bx, by = b
        px, py = p

        vx = bx - ax
        vy = by - ay
        vv = vx * vx + vy * vy
        if vv < 1e-12:
            logger.debug("Точки a и b стоят слишком близко или совпадают (проекция невозможна)")
            return (0.0, 0.0)

        t = ((px - ax) * vx + (py - ay) * vy) / vv
        return (ax + t * vx, ay + t * vy)
    except (TypeError, ValueError) as e:
        logger.error(f"Ошибка при проекции точки: {e}")
        return (0.0, 0.0)


def calculate_dsa_excel(points: List[Point]) -> Tuple[float, Point]:
    """
    DsA по Excel-формуле:

      proj = proj(P3 на P1-P2)
      K2 = (projY - P3Y) / (projX - P3X)
      K3 = (projY - P8Y) / (projX - P8X)
      DsA = -deg(atan((K2-K3)/(1+K3*K2)))

    Точки (8 шт): P1..P8 в порядке 1..8.
    """
    if not isinstance(points, (list, tuple)) or len(points) != 8:
        return 0.0, (0.0, 0.0)

    p1, p2, p3, p4, p5, p6, p7, p8 = points

    proj = project_point_to_line(p3, p1, p2)

    dx_p3 = proj[0] - p3[0]
    dy_p3 = proj[1] - p3[1]
    dx_p8 = proj[0] - p8[0]
    dy_p8 = proj[1] - p8[1]

    if abs(dx_p3) < 1e-10:
        K2 = 1e10 if dy_p3 > 0 else -1e10
    else:
        K2 = dy_p3 / dx_p3

    if abs(dx_p8) < 1e-10:
        K3 = 1e10 if dy_p8 > 0 else -1e10
    else:
        K3 = dy_p8 / dx_p8

    denominator = 1 + K3 * K2
    if abs(denominator) < 1e-10:
        DsA = 90.0 if (K2 - K3) > 0 else -90.0
    else:
        DsA = -float(np.degrees(np.arctan((K2 - K3) / denominator)))

    return float(DsA), proj


def calculate_indices(points: List[Point]) -> Dict[str, float]:
    """
    CI = dist(P5,P6) / dist(P6,P7)
    HI = dist(P5,P7) / dist(P3,P4)
    DsA = calculate_dsa_excel
    """
    if not isinstance(points, (list, tuple)) or len(points) != 8:
        return {"CI": 0.0, "DsA": 0.0, "HI": 0.0}

    p1, p2, p3, p4, p5, p6, p7, p8 = points

    d56 = dist(p5, p6)
    d67 = dist(p6, p7)
    ci = d56 / d67 if d67 > 1e-12 else 0.0

    d57 = dist(p5, p7)
    d34 = dist(p3, p4)
    hi = d57 / d34 if d34 > 1e-12 else 0.0

    dsa, _ = calculate_dsa_excel(points)

    return {"CI": float(ci), "DsA": float(dsa), "HI": float(hi)}


def identify_breed(CI: float, DsA: float, HI: float):
    """
    Возвращает 2 значения, как ожидает data_models.py:
      (breeds_found, index_valid)
    """
    breeds_found: List[str] = []
    index_valid = {"CI": False, "DsA": False, "HI": False}

    for name, ranges in BREEDS.items():
        ci_ok = ranges["CI"][0] <= CI <= ranges["CI"][1]
        dsa_ok = ranges["DsA"][0] <= DsA <= ranges["DsA"][1]
        hi_ok = ranges["HI"][0] <= HI <= ranges["HI"][1]

        if ci_ok:
            index_valid["CI"] = True
        if dsa_ok:
            index_valid["DsA"] = True
        if hi_ok:
            index_valid["HI"] = True

        if ci_ok and dsa_ok and hi_ok:
            breeds_found.append(name)

    return breeds_found, index_valid


def get_problem_points(index_valid: Dict[str, bool]) -> List[int]:
    problem_points = set()
    for index_name, is_valid in index_valid.items():
        if not is_valid and index_name in INDEX_POINTS:
            problem_points.update(INDEX_POINTS[index_name])
    return list(problem_points)


def ci_to_alpatov(ci: float) -> float:
    if ci <= 0:
        return 0.0
    return float((0.0381 * ci + 0.9982) / ci)


def ci_to_alpatov_classic(ci: float) -> float:
    """Классический кубитальный индекс в процентах по В. В. Алпатову (b/a * 100% = 100 / CI)."""
    if ci is None or not math.isfinite(float(ci)) or float(ci) <= 0:
        return 0.0
    return float(100.0 / float(ci))


def calculate_ruttner_classes(dsa_values: List[float]) -> Dict[str, float]:
    """
    Классификация дискоидального смещения (DsA) по Ф. Руттнеру:
      '-' (отрицательное): DsA < -0.5°
      '0' (нейтральное):  -0.5° <= DsA <= +0.5°
      '+' (положительное): DsA > +0.5°
    """
    valid = [float(v) for v in (dsa_values or []) if v is not None and math.isfinite(float(v))]
    total = len(valid)
    if total == 0:
        return {
            "minus": 0, "zero": 0, "plus": 0, "total": 0,
            "pct_minus": 0.0, "pct_zero": 0.0, "pct_plus": 0.0,
        }
    minus_cnt = sum(1 for v in valid if v < -0.5)
    zero_cnt = sum(1 for v in valid if -0.5 <= v <= 0.5)
    plus_cnt = sum(1 for v in valid if v > 0.5)
    return {
        "minus": minus_cnt,
        "zero": zero_cnt,
        "plus": plus_cnt,
        "total": total,
        "pct_minus": 100.0 * minus_cnt / total,
        "pct_zero": 100.0 * zero_cnt / total,
        "pct_plus": 100.0 * plus_cnt / total,
    }


def check_wing_orientation(points: List[Point]) -> Dict[str, object]:
    """
    Проверка топологии и ориентации 8 точек крыла (в экранных или WingsDig координатах).
    Проверяет:
    - не перепутаны ли местами точки 3 и 4 (в норме проекция P4 ближе к P1, чем P3: t_p4 < t_p3);
    - порядок точек кубитальной ячейки P5 -> P6 -> P7 вдоль оси P1 -> P2.
    """
    if not isinstance(points, (list, tuple)) or len(points) != 8:
        return {"is_standard": False, "is_swapped_p3_p4": False, "is_inverted_cubital": False, "warning": "Не хватает точек крыла (нужно 8)"}

    p1, p2, p3, p4, p5, p6, p7, p8 = points
    vx = p2[0] - p1[0]
    vy = p2[1] - p1[1]
    vv = vx * vx + vy * vy
    if vv < 1e-6:
        return {"is_standard": False, "is_swapped_p3_p4": False, "is_inverted_cubital": False, "warning": "Точки 1 и 2 стоят слишком близко или совпадают"}

    def _proj_t(pt: Point) -> float:
        return ((pt[0] - p1[0]) * vx + (pt[1] - p1[1]) * vy) / vv

    t3 = _proj_t(p3)
    t4 = _proj_t(p4)
    t5 = _proj_t(p5)
    t6 = _proj_t(p6)
    t7 = _proj_t(p7)

    swapped_p3_p4 = t3 < t4
    # Равные проекции могут соответствовать разным точкам на поперечной жилке.
    inverted_cubital = t5 > t7 or t6 < t5 - 1e-9 or t6 > t7 + 1e-9
    warnings = []
    if swapped_p3_p4:
        warnings.append("Возможно, перепутаны точки 3 и 4")
    if t5 > t7:
        warnings.append("Точки 5, 6, 7 стоят в обратном порядке")
    elif inverted_cubital:
        warnings.append("Проверьте порядок точек 5, 6 и 7")

    return {
        "is_standard": not (swapped_p3_p4 or inverted_cubital),
        "is_swapped_p3_p4": swapped_p3_p4,
        "is_inverted_cubital": inverted_cubital,
        "warning": "; ".join(warnings),
    }


def calculate_breed_distance(ci: float, dsa: float, hi: float, breed_name: str) -> float:
    """
    Нормированное 3D-расстояние от (ci, dsa, hi) до центра эталонного диапазона породы.
    Значение <= 1.0 означает попадание внутрь эталонного эллипсоида породы.
    """
    from .constants import BREED_RANGES
    if breed_name not in BREED_RANGES:
        return float("inf")
    ranges = BREED_RANGES[breed_name]
    d2 = 0.0
    for val, key in ((ci, "CI"), (dsa, "DsA"), (hi, "HI")):
        lo, hi_bound = ranges[key]
        center = 0.5 * (lo + hi_bound)
        half = max(1e-6, 0.5 * (hi_bound - lo))
        d2 += ((float(val) - center) / half) ** 2
    return float(math.sqrt(d2 / 3.0))


# Совместимость с core/__init__.py (если импортирует эти имена)
def calculate_ci(points: List[Point]) -> float:
    return calculate_indices(points).get("CI", 0.0)


def calculate_hi(points: List[Point]) -> float:
    return calculate_indices(points).get("HI", 0.0)


def calculate_dsa(points: List[Point]) -> float:
    return calculate_indices(points).get("DsA", 0.0)


def get_breed_scores(
    CI: Optional[float] = None,
    DsA: Optional[float] = None,
    HI: Optional[float] = None,
    points: Optional[List[Point]] = None,
) -> Dict[str, float]:
    if points is not None:
        idx = calculate_indices(points)
        CI = idx.get("CI", 0.0)
        DsA = idx.get("DsA", 0.0)
        HI = idx.get("HI", 0.0)

    if CI is None or DsA is None or HI is None:
        return {}

    def score_in_range(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        if lo <= val <= hi:
            return 1.0
        width = hi - lo
        dist_out = (lo - val) if val < lo else (val - hi)
        s = 1.0 - (dist_out / width)
        return float(max(0.0, min(1.0, s)))

    scores: Dict[str, float] = {}
    for breed, ranges in BREEDS.items():
        s_ci = score_in_range(float(CI), *ranges["CI"])
        s_dsa = score_in_range(float(DsA), *ranges["DsA"])
        s_hi = score_in_range(float(HI), *ranges["HI"])
        scores[breed] = float((s_ci + s_dsa + s_hi) / 3.0)

    return scores



def calculate_breed_probability_parts(
    ci_values: List[float],
    dsa_values: List[float],
    hi_values: List[float],
    breed_name: str,
) -> Dict[str, float]:
    """
    Рассчитать доли перекрытия расчётных диапазонов семьи с эталоном породы по CI, DsA и HI
    и их произведение (как в Excel «Порода по крыльям» v.2.5, лист «Результаты», K23:K26).

    Возвращает словарь {"ci": p_ci, "dsa": p_dsa, "hi": p_hi, "total": p_ci * p_dsa * p_hi} (в долях 0..1).
    """
    from .constants import BREED_RANGES

    if breed_name not in BREED_RANGES:
        return {"ci": 0.0, "dsa": 0.0, "hi": 0.0, "total": 0.0}

    def _mean_stdev(values: List[float]) -> Tuple[float, float]:
        vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        if not vals:
            return 0.0, 0.0
        mean = float(np.mean(vals))
        if len(vals) > 1:
            stdev = float(np.std(vals, ddof=1))
            stdev = float(round(stdev, 3))  # Excel: ROUND(STDEV(...),3)
        else:
            stdev = 0.0
        return mean, stdev

    def _fraction(mean: float, stdev: float, bounds: Tuple[float, float]) -> float:
        lo = mean - stdev * 1.96
        hi = mean + stdev * 1.96
        low, high = bounds
        span = hi - lo
        if span == 0:
            # При усреднении 24 значений 1.73 получается 1.7299999999999998.
            eps = 1e-9
            return float(low - eps <= mean <= high + eps)
        return max(0.0, min(hi, high) - max(lo, low)) / span

    ci_mean, ci_sd = _mean_stdev(ci_values)
    dsa_mean, dsa_sd = _mean_stdev(dsa_values)
    hi_mean, hi_sd = _mean_stdev(hi_values)

    br = BREED_RANGES[breed_name]
    p_ci = _fraction(ci_mean, ci_sd, br["CI"])
    p_dsa = _fraction(dsa_mean, dsa_sd, br["DsA"])
    p_hi = _fraction(hi_mean, hi_sd, br["HI"])
    total = float(p_ci * p_dsa * p_hi)
    return {
        "ci": float(p_ci),
        "dsa": float(p_dsa),
        "hi": float(p_hi),
        "total": total,
    }


def calculate_breed_probability(
    ci_values: List[float],
    dsa_values: List[float],
    hi_values: List[float],
    breed_name: str
) -> float:
    """
    Рассчитать перекрытие с эталоном по формуле Excel (58 WD.xlsm, лист "Результаты", K23:K26).

    Excel делает так:
    - Считает среднее и STDEV (выборочное, ddof=1) по значениям (как на листе "Индексы")
    - STDEV округляется до 3 знаков (ROUND(...,3))
    - Диапазон промеров от mean - stdev*1.96 до mean + stdev*1.96
    - Перекрытие = (объём пересечения интервала семьи с диапазонами породы по CI, DsA, HI)
                    / (объём интервала семьи)
    """
    return calculate_breed_probability_parts(ci_values, dsa_values, hi_values, breed_name)["total"]


# =============================================================================
# СТИЛЬ ПОСТАНОВКИ ТОЧКИ 4 (P4 - ОСТРАЯ РАЗВИЛКА ЖИЛОК ДЛЯ HI)
# =============================================================================

P4_STYLE_BALANCED = "balanced"
P4_STYLE_KARTASHOV = "kartashov_axes"
P4_STYLE_CBEEWING = "cbeewing_inner"

P4_STYLE_LABELS: Dict[str, str] = {
    P4_STYLE_BALANCED: "Стандарт NeuroWings (баланс)",
    P4_STYLE_KARTASHOV: "По осям жилок («Порода по крыльям» v.2.5, Рис. 15)",
    P4_STYLE_CBEEWING: "Внутренний угол (CBeeWing)",
}

P4_STYLE_SHORT_LABELS: Dict[str, str] = {
    P4_STYLE_BALANCED: "баланс NeuroWings",
    P4_STYLE_KARTASHOV: "оси жилок («Порода по крыльям» v.2.5)",
    P4_STYLE_CBEEWING: "угол ячейки (CBeeWing)",
}

_P4_STYLE_DELTAS: Dict[str, float] = {
    P4_STYLE_BALANCED: 0.0,
    P4_STYLE_KARTASHOV: -0.0087,  # К пересечению осей тёмных жилок по «Порода по крыльям» v.2.5, эталон 4800 DPI
    P4_STYLE_CBEEWING: +0.0060,   # Глубже во внутренний угол просвета ячейки (школа CooRecorder / CBeeWing)
}


def normalize_p4_style(style: Optional[str]) -> str:
    """Нормализовать код стиля постановки точки 4 ('balanced', 'kartashov_axes', 'cbeewing_inner')."""
    s = str(style or "").strip().lower()
    if s in _P4_STYLE_DELTAS:
        return s
    return P4_STYLE_BALANCED


def p4_style_delta_span(style: Optional[str]) -> float:
    """Вернуть относительный сдвиг точки P4 вдоль биссектрисы развилки (в долях от длины крыла P1-P2)."""
    return float(_P4_STYLE_DELTAS[normalize_p4_style(style)])


def valid_p4_inputs(points: List[Point]) -> bool:
    """Для сдвига P4 нужны ось P1-P2 и обе жилки P3-P4-P5."""
    return len(points) == 8 and all(math.isfinite(x) and math.isfinite(y) for x, y in points[:5])


def apply_p4_style_to_points(
    base_points: List[Point],
    style: Optional[str] = P4_STYLE_BALANCED,
) -> List[Point]:
    """
    Применить выбранную школу постановки точки 4 (P4) к 8 базовым точкам крыла (в режиме balanced).
    Сдвигает только P4 (индекс 3) вдоль биссектрисы развилки жилок P4->P3 и P4->P5;
    остальные 7 точек (и CI, и DsA) остаются полностью неизменными.
    """
    out = [(float(x), float(y)) for x, y in (base_points or [])]
    if not valid_p4_inputs(out):
        return out
    delta = p4_style_delta_span(style)
    if abs(delta) < 1e-9:
        return out

    p1x, p1y = out[0]
    p2x, p2y = out[1]
    span = float(np.hypot(p2x - p1x, p2y - p1y))
    if span < 20.0:
        return out

    p3x, p3y = out[2]
    p4x, p4y = out[3]
    p5x, p5y = out[4]

    v43x, v43y = p3x - p4x, p3y - p4y
    n43 = float(np.hypot(v43x, v43y))
    v45x, v45y = p5x - p4x, p5y - p4y
    n45 = float(np.hypot(v45x, v45y))
    if n43 < 1e-3 or n45 < 1e-3:
        return out

    bx = v43x / n43 + v45x / n45
    by = v43y / n43 + v45y / n45
    nb = float(np.hypot(bx, by))
    if nb < 1e-3:
        return out

    bx /= nb
    by /= nb
    shift = delta * span
    nx, ny = p4x + shift * bx, p4y + shift * by
    if math.isfinite(nx) and math.isfinite(ny):
        out[3] = (nx, ny)
    return out


# Границы классов с листа «Графики» книги «Порода по крыльям» v.2.5 (А. Б. Карташёв)
# (Руттнер для КИ, Крубер для ДС и ГИ).
KARTASHOV_CI_BOUNDS: Tuple[float, ...] = (
    0.71, 0.76, 0.81, 0.87, 0.93, 1.00, 1.07, 1.14, 1.22, 1.31,
    1.40, 1.50, 1.61, 1.73, 1.86, 2.00, 2.16, 2.33, 2.53, 2.75,
    3.00, 3.29, 3.62, 4.00, 4.45, 5.00, 5.67, 6.50, 7.57, 9.00, 10.50,
)
KARTASHOV_DSA_BOUNDS: Tuple[float, ...] = (
    -16.29, -15.31, -14.33, -13.36, -12.39, -11.42, -10.46, -9.50, -8.54, -7.59,
    -6.63, -5.68, -4.73, -3.78, -2.84, -1.89, -0.95, 0.00, 0.95, 1.89,
    2.84, 3.78, 4.73, 5.68, 6.63, 7.59, 8.54, 9.50, 10.46, 11.42, 12.39,
)
KARTASHOV_HI_BOUNDS: Tuple[float, ...] = (
    0.600, 0.616, 0.630, 0.648, 0.666, 0.685, 0.704, 0.724, 0.744, 0.765,
    0.786, 0.807, 0.829, 0.852, 0.875, 0.899, 0.923, 0.948, 0.974, 1.000,
    1.027, 1.053, 1.083, 1.113, 1.143, 1.174, 1.206, 1.239, 1.272, 1.308,
    1.344, 1.381, 1.420,
)


def _find_ruttner_ci_peaks(
    counts: List[int], eval_breed: Optional[str] = None
) -> Tuple[List[Dict[str, object]], float]:
    padded = [0, *counts, 0]
    neighborhoods = list(zip(padded, padded[1:], padded[2:]))
    local_counts = [left + center + right for left, center, right in neighborhoods]
    smoothed = [0.25 * left + 0.5 * center + 0.25 * right for left, center, right in neighborhoods]
    min_peak_height = 0.20 * max(smoothed)
    candidates = [
        index for index, height in enumerate(smoothed)
        if local_counts[index] >= 2
        and height >= min_peak_height
        and (index == 0 or height >= smoothed[index - 1])
        and (index == len(smoothed) - 1 or height >= smoothed[index + 1])
    ]

    breed_peak_classes = set()
    if eval_breed in BREEDS:
        ci_lo, ci_hi = BREEDS[eval_breed]["CI"]
        breed_peak_classes = {
            index for index in candidates
            if KARTASHOV_CI_BOUNDS[index] <= ci_hi
            and (eval_breed == "Mellifera" or ci_lo <= KARTASHOV_CI_BOUNDS[index])
        }

    neighbors = set(zip(candidates, candidates[1:]))
    best_pair = None
    best_score = (False, 0.0, 0.0)
    for left, right in combinations(candidates, 2):
        if right - left < 3:
            continue
        if left in breed_peak_classes and right in breed_peak_classes:
            continue
        smaller_peak = min(smoothed[left], smoothed[right])
        valley = min(smoothed[left + 1:right])
        if valley > 0.55 * smaller_peak:
            continue
        # При сравнении с породой сначала ищем границу между соседними пиками.
        # Два крайних пика с третьим между ними описывают уже несколько спадов.
        adjacent = bool(breed_peak_classes) and (left, right) in neighbors
        score = (adjacent, smoothed[left] + smoothed[right], 1.0 - valley / smaller_peak)
        if score > best_score:
            best_pair = (left, right)
            best_score = score

    if best_pair is None:
        return [], 0.0
    peaks = [
        {
            "class_num": index,
            "ci_bound": float(KARTASHOV_CI_BOUNDS[index]),
            "count": local_counts[index],
        }
        for index in best_pair
    ]
    return peaks, round(100.0 * best_score[2], 1)


def analyze_ruttner_ci_distribution(
    ci_values: List[float], eval_breed: Optional[str] = None
) -> Dict[str, object]:
    """Разложить CI по классам Руттнера и отметить пики с учётом выбранной породы.

    >>> ci = [1.40] * 7 + [1.73] * 16
    >>> analyze_ruttner_ci_distribution(ci, "Mellifera")["is_bimodal"]
    False
    >>> analyze_ruttner_ci_distribution(ci)["is_bimodal"]
    True
    >>> ci = [1.40] * 11 + [1.73] * 10 + [2.75] * 6
    >>> [p["ci_bound"] for p in analyze_ruttner_ci_distribution(ci, "Mellifera")["peaks"]]
    [1.73, 2.75]
    """
    clean = []
    for value in ci_values:
        try:
            if math.isfinite(value) and value > 0:
                clean.append(float(value))
        except (TypeError, OverflowError, ValueError):
            continue

    n = len(clean)
    counts = [0] * len(KARTASHOV_CI_BOUNDS)
    for value in clean:
        index = bisect_left(KARTASHOV_CI_BOUNDS, value)
        counts[min(index, len(counts) - 1)] += 1

    border_16_17_pct = 100.0 * (counts[16] + counts[17]) / n if n else 0.0
    le_200_pct = 100.0 * sum(value <= 2.00 for value in clean) / n if n else 0.0
    carnica_border_warning = bool(
        eval_breed == "Carnica" and n >= 10 and (border_16_17_pct + le_200_pct) > 15.0
    )
    peaks, valley_depth_pct = _find_ruttner_ci_peaks(counts, eval_breed=eval_breed) if n >= 15 else ([], 0.0)

    messages = []
    if peaks:
        messages.append(
            f"У кубитального индекса (CI) два пика в классах {peaks[0]['class_num']} "
            f"и {peaks[1]['class_num']}. Возможные причины - спаривание матки с трутнями "
            "разных линий или залёт чужих трутней на облётник."
        )
    if carnica_border_warning:
        border_message = (
            f"{border_16_17_pct:.1f}% пчёл попали в пограничные классы Руттнера 16-17 "
            "(CI 2.00-2.33)."
        )
        if le_200_pct > 0:
            border_message += f" Ещё у {le_200_pct:.1f}% пчёл CI <= 2.00."
        messages.append(
            border_message + " Общая доля выше 15% может указывать на примесь другой породы у Карники."
        )

    return {
        "n": n,
        "counts": counts,
        "border_16_17_pct": border_16_17_pct,
        "le_200_pct": le_200_pct,
        "carnica_border_warning": carnica_border_warning,
        "is_bimodal": bool(peaks),
        "peaks": peaks,
        "valley_depth_pct": valley_depth_pct,
        "summary_ru": "\n".join(messages),
    }


# Индексы 0-based строк листа «Графики» для критических областей 1-го и 2-го ранга
# (строго 1:1 по формулам листа «Анализ» R26..R58 программы «Порода по крыльям» v.2.5)
_KARTASHOV_HYB_SLICES = {
    "CI": {
        "Mellifera": (set(range(16, 19)), set(range(19, 31))),
        "Caucasica": (set(range(19, 22)) | set(range(12, 15)), set(range(22, 31)) | set(range(0, 12))),
        "Ligustica": (set(range(21, 24)) | set(range(14, 17)), set(range(24, 31)) | set(range(0, 14))),
        "Carnica":   (set(range(15, 18)), set(range(0, 15))),
    },
    "DsA": {
        "Mellifera": (set(range(18, 21)), set(range(21, 31))),
        "Caucasica": (set(range(21, 24)) | set(range(11, 14)), set(range(24, 31)) | set(range(0, 11))),
        "Ligustica": (set(range(23, 26)) | set(range(15, 18)), set(range(26, 31)) | set(range(0, 15))),
        "Carnica":   (set(range(15, 18)), set(range(0, 15))),
    },
    "HI": {
        "Mellifera": (set(range(17, 20)), set(range(20, 33))),
        "Caucasica": (set(range(21, 24)) | set(range(4, 7)), set(range(24, 33)) | set(range(0, 4))),
        "Ligustica": (set(range(27, 30)) | set(range(14, 17)), set(range(30, 33)) | set(range(0, 14))),
        "Carnica":   (set(range(14, 17)), set(range(0, 14))),
    },
}


def calculate_hybridization_score(
    values: List[float],
    breed_name: str,
    index_type: str,
    mating_mode: str = "purebred",
) -> int:
    """
    Рассчитать баллы за гибридизацию по «Порода по крыльям» v.2.5
    (А. Б. Карташёв, листы «Графики» и «Анализ»).

    Использует фиксированные шкалы классов Руттнера (CI) и Крубера (DsA, HI)
    и точные диапазоны критических областей 1-го ранга (допускается <= 15%)
    и 2-го ранга (допускается <= 2%).
    """
    from .constants import BREED_RANGES

    if not values or breed_name not in BREED_RANGES:
        return 0

    breed_range = BREED_RANGES[breed_name][index_type]
    breed_min, breed_max = breed_range

    valid_values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not valid_values:
        return 0

    total_wings = len(valid_values)
    bounds_map = {
        "CI": KARTASHOV_CI_BOUNDS,
        "DsA": KARTASHOV_DSA_BOUNDS,
        "HI": KARTASHOV_HI_BOUNDS,
    }
    bounds = bounds_map.get(index_type)
    if not bounds:
        return 0

    # Определяем класс каждого крыла по таблице «Графики»
    counts = [0] * len(bounds)
    out_of_bounds_hybrid = 0
    for v in valid_values:
        placed = False
        for i, b in enumerate(bounds):
            if v <= b:
                counts[i] += 1
                placed = True
                break
        if not placed:
            # Значение правее последнего класса таблицы
            if v > breed_max:
                out_of_bounds_hybrid += 1
            else:
                counts[-1] += 1

    slices_for_index = _KARTASHOV_HYB_SLICES.get(index_type, {})
    if breed_name in slices_for_index:
        rank1_bins, rank2_bins = slices_for_index[breed_name]
        rank1 = sum(counts[i] for i in rank1_bins if 0 <= i < len(counts))
        rank2 = sum(counts[i] for i in rank2_bins if 0 <= i < len(counts)) + out_of_bounds_hybrid
        # Если все значения экстремально вышли за нижнюю границу первой породы (напр. CI < 0.71)
        if breed_name == "Mellifera":
            for v in valid_values:
                if v < breed_min:
                    rank2 += 1
    else:
        # Для дополнительных пород (Carpatica, Ukrainian, FarEast) - отсчёт 3 классов от границ породы
        min_idx = 0
        for i, b in enumerate(bounds):
            if b >= breed_min - 1e-9:
                min_idx = i
                break
        max_idx = len(bounds) - 1
        for i, b in enumerate(bounds):
            if b >= breed_max - 1e-9:
                max_idx = i
                break
        rank1 = 0
        rank2 = out_of_bounds_hybrid
        for i, c in enumerate(counts):
            if c == 0:
                continue
            if i < min_idx:
                dist = min_idx - i
                if dist <= 3:
                    rank1 += c
                else:
                    rank2 += c
            elif i > max_idx:
                dist = i - max_idx
                if dist <= 3:
                    rank1 += c
                else:
                    rank2 += c

    pct_rank2 = 100.0 * rank2 / total_wings
    pct_rank1 = 100.0 * rank1 / total_wings
    r1_scale = 1.15 if mating_mode == "free_mated" else 1.0
    if pct_rank2 > 2.0 or pct_rank1 > 15.0 * r1_scale:
        return 0
    if pct_rank2 > 1.0 or pct_rank1 > 7.5 * r1_scale:
        return 1
    if pct_rank2 > 0.0 or pct_rank1 > 0.0:
        return 2
    return 3
