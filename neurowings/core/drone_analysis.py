"""Оценка отцовской семьи по крыльям трутней."""

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from math import isfinite
from statistics import mean, stdev
from typing import Dict, List, Optional

import numpy as np

from .calculations import KARTASHOV_CI_BOUNDS
from .colony_analysis import IndexStats, MIN_ADVICE_WINGS, sample_warning
from .constants import BREEDS, BREED_SHORT_NAMES_RU
from .data_models import wing_span_to_mm

CASTE_WORKER = "worker"
CASTE_DRONE = "drone"
VALID_CASTES = (CASTE_WORKER, CASTE_DRONE)


def normalize_caste(value: Optional[str]) -> str:
    if (value or "").strip().casefold() in ("drone", "drones", "трутень", "трутни", "♂♂"):
        return CASTE_DRONE
    return CASTE_WORKER


# Элемент k-1 задаёт начало класса k. Под первой границей лежит класс 0.
DRONE_RUTTNER_CI_BOUNDS = tuple(
    round((30 + (k - 6)) / (30 - (k - 6)), 2) for k in range(1, 6)
) + KARTASHOV_CI_BOUNDS[5:]


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if isfinite(value) else None


def classify_drone_ruttner_class(ci_value: float) -> int:
    value = _number(ci_value)
    if value is None or value <= 0:
        raise ValueError("Кубитальный индекс должен быть положительным числом.")
    return bisect_right(DRONE_RUTTNER_CI_BOUNDS, value)


def build_drone_ci_histogram(ci_values: List[float]) -> Dict[str, object]:
    """Номер класса служит индексом в списке частот, включая класс 0."""
    counts = [0] * (len(DRONE_RUTTNER_CI_BOUNDS) + 1)
    for raw in ci_values:
        value = _number(raw)
        if value is not None and value > 0:
            counts[classify_drone_ruttner_class(value)] += 1
    return {"bounds": DRONE_RUTTNER_CI_BOUNDS, "counts": counts, "total": sum(counts)}


# Для Mellifera взяты границы Руттнера. Для остальных пород это ориентиры.
DRONE_BREED_STANDARDS = {
    breed: {
        "target": target, "min_mean_ci": min_mean, "min_wing_ci": min_wing,
        "DsA": BREEDS[breed]["DsA"], "HI": BREEDS[breed]["HI"],
        "note": "Главный признак для выбраковки трутней по Руттнеру - кубитальный индекс. "
                "Дискоидальное смещение и гантельный индекс даны для справки.",
    }
    for breed, target, min_mean, min_wing in (
        ("Mellifera", (1.80, 2.00), 1.70, 1.40),
        ("Carnica", (2.40, 3.00), 2.20, 1.86),
        ("Caucasica", (1.75, 2.35), 1.65, 1.35),
        ("Ligustica", (2.00, 2.80), 1.85, 1.50),
        ("Carpatica", (2.10, 2.90), 1.95, 1.60),
        ("Macedonica", (1.90, 2.60), 1.75, 1.45),
    )
}


def check_drone_wing_size_mm(wing_spans_mm: List[float]) -> Dict[str, object]:
    """Проверить отрезок P1-P2. Порог 3,6 мм - 80% от ориентира 4,5 мм."""
    spans = [v for raw in wing_spans_mm if (v := _number(raw)) is not None and v > 0]
    small = sum(v < 3.6 for v in spans)
    if not spans:
        status, note = "no_dpi", "Для расстояния между точками 1 и 2 нужен масштаб скана."
    elif small:
        status, note = "suspect", (
            "Есть крылья с расстоянием между точками 1 и 2 меньше 3,6 мм. "
            "Проверьте масштаб скана и положение обеих точек."
        )
    else:
        status, note = "normal", "Расстояние между точками 1 и 2 на всех измеренных крыльях не меньше 3,6 мм."
    return {
        "status": status, "note": note, "count": len(spans), "small_count": small,
        "small_pct": 100 * small / len(spans) if spans else 0.0,
        "mean_mm": mean(spans) if spans else None, "threshold_mm": 3.6,
    }


HAMULI_NORMS = {"worker": (14, 28), "queen": (13, 23), "drone": (13, 29)}
HAMULI_BREED_MEANS = {
    "Carnica": 20.0, "Mellifera": 20.4, "Ligustica": 21.0,
    "Caucasica": 21.5, "Carpatica": 21.6,
}


@dataclass
class HindwingTraits:
    caste: str
    hamuli_range: tuple
    mean_hamuli: Optional[float]
    breed_mean_hamuli: Optional[float]
    out_of_norm_indices: List[int]
    extra_venation_count: int
    extra_venation_total: int
    extra_venation_pct: Optional[float]
    lineage_marker_note: str
    warnings: List[str]


def _hamuli_count(raw) -> Optional[int]:
    if isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, str):
        try:
            value = Decimal(raw.strip())
        except InvalidOperation:
            return None
        if not value.is_finite() or not 1 <= value <= 60 or value != int(value):
            return None
        return int(value)
    if isinstance(raw, (float, np.floating)):
        value = float(raw)
        if not isfinite(value) or not value.is_integer():
            return None
    elif not isinstance(raw, (int, np.integer)):
        return None
    count = int(raw)
    return count if 1 <= count <= 60 else None


def analyze_hindwing_traits(hamuli_counts=None, extra_venation_flags=None,
                            caste="drone", target_breed=None) -> HindwingTraits:
    """Номера в out_of_norm_indices отсчитываются от нуля в исходной пробе."""
    if (caste or "").strip().casefold() in ("queen", "матка"):
        caste = "queen"
    else:
        caste = normalize_caste(caste)
    lo, hi = HAMULI_NORMS[caste]
    counts, outside, warnings = [], [], []
    for i, raw in enumerate(() if hamuli_counts is None else hamuli_counts):
        count = _hamuli_count(raw)
        if count is None:
            warnings.append(f"Крыло {i + 1}: укажите целое число зацепок от 1 до 60.")
            continue
        counts.append(count)
        if not lo <= count <= hi:
            outside.append(i)
            warnings.append(f"Крыло {i + 1}: зацепок {count}, обычный диапазон {lo}-{hi}.")

    flags = []
    for i, flag in enumerate(() if extra_venation_flags is None else extra_venation_flags):
        if flag in (0, 1):
            flags.append(bool(flag))
        elif flag is not None:
            warnings.append(f"Крыло {i + 1}: отметьте, есть ли добавочные жилки.")
    extra = sum(flags)
    note = ("Добавочные жилки заднего крыла трутней отражают особенности их матки "
            "и служат признаком отцовской линии.") if caste == CASTE_DRONE else ""
    return HindwingTraits(
        caste, (lo, hi), mean(counts) if counts else None, HAMULI_BREED_MEANS.get(target_breed),
        outside, extra, len(flags), 100 * extra / len(flags) if flags else None, note, warnings,
    )


@dataclass
class DroneColonyResult:
    target_breed: Optional[str]
    valid_count: int
    ci: IndexStats
    dsa: IndexStats
    hi: IndexStats
    ci_histogram: Dict[str, object]
    below_class_11_count: int
    below_class_11_pct: float
    sub_unit_count: int
    mean_ci_below_170: bool
    size_check: Dict[str, object]
    hindwing: Optional[HindwingTraits]
    breed_fit_pct: Optional[float] = None
    verdict_status: str = "no_data"
    verdict_title: str = "Нет данных"
    recommendations: List[str] = field(default_factory=list)
    auto_reference: bool = False

    @property
    def reference_label(self) -> str:
        name = BREED_SHORT_NAMES_RU.get(self.target_breed)
        if not name:
            return "Ориентир не выбран"
        source = "автовыбор по нормам рабочих пчёл" if self.auto_reference else "выбран вручную"
        return f"Ориентир - {name} ({source})"

    def to_summary_dict(self) -> dict:
        return {**asdict(self), "reference_label": self.reference_label}


def _get(record, key, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _stats(values):
    if not values:
        return IndexStats()
    avg = mean(values)
    sd = stdev(values) if len(values) > 1 else 0.0
    return IndexStats(values=values, mean=avg, std=sd, sem=sd / len(values) ** 0.5,
                      cv=100 * sd / abs(avg) if avg else 0.0,
                      min_val=min(values), max_val=max(values))


def analyze_drone_colony(wings, target_breed=None, hamuli_counts=None,
                         extra_venation_flags=None, image_dpi=None, *, auto_reference=False) -> DroneColonyResult:
    """Принять скан или промеры. Данные задних крыльев задаются отдельной пробой.

    breed_fit_pct - процент трутней, прошедших индивидуальный нижний порог КИ.
    Целевой диапазон среднего применяется только к среднему по семье.
    """
    dpi = image_dpi if image_dpi is not None else _get(wings, "dpi")
    indices = {"CI": [], "DsA": [], "HI": []}
    spans = []
    for wing in _get(wings, "wings", wings):
        analysis = _get(wing, "analysis", wing)
        if not _get(wing, "is_enabled", True) or not _get(analysis, "is_valid", True):
            continue
        ci = _number(_get(analysis, "CI"))
        if ci is None or ci <= 0:
            continue
        indices["CI"].append(ci)
        for name in ("DsA", "HI"):
            value = _number(_get(analysis, name))
            if value is not None:
                indices[name].append(value)
        span = _number(_get(analysis, "wing_span_mm"))
        if span is None or span <= 0:
            span = wing_span_to_mm(_number(_get(analysis, "wing_span_px")) or 0, dpi)
        if span is not None:
            spans.append(span)

    ci = _stats(indices["CI"])
    n = len(ci.values)
    below = sum(value < 1.40 for value in ci.values)
    hindwing = None
    if hamuli_counts is not None or extra_venation_flags is not None:
        hindwing = analyze_hindwing_traits(hamuli_counts, extra_venation_flags,
                                           target_breed=target_breed)
    result = DroneColonyResult(
        target_breed=target_breed, auto_reference=auto_reference,
        valid_count=n, ci=ci, dsa=_stats(indices["DsA"]),
        hi=_stats(indices["HI"]), ci_histogram=build_drone_ci_histogram(ci.values),
        below_class_11_count=below, below_class_11_pct=100 * below / n if n else 0.0,
        sub_unit_count=sum(value < 1 for value in ci.values),
        mean_ci_below_170=bool(n and ci.mean < 1.70),
        size_check=check_drone_wing_size_mm(spans), hindwing=hindwing,
    )
    if not n:
        result.recommendations.append("Добавьте крыло с измеренным кубитальным индексом.")
        return result

    standard = DRONE_BREED_STANDARDS.get(target_breed)
    result.verdict_status = "conditional"
    result.verdict_title = "Условно годна - нужен контроль"
    if standard is None:
        result.verdict_title = "Нужен ориентир сравнения"
        result.recommendations.append("Выберите эталон на вкладке «Интерпретация».")
        return _apply_sample_warning(result)

    low = sum(value < standard["min_wing_ci"] for value in ci.values)
    result.breed_fit_pct = 100 * (n - low) / n
    if ci.mean < standard["min_mean_ci"]:
        result.recommendations.append(
            f"Средний кубитальный индекс {ci.mean:.3f} ниже порога {standard['min_mean_ci']:.2f}."
        )
    if low and (target_breed == "Mellifera" or 10 * low > n):
        result.recommendations.append(
            f"У {low} из {n} трутней кубитальный индекс ниже {standard['min_wing_ci']:.2f}."
        )
    if result.recommendations:
        result.verdict_status = "unfit"
        result.verdict_title = "Не пригодна для случного пункта"
    else:
        lo, hi = standard["target"]
        if not lo <= ci.mean <= hi:
            result.recommendations.append(f"Средний индекс за пределами ориентира {lo:.2f}-{hi:.2f}.")
        if low:
            result.recommendations.append("Перепроверьте крылья с низким кубитальным индексом.")
        if not result.recommendations:
            result.verdict_status = "fit"
            result.verdict_title = "Годна как отцовская семья"
    if result.size_check["status"] == "suspect":
        result.recommendations.append(result.size_check["note"])
    return _apply_sample_warning(result)


def _apply_sample_warning(result: DroneColonyResult) -> DroneColonyResult:
    # Сохраняем verdict_status для проверки численных порогов по CI.
    if result.valid_count < MIN_ADVICE_WINGS:
        result.verdict_title, advice = sample_warning(result.valid_count)
        result.recommendations.insert(0, advice)
    elif result.auto_reference and result.target_breed in DRONE_BREED_STANDARDS:
        # При автовыборе пороги относятся к гипотезе, а не к подтверждённой породе.
        result.verdict_title = "Предварительное сравнение"
        result.recommendations.insert(0, "Порода не подтверждена. Уточните эталон на вкладке «Интерпретация».")
    return result
