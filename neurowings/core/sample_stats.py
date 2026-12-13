"""Доля крыльев в границах эталона и неопределённость её оценки."""
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import NormalDist
from typing import Optional

_Z95 = NormalDist().inv_cdf(.975)
SAMPLING_NOTE = (
    "Интервал Уилсона 95% оценивает долю пчёл в границах выбранного эталона "
    "при случайном независимом отборе по одному крылу от разных рабочих пчёл. "
    "Эталон следует выбрать заранее. Промеры не доказывают чистопородность."
)
OVERLAP_NOTE = (
    "По методике А. Б. Карташёва перемножаются доли пересечения трёх расчётных "
    "диапазонов с эталоном. Это мера сходства, а не вероятность происхождения."
)


@dataclass(frozen=True)
class SampleMatch:
    """Доли в процентах. Границы эталона строгие даже при свободном спаривании."""
    matched: int
    n: int
    pct: float
    low: float
    high: float
    overlap: float


def wilson95(matched: int, n: int):
    """Двусторонний интервал Уилсона без поправки на непрерывность, в процентах."""
    if type(n) is not int or type(matched) is not int or n < 1 or not 0 <= matched <= n:
        raise ValueError("Нужно целое число совпадений от нуля до числа измеренных крыльев.")
    z2 = _Z95 ** 2
    midpoint = matched + z2 / 2
    distance = _Z95 * sqrt(matched * (n - matched) / n + z2 / 4)
    return (
        0.0 if matched == 0 else 100 * (midpoint - distance) / (n + z2),
        100.0 if matched == n else 100 * (midpoint + distance) / (n + z2),
    )


def sample_match(res, breed=None) -> Optional[SampleMatch]:
    """Используем один снимок расчёта и только крылья с полными тройками."""
    if (res is None or getattr(res, "caste", "worker") != "worker"
            or getattr(res, "drone_result", None) is not None):
        return None
    if breed is None:
        breed = getattr(res, "eval_breed", None)
    n = len(getattr(res, "wing_numbers_valid", ()))
    if not n or not breed:
        return None
    matched = res.breed_counts.get(breed)
    overlap = res.breed_probabilities.get(breed)
    if (type(matched) is not int or not 0 <= matched <= n or overlap is None
            or not isfinite(overlap) or not 0 <= overlap <= 1):
        return None
    low, high = wilson95(matched, n)
    return SampleMatch(matched, n, 100 * matched / n, low, high, 100 * overlap)
