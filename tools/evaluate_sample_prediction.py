"""Офлайн-проверка прогноза доли попаданий в эталон. Приложение этот код не вызывает.

Из корня проекта: python -m tools.evaluate_sample_prediction Промеры.csv Результаты.csv
Одна строка входа = одно крыло. Группы заданы до эксперимента по исходным сканам.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from neurowings.core.calculations import calculate_breed_probability
from neurowings.core.constants import BREEDS, CLASSIC_BREEDS

INDICES = ("CI", "DsA", "HI")
REPEATS = 64
SEED = 285


def load_groups(path: Path) -> dict[int, np.ndarray]:
    groups = {}
    seen = set()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter=";"):
            group, wing = int(row["Группа"]), int(row["Крыло"])
            if wing in seen:
                raise ValueError(f"Повтор номера крыла {wing}")
            seen.add(wing)
            values = [float(row[k].replace(",", ".")) for k in INDICES]
            if not all(map(math.isfinite, values)) or min(values[0], values[2]) <= 0:
                raise ValueError(f"Некорректные промеры крыла {wing}")
            groups.setdefault(group, []).append(values)
    return {group: np.array(values) for group, values in groups.items()}


def bounds(breed):
    return np.array([BREEDS[breed][k] for k in INDICES]).T


def share(points, breed):
    lo, hi = bounds(breed)
    return float(np.mean(np.all((points >= lo) & (points <= hi), axis=1)))


def estimate(train, standard_draws):
    """Эталон и все оценки зависят только от первой части скана."""
    empirical, overlap, breed = max(
        ((share(train, key), calculate_breed_probability(*train.T, key), key)
         for key in CLASSIC_BREEDS),
        key=lambda item: item[:2],
    )
    # Полная ковариация сохраняет связи CI, DsA, HI. Нулевой разброс допустим.
    center = train[0] + (train - train[0]).mean(axis=0)
    residuals = train - center
    cov = residuals.T @ residuals / (len(train) - 1)
    eigenvalues, basis = np.linalg.eigh(cov)
    factor = basis * np.sqrt(np.maximum(eigenvalues, 0.0))
    simulated = center + standard_draws @ factor.T
    joint = share(simulated, breed)

    # Контроль: тот же нормальный закон с теми же разбросами, но без связей.
    independent = 1.0
    for mu, var, (lo, hi) in zip(center, np.diag(cov), bounds(breed).T):
        if var == 0:
            independent *= float(lo <= mu <= hi)
        else:
            dist = NormalDist(mu, math.sqrt(var))
            independent *= dist.cdf(hi) - dist.cdf(lo)
    return breed, empirical, overlap, independent, joint


def splits(length, n, group):
    rng = np.random.default_rng([SEED, group, n])
    for _ in range(REPEATS):
        order = rng.permutation(length)
        yield order[:n], order[n:]


def evaluate(groups):
    # Число повторов не увеличивает число независимых сканов.
    for n, min_test in ((24, 6), (10, 10), (30, 6)):
        for group, points in sorted(groups.items()):
            if len(points) < n + min_test:
                continue
            noise = np.random.default_rng([SEED, group, n, 1])
            for index, (first, second) in enumerate(splits(len(points), n, group), start=1):
                draws = noise.standard_normal((8192, 3))
                breed, *scores = estimate(points[first], np.vstack((draws, -draws)))
                actual = share(points[second], breed)
                yield group, n, len(second), index, breed, actual, *scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(evaluate(load_groups(args.input)))
    if not rows:
        parser.error("Не нашлось ни одной группы от 20 крыльев")
    with args.output.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, delimiter=";")
        writer.writerow(["Группа", "В первой", "Во второй", "Повтор", "Эталон",
                         "Доля во второй, %", "Доля в первой, %", "Перекрытие, %",
                         "Без связей, %", "С учётом связей, %"])
        for *ids, target, empirical, overlap, independent, joint in rows:
            values = (target, empirical, overlap, independent, joint)
            writer.writerow([*ids, *(f"{100*v:.8f}".replace(".", ",") for v in values)])


if __name__ == "__main__":
    main()
