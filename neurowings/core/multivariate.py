"""Классификация по нескольким признакам для режима «Наука / НИИ»."""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calculations import calculate_indices
from .constants import BREEDS, BREED_NAMES_RU
from .landmarks19 import calculate_19pt_indices, centroid_size, procrustes_superimpose


_INDEX_NAMES = ("CI", "DsA", "HI")
_EXTENDED_INDEX_NAMES = (*_INDEX_NAMES, "precubital_index", "radial_index")


@dataclass
class ReferenceBreedStats:
    breed: str
    mean: np.ndarray
    cov: np.ndarray
    inv_cov: np.ndarray
    log_det: float
    sample_count: int
    feature_names: Tuple[str, ...]


@dataclass
class MahalanobisResult:
    best_breed: str
    best_breed_ru: str
    second_breed: Optional[str]
    top2_margin_pct: float
    distances: Dict[str, float]
    distances_sq: Dict[str, float]
    posteriors_pct: Dict[str, float]
    chi2_tail_prob: float
    is_outlier: bool


@dataclass
class ColonyMultivariateResult:
    mode: str
    wing_results: List[MahalanobisResult]
    mean_posteriors_pct: Dict[str, float]
    centroid_result: Optional[MahalanobisResult]
    procrustes_consensus: Optional[np.ndarray]
    summary_ru: str
    valid_wing_count: int
    skipped_wing_count: int
    cva_summary: Optional[Dict[str, Any]] = None
    feature_mode: str = "8pt"


@dataclass
class CVAModel:
    breeds: Tuple[str, ...]
    feature_names: Tuple[str, ...]
    grand_mean: np.ndarray
    scalings: np.ndarray
    explained_variance_ratio: np.ndarray
    centroids_cv: np.ndarray
    train_accuracy: float


def _matrix(values, width=None) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]
        or (width is not None and matrix.shape[1] != width)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Нужна непустая таблица конечных чисел с заданным числом признаков")
    return matrix


def _vector(values, width=None) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if (
        vector.ndim != 1 or not vector.size or (width is not None and vector.size != width)
        or not np.isfinite(vector).all()
    ):
        raise ValueError("Нужен вектор конечных чисел с заданным числом признаков")
    return vector


def _reference(breed, mean, cov, n, names):
    if not np.isfinite(cov).all():
        raise ValueError("Ковариация выходит за диапазон конечных чисел")
    chol = np.linalg.cholesky(cov)
    inv_chol = np.linalg.solve(chol, np.eye(len(mean)))
    return ReferenceBreedStats(
        breed, mean, cov, inv_chol.T @ inv_chol,
        float(2 * np.log(np.diag(chol)).sum()), n, names,
    )


def build_default_8pt_references() -> Dict[str, ReferenceBreedStats]:
    """Оценить эталоны по интервалам BREEDS, без обучающих измерений."""
    correlations = np.array([[1, .15, .25], [.15, 1, .10], [.25, .10, 1]])
    correlations = .92 * correlations + .08 * np.eye(3)
    references = {}
    for breed, ranges in BREEDS.items():
        bounds = np.array([ranges[name] for name in _INDEX_NAMES], dtype=float)
        deviations = np.maximum((bounds[:, 1] - bounds[:, 0]) / 4, 1e-8)
        cov = correlations * np.outer(deviations, deviations)
        references[breed] = _reference(breed, bounds.mean(axis=1), cov, 0, _INDEX_NAMES)
    return references


def build_default_19pt_references() -> Dict[str, ReferenceBreedStats]:
    """Эталоны из пяти индексов. Для PcI и RI общий ориентир для всех пород.

    Породных промеров PcI и RI в BREEDS нет. Общий центр 1 означает равные
    плечи, разброс 1 задаёт мягкий вес в расстоянии. Для разделения пород
    по этим индексам передайте эталоны, обученные на размеченных крыльях.
    """
    references = {}
    for breed, ref in build_default_8pt_references().items():
        covariance = np.eye(5)
        covariance[:3, :3] = ref.cov
        references[breed] = _reference(
            breed, np.append(ref.mean, [1.0, 1.0]), covariance, 0, (*_INDEX_NAMES, "PcI", "RI"),
        )
    return references


def _diagonal_shrinkage(centered, covariance):
    """Оценить долю шума во внедиагональных элементах выборочной матрицы."""
    n = len(centered)
    if n <= 2:
        return 1.0
    second_moments = centered ** 2
    squared_products = second_moments.T @ second_moments
    # Дисперсия среднего произведения с поправкой на выборочную ковариацию.
    product_noise = (n * squared_products / (n - 1) ** 2 - covariance ** 2) / (n - 1)
    off_diagonal = ~np.eye(covariance.shape[0], dtype=bool)
    signal = np.sum(covariance[off_diagonal] ** 2)
    if signal <= 0:
        return 1.0
    return float(np.clip(product_noise[off_diagonal].sum() / signal, 0, 1))


def fit_breed_references_from_samples(
    samples_by_breed: Dict[str, Sequence[Sequence[float]]],
    feature_names: Tuple[str, ...], shrinkage: float = 0.08,
) -> Dict[str, ReferenceBreedStats]:
    """Обучить гауссовы эталоны на признаках одной размерности и шкалы."""
    names = tuple(feature_names)
    if not names or not samples_by_breed or not 0 <= shrinkage <= 1:
        raise ValueError("Нужны выборки, признаки и коэффициент регуляризации от 0 до 1")
    matrices = {breed: _matrix(rows, len(names)) for breed, rows in samples_by_breed.items()}
    means = {breed: rows.mean(axis=0) for breed, rows in matrices.items()}
    residuals = {breed: rows - means[breed] for breed, rows in matrices.items()}
    degrees = sum(len(rows) - 1 for rows in matrices.values())
    pooled_var = sum(np.sum(rows ** 2, axis=0) for rows in residuals.values()) / max(degrees, 1)
    # Для обучения по одному крылу на породу используем общий масштаб признака.
    fallback_var = np.vstack(list(matrices.values())).var(axis=0)
    pooled_var = np.where(pooled_var > 0, pooled_var, fallback_var)
    variance_floor = 1e-8 * np.where(pooled_var > 0, pooled_var, 1.0)
    references = {}
    for breed, rows in residuals.items():
        n, d = rows.shape
        cov = rows.T @ rows / max(n - 1, 1)
        variances = cov.diagonal()
        target = np.diag(np.where(variances > 0, variances, pooled_var))
        alpha = max(shrinkage, _diagonal_shrinkage(rows, cov)) if n <= d else shrinkage
        if n == 1:
            alpha = 1.0
        cov = (1 - alpha) * cov + alpha * target + np.diag(variance_floor)
        references[breed] = _reference(breed, means[breed], cov, n, names)
    return references


def _percentages(weights):
    total = float(sum(weights.values()))
    # Остаток у наибольшей доли сохраняет сумму 100 и не делает малые доли отрицательными.
    largest = max(weights, key=weights.get)
    result = {key: float(100 * value / total) for key, value in weights.items() if key != largest}
    result[largest] = 100.0 - sum(result.values())
    return result


def _weights_from_log_scores(scores):
    top = max(scores.values())
    return _percentages({key: math.exp(value - top) for key, value in scores.items()})


def _chi2_tail(distance_sq, df):
    if df == 1:
        return math.erfc(math.sqrt(distance_sq / 2))
    # Приближение Уилсона и Хилферти для хвоста распределения хи-квадрат.
    normal = ((distance_sq / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 1.0 if distance_sq == 0 else 0.5 * math.erfc(normal / math.sqrt(2))


def classify_mahalanobis(
    features: Sequence[float], references: Optional[Dict[str, ReferenceBreedStats]] = None,
) -> MahalanobisResult:
    """Оценить вероятности по гауссовым плотностям при равных долях пород."""
    refs = build_default_8pt_references() if references is None else references
    if not refs:
        raise ValueError("Для классификации нужен хотя бы один эталон")
    x = _vector(features)
    # Общий масштаб не меняет порядок расстояний и защищает квадраты от переполнения.
    magnitude = max(1.0, float(np.max(np.abs(x))), *(float(np.max(np.abs(r.mean))) for r in refs.values()))
    scaled_sq = {}
    for breed, ref in refs.items():
        if ref.mean.shape != x.shape or ref.inv_cov.shape != (len(x), len(x)):
            raise ValueError("Размерность признаков крыла и эталона различается")
        scaled = x / magnitude - ref.mean / magnitude
        scaled_sq[breed] = max(0.0, float(scaled @ ref.inv_cov @ scaled))
    closest = min(scaled_sq.values())
    scores = {
        breed: -0.5 * ((scaled_sq[breed] - closest) * magnitude * magnitude + ref.log_det)
        for breed, ref in refs.items()
    }
    distances = {breed: math.sqrt(value) * magnitude for breed, value in scaled_sq.items()}
    distances_sq = {breed: value * value for breed, value in distances.items()}
    posteriors = _weights_from_log_scores(scores)
    ordered = sorted(scores, key=scores.get, reverse=True)
    best = ordered[0]
    second = ordered[1] if len(ordered) > 1 else None
    tail_prob = _chi2_tail(distances_sq[best], x.size)
    return MahalanobisResult(
        best, BREED_NAMES_RU.get(best, best), second,
        posteriors[best] - posteriors.get(second, 0.0),
        distances, distances_sq, posteriors, tail_prob, tail_prob < .01,
    )


def _get_field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _wing_points(wing, count):
    active_points = getattr(wing, "get_active_points", None)
    if count == 8 and callable(active_points):
        points = active_points()
    else:
        points = _get_field(wing, f"points_{count}", _get_field(wing, "points", wing))
    if len(points) != count:
        raise ValueError("Неверное число точек крыла")
    return _matrix([(p.x, p.y) if hasattr(p, "x") else p for p in points], 2)


def _index_vector(indices, names):
    return [indices[name] if isinstance(indices, dict) else getattr(indices, name) for name in names]


def _features_8pt(wing, width, names):
    analysis = _get_field(wing, "analysis")
    if width == 3:
        if analysis is not None:
            return _index_vector(analysis, names)
        if isinstance(wing, dict) and all(name in wing for name in _INDEX_NAMES):
            return _index_vector(wing, names)
        if isinstance(wing, (tuple, list, np.ndarray)) and np.shape(wing) == (3,):
            return wing
    points = _wing_points(wing, 8)
    if len(np.unique(points, axis=0)) != 8 or np.linalg.matrix_rank(points - points[0]) < 2:
        raise ValueError("Совпавшие точки или вырожденная геометрия крыла")
    if width == 16:
        return points.ravel()
    return _index_vector(calculate_indices([tuple(point) for point in points]), names)


def classify_colony_mahalanobis(
    wings, mode: str = "8pt", references: Optional[Dict[str, ReferenceBreedStats]] = None,
    feature_extractor=None, *, procrustes_reference=None, points_y_origin="bottom",
) -> ColonyMultivariateResult:
    """Усреднить вероятности крыльев и классифицировать семейный центр.

    Для 38 координат новые крылья и обучающие образцы должны использовать
    один консенсус. Передайте обучающий консенсус в procrustes_reference.
    Функция feature_extractor получает исходное крыло и возвращает его признаки.
    У 19-точечной записи поле y_origin уточняет направление оси Y.
    В режиме пяти индексов семейный центр измеряется на средней выровненной форме.
    """
    if mode not in ("8pt", "19pt"):
        raise ValueError("Поддерживаются режимы 8pt и 19pt")
    refs = references
    if refs is None:
        refs = build_default_19pt_references() if mode == "19pt" else build_default_8pt_references()
    if not refs:
        raise ValueError("Для классификации нужен хотя бы один эталон")
    first = next(iter(refs.values()))
    width = first.mean.size
    if any(ref.mean.size != width or ref.feature_names != first.feature_names for ref in refs.values()):
        raise ValueError("Все эталоны должны описывать одни и те же признаки в одном порядке")
    supported = (3, 16) if mode == "8pt" else (3, 5, 38)
    if feature_extractor is None and width not in supported:
        raise ValueError("Для такой размерности нужна функция извлечения признаков")
    standard_names = _EXTENDED_INDEX_NAMES[:width]
    aliases = {"PcI": "precubital_index", "RI": "radial_index"}
    ref_names = tuple(aliases.get(name, name) for name in first.feature_names)
    index_names = ref_names if set(ref_names) == set(standard_names) else standard_names

    features = []
    shapes = []
    skipped = 0
    use_tangent = mode == "19pt" and width == 38 and feature_extractor is None
    for wing in wings:
        analysis = _get_field(wing, "analysis")
        if not all(_get_field(item, flag, True) for item, flag in (
            (wing, "is_enabled"), (wing, "is_valid"), (analysis, "is_valid"),
        )):
            skipped += 1
            continue
        try:
            if mode == "19pt":
                shape = _wing_points(wing, 19)
                wing_y_origin = _get_field(wing, "y_origin")
                if (wing_y_origin if wing_y_origin is not None else points_y_origin) == "top":
                    shape[:, 1] *= -1
                if _get_field(wing, "is_mirrored", False):
                    shape[:, 0] *= -1
                size = centroid_size(shape)
                if not 0 < size < math.inf:
                    raise ValueError("Нулевой или неконечный размер крыла")
                indices = calculate_19pt_indices(shape)
                if not indices["is_valid"]:
                    raise ValueError("У крыла есть неопределённые промеры")
            if feature_extractor is not None:
                value = feature_extractor(wing)
            elif mode == "8pt":
                value = _features_8pt(wing, width, index_names)
            elif not use_tangent:
                value = _index_vector(indices, index_names)
            if not use_tangent:
                features.append(_vector(value, width))
            if mode == "19pt":
                shapes.append(shape)
        except (ValueError, TypeError, KeyError, AttributeError, np.linalg.LinAlgError):
            skipped += 1

    consensus = None
    if shapes:
        alignment = procrustes_superimpose(shapes)
        consensus = alignment["consensus_shape"]
        if use_tangent:
            if procrustes_reference is not None:
                alignment = procrustes_superimpose(shapes, reference=procrustes_reference)
            features = alignment["tangent_coords"]
    if not len(features):
        return ColonyMultivariateResult(
            mode, [], {}, None, consensus, "Нет пригодных крыльев для анализа.", 0, skipped, feature_mode=mode,
        )
    results = [classify_mahalanobis(row, refs) for row in features]
    averages = _percentages({
        breed: sum(result.posteriors_pct[breed] for result in results) for breed in refs
    })
    mean_features = np.mean(features, axis=0)
    if mode == "19pt" and width == 5 and feature_extractor is None and len(shapes) > 1:
        consensus_indices = calculate_19pt_indices(consensus)
        if consensus_indices["is_valid"]:
            mean_features = _index_vector(consensus_indices, index_names)
    centroid = classify_mahalanobis(mean_features, refs)
    summary = (
        f"Крыльев в анализе: {len(results)}. Пропущено: {skipped}. "
        f"Средние признаки семьи ближе всего к эталону «{centroid.best_breed_ru}»."
    )
    if centroid.is_outlier:
        summary += " Средние признаки семьи сильно отличаются от этого эталона."
    cva_summary = _project_reference_cva(refs, mean_features) if len(refs) > 1 else None
    return ColonyMultivariateResult(
        mode, results, averages, centroid, consensus, summary, len(results), skipped,
        cva_summary=cva_summary, feature_mode=mode,
    )


def _project_reference_cva(references, mean_features):
    # Симметричные точки точно воспроизводят центр и выборочную ковариацию
    # каждого эталона. CVA использует только эти два момента распределения.
    width = len(mean_features)
    samples, labels = [], []
    for breed, ref in references.items():
        offset = math.sqrt((2 * width - 1) / 2) * np.linalg.cholesky(ref.cov).T
        samples.extend((ref.mean + offset, ref.mean - offset))
        labels.extend([breed] * (2 * width))
    model = fit_cva(np.concatenate(samples), labels, n_components=min(2, width, len(references) - 1))
    coords = project_cva(model, [mean_features])[0]
    breed = model.breeds[int(np.argmin(np.sum((model.centroids_cv - coords) ** 2, axis=1)))]
    return {
        "CV1": float(coords[0]),
        "CV2": float(coords[1]) if len(coords) > 1 else None,
        "cva_breed": breed,
        "cva_explained_variance": model.explained_variance_ratio.tolist(),
    }


def fit_cva(
    X: Sequence[Sequence[float]], labels: Sequence[str], reg: float = 1e-3,
    n_components: Optional[int] = None,
) -> CVAModel:
    """Обучить канонический анализ по внутригрупповому и межгрупповому разбросу."""
    x = _matrix(X)
    labels = tuple(labels)
    if len(labels) != len(x):
        raise ValueError("Число меток породы должно совпадать с числом образцов")
    breeds = tuple(sorted(set(labels)))
    if len(breeds) < 2 or not math.isfinite(reg) or reg < 0:
        raise ValueError("Нужны как минимум две породы и неотрицательная регуляризация")
    max_components = min(len(breeds) - 1, x.shape[1])
    k = max_components if n_components is None else n_components
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= max_components:
        raise ValueError(f"Число канонических осей должно быть от 1 до {max_components}")

    grand_mean = x.mean(axis=0)
    within = np.zeros((x.shape[1], x.shape[1]))
    between = np.zeros_like(within)
    means = []
    label_array = np.array(labels)
    for breed in breeds:
        group = x[label_array == breed]
        mean = group.mean(axis=0)
        means.append(mean)
        centered = group - mean
        within += centered.T @ centered
        diff = mean - grand_mean
        between += len(group) * np.outer(diff, diff)

    # Масштаб по признакам сохраняет сопоставимость индексов и углов.
    variance = (within + between).diagonal()
    scale = np.sqrt(np.where(variance > 0, variance, 1.0))
    within = within / np.outer(scale, scale)
    between = between / np.outer(scale, scale)
    values, vectors = np.linalg.eigh(within)
    values = np.maximum(values, 0) + max(reg, np.finfo(float).eps * x.shape[1])
    whitening = vectors / np.sqrt(values)
    symmetric = whitening.T @ between @ whitening
    eigenvalues, eigenvectors = np.linalg.eigh((symmetric + symmetric.T) / 2)
    order = np.argsort(eigenvalues)[::-1][:max_components]
    variance = np.maximum(eigenvalues[order], 0)
    ratio = variance[:k] / variance.sum() if variance.sum() > 0 else np.zeros(k)
    # Оси нормированы по объединённой внутригрупповой ковариации.
    normalizer = math.sqrt(max(len(x) - len(breeds), 1))
    scalings = normalizer * (whitening @ eigenvectors[:, order[:k]]) / scale[:, None]
    for axis in scalings.T:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    centroids = (np.asarray(means) - grand_mean) @ scalings
    names = tuple(f"x{index + 1}" for index in range(x.shape[1]))
    model = CVAModel(breeds, names, grand_mean, scalings, ratio, centroids, 0.0)
    predicted = [row["best_breed"] for row in predict_cva(model, x)]
    model.train_accuracy = float(np.mean(np.asarray(predicted) == label_array))
    return model


def project_cva(model: CVAModel, X: Sequence[Sequence[float]]) -> np.ndarray:
    """Спроецировать строки признаков на канонические оси."""
    return (_matrix(X, len(model.grand_mean)) - model.grand_mean) @ model.scalings


def predict_cva(model: CVAModel, X: Sequence[Sequence[float]]) -> List[Dict[str, Any]]:
    """Оценить классы по расстояниям до центров групп в канонических осях."""
    predictions = []
    for point in project_cva(model, X):
        squared = np.sum((model.centroids_cv - point) ** 2, axis=1)
        scores = dict(zip(model.breeds, -0.5 * squared))
        best = model.breeds[int(np.argmin(squared))]
        predictions.append({
            "best_breed": best,
            "best_breed_ru": BREED_NAMES_RU.get(best, best),
            "distances": dict(zip(model.breeds, map(float, np.sqrt(squared)))),
            "posteriors_pct": _weights_from_log_scores(scores),
        })
    return predictions
