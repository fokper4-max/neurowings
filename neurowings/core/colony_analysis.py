#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Единый доменный сервис морфометрического анализа пчелосемьи.

Устраняет дублирование математических формул между:
- AnalysisWidget (таблица анализа)
- BatchResultsWidget (сводная таблица по пасеке)
- InterpretationWidget / GlobalInterpretationWidget (экспертное заключение)
- PDF-Паспорт пчелосемьи (pdf_passport.py)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .constants import (
    BREEDS, CLASSIC_BREEDS, BREED_NAMES_RU, BREED_BIOLOGY_NOTES, format_breed_ru
)
from .breed_standards import get_active_primary_breeds
from .calculations import (
    ci_to_alpatov,
    ci_to_alpatov_classic,
    calculate_breed_probability,
    calculate_breed_probability_parts,
    calculate_hybridization_score,
    calculate_ruttner_classes,
    calculate_breed_distance,
    analyze_ruttner_ci_distribution,
    is_kausche_outlier,
    measure_kausche_angle,
)
from .data_models import Wing, ImageData, wing_span_to_mm
from .multivariate import classify_colony_mahalanobis


class _InheritedWorkerCaste(str):
    """Значение по умолчанию, отличимое от явно переданного "worker"."""


_DEFAULT_CASTE = _InheritedWorkerCaste("worker")


MIN_FAMILY_WINGS = 15  # С этого объёма пробы сравниваем баллы в рейтинге.
MIN_ADVICE_WINGS = 24
TARGET_WINGS = 30


def sample_warning(count: int) -> Tuple[str, str]:
    """До 24 пригодных крыльев показываем промеры, но не оцениваем семью для разведения."""
    if count == 0:
        return "Нет пригодных крыльев", "Проверьте разметку и галочки напротив крыльев."
    if count >= MIN_ADVICE_WINGS:
        return "", ""
    title = "Мало крыльев для оценки семьи" if count < MIN_FAMILY_WINGS else "Предварительно"
    return title, (
        f"Учтено крыльев: {count}. Для вывода о семье нужно хотя бы {MIN_ADVICE_WINGS}. "
        f"До {TARGET_WINGS} не хватает ещё {TARGET_WINGS - count}."
    )


def _complete_measurements(wing: Wing) -> bool:
    a = wing.analysis
    return bool(a and a.is_valid and all(
        v is not None and math.isfinite(v) for v in (a.CI, a.DsA, a.HI)
    ) and a.CI > 0 and a.HI > 0)


HYBRIDIZATION_LABELS = {
    3: "отсутствует",
    2: "несущественная",
    1: "допустимая",
    0: "ГИБРИД",
}


@dataclass
class IndexStats:
    """Статистика по одному морфометрическому индексу."""
    values: List[float] = field(default_factory=list)
    mean: float = 0.0
    std: float = 0.0
    sem: float = 0.0
    cv: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0


@dataclass
class ColonyAnalysisResult:
    """Полный результат морфометрического анализа пробы пчелосемьи."""
    total_wings_all: int = 0
    disabled_wings_count: int = 0
    total: int = 0  # Число активных (включённых в расчёт) крыльев
    valid_count: int = 0
    identified: int = 0
    not_identified: int = 0
    id_wings_pct: float = 0.0
    not_id_pct: float = 0.0

    ci: IndexStats = field(default_factory=IndexStats)
    dsa: IndexStats = field(default_factory=IndexStats)
    hi: IndexStats = field(default_factory=IndexStats)
    alpatov: IndexStats = field(default_factory=IndexStats)
    alpatov_pct: float = 0.0
    alpatov_classic_pct: float = 0.0

    breed_counts: Dict[str, int] = field(default_factory=dict)
    breed_probabilities: Dict[str, float] = field(default_factory=dict)
    breed_prob_parts: Dict[str, float] = field(default_factory=dict)
    breed_distances: Dict[str, float] = field(default_factory=dict)

    dominant_breed: Optional[str] = None
    dominant_breed_str: str = "-"
    dominant_breed_ru: str = "Помесь / Бакфаст (вне стандарта)"
    closest_breed: Optional[str] = None
    eval_breed: Optional[str] = None
    eval_breed_ru: str = "Помесь / Бакфаст (вне стандарта)"

    breed_match_pct: float = 0.0
    penalty_not_id: int = 0
    breed_score: int = 0
    breed_score_mode: str = "excel_strict"
    ci_integrity: str = "большой разброс (неоднородна)"
    ci_score: int = 0
    dsa_integrity: str = "не оценивается (среднее около 0°)"
    hi_integrity: str = "большой разброс (неоднородна)"
    hi_score: int = 0

    ci_hyb_score: int = 0
    ci_hybrid: str = "ГИБРИД"
    dsa_hyb_score: int = 0
    dsa_hybrid: str = "ГИБРИД"
    hi_hyb_score: int = 0
    hi_hybrid: str = "ГИБРИД"

    total_score: int = 0
    max_possible_score: int = 18
    verdict_title: str = "Нет данных"
    verdict_recommendation: str = ""
    verdict_level: str = "neutral"  # 'elite', 'good', 'warn', 'bad', 'neutral'

    ruttner: Dict[str, float] = field(default_factory=dict)
    wing_numbers_valid: List[int] = field(default_factory=list)
    wings_in_eval_breed: List[int] = field(default_factory=list)
    wings_out_of_eval_breed: List[int] = field(default_factory=list)
    wings_out_of_all_breeds: List[int] = field(default_factory=list)
    kausche_outliers: List[int] = field(default_factory=list)
    kausche_mean_deg: float = 0.0
    bimodality: Dict[str, object] = field(default_factory=dict)
    wing_span_mm_mean: Optional[float] = None
    wing_span_mm_cv: Optional[float] = None
    wing_size_warning: str = ""
    comb_age: str = ""
    breed_biology: Dict[str, str] = field(default_factory=dict)
    caste: str = "worker"
    science_mode: bool = False
    drone_result: Optional[object] = None
    multivariate_result: Optional[object] = None

    @property
    def assessment_count(self) -> int:
        """Полные тройки для рабочих пчёл, измеренные CI для трутней."""
        if self.drone_result is not None:
            return self.drone_result.valid_count
        # Сводки прежнего формата хранили только total без списка номеров.
        if not self.total_wings_all and not self.wing_numbers_valid:
            return self.valid_count or self.total
        return len(self.wing_numbers_valid)

    def to_summary_dict(self) -> Dict[str, object]:
        """Словарь для сохранения в ImageData.analysis_results."""
        summary = {
            "total": self.total,
            "assessment_count": self.assessment_count,
            "total_all": self.total_wings_all,
            "disabled_count": self.disabled_wings_count,
            "identified": self.identified,
            "breed_match_pct": self.breed_match_pct,
            "mean_ci": self.ci.mean,
            "std_ci": self.ci.std,
            "cv_ci": self.ci.cv,
            "alpatov_pct": self.alpatov_pct,
            "mean_dsa": self.dsa.mean,
            "std_dsa": self.dsa.std,
            "cv_dsa": self.dsa.cv,
            "mean_hi": self.hi.mean,
            "std_hi": self.hi.std,
            "cv_hi": self.hi.cv,
            "breed": self.dominant_breed_str,
            "breed_ru": self.dominant_breed_ru,
            "eval_breed": self.eval_breed or "-",
            "eval_breed_ru": self.eval_breed_ru,
            "score": self.total_score,
            "breed_score_mode": self.breed_score_mode,
            "verdict_title": self.verdict_title,
            "verdict_recommendation": self.verdict_recommendation,
            "kausche_outliers_count": len(self.kausche_outliers),
            "is_bimodal": bool(self.bimodality.get("is_bimodal")),
            "comb_age": self.comb_age,
            "wing_span_mm_mean": self.wing_span_mm_mean,
            "caste": self.caste,
            "science_mode": self.science_mode,
        }
        if self.drone_result is not None:
            drone = self.drone_result
            # Сводная таблица читает числовые поля до выбора режима отображения.
            # Как в QR, ноль у трутней означает, что шкала рабочих пчёл не применяется.
            summary.update(score=0, breed_score_mode=None, breed_match_pct=0.0, identified=0,
                           drone_verdict=drone.verdict_title, verdict_title=drone.verdict_title,
                           drone_reference=drone.reference_label,
                           verdict_recommendation=" ".join(drone.recommendations))
            for name, stats in (("ci", drone.ci), ("dsa", drone.dsa), ("hi", drone.hi)):
                summary[f"mean_{name}"] = stats.mean
                summary[f"std_{name}"] = stats.std
                summary[f"cv_{name}"] = stats.cv
            summary["alpatov_pct"] = (sum(ci_to_alpatov(ci) * 100 for ci in drone.ci.values)
                                      / drone.valid_count if drone.valid_count else 0.0)
        if self.multivariate_result is not None:
            centroid = self.multivariate_result.centroid_result
            summary["mahalanobis_breed"] = centroid.best_breed if centroid is not None else None
            cva = self.multivariate_result.cva_summary
            if cva is not None:
                summary.update(cva_cv1=cva["CV1"], cva_cv2=cva["CV2"], cva_breed=cva["cva_breed"])
                summary["cva_explained_variance"] = cva["cva_explained_variance"]
        summary["science_cva"] = self.science_mode
        return summary


def _compute_index_stats(values: List[float], abs_mean_for_cv: bool = True) -> IndexStats:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return IndexStats()
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    # В Excel («Порода по крыльям» v.2.5, лист «Индексы» строки 103-104 и лист «Анализ» строки 6-8):
    # СКО = ROUND(STDEV(...), 3), SE = СКО / SQRT(N), Квар = ROUND(СКО / МО, 3) * 100%
    std_rounded = round(std, 3)
    sem = float(std_rounded / math.sqrt(len(clean))) if clean else 0.0
    denom = abs(mean) if abs_mean_for_cv else mean
    cv = float(round(abs(std_rounded / denom), 3) * 100.0) if denom != 0 else 0.0
    return IndexStats(
        values=clean,
        mean=mean,
        std=std,
        sem=sem,
        cv=cv,
        min_val=float(min(clean)),
        max_val=float(max(clean)),
    )


BREED_SCORE_MODE_EXCEL = "excel_strict"
BREED_SCORE_MODE_THRESHOLD_90 = "threshold_90"


def normalize_breed_score_mode(mode: Optional[str]) -> str:
    """Нормализовать режим расчёта п.6 ('excel_strict' по умолчанию или 'threshold_90')."""
    if str(mode or "").strip().lower() == BREED_SCORE_MODE_THRESHOLD_90:
        return BREED_SCORE_MODE_THRESHOLD_90
    return BREED_SCORE_MODE_EXCEL


def _excel_roundup_score(id_pct: float) -> int:
    """Баллы за вероятность соответствия породе 1:1 по формуле Excel (Анализ!D15): 5 + ROUNDUP((ROUND(P,3) - 100%)/10%, 0)."""
    # В Excel Анализ!C15: ROUND(P, 3) в долях (т.е. до 0.1% в процентах)
    pct_rounded = round(float(id_pct), 1)
    diff = (pct_rounded - 100.0) / 10.0
    # В Excel функция ROUNDUP(x, 0) округляет ОТ НУЛЯ по модулю (напр. ROUNDUP(-8.45, 0) = -9)
    if abs(diff) < 1e-12:
        roundup_value = 0
    elif diff > 0:
        roundup_value = int(math.ceil(diff - 1e-12))
    else:
        roundup_value = -int(math.ceil(abs(diff) - 1e-12))
    return 5 + roundup_value


def _threshold_90_breed_score(id_pct: float) -> int:
    """Исправленный монотонный порог п.6: 90.0-100.0% = +5, 80.0-89.9% = +4, ..., 0.1-9.9% = -4, 0.0% = -5."""
    pct_rounded = round(max(0.0, min(100.0, float(id_pct))), 1)
    if pct_rounded <= 0.0:
        return -5
    return min(5, int(math.floor((pct_rounded + 1e-9) / 10.0)) - 4)


def calculate_breed_match_score(
    id_pct: float,
    breed_score_mode: str = BREED_SCORE_MODE_EXCEL,
) -> int:
    """Вычислить баллы п.6 в выбранном режиме ('excel_strict' или 'threshold_90')."""
    if normalize_breed_score_mode(breed_score_mode) == BREED_SCORE_MODE_THRESHOLD_90:
        return _threshold_90_breed_score(id_pct)
    return _excel_roundup_score(id_pct)


def _build_verdict(
    score: int,
    eval_breed_ru: str,
    total: int,
    identified: int,
    mating_mode: str = "purebred",
    means_in_expanded_breed: bool = False,
) -> Tuple[str, str, str]:
    is_free = (mating_mode == "free_mated")
    mode_tag = " (режим: свободноспаренная матка)" if is_free else ""
    if total == 0:
        return ("Нет активных крыльев для расчёта", "Отметьте крылья в таблице или распознайте скан.", "neutral")
    if total < MIN_ADVICE_WINGS:
        title, advice = sample_warning(total)
        return title + mode_tag, advice, "neutral"
    if identified == 0 and not (is_free and means_in_expanded_breed):
        return (
            f"Помесь / вне стандарта чистых пород{mode_tag}",
            "Ни одно крыло не попало в стандарт чистых пород (похоже на сильную помесь или Бакфаст). Лучше держать семью просто на мёд, а маток от неё не выводить.",
            "bad",
        )
    if score >= 17:
        return (
            f"Элита породы: {eval_breed_ru}{mode_tag}",
            "Образцовая чистопородная семья (17-18 баллов). Отлично подходит как основа линии и для вывода племенных маток.",
            "elite",
        )
    if score >= 15:
        return (
            f"Чистопородная семья: {eval_breed_ru}{mode_tag}",
            "Сильная чистопородная семья (15-16 баллов). Спокойно подходит для разведения и вывода племенных маток.",
            "good",
        )
    if is_free and score >= 11 and means_in_expanded_breed:
        return (
            f"Чистопородная свободноспаренная семья: {eval_breed_ru}{mode_tag}",
            "Хорошая породность для свободноспаренной матки (от 11 баллов, средние промеры в допуске ±15%). Надёжная рабочая чистопородная семья для пасеки.",
            "good",
        )
    if score >= 10:
        return (
            f"Хорошая семья ({eval_breed_ru}) - подходит для селекции{mode_tag}",
            "Неплохая породность (10-14 баллов), но есть небольшой разброс или лёгкие следы примеси. Подойдёт для отбора и контроля трутневого фона.",
            "warn",
        )
    if score >= 5:
        return (
            f"Рабочая семья на мёд ({eval_breed_ru} с примесью){mode_tag}",
            "Заметна примесь других пород (5-9 баллов). Подходит для сбора мёда и вывода маток только «для себя», но не для племенного разведения.",
            "warn",
        )
    return (
        f"Сильная помесь / гибридная семья{mode_tag}",
        "Низкий балл чистоты породы (< 5 баллов) и сильный разброс признаков. Лучше запланировать замену матки на чистопородную.",
        "bad",
    )


def _wing_size_warning(comb_age: str, wing_span_mm_cv: Optional[float]) -> str:
    messages = []
    if comb_age == "dark":
        messages.append(
            "Старый тёмный сот (12+ поколений). По В. В. Малкову пчёлы и их крылья "
            "на таких сотах могут быть мельче даже при том же генотипе. Это фенокопия, "
            "то есть изменение размера из-за условий роста."
        )
    if wing_span_mm_cv is not None and wing_span_mm_cv > 5.0:
        messages.append(
            "Разброс размеров крыльев выше 5% (Kvar). Возможные причины - нехватка "
            "белкового корма, переохлаждение или стресс из-за клеща. "
            "Г. Ф. Таранов описывал, как кормление влияет на размер пчёл."
        )
    return "\n".join(messages)


class ColonyAnalysisService:
    """Сервис расчёта статистики и породной оценки пчелосемьи."""

    @staticmethod
    def analyze_wings(
        wings: List[Wing],
        target_breed: Optional[str] = None,
        mating_mode: str = "purebred",
        breed_score_mode: str = BREED_SCORE_MODE_EXCEL,
        comb_age: str = "",
        image_dpi: Optional[float] = None,
        caste: str = "worker",
        science_mode: bool = False,
        hamuli_counts: Optional[List[int]] = None,
        extra_venation_flags: Optional[List[bool]] = None,
        *,
        points_y_origin: str = "bottom",
    ) -> ColonyAnalysisResult:
        from .drone_analysis import analyze_drone_colony, normalize_caste

        result = ColonyAnalysisService._analyze_base_wings(
            wings, target_breed, mating_mode, breed_score_mode, comb_age, image_dpi
        )
        result.caste = normalize_caste(caste)
        result.science_mode = science_mode
        if result.caste == "worker" and not science_mode:
            return result

        ready_wings = [wing for wing in (wings or []) if not getattr(wing, "template_points_pending", False)]
        if result.caste == "drone":
            if result.eval_breed is None and target_breed in BREEDS:
                result.eval_breed = target_breed
                result.eval_breed_ru = format_breed_ru(target_breed)
            result.drone_result = analyze_drone_colony(
                ready_wings,
                target_breed=result.eval_breed,
                auto_reference=target_breed not in BREEDS,
                hamuli_counts=hamuli_counts,
                extra_venation_flags=extra_venation_flags,
                image_dpi=image_dpi,
            )
        if science_mode:
            ready_wings = [w for w in ready_wings if w.analysis is None or _complete_measurements(w)]
            # Сразу после загрузки точки уже есть, а обычные индексы ещё не рассчитаны.
            has_19 = any(
                len(getattr(wing, "points_19", ())) == 19 for wing in ready_wings
                if getattr(wing, "is_enabled", True) and (wing.analysis is None or wing.analysis.is_valid)
            )
            mode = "19pt" if has_19 else "8pt"
            try:
                result.multivariate_result = classify_colony_mahalanobis(
                    ready_wings, mode=mode, points_y_origin=points_y_origin,
                )
            except Exception:
                logging.getLogger(__name__).warning("Не удалось выполнить анализ Махаланобиса", exc_info=True)
        return result

    @staticmethod
    def _analyze_base_wings(
        wings: List[Wing],
        target_breed: Optional[str] = None,
        mating_mode: str = "purebred",
        breed_score_mode: str = BREED_SCORE_MODE_EXCEL,
        comb_age: str = "",
        image_dpi: Optional[float] = None,
    ) -> ColonyAnalysisResult:
        score_mode = normalize_breed_score_mode(breed_score_mode)
        res = ColonyAnalysisResult(breed_score_mode=score_mode, comb_age=str(comb_age or "").strip())
        wings = wings or []

        is_free = (mating_mode == "free_mated")
        res.total_wings_all = len(wings)
        active_entries: List[Tuple[int, Wing]] = [
            (idx + 1, w) for idx, w in enumerate(wings)
            if getattr(w, "is_enabled", True) and not getattr(w, "template_points_pending", False)
        ]
        res.disabled_wings_count = res.total_wings_all - len(active_entries)
        res.total = len(active_entries)

        if res.total == 0:
            if wings:
                res.verdict_title, res.verdict_recommendation, res.verdict_level = _build_verdict(
                    0, "-", 0, 0, mating_mode=mating_mode
                )
            res.bimodality = analyze_ruttner_ci_distribution([])
            res.wing_size_warning = _wing_size_warning(res.comb_age, None)
            return res

        ci_values: List[float] = []
        dsa_values: List[float] = []
        hi_values: List[float] = []
        alpatov_values: List[float] = []
        valid_numbers: List[int] = []
        kausche_angles: List[float] = []
        wing_spans_mm: List[float] = []

        # valid_count хранит число крыльев с принятой разметкой. У импортированных
        # промеров отдельные индексы могут отсутствовать даже при is_valid=True.
        res.valid_count = sum(1 for _, w in active_entries if w.analysis and w.analysis.is_valid)
        measured_entries = [(num, w) for num, w in active_entries if _complete_measurements(w)]
        if not measured_entries:
            res.verdict_title, res.verdict_recommendation = sample_warning(0)
            res.dominant_breed_ru = res.eval_breed_ru = "Нет данных"
            res.ci_hybrid = res.dsa_hybrid = res.hi_hybrid = "нет данных"
            res.ci_integrity = res.hi_integrity = "нет данных"
            res.bimodality = analyze_ruttner_ci_distribution([])
            res.wing_size_warning = _wing_size_warning(res.comb_age, None)
            return res

        for wing_num, w in measured_entries:
            span_mm = getattr(w.analysis, "wing_span_mm", None)
            if span_mm is None:
                span_mm = wing_span_to_mm(getattr(w.analysis, "wing_span_px", 0.0), image_dpi)
            if span_mm is not None and 1.5 <= span_mm <= 12.0:
                wing_spans_mm.append(span_mm)
            valid_numbers.append(wing_num)
            angle = getattr(w.analysis, "kausche_angle", 0.0)
            allow_zero = False
            if angle == 0.0:
                measured = getattr(w.analysis, "kausche_angle_measured", None)
                if measured is None:
                    measured = measure_kausche_angle(w.get_active_points()) == 0.0
                allow_zero = measured
            if math.isfinite(angle) and (angle > 0.0 or allow_zero):
                kausche_angles.append(angle)
                if is_kausche_outlier(angle, allow_zero=allow_zero):
                    res.kausche_outliers.append(wing_num)
            ci_values.append(float(w.analysis.CI))
            alpatov_values.append(ci_to_alpatov(w.analysis.CI) * 100.0)
            dsa_values.append(float(w.analysis.DsA))
            hi_values.append(float(w.analysis.HI))
        res.wing_numbers_valid = valid_numbers
        if kausche_angles:
            res.kausche_mean_deg = sum(kausche_angles) / len(kausche_angles)
        if wing_spans_mm:
            res.wing_span_mm_mean = float(np.mean(wing_spans_mm))
            if len(wing_spans_mm) >= 3:
                res.wing_span_mm_cv = 100.0 * float(np.std(wing_spans_mm, ddof=1)) / res.wing_span_mm_mean
        res.wing_size_warning = _wing_size_warning(res.comb_age, res.wing_span_mm_cv)

        # В программе «Порода по крыльям» v.2.5 идентифицированными считаются крылья,
        # попавшие хотя бы в одну из 4 классических пород Руттнера (CLASSIC_BREEDS).
        # Если пользователь добавил свою породу или отключил часть классических -
        # учитываем активный пул основных пород (get_active_primary_breeds()).
        primary_breeds = get_active_primary_breeds()
        primary_set = set(primary_breeds)
        classic_identified = {
            wing_num for wing_num, w in measured_entries
            if w.analysis and w.analysis.breeds and any(b in primary_set for b in w.analysis.breeds)
        }
        all_identified = {
            wing_num for wing_num, w in measured_entries if w.analysis and w.analysis.is_identified
        }
        if target_breed and target_breed not in ("auto",) and target_breed not in primary_set:
            identified_numbers = all_identified
        else:
            identified_numbers = classic_identified or all_identified
        res.identified = len(identified_numbers)
        res.wings_out_of_all_breeds = [
            wing_num for wing_num, _ in measured_entries if wing_num not in identified_numbers
        ]
        res.not_identified = res.assessment_count - res.identified
        res.id_wings_pct = 100.0 * res.identified / res.assessment_count
        res.not_id_pct = 100.0 * res.not_identified / res.assessment_count

        res.ci = _compute_index_stats(ci_values)
        res.dsa = _compute_index_stats(dsa_values)
        res.hi = _compute_index_stats(hi_values)
        res.alpatov = _compute_index_stats(alpatov_values)
        res.alpatov_pct = res.alpatov.mean
        res.alpatov_classic_pct = ci_to_alpatov_classic(res.ci.mean)
        res.ruttner = calculate_ruttner_classes(dsa_values)

        # Подсчёт числа крыльев по всем породам справочника
        breed_counts: Dict[str, int] = {b: 0 for b in BREEDS}
        for _, w in measured_entries:
            if w.analysis and w.analysis.breeds:
                for b in w.analysis.breeds:
                    if b in breed_counts:
                        breed_counts[b] += 1
        res.breed_counts = breed_counts

        # Вероятность соответствия породе - по ВСЕМ валидным активным крыльям пробы (без selection bias!)
        breed_probabilities: Dict[str, float] = {}
        breed_distances: Dict[str, float] = {}
        for breed_name in BREEDS:
            if ci_values and dsa_values and hi_values:
                prob = calculate_breed_probability(ci_values, dsa_values, hi_values, breed_name)
                dist_val = calculate_breed_distance(res.ci.mean, res.dsa.mean, res.hi.mean, breed_name)
            else:
                prob = 0.0
                dist_val = float("inf")
            breed_probabilities[breed_name] = prob
            breed_distances[breed_name] = dist_val

        res.breed_probabilities = breed_probabilities
        res.breed_distances = breed_distances

        if breed_distances:
            res.closest_breed = min(breed_distances, key=breed_distances.get)

        # Выбор преобладающей породы:
        # Сначала смотрим основные активные породы (при заводских настройках - 4 классические породы 1:1 с Excel),
        # но ТОЛЬКО если есть хотя бы 1 идентифицированное крыло!
        classic_max = (
            max(primary_breeds, key=lambda b: (breed_counts.get(b, 0), breed_probabilities.get(b, 0.0)))
            if primary_breeds
            else None
        )
        all_max = (
            max(BREEDS.keys(), key=lambda b: (breed_counts.get(b, 0), breed_probabilities.get(b, 0.0)))
            if BREEDS
            else None
        )

        if res.identified > 0 and classic_max and breed_counts.get(classic_max, 0) > 0:
            res.dominant_breed = classic_max
            res.dominant_breed_str = classic_max
            res.dominant_breed_ru = format_breed_ru(classic_max)
        elif res.identified > 0 and all_max and breed_counts.get(all_max, 0) > 0:
            res.dominant_breed = all_max
            res.dominant_breed_str = all_max
            res.dominant_breed_ru = format_breed_ru(all_max)
        else:
            res.dominant_breed = None
            res.dominant_breed_str = "-"
            res.dominant_breed_ru = format_breed_ru(None)

        # Определяем целевую породу для оценки (eval_breed)
        if target_breed and target_breed != "auto" and target_breed in BREEDS:
            res.eval_breed = target_breed
        else:
            res.eval_breed = res.dominant_breed

        res.eval_breed_ru = format_breed_ru(res.eval_breed)
        res.bimodality = analyze_ruttner_ci_distribution(ci_values, eval_breed=res.eval_breed)
        if res.eval_breed:
            res.breed_biology = dict(BREED_BIOLOGY_NOTES.get(res.eval_breed, {}))

        # Какие крылья укладываются в стандарт целевой породы (eval_breed)
        means_in_expanded_breed = False
        if res.eval_breed and res.eval_breed in BREEDS:
            br = BREEDS[res.eval_breed]
            exp_factor = 0.15 if is_free else 0.0
            ci_lo, ci_hi = br["CI"]
            ci_exp = exp_factor * (ci_hi - ci_lo)
            dsa_lo, dsa_hi = br["DsA"]
            dsa_exp = exp_factor * (dsa_hi - dsa_lo)
            hi_lo, hi_hi = br["HI"]
            hi_exp = exp_factor * (hi_hi - hi_lo)

            for wing_num, w in measured_entries:
                ci_ok = (ci_lo - ci_exp) <= w.analysis.CI <= (ci_hi + ci_exp)
                dsa_ok = (dsa_lo - dsa_exp) <= w.analysis.DsA <= (dsa_hi + dsa_exp)
                hi_ok = (hi_lo - hi_exp) <= w.analysis.HI <= (hi_hi + hi_exp)
                if ci_ok and dsa_ok and hi_ok:
                    res.wings_in_eval_breed.append(wing_num)
                else:
                    res.wings_out_of_eval_breed.append(wing_num)

            if ci_values and dsa_values and hi_values:
                means_in_expanded_breed = (
                    (ci_lo - ci_exp) <= res.ci.mean <= (ci_hi + ci_exp)
                    and (dsa_lo - dsa_exp) <= res.dsa.mean <= (dsa_hi + dsa_exp)
                    and (hi_lo - hi_exp) <= res.hi.mean <= (hi_hi + hi_exp)
                )
        else:
            for wing_num, w in measured_entries:
                if w.analysis and w.analysis.is_identified:
                    res.wings_in_eval_breed.append(wing_num)
                else:
                    res.wings_out_of_eval_breed.append(wing_num)

        # 1. Штраф за неидентифицированные крылья:
        # В Excel «Порода по крыльям» v.2.5 (лист «Анализ» строка 4): «За каждые 5% (после округления) начисляется "-1"»
        res.penalty_not_id = -int(math.floor(res.not_id_pct / 5.0 + 0.5))

        # 2. Вероятностная оценка и баллы (-5..5)
        res.breed_score_mode = score_mode
        if res.eval_breed and res.eval_breed in breed_probabilities:
            res.breed_match_pct = breed_probabilities[res.eval_breed] * 100.0
            res.breed_score = calculate_breed_match_score(res.breed_match_pct, score_mode)
            if ci_values and dsa_values and hi_values:
                res.breed_prob_parts = calculate_breed_probability_parts(
                    ci_values, dsa_values, hi_values, res.eval_breed
                )
        else:
            res.breed_match_pct = 0.0
            res.breed_score = 0
            res.breed_prob_parts = {}

        cv_scale = 1.15 if is_free else 1.0

        # 3. Целостность семьи по CI (0..2)
        if not ci_values:
            res.ci_integrity = "нет данных"
            res.ci_score = 0
        elif res.ci.cv < 12.5 * cv_scale:
            res.ci_integrity = "идеальная"
            res.ci_score = 2
        elif res.ci.cv <= 20.0 * cv_scale:
            res.ci_integrity = "нормальная"
            res.ci_score = 1
        else:
            res.ci_integrity = "большой разброс (неоднородна)"
            res.ci_score = 0

        # 4. Целостность семьи по DsA (информативно, без баллов)
        if not dsa_values or abs(res.dsa.mean) < 0.5:
            res.dsa_integrity = "не оценивается (среднее около 0°)"
        elif res.dsa.cv < 50.0 * cv_scale:
            res.dsa_integrity = "нормальная"
        else:
            res.dsa_integrity = "большой разброс (неоднородна)"

        # 5. Целостность семьи по HI (0..2)
        if not hi_values:
            res.hi_integrity = "нет данных"
            res.hi_score = 0
        elif res.hi.cv < 6.5 * cv_scale:
            res.hi_integrity = "идеальная"
            res.hi_score = 2
        elif res.hi.cv <= 7.5 * cv_scale:
            res.hi_integrity = "нормальная"
            res.hi_score = 1
        else:
            res.hi_integrity = "большой разброс (неоднородна)"
            res.hi_score = 0

        # 6. Гибридизация по CI, DsA, HI (по 0..3 балла, но ТОЛЬКО если порода определена!)
        if res.eval_breed and res.eval_breed in BREEDS:
            res.ci_hyb_score = calculate_hybridization_score(ci_values, res.eval_breed, "CI", mating_mode=mating_mode)
            res.dsa_hyb_score = calculate_hybridization_score(dsa_values, res.eval_breed, "DsA", mating_mode=mating_mode)
            res.hi_hyb_score = calculate_hybridization_score(hi_values, res.eval_breed, "HI", mating_mode=mating_mode)
        else:
            res.ci_hyb_score = 0
            res.dsa_hyb_score = 0
            res.hi_hyb_score = 0

        res.ci_hybrid = HYBRIDIZATION_LABELS.get(res.ci_hyb_score, "ГИБРИД")
        res.dsa_hybrid = HYBRIDIZATION_LABELS.get(res.dsa_hyb_score, "ГИБРИД")
        res.hi_hybrid = HYBRIDIZATION_LABELS.get(res.hi_hyb_score, "ГИБРИД")

        # 7. Итого баллов (сумма 7 слагаемых по «Порода по крыльям» v.2.5, максимум 18 баллов)
        res.total_score = (
            res.penalty_not_id
            + res.breed_score
            + res.ci_score
            + res.hi_score
            + res.ci_hyb_score
            + res.dsa_hyb_score
            + res.hi_hyb_score
        )

        res.verdict_title, res.verdict_recommendation, res.verdict_level = _build_verdict(
            res.total_score,
            res.eval_breed_ru,
            res.assessment_count,
            res.identified if not (target_breed and target_breed in BREEDS) else len(res.wings_in_eval_breed),
            mating_mode=mating_mode,
            means_in_expanded_breed=means_in_expanded_breed,
        )
        return res

    @staticmethod
    def analyze_image(
        image_data: ImageData,
        target_breed: Optional[str] = None,
        reanalyze_wings: bool = True,
        mating_mode: str = "purebred",
        breed_score_mode: str = BREED_SCORE_MODE_EXCEL,
        comb_age: Optional[str] = None,
        image_dpi: Optional[float] = None,
        caste: str = _DEFAULT_CASTE,
        science_mode: bool = False,
        hamuli_counts: Optional[List[int]] = None,
        extra_venation_flags: Optional[List[bool]] = None,
    ) -> ColonyAnalysisResult:
        score_mode = normalize_breed_score_mode(breed_score_mode)
        eff_comb_age = getattr(image_data, "comb_age", "") if comb_age is None else comb_age
        eff_dpi = getattr(image_data, "dpi", None) if image_dpi is None else image_dpi
        if caste is _DEFAULT_CASTE:
            caste = getattr(image_data, "caste", "worker")
        if hamuli_counts is None:
            hamuli_counts = getattr(image_data, "hamuli_counts", None)
        if extra_venation_flags is None:
            extra_venation_flags = getattr(image_data, "extra_venation_flags", None)
        wings = image_data.wings if image_data else []
        if not wings:
            # Сохраняем прежнее поведение пустого скана при расчёте базовых полей.
            target_breed = None
            mating_mode = "purebred"
        elif reanalyze_wings and hasattr(image_data, "analyze_all_wings"):
            if eff_dpi is None:
                image_data.analyze_all_wings()
            else:
                image_data.analyze_all_wings(image_dpi=eff_dpi)
        result = ColonyAnalysisService.analyze_wings(
            wings,
            target_breed=target_breed,
            mating_mode=mating_mode,
            breed_score_mode=score_mode,
            comb_age=eff_comb_age,
            image_dpi=eff_dpi,
            caste=caste,
            science_mode=science_mode,
            hamuli_counts=hamuli_counts,
            extra_venation_flags=extra_venation_flags,
            points_y_origin="top" if getattr(image_data, "height", 0) else "bottom",
        )
        if wings and isinstance(getattr(image_data, "analysis_results", None), dict):
            for key in ("drone_verdict", "drone_reference", "mahalanobis_breed", "cva_cv1", "cva_cv2", "cva_breed",
                        "cva_explained_variance"):
                image_data.analysis_results.pop(key, None)
            image_data.analysis_results.update(result.to_summary_dict())
        return result


def analyze_colony(
    wings_or_image,
    target_breed: Optional[str] = None,
    reanalyze_wings: bool = True,
    mating_mode: str = "purebred",
    breed_score_mode: str = BREED_SCORE_MODE_EXCEL,
    caste: str = _DEFAULT_CASTE,
    science_mode: bool = False,
    hamuli_counts: Optional[List[int]] = None,
    extra_venation_flags: Optional[List[bool]] = None,
) -> ColonyAnalysisResult:
    """Удобная функция-фасад для расчёта статистики семьи по ImageData или списку Wing."""
    if isinstance(wings_or_image, list):
        return ColonyAnalysisService.analyze_wings(
            wings_or_image,
            target_breed=target_breed,
            mating_mode=mating_mode,
            breed_score_mode=breed_score_mode,
            caste=caste,
            science_mode=science_mode,
            hamuli_counts=hamuli_counts,
            extra_venation_flags=extra_venation_flags,
        )
    return ColonyAnalysisService.analyze_image(
        wings_or_image,
        target_breed=target_breed,
        reanalyze_wings=reanalyze_wings,
        mating_mode=mating_mode,
        breed_score_mode=breed_score_mode,
        caste=caste,
        science_mode=science_mode,
        hamuli_counts=hamuli_counts,
        extra_venation_flags=extra_venation_flags,
    )


CI_BINS: List[float] = [
    0.71, 0.76, 0.81, 0.87, 0.93, 1.0, 1.07, 1.14, 1.22, 1.31,
    1.4, 1.5, 1.61, 1.73, 1.86, 2.0, 2.16, 2.33, 2.53, 2.75,
    3.0, 3.29, 3.62, 4.0, 4.45, 5.0, 5.67, 6.5, 7.57, 9.0, 10.5,
]
DSA_BINS: List[float] = [
    -16.29, -15.31, -14.33, -13.36, -12.39, -11.42, -10.46, -9.5, -8.54, -7.59,
    -6.63, -5.68, -4.73, -3.78, -2.84, -1.89, -0.95, 0.0, 0.95, 1.89,
    2.84, 3.78, 4.73, 5.68, 6.63, 7.59, 8.54, 9.5, 10.46, 11.42, 12.39,
]
HI_BINS: List[float] = [
    0.6, 0.616, 0.63, 0.648, 0.666, 0.685, 0.704, 0.724, 0.744, 0.765,
    0.786, 0.807, 0.829, 0.852, 0.875, 0.899, 0.923, 0.948, 0.974, 1.0,
    1.027, 1.053, 1.083, 1.113, 1.143, 1.174, 1.206, 1.239, 1.272, 1.308,
    1.344, 1.381, 1.42,
]


def find_best_bees(
    wings: List[Wing],
    peak_width: int = 2,
) -> List[int]:
    """Определить «лучших пчёл» семьи 1:1 по алгоритму «Порода по крыльям» v.2.5 (Лучшая пчела.xlsm, лист «База» + Макрос2).

    Тройная фильтрация по пикам графиков CI → DsA → HI:
    1) По всей пробе семьи через FREQUENCY(vals, bins) находится пиковая корзина m (в первых 31 корзинах)
       для каждого из трёх индексов (CI, DsA, HI).
    2) Границы отбора для ширины пика pw (1, 2 или 3):
       low_idx = max(0, m - 1 - (1 if pw == 3 else 0)) -> v_min_bound = bins[low_idx]
       high_idx = min(len(bins) - 1, m + (1 if pw > 1 else 0)) -> v_max_bound = bins[high_idx]
    3) Крыло проходит фильтр по индексу, если v_min_bound <= round(val, 3) <= v_max_bound.
    4) Если при текущем peak_width после 3 фильтров получилось 0 крыльев и peak_width < 3,
       автоматически пробуется peak_width + 1 (вплоть до 3).

    Args:
        wings: Список крыльев семьи (Wing).
        peak_width: Ширина пика (по умолчанию 2; 1 = узкий пик, 2 = стандарт, 3 = широкий).
    Returns:
        Список 0-based индексов «лучших» крыльев.
    """
    if not wings:
        return []

    # Собираем валидные крылья с индексами
    entries = []
    for idx, w in enumerate(wings):
        if not getattr(w, 'is_enabled', True):
            continue
        if not (w.analysis and w.analysis.is_valid and w.analysis.CI > 0 and w.analysis.HI > 0):
            continue
        entries.append((idx, float(w.analysis.CI), float(w.analysis.DsA), float(w.analysis.HI)))

    if not entries:
        return []

    def _excel_frequency_peak(vals: List[float], bins: List[float]) -> int:
        """Аналог FREQUENCY(vals, bins) в Excel и поиск первого максимума в первых 31 корзинах."""
        counts = [0] * len(bins)
        for val in vals:
            for i, b in enumerate(bins):
                if i == 0:
                    if val <= b + 1e-9:
                        counts[0] += 1
                        break
                else:
                    if bins[i - 1] + 1e-9 < val <= b + 1e-9:
                        counts[i] += 1
                        break
        first_31 = counts[:31]
        max_cnt = max(first_31) if first_31 else 0
        return first_31.index(max_cnt) if max_cnt > 0 else 0

    def _peak_bounds(m: int, bins: List[float], pw: int) -> Tuple[float, float]:
        low_idx = max(0, m - 1 - (1 if pw == 3 else 0))
        high_idx = min(len(bins) - 1, m + (1 if pw > 1 else 0))
        return bins[low_idx], bins[high_idx]

    ci_all = [it[1] for it in entries]
    dsa_all = [it[2] for it in entries]
    hi_all = [it[3] for it in entries]

    m_ci = _excel_frequency_peak(ci_all, CI_BINS)
    m_dsa = _excel_frequency_peak(dsa_all, DSA_BINS)
    m_hi = _excel_frequency_peak(hi_all, HI_BINS)

    pw_start = max(1, min(3, int(peak_width)))
    for pw in range(pw_start, 4):
        ci_min, ci_max = _peak_bounds(m_ci, CI_BINS, pw)
        dsa_min, dsa_max = _peak_bounds(m_dsa, DSA_BINS, pw)
        hi_min, hi_max = _peak_bounds(m_hi, HI_BINS, pw)

        step1 = [it for it in entries if ci_min - 1e-9 <= round(it[1], 3) <= ci_max + 1e-9]
        step2 = [it for it in step1 if dsa_min - 1e-9 <= round(it[2], 3) <= dsa_max + 1e-9]
        step3 = [it for it in step2 if hi_min - 1e-9 <= round(it[3], 3) <= hi_max + 1e-9]
        if step3:
            return sorted([it[0] for it in step3])

    return []
