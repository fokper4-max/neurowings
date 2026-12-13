"""Расчёт текущей пробы для окна анализа и одиночного PDF-паспорта."""

from copy import copy
import inspect
import logging

import numpy as np

from ..core.colony_analysis import ColonyAnalysisService
from ..core.drone_analysis import CASTE_DRONE, CASTE_WORKER, analyze_drone_colony
from ..core.licensing import LicenseManager
from ..core.multivariate import classify_colony_mahalanobis


def analyze_sample(data, aggregate_meta, *, caste, science_mode, target_breed, mating_mode,
                   breed_score_mode, comb_age, reanalyze_wings=False):
    aggregate = isinstance(data, list)
    measurements = getattr(data, "__dict__", {})
    if aggregate and isinstance(aggregate_meta, dict):
        measurements = aggregate_meta
    kwargs = {
        "target_breed": target_breed,
        "mating_mode": mating_mode,
        "breed_score_mode": breed_score_mode,
        "comb_age": comb_age,
        "image_dpi": getattr(data, "dpi", None),
    }
    analyze = ColonyAnalysisService.analyze_wings if aggregate else ColonyAnalysisService.analyze_image
    if not aggregate:
        kwargs["reanalyze_wings"] = reanalyze_wings
    modes = {
        "caste": caste,
        "science_mode": science_mode,
        "hamuli_counts": measurements.get("hamuli_counts"),
        "extra_venation_flags": measurements.get("extra_venation_flags"),
    }
    params = inspect.signature(analyze).parameters
    kwargs.update({key: value for key, value in modes.items() if key in params})
    res = analyze(data, **kwargs)
    res.caste = caste
    res.science_mode = science_mode
    need_drone = caste == CASTE_DRONE and getattr(res, "drone_result", None) is None
    need_science = science_mode and getattr(res, "multivariate_result", None) is None
    if not (need_drone or need_science):
        return res
    wings = data if aggregate else data.wings
    active = [wing for wing in wings if getattr(wing, "is_enabled", True)
              and not getattr(wing, "template_points_pending", False)]
    if need_drone:
        res.drone_result = analyze_drone_colony(
            active, target_breed=res.eval_breed, hamuli_counts=modes["hamuli_counts"],
            auto_reference=not target_breed or target_breed != res.eval_breed,
            extra_venation_flags=modes["extra_venation_flags"], image_dpi=kwargs["image_dpi"],
        )
    if need_science:
        mode_19 = any(len(getattr(wing, "points_19", ())) == 19 for wing in active)
        try:
            res.multivariate_result = classify_colony_mahalanobis(active, mode="19pt" if mode_19 else "8pt")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            logging.getLogger(__name__).exception("Ошибка сравнения с породными эталонами")
    return res


def prepare_passport_sample(data, aggregate_meta, result, *, caste, science_mode, **analysis_options):
    """Проверить тариф после выбора файла и подготовить пробу для PDF отдельно от окна."""
    manager = LicenseManager()
    drone_allowed = manager.check_feature("drone_mode")[0]
    science_allowed = manager.check_feature("mahalanobis_cva")[0]
    caste = caste if drone_allowed else CASTE_WORKER
    science_mode = science_mode and science_allowed

    export_data = copy(data)
    if not isinstance(export_data, list):
        export_data.caste = caste
        export_data.science_mode = science_mode
        export_data.analysis_results = {}

    if (result is None or getattr(result, "caste", CASTE_WORKER) != caste
            or getattr(result, "science_mode", False) != science_mode
            or (not drone_allowed and getattr(result, "drone_result", None) is not None)
            or (not science_allowed and getattr(result, "multivariate_result", None) is not None)):
        result = analyze_sample(export_data, aggregate_meta, caste=caste, science_mode=science_mode,
                                **analysis_options)
    return export_data, result
