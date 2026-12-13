#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Генератор двухстраничного PDF-Паспорта морфометрии пчелосемьи
(стр. 1 - сводная таблица и графики, стр. 2 - подробная расшифровка простыми словами для пчеловода).
"""

from __future__ import annotations

import os
import re
import tempfile
import textwrap
from collections import Counter
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.style
import numpy as np

from . import constants
from .constants import (
    APP_NAME, APP_VERSION, APP_TELEGRAM_LABEL,
    BREEDS, BREED_COLORS_HEX, BREED_SHORT_NAMES_RU
)
from .data_models import Wing, ImageData
from .colony_analysis import MIN_ADVICE_WINGS, MIN_FAMILY_WINGS, ColonyAnalysisResult, analyze_colony
from .drone_analysis import DRONE_BREED_STANDARDS, DroneColonyResult, normalize_caste
from .multivariate import ColonyMultivariateResult
from .passport_verify import create_passport_qr_bundle, make_qr_matrix


def _draw_confidence_ellipse(ax, x_vals, y_vals, color="#d9480f", label="Область 95% семьи"):
    """Нарисовать 95% доверительный эллипс двумерного распределения (x_vals, y_vals)."""
    from matplotlib.patches import Ellipse

    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    if x.size < 3 or y.size < 3:
        return
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    if vals[0] <= 1e-9 or vals[1] <= 1e-9:
        return

    theta = float(np.degrees(np.arctan2(*vecs[:, 0][::-1])))
    # chi2(df=2, p=0.95) = 5.991 -> sqrt(5.991) = 2.4477
    width, height = 2.0 * 2.4477 * np.sqrt(vals)
    ellipse = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=float(width),
        height=float(height),
        angle=theta,
        edgecolor=color,
        facecolor=color,
        alpha=0.14,
        linewidth=2.0,
        linestyle="--",
        label=label,
        zorder=4,
    )
    ax.add_patch(ellipse)


def _compute_axis_limits(
    values: List[float],
    base_lo: float,
    base_hi: float,
    pad_frac: float = 0.10,
    min_pad: float = 0.0,
    extra_hi_pad: float = 0.0,
) -> tuple[float, float]:
    """Вычислить пределы оси с запасом >= pad_frac, чтобы не обрезать крайние точки и подписи."""
    lo, hi = float(base_lo), float(base_hi)
    if values:
        v_min = float(min(values))
        v_max = float(max(values))
        span = max(v_max - v_min, (base_hi - base_lo) * 0.35)
        pad = max(span * pad_frac, min_pad)
        lo = min(lo, v_min - pad)
        hi = max(hi, v_max + pad + extra_hi_pad)
    return lo, hi


_COMB_LABELS = {
    "light": "Светлый (1-3 пок.)",
    "medium": "Коричневый (4-11 пок.)",
    "dark": "Старый тёмный (12+ пок.)",
}

# До обновления справочника используем наблюдения, которые можно проверить на пасеке.
_FORAGE_NOTES = {
    "Carnica": "Отметьте, как семья работает на весеннем цветении садов и рапса.",
    "Carpatica": "Сравните привес улья во время цветения садов и лугов.",
    "Mellifera": "Запишите привес улья во время цветения липы и гречихи.",
    "Caucasica": "Понаблюдайте за работой пчёл на цветущем клевере.",
    "Ligustica": "Сравните сбор мёда в начале и на пике летнего цветения.",
    "Macedonica": "Отметьте привес улья во время цветения местных медоносов.",
}
_FALLBACK_BIOLOGY = {
    breed: {
        "winter_temp": "Запишите температуру в зимовнике и расход корма за зиму.",
        "forage_pollination": note,
        "management_tip": "Сравните записи с другими семьями той же пасеки.",
    }
    for breed, note in _FORAGE_NOTES.items()
}


def _plain_text(value, limit):
    text = " ".join(str(value if value is not None else "").split())
    text = text.replace(chr(0x2014), "-").replace(chr(0x2013), "-")
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


@dataclass
class _Passport:
    name: str
    result: ColonyAnalysisResult
    queen_number: str
    tergite_color: str
    comb_age: str
    subtitle: str
    family_details: tuple[str, ...]
    apiary: str = ""
    mating_mode: Optional[str] = None
    caste: str = "worker"
    scutum_width_mm: Optional[float] = None
    drone_summary: Optional[Dict[str, Any] | DroneColonyResult] = None
    multivariate_summary: Optional[Dict[str, Any] | ColonyMultivariateResult] = None

    @property
    def drone(self):
        return self.drone_summary if self.caste == "drone" else None


def _passport(data, res, name=None, queen_number=None, tergite_color=None,
              comb_age=None, apiary=None, notes=None, subtitle=None, mating_mode=None,
              caste=None, scutum_width_mm=None, drone_summary=None,
              multivariate_summary=None):
    def metadata(field, override):
        return getattr(data, field, "") if override is None else override

    default_name = data.path.stem if isinstance(data, ImageData) else "Сводная проба"
    age = metadata("comb_age", comb_age)
    apiary = metadata("apiary", apiary)
    result_caste = getattr(res, "caste", "worker")
    caste = caste or result_caste
    if normalize_caste(caste) == "drone" or normalize_caste(result_caste) == "drone":
        caste = "drone"
    details = []
    for label, value, limit in (("Пасека", apiary, 100),
                                ("Заметки", metadata("notes", notes), 300)):
        if cleaned := _plain_text(value, limit):
            details.append(f"{label}: {cleaned}")
    return _Passport(
        _plain_text(name or default_name, 220), res,
        _plain_text(queen_number or getattr(data, "queen_number", ""), 30),
        _plain_text(tergite_color or getattr(data, "tergite_color", ""), 36),
        _plain_text(_COMB_LABELS.get(age, age), 40), _plain_text(subtitle, 95),
        tuple(details), _plain_text(apiary, 100), mating_mode,
        _plain_text(caste, 20),
        getattr(data, "scutum_width_mm", None) if scutum_width_mm is None else scutum_width_mm,
        getattr(res, "drone_result", None) if drone_summary is None else drone_summary,
        getattr(res, "multivariate_result", None) if multivariate_summary is None else multivariate_summary,
    )


def _check_pdf_target(target):
    if target.suffix.lower() == ".pdf":
        return
    try:
        target.lstat()
    except FileNotFoundError:
        return
    raise FileExistsError(f"PDF не может заменить существующий файл «{target.name}».")


def _summary_value(summary, key):
    if isinstance(summary, dict):
        return summary.get(key)
    return getattr(summary, key, None)


def _passport_extension_lines(drone_summary=None, multivariate_summary=None):
    lines = []
    if drone_summary:
        parts = []
        verdict = _summary_value(drone_summary, "verdict_title")
        below = _summary_value(drone_summary, "below_class_11_count")
        hamuli = _summary_value(drone_summary, "hamuli_mean")
        if hamuli is None:
            hamuli = _summary_value(_summary_value(drone_summary, "hindwing"), "mean_hamuli")
        if verdict:
            parts.append(f"Вердикт по трутням: {_plain_text(verdict, 80)}")
        if below is not None:
            parts.append(f"Ниже класса 11: {below}")
        if hamuli is not None:
            parts.append(f"Зацепки: {float(hamuli):.2f}")
        if parts:
            lines.append(" | ".join(parts))
    if multivariate_summary:
        parts = []
        breed = _summary_value(multivariate_summary, "best_breed_ru")
        posterior = _summary_value(multivariate_summary, "top_posterior_pct")
        centroid = _summary_value(multivariate_summary, "centroid_result")
        if centroid is not None:
            breed = breed or _summary_value(centroid, "best_breed_ru")
            probabilities = _summary_value(centroid, "posteriors_pct") or {}
            if posterior is None:
                posterior = probabilities.get(_summary_value(centroid, "best_breed"))
        if _summary_value(centroid, "is_outlier") or _summary_value(multivariate_summary, "is_outlier"):
            parts.append("Многомерная оценка: промеры далеко от всех эталонов. Проверьте точки.")
        else:
            if breed:
                parts.append(f"Многомерная оценка: {_plain_text(breed, 60)}")
            if posterior is not None:
                parts.append(f"относительный вес {float(posterior):.1f}%")
        if parts:
            lines.append(" | ".join(parts))
        cva = _summary_value(multivariate_summary, "cva_summary")
        if cva:
            axes = [f"{axis}: {float(value):.2f}" for axis in ("CV1", "CV2")
                    if (value := _summary_value(cva, axis)) is not None]
            if axes:
                lines.append(" | ".join(axes))
    return lines


@contextmanager
def _atomic_pdf(target):
    from matplotlib.backends.backend_pdf import PdfPages

    _check_pdf_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, suffix=".pdf")
    os.close(fd)
    try:
        with matplotlib.style.context("default"), matplotlib.rc_context({
            "pdf.fonttype": 42, "ps.fonttype": 42,
            "font.family": "DejaVu Sans", "text.parse_math": False,
        }), PdfPages(temporary) as pdf:
            yield pdf
        _check_pdf_target(target)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _prepare_passport_image(data, p4_style, comb_age=None):
    """Подготовить промеры для экспорта, сохранив исходные точки и номера крыльев."""
    image = copy(data) if isinstance(data, ImageData) else ImageData(Path("."), wings=data)
    if comb_age is not None:
        image.comb_age = comb_age
    image.analysis_results = {}
    wings = image.wings
    image.wings = []
    prepared = []
    for wing in wings:
        if not isinstance(wing, Wing):
            continue
        if wing.is_enabled and not wing.template_points_pending and len(wing.points) == 8:
            apply_style = p4_style is not None and wing.can_apply_p4_style()
            if apply_style or wing.analysis is None:
                wing = deepcopy(wing) if apply_style else copy(wing)
                shifted = apply_style and wing.apply_p4_style(p4_style)
                if shifted or wing.analysis is None:
                    image.wings.append(wing)
        prepared.append(wing)
    if image.wings:
        image.analyze_all_wings(force=True)
    image.wings = prepared
    return image


def generate_pdf_passport(
    data: Union[ImageData, List[Wing]],
    output_path: Union[str, Path],
    sample_name: Optional[str] = None,
    target_breed: Optional[str] = None,
    analysis_result: Optional[ColonyAnalysisResult] = None,
    subtitle: Optional[str] = None,
    queen_number: Optional[str] = None,
    tergite_color: Optional[str] = None,
    p4_style: Optional[str] = None,
    apiary: Optional[str] = None,
    notes: Optional[str] = None,
    comb_age: Optional[str] = None,
    include_qr: bool = True,
    caste: Optional[str] = None,
    scutum_width_mm: Optional[float] = None,
    drone_summary: Optional[Dict[str, Any] | DroneColonyResult] = None,
    multivariate_summary: Optional[Dict[str, Any] | ColonyMultivariateResult] = None,
) -> Path:
    """Сохранить две страницы паспорта. Поддерживается и прежний порядок (путь, данные)."""
    if isinstance(data, (str, Path)) and not isinstance(output_path, (str, Path)):
        data, output_path = output_path, data
    target = Path(output_path)
    result = analysis_result
    if result is None:
        source = data if p4_style is None else _prepare_passport_image(data, p4_style)
        result = analyze_colony(
            source, target_breed=target_breed,
            reanalyze_wings=p4_style is None and not isinstance(data, list),
            caste=caste or getattr(data, "caste", "worker"),
            science_mode=getattr(data, "science_mode", False),
        )
    if not result.assessment_count:
        raise ValueError("Нет пригодных крыльев для паспорта. Проверьте разметку и галочки.")
    family = _passport(data, result, sample_name, queen_number, tergite_color,
                       comb_age, apiary, notes, subtitle, caste=caste,
                       scutum_width_mm=scutum_width_mm, drone_summary=drone_summary,
                       multivariate_summary=multivariate_summary)
    with _atomic_pdf(target) as pdf:
        _render_passport_pages(pdf, family, p4_style, include_qr)
    return target


_CATEGORIES = ("Элита", "Репродуктор", "Селекция", "Пользовательная", "Помесь")
_SMALL_SAMPLE_CATEGORY = "Мало крыльев"


def _drone_reference(result, summary):
    label = _summary_value(summary, "reference_label")
    if label:
        return label
    # В ранних версиях источник ориентира не сохранялся.
    name = BREED_SHORT_NAMES_RU.get(result.eval_breed)
    return f"Ориентир - {name}" if name else "Ориентир не выбран"


def _drone_conclusion(summary):
    title = _plain_text(_summary_value(summary, "verdict_title") or "Нет данных", 100)
    notes = _summary_value(summary, "recommendations") or []
    return " ".join([title + ".", *(_plain_text(note, 200) for note in notes)])


def _category(result, drone=None):
    if drone is None and getattr(result, "caste", "worker") == "drone":
        drone = getattr(result, "drone_result", None)
    count = _summary_value(drone, "valid_count")
    count = result.assessment_count if count is None else count
    if not count:
        return "Нет данных"
    if count < MIN_FAMILY_WINGS:
        return _SMALL_SAMPLE_CATEGORY
    if count < MIN_ADVICE_WINGS:
        return "Предварительно"
    if drone is not None:
        if _summary_value(drone, "auto_reference"):
            return "Предварительно"
        return {"fit": "Пригодна", "conditional": "Условно годна", "unfit": "Выбраковка"}.get(
            _summary_value(drone, "verdict_status"), _summary_value(drone, "verdict_title") or "Нет данных"
        )
    for label, threshold in zip(_CATEGORIES, (17, 15, 10, 5)):
        if result.total_score >= threshold:
            return label
    return _CATEGORIES[-1]


def _apiary_families(entries, target_breed, breed_score_mode, mating_mode, p4_style=None):
    families = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        data = entry.get("data")
        wings = data.wings if isinstance(data, ImageData) else data
        if not isinstance(wings, (list, tuple)):
            continue
        active = [w for w in wings if isinstance(w, Wing) and w.is_enabled
                  and not getattr(w, "template_points_pending", False)]
        if not any((w.analysis and w.analysis.is_valid) or len(w.points) == 8 for w in active):
            continue
        result = entry.get("result")
        result_mating_mode = None
        if result is None:
            image = _prepare_passport_image(data, p4_style, entry.get("comb_age"))
            result = analyze_colony(image, target_breed=target_breed, reanalyze_wings=False,
                                    breed_score_mode=breed_score_mode, mating_mode=mating_mode,
                                    caste=entry.get("caste") or image.caste,
                                    science_mode=getattr(image, "science_mode", False))
            result_mating_mode = mating_mode
        if not result.assessment_count:
            continue
        fields = {key: entry.get(key) for key in
                  ("name", "queen_number", "tergite_color", "comb_age", "apiary", "notes", "subtitle",
                   "caste", "scutum_width_mm", "drone_summary", "multivariate_summary") if key in entry}
        families.append(_passport(data, result, mating_mode=result_mating_mode, **fields))
    return families


def _render_apiary_summary(pdf, families, title):
    from matplotlib.figure import Figure

    count = len(families)
    worker_scores = [f.result.total_score for f in families
                     if f.drone is None and f.result.assessment_count >= MIN_FAMILY_WINGS]
    mean_text = (f"    Средний балл: {sum(worker_scores) / len(worker_scores):.1f}" if worker_scores else "")
    categories = Counter(_category(f.result, f.drone) for f in families)
    entries = [f"{label}: {n}" for label, n in categories.items()]
    per_line = 5
    category_text = "\n".join("   |   ".join(entries[i:i + per_line])
                              for i in range(0, len(entries), per_line))
    rows_per_page = 30
    pages = (count + rows_per_page - 1) // rows_per_page
    for page in range(pages):
        fig = Figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.06, 0.045, 0.88, 0.91])
        ax.axis("off")
        ax.text(0, 1, "Сводка по пасеке", fontsize=20, weight="bold", color="#1b4965", va="top")
        ax.text(0, 0.955, _plain_text(title, 72), fontsize=10, va="top")
        ax.text(0, 0.915, f"{datetime.now():%d.%m.%Y}    Семей: {count}{mean_text}",
                fontsize=11, weight="bold", va="top")
        ax.text(0, 0.877, category_text,
                fontsize=8, va="top", color="#34495e")
        start = page * rows_per_page
        rows = []
        page_families = families[start:start + rows_per_page]
        for family in page_families:
            res = family.result
            drone = family.drone
            rows.append([_plain_text(family.name, 22), _plain_text(family.queen_number, 13) or "-",
                         _plain_text(BREED_SHORT_NAMES_RU.get(res.eval_breed, res.eval_breed_ru), 17),
                         "-" if drone is not None else f"{res.breed_match_pct:.1f}",
                         "-" if drone is not None else str(res.total_score),
                         _plain_text(_category(res, drone), 26)])
        height = (len(rows) + 1) * 0.025
        table = ax.table(cellText=rows,
                         colLabels=["Семья", "№ матки", "Ориентир" if any(f.drone for f in page_families) else "Порода",
                                    "Совпадение, %", "Балл", "Категория"],
                         colWidths=[0.205, 0.135, 0.185, 0.16, 0.075, 0.24],
                         cellLoc="left", colLoc="left", bbox=[0, 0.835 - height, 1, height])
        table.auto_set_font_size(False)
        table.set_fontsize(7.8)
        for (row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#d8e1e8")
            cell.set_linewidth(0.5)
            if row == 0:
                cell.set_facecolor("#1b4965")
                cell.set_text_props(color="white", weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#f1f6fa")
        ax.text(1, 0, f"Сводка {page + 1} из {pages}", ha="right", fontsize=8, color="#64748b")
        pdf.savefig(fig, facecolor="#ffffff")


def generate_apiary_pdf_book(
    entries: List[Dict[str, object]],
    output_path: Union[str, Path],
    apiary_title: str = "Сводный сборник паспортов пасеки",
    target_breed: Optional[str] = None,
    breed_score_mode: str = "excel_strict",
    mating_mode: str = "purebred",
    p4_style: Optional[str] = None,
) -> Path:
    """Сохранить общую таблицу и по две страницы на каждую измеренную семью."""
    families = _apiary_families(entries, target_breed, breed_score_mode, mating_mode, p4_style)
    if not families:
        raise ValueError("Нет семей с измеренными крыльями для выгрузки PDF.")
    target = Path(output_path)
    with _atomic_pdf(target) as pdf:
        _render_apiary_summary(pdf, families, apiary_title)
        for family in families:
            _render_passport_pages(pdf, family, p4_style)
    return target


def _safe_pdf_stem(name):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().rstrip(". ")
    # Оставляем место для суффикса и расширения даже на дисках с лимитом 255 байт.
    stem = stem.encode("utf-8")[:210].decode("utf-8", errors="ignore").rstrip(". ") or "Семья"
    device = stem.split(".", 1)[0].rstrip().upper()
    if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", device):
        stem = "_" + stem
    return stem


def export_apiary_pdf_folder(
    entries: List[Dict[str, object]],
    folder_path: Union[str, Path],
    target_breed: Optional[str] = None,
    breed_score_mode: str = "excel_strict",
    mating_mode: str = "purebred",
    p4_style: Optional[str] = None,
) -> List[Path]:
    """Сохранить отдельные паспорта. Существующие имена пропускаются."""
    families = _apiary_families(entries, target_breed, breed_score_mode, mating_mode, p4_style)
    folder = Path(folder_path)
    folder.mkdir(parents=True, exist_ok=True)
    used = {path.name.casefold() for path in folder.iterdir()}
    paths = []
    for family in families:
        stem = _safe_pdf_stem(family.name)
        number = 0
        while True:
            number += 1
            name = (stem if number == 1 else f"{stem}_{number}") + ".pdf"
            if name.casefold() in used:
                continue
            target = folder / name
            try:
                target.touch(exist_ok=False)
            except FileExistsError:
                continue
            break
        try:
            with _atomic_pdf(target) as pdf:
                _render_passport_pages(pdf, family, p4_style)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        used.add(name.casefold())
        paths.append(target)
    return paths


def _render_passport_pages(pdf, family, p4_style, include_qr=True):
    from .calculations import normalize_p4_style

    now = datetime.now()
    date = now.strftime("%d.%m.%Y %H:%M")
    style = normalize_p4_style(p4_style)
    level = family.result.verdict_level
    if _summary_value(family.drone, "auto_reference"):
        level = "neutral"
    elif family.drone is not None and family.result.assessment_count >= MIN_ADVICE_WINGS:
        level = {"fit": "good", "conditional": "warn", "unfit": "bad"}.get(
            _summary_value(family.drone_summary, "verdict_status"), "neutral"
        )
    bg, border = {
        "elite": ("#ebfbee", "#2b8a3e"), "good": ("#ebfbee", "#2b8a3e"),
        "warn": ("#fff9db", "#e67700"), "bad": ("#fff5f5", "#c92a2a"),
        "neutral": ("#f8f9fa", "#495057"),
    }.get(level, ("#f8f9fa", "#2c5aa0"))
    pdf.savefig(_build_measurement_page(
        family, date, style, bg, border, include_qr=include_qr, passport_date=now.date(),
    ), facecolor="#ffffff")
    pdf.savefig(_build_plain_language_page(
        res=family.result, title_str=family.name, date_str=date,
        queen_clean=family.queen_number, tergite_clean=family.tergite_color,
        family_details=family.family_details, eff_p4_style=style, bg_hex=bg, border_hex=border,
        caste=family.caste, scutum_width_mm=family.scutum_width_mm,
        drone_summary=family.drone_summary, multivariate_summary=family.multivariate_summary,
    ), facecolor="#ffffff")


def _build_measurement_page(family, date_str, eff_p4_style, bg_hex, border_hex,
                            *, include_qr=True, passport_date=None):
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle, FancyBboxPatch
    from matplotlib.gridspec import GridSpec

    from .calculations import P4_STYLE_BALANCED, P4_STYLE_SHORT_LABELS

    res = family.result
    title_str = family.name
    queen_clean, tergite_clean = family.queen_number, family.tergite_color
    footer_notes = []
    if family.drone is None and getattr(res, "breed_score_mode", "excel_strict") == "threshold_90":
        footer_notes.append("Порог п.6: 5 баллов от 90%")
    if eff_p4_style != P4_STYLE_BALANCED:
        footer_notes.append(f"Точка 4: {P4_STYLE_SHORT_LABELS.get(eff_p4_style, eff_p4_style)}")
    extension_lines = [
        wrapped for line in _passport_extension_lines(family.drone_summary, family.multivariate_summary)
        for wrapped in textwrap.wrap(line, width=100)
    ]
    extension_height = 0.14 * len(extension_lines)
    header_height = 1.38 + extension_height

    qr_bundle = None
    qr_matrix = None
    if include_qr:
        qr_bundle = create_passport_qr_bundle(
            res, title_str, passport_date, queen_number=queen_clean, tergite_color=tergite_clean,
            p4_style=eff_p4_style, mating_mode=family.mating_mode, apiary=family.apiary,
            caste=family.caste, drone_verdict=_summary_value(family.drone_summary, "verdict_title"),
        )
        qr_matrix = make_qr_matrix(qr_bundle["url"])
    extended_footer = qr_matrix is not None or bool(footer_notes)
    header_right = 0.825 if qr_matrix is not None else 0.97

    # Лист A4 вертикальный (8.27 x 11.69 дюймов)
    # При 150 dpi в плотном QR остаётся меньше двух пикселей на клетку.
    fig = Figure(figsize=(8.27, 11.69), dpi=450 if qr_matrix is not None else 150)
    fig.patch.set_facecolor("#ffffff")

    gs = GridSpec(
        4, 3,
        figure=fig,
        # Дополнительное место для подвала берём из ряда гистограмм.
        height_ratios=[header_height, 1.48, 2.25, 1.14 if extended_footer else 1.32],
        hspace=0.46,
        wspace=0.28,
        left=0.07,
        right=0.96,
        top=0.96,
        bottom=0.112 if extended_footer else 0.088,
    )

    # 1. ШАПКА ПАСПОРТА
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis("off")

    header_box = FancyBboxPatch(
        (0.004, 0.03), 0.992, 0.94,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        transform=ax_header.transAxes,
        facecolor=bg_hex,
        edgecolor=border_hex,
        linewidth=1.6,
        zorder=1,
    )
    ax_header.add_patch(header_box)

    subtitle_clean = family.subtitle
    title_display = f"ПАСПОРТ МОРФОМЕТРИИ ПЧЕЛОСЕМЬИ: «{title_str}»"
    if len(title_display) > 62:
        title_display = title_display[:58].rstrip(" ,;:-.") + "...»"
    title_fs = 10.2 if len(title_display) <= 50 else (9.2 if len(title_display) <= 56 else 8.6)

    title_artist = ax_header.text(
        0.03, 0.91,
        title_display,
        fontsize=title_fs, fontweight="bold", color="#1a1a1a", va="top",
        transform=ax_header.transAxes, zorder=2,
    )
    date_artist = ax_header.text(
        header_right, 0.90,
        f"Дата: {date_str}",
        fontsize=8.5, color="#444444", ha="right", va="top",
        transform=ax_header.transAxes, zorder=2,
    )

    subtitle_artist = None
    if subtitle_clean:
        subtitle_artist = ax_header.text(
            0.03, 0.76,
            _plain_text(subtitle_clean, 62) if family.comb_age else subtitle_clean,
            fontsize=7.9, color="#495057", va="top",
            transform=ax_header.transAxes, zorder=2,
        )
        breed_y = 0.61
        stats_y = 0.46
        verdict_y = 0.30
    else:
        breed_y, stats_y, verdict_y = 0.73, 0.55, 0.37
        if family.comb_age and (queen_clean or tergite_clean or qr_matrix is not None):
            breed_y, stats_y, verdict_y = 0.61, 0.46, 0.30

    extension_parts = []
    if family.caste != "worker":
        caste_labels = {"drone": "Трутни", "queen": "Матка", "worker": "Рабочие пчёлы"}
        extension_parts.append(f"Каста: {caste_labels.get(family.caste, family.caste)}")
    if family.scutum_width_mm is not None:
        extension_parts.append(f"Скутум матки: {float(family.scutum_width_mm):.2f} мм")
    extension_artist = None
    if extension_parts:
        extension_artist = ax_header.text(
            0.03, 0.68, " | ".join(extension_parts), fontsize=7.5,
            color="#495057", va="top", transform=ax_header.transAxes, zorder=2,
        )
        breed_y -= 0.10
        stats_y -= 0.10
        verdict_y -= 0.10

    in_target_count = len(res.wings_in_eval_breed)
    in_target_pct = (100.0 * in_target_count / res.assessment_count) if res.assessment_count > 0 else 0.0

    drone = family.drone
    breed_line = f"Порода: {res.eval_breed_ru}"
    if res.assessment_count < MIN_ADVICE_WINGS:
        breed_line = (f"Сравнение: {res.eval_breed_ru}" if res.eval_breed else "Промеры вне стандартов пород")
    if drone is not None:
        breed_line = _drone_reference(res, drone)
    else:
        breed_line += f"  |  Балл: {res.total_score} из {res.max_possible_score}"
    badge_parts = []
    if queen_clean:
        badge_parts.append(f"Матка №: {queen_clean}")
    if tergite_clean:
        badge_parts.append(f"Тергиты: {tergite_clean}")
    comb_artist = None
    if family.comb_age:
        # Возраст сота получает свою строку под датой, даже при длинном номере матки.
        comb_artist = ax_header.text(
            header_right, 0.76, f"Сот: {family.comb_age}", fontsize=7.4,
            ha="right", va="top", color="#1864ab", transform=ax_header.transAxes,
        )
    badge_text = " | ".join(badge_parts)

    combined_header_len = len(breed_line) + len(badge_text)
    separate_badge_row = bool(badge_text) and combined_header_len > (74 if qr_matrix is not None else 85)
    if separate_badge_row:
        breed_y = 0.65 if family.comb_age or subtitle_clean else 0.76
        if qr_matrix is not None and (family.comb_age or subtitle_clean):
            breed_y = 0.63
        stats_y, verdict_y = breed_y - 0.26, breed_y - 0.39
    breed_fontsize = 9.4 if len(breed_line) <= 68 else 8.6
    if badge_text:
        if combined_header_len > 92:
            breed_fontsize = min(breed_fontsize, 7.9)
        elif combined_header_len > 78:
            breed_fontsize = min(breed_fontsize, 8.3)
        else:
            breed_fontsize = min(breed_fontsize, 8.7)
    breed_artist = ax_header.text(
        0.03, breed_y,
        breed_line,
        fontsize=breed_fontsize, fontweight="bold", color=border_hex, va="top",
        transform=ax_header.transAxes, zorder=2,
    )
    badge_artist = None
    if badge_text:
        if combined_header_len > 96:
            badge_fs = 6.5
        elif len(badge_text) <= 32:
            badge_fs = 8.2
        elif len(badge_text) <= 48:
            badge_fs = 7.4
        else:
            badge_fs = 6.8
        badge_artist = ax_header.text(
            0.03 if separate_badge_row else header_right - (0.004 if qr_matrix is not None else 0),
            breed_y - 0.13 if separate_badge_row else breed_y,
            badge_text,
            fontsize=badge_fs, fontweight="bold", color="#1864ab",
            ha="left" if separate_badge_row else "right", va="top",
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor="#e7f5ff",
                edgecolor="#74c0fc",
                linewidth=0.8,
            ),
            transform=ax_header.transAxes, zorder=3,
        )

    prob_parts = getattr(res, "breed_prob_parts", None) or {}
    if prob_parts and res.eval_breed:
        parts_txt = (
            f" | Совпадение 95%: {res.breed_match_pct:.1f}% "
            f"(CI {prob_parts.get('ci', 0.0) * 100.0:.0f}% × "
            f"DsA {prob_parts.get('dsa', 0.0) * 100.0:.0f}% × "
            f"HI {prob_parts.get('hi', 0.0) * 100.0:.0f}%)"
        )
    else:
        parts_txt = ""
    stats_line = (
        f"Крыльев: {res.assessment_count} | "
        f"В стандартах пород: {res.identified} ({res.id_wings_pct:.1f}%) | "
        f"В породе: {in_target_count} ({in_target_pct:.1f}%)"
        f"{parts_txt}"
    )
    drone_stats = res.drone_result or res
    if drone is not None:
        stats_line = f"Трутней: {res.assessment_count} | Средний кубитальный индекс: {drone_stats.ci.mean:.3f}"
        if getattr(drone_stats, "breed_fit_pct", None) is not None:
            stats_line += f" | Прошли индивидуальный порог: {drone_stats.breed_fit_pct:.1f}%"
    stats_fontsize = 8.2 if len(stats_line) <= 78 else (7.3 if len(stats_line) <= 104 else 6.7)
    stats_artist = ax_header.text(
        0.03, stats_y,
        stats_line,
        fontsize=stats_fontsize, fontweight="bold", color="#343a40", va="top",
        transform=ax_header.transAxes, zorder=2,
    )

    conclusion = (_drone_conclusion(drone) if drone is not None
                  else f"{res.verdict_title}. {res.verdict_recommendation}")
    conclusion_raw = f"Заключение: {conclusion}"
    conclusion_wrapped = textwrap.fill(conclusion_raw, width=98)
    conclusion_fontsize = 7.7 if conclusion_wrapped.count("\n") >= 2 else 8.3
    conclusion_artist = ax_header.text(
        0.03, verdict_y,
        conclusion_wrapped,
        fontsize=conclusion_fontsize, color="#222222", va="top",
        transform=ax_header.transAxes, zorder=2,
        linespacing=1.22,
    )

    extension_summary = None
    if extension_lines:
        inset = extension_height / header_height
        for artist in ax_header.texts:
            x, y = artist.get_position()
            artist.set_position((x, inset + y * (1 - inset)))
        extension_summary = ax_header.text(
            0.03, inset + 0.055, "\n".join(extension_lines), fontsize=7.5,
            color="#495057", va="top", transform=ax_header.transAxes, zorder=2,
        )

    # Проверяем ширину надписей по шрифту, включая кириллицу и длинные имена.
    renderer = RendererAgg(1, 1, fig.dpi)
    right_px = ax_header.transAxes.transform((header_right, 0))[0]

    def fit_header_text(artist, neighbor=None, gap=0.015):
        if artist is None:
            return
        right = right_px
        if neighbor is not None:
            right = neighbor.get_window_extent(renderer).x0 - gap * ax_header.bbox.width
        bounds = artist.get_window_extent(renderer)
        if bounds.x1 > right and bounds.width:
            artist.set_fontsize(artist.get_fontsize() * (right - bounds.x0) / bounds.width)

    fit_header_text(title_artist, date_artist)
    fit_header_text(subtitle_artist, comb_artist)
    fit_header_text(extension_artist)
    fit_header_text(breed_artist, None if separate_badge_row else badge_artist)
    if separate_badge_row:
        fit_header_text(badge_artist)
    fit_header_text(stats_artist)
    fit_header_text(conclusion_artist)
    fit_header_text(extension_summary)

    # Оставляем запас для различий метрик шрифта в Agg и готовом PDF.
    header_box_pos = ax_header.get_position()
    to_axes = ax_header.transAxes.inverted()
    padding = renderer.points_to_pixels(5) / ax_header.bbox.height
    bottom = conclusion_artist.get_window_extent(renderer).transformed(to_axes).y0
    if extension_summary is not None:
        extension_summary.set_y(min(extension_summary.get_position()[1], bottom - padding))
        bottom = extension_summary.get_window_extent(renderer).transformed(to_axes).y0

    # При нехватке места расширяем рамку вниз в промежуток перед таблицей.
    # Сохраняем положение надписей на листе и исходную область для QR.
    frame_y = header_box.get_y()
    if bottom < frame_y + padding:
        growth = (frame_y + padding - bottom) / (1 - frame_y)
        height = header_box_pos.height * (1 + growth)
        ax_header.set_position((header_box_pos.x0, header_box_pos.y1 - height,
                                header_box_pos.width, height))
        for artist in ax_header.texts:
            y = artist.get_position()[1]
            artist.set_y((y + growth) / (1 + growth))

    if qr_matrix is not None:
        qr_w = 0.117
        qr_h = qr_w * fig.get_figwidth() / fig.get_figheight()
        qr_x = header_box_pos.x0 + 0.98 * header_box_pos.width - qr_w
        qr_y = header_box_pos.y1 - 0.09 * header_box_pos.height - qr_h
        ax_qr = fig.add_axes([qr_x, qr_y, qr_w, qr_h])
        # Встраиваем сетку с одинаковым размером каждой клетки. При пересчёте
        # через dpi листа ширина соседних клеток могла отличаться на пиксель.
        qr_pixels = qr_matrix.repeat(8, axis=0).repeat(8, axis=1)
        ax_qr.imshow(qr_pixels, cmap="gray", vmin=0, vmax=255, interpolation="none")
        ax_qr.set_aspect("equal")
        ax_qr.axis("off")
        fig.text(
            qr_x + qr_w / 2, qr_y - 0.004, f"Проверка QR\n{qr_bundle['passport_id']}",
            ha="center", va="top", fontsize=5.6, linespacing=1.15, color="#444444",
        )
    # 2. СВОДНАЯ ТАБЛИЦА ПОКАЗАТЕЛЕЙ И КЛАССОВ РУТТНЕРА
    ax_table = fig.add_subplot(gs[1, :])
    ax_table.axis("off")
    ax_table.set_title(
        "Основные промеры крыльев семьи (простыми словами)",
        fontsize=10.8, fontweight="bold", color="#1e3a8a", loc="left", pad=5,
    )

    rutt = res.ruttner
    rutt_str = (
        f"Минус: {rutt.get('minus', 0)} ({rutt.get('pct_minus', 0.0):.0f}%) | "
        f"Плюс: {rutt.get('plus', 0)} ({rutt.get('pct_plus', 0.0):.0f}%)\n"
        f"Около 0° (±0.5°): {rutt.get('zero', 0)} ({rutt.get('pct_zero', 0.0):.1f}%)"
    )

    eval_ranges = BREEDS.get(res.eval_breed or "", {})
    ci_std_str = f"{eval_ranges['CI'][0]:.2f} .. {eval_ranges['CI'][1]:.2f}" if "CI" in eval_ranges else "-"
    dsa_std_str = f"{eval_ranges['DsA'][0]:+.2f}° .. {eval_ranges['DsA'][1]:+.2f}°" if "DsA" in eval_ranges else "-"
    hi_std_str = f"{eval_ranges['HI'][0]:.3f} .. {eval_ranges['HI'][1]:.3f}" if "HI" in eval_ranges else "-"

    col_labels = [
        "Промер крыла",
        "Среднее ±\nточность",
        "Отклон.\n(СКО)",
        "Ровность семьи\n(разброс Kvar)",
        "От .. До\n(мин..макс)",
        "Ориентир" if drone is not None else "Стандарт\nпороды",
        "Баллы\n(ровн. / чист.)",
    ]
    col_widths = [0.200, 0.140, 0.086, 0.232, 0.116, 0.118, 0.108]

    def _fmt_cv_integrity(cv_val: float, integrity_txt: str) -> str:
        if "(" in integrity_txt:
            wrapped = integrity_txt.replace(" (", "\n(", 1)
            return f"{cv_val:.1f}%\n{wrapped}"
        return f"{cv_val:.1f}%\n({integrity_txt})"

    table_rows = [
        [
            "Кубитальный (CI)\nпропорция жилок",
            f"{res.ci.mean:.3f} ± {res.ci.sem:.3f}\n({res.alpatov_pct:.1f}% Алпатова)",
            f"{res.ci.std:.3f}",
            _fmt_cv_integrity(res.ci.cv, res.ci_integrity),
            f"{res.ci.min_val:.2f} .. {res.ci.max_val:.2f}",
            ci_std_str,
            f"+{res.ci_score} / +{res.ci_hyb_score}",
        ],
        [
            "Дискоидальное (DsA)\nкомпас Север/Юг",
            f"{res.dsa.mean:+.2f}° ± {res.dsa.sem:.2f}°",
            f"{res.dsa.std:.2f}°",
            f"Сдвиг жилки (Руттнер):\n{rutt_str}",
            f"{res.dsa.min_val:+.2f}° .. {res.dsa.max_val:+.2f}°",
            dsa_std_str,
            f"- / +{res.dsa_hyb_score}",
        ],
        [
            "Гантельный (HI)\nконтроль примесей",
            f"{res.hi.mean:.3f} ± {res.hi.sem:.3f}",
            f"{res.hi.std:.3f}",
            _fmt_cv_integrity(res.hi.cv, res.hi_integrity),
            f"{res.hi.min_val:.3f} .. {res.hi.max_val:.3f}",
            hi_std_str,
            f"+{res.hi_score} / +{res.hi_hyb_score}",
        ],
    ]

    if drone is not None:
        ci = drone_stats.ci
        standard = DRONE_BREED_STANDARDS.get(res.eval_breed)
        ci_range = ("%.2f .. %.2f" % standard["target"]) if standard else "-"
        table_rows[0][1:6] = [
            f"{ci.mean:.3f} ± {ci.sem:.3f}", f"{ci.std:.3f}", f"{ci.cv:.1f}%",
            f"{ci.min_val:.2f} .. {ci.max_val:.2f}", ci_range,
        ]
        for idx, stat in enumerate((drone_stats.dsa, drone_stats.hi), 1):
            table_rows[idx][1:6] = [
                f"{stat.mean:.3f} ± {stat.sem:.3f}", f"{stat.std:.3f}", "Для справки",
                f"{stat.min_val:.3f} .. {stat.max_val:.3f}", "-",
            ] if stat.values else ["-"] * 5
        col_labels = col_labels[:-1]
        col_widths = col_widths[:-1]
        width_sum = sum(col_widths)
        col_widths = [width / width_sum for width in col_widths]
        table_rows = [row[:-1] for row in table_rows]
    tbl_height = 0.93
    tbl = ax_table.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
        bbox=[0.0, 0.0, 1.0, tbl_height],
    )
    tbl.auto_set_font_size(False)

    # Распределяем высоты строк пропорционально числу строк текста (у DsA 3 строки с классами Руттнера)
    row_fracs = [0.21, 0.24, 0.31, 0.24]
    row_heights = [f * tbl_height for f in row_fracs]
    row_ys = []
    cur_y = tbl_height
    for rh in row_heights:
        cur_y -= rh
        row_ys.append(max(0.0, cur_y))

    row_score_colors = {
        1: "#ebfbee" if (res.ci_score + res.ci_hyb_score) >= 4 else ("#fff9db" if (res.ci_score + res.ci_hyb_score) >= 2 else "#fff5f5"),
        2: "#ebfbee" if res.dsa_hyb_score >= 2 else ("#fff9db" if res.dsa_hyb_score >= 1 else "#fff5f5"),
        3: "#ebfbee" if (res.hi_score + res.hi_hyb_score) >= 4 else ("#fff9db" if (res.hi_score + res.hi_hyb_score) >= 2 else "#fff5f5"),
    }
    for (row_i, col_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d6dee8")
        cell.set_linewidth(0.75)
        cell.PAD = 0.03
        cell.set_height(row_heights[row_i])
        cell.set_y(row_ys[row_i])
        if row_i == 0:
            cell.set_facecolor("#e8f1fb")
            cell.set_text_props(fontsize=6.8, weight="bold", color="#1e3a8a", linespacing=1.15)
        elif col_i == 6:
            cell.set_facecolor(row_score_colors.get(row_i, "#ffffff"))
            cell.set_text_props(fontsize=7.2, weight="bold", color="#1e293b", linespacing=1.16)
        else:
            cell.set_facecolor("#f8fafc" if row_i % 2 == 0 else "#ffffff")
            cell_fs = 6.5 if (row_i == 2 and col_i == 3) else 6.8
            cell.set_text_props(fontsize=cell_fs, color="#1e293b", linespacing=1.16)

    # 3. ТРИ 2D-КАРТЫ ПОРОДНОСТИ: DsA ↔ CI, HI ↔ CI и DsA ↔ HI
    ax_2d_dsa = fig.add_subplot(gs[2, 0])
    ax_2d_hi = fig.add_subplot(gs[2, 1])
    ax_2d_dsa_hi = fig.add_subplot(gs[2, 2])

    b_dsa_lo = min((r["DsA"][0] for r in BREEDS.values()), default=-15.31)
    b_dsa_hi = max((r["DsA"][1] for r in BREEDS.values()), default=12.39)
    b_ci_lo = min((r["CI"][0] for r in BREEDS.values()), default=0.76)
    b_ci_hi = max((r["CI"][1] for r in BREEDS.values()), default=5.67)
    b_hi_lo = min((r["HI"][0] for r in BREEDS.values()), default=0.616)
    b_hi_hi = max((r["HI"][1] for r in BREEDS.values()), default=1.420)

    dsa_xlim = _compute_axis_limits(
        res.dsa.values, base_lo=min(-16.0, b_dsa_lo - 0.7), base_hi=max(13.5, b_dsa_hi + 1.0),
        pad_frac=0.10, min_pad=1.6, extra_hi_pad=0.5
    )
    ci_ylim = _compute_axis_limits(
        res.ci.values, base_lo=min(0.65, b_ci_lo - 0.1), base_hi=max(5.85, b_ci_hi + 0.15),
        pad_frac=0.10, min_pad=0.30, extra_hi_pad=0.10
    )
    hi_lim = _compute_axis_limits(
        res.hi.values, base_lo=min(0.58, b_hi_lo - 0.04), base_hi=max(1.46, b_hi_hi + 0.04),
        pad_frac=0.10, min_pad=0.05, extra_hi_pad=0.02
    )

    legend_handles = []
    for b_key, b_ranges in (BREEDS.items() if drone is None else ()):
        color = BREED_COLORS_HEX.get(b_key, "#888888")
        short_ru = BREED_SHORT_NAMES_RU.get(b_key, b_key)
        dsa_lo, dsa_hi = b_ranges["DsA"]
        ci_lo, ci_hi = b_ranges["CI"]
        hi_lo, hi_hi = b_ranges["HI"]

        rect1 = Rectangle(
            (dsa_lo, ci_lo), dsa_hi - dsa_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            label=short_ru, zorder=1,
        )
        ax_2d_dsa.add_patch(rect1)
        legend_handles.append(rect1)

        rect2 = Rectangle(
            (hi_lo, ci_lo), hi_hi - hi_lo, ci_hi - ci_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            zorder=1,
        )
        ax_2d_hi.add_patch(rect2)

        rect3 = Rectangle(
            (dsa_lo, hi_lo), dsa_hi - dsa_lo, hi_hi - hi_lo,
            facecolor=color, edgecolor=color, alpha=0.14, linewidth=1.1,
            zorder=1,
        )
        ax_2d_dsa_hi.add_patch(rect3)

    ax_2d_dsa.set_xlim(*dsa_xlim)
    ax_2d_dsa.set_ylim(*ci_ylim)
    ax_2d_hi.set_xlim(*hi_lim)
    ax_2d_hi.set_ylim(*ci_ylim)
    ax_2d_dsa_hi.set_xlim(*dsa_xlim)
    ax_2d_dsa_hi.set_ylim(*hi_lim)

    if res.ci.values and res.dsa.values and res.hi.values:
        in_set = set(res.wings_in_eval_breed)
        pts_data = [
            (w_num, float(ci_v), float(dsa_v), float(hi_v), w_num in in_set)
            for w_num, ci_v, dsa_v, hi_v in zip(
                res.wing_numbers_valid, res.ci.values, res.dsa.values, res.hi.values
            )
        ]

        for draw_ok in (True, False):
            subset = [p for p in pts_data if p[4] is draw_ok]
            if not subset:
                continue
            pt_color = "#1864ab" if drone is not None else ("#2b8a3e" if draw_ok else "#e03131")
            z_pts = 5.0 if draw_ok else 5.5
            ax_2d_dsa.scatter(
                [p[2] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )
            ax_2d_hi.scatter(
                [p[3] for p in subset],
                [p[1] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )
            ax_2d_dsa_hi.scatter(
                [p[2] for p in subset],
                [p[3] for p in subset],
                c=pt_color, s=20, edgecolors="white", linewidth=0.45, zorder=z_pts,
            )

        _draw_confidence_ellipse(ax_2d_dsa, res.dsa.values, res.ci.values, color="#d9480f")
        center_handle = ax_2d_dsa.scatter(
            [res.dsa.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7,
            label="Центр семьи", zorder=7,
        )
        legend_handles.append(center_handle)

        _draw_confidence_ellipse(ax_2d_hi, res.hi.values, res.ci.values, color="#d9480f")
        ax_2d_hi.scatter(
            [res.hi.mean], [res.ci.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7, zorder=7,
        )

        _draw_confidence_ellipse(ax_2d_dsa_hi, res.dsa.values, res.hi.values, color="#d9480f")
        ax_2d_dsa_hi.scatter(
            [res.dsa.mean], [res.hi.mean],
            c="#d9480f", marker="X", s=58, edgecolors="black", linewidth=0.7, zorder=7,
        )

        # Компактные подписи номеров проблемных крыльев (выбросов) с чередованием смещения против слипания
        outliers = sorted([p for p in pts_data if drone is None and not p[4]], key=lambda p: (p[2], p[1]))
        offsets = [(4.0, 3.0), (4.0, -7.5), (-4.0, 3.0), (-4.0, -7.5)]
        for idx_o, (w_num, ci_v, dsa_v, hi_v, _ok) in enumerate(outliers[:10]):
            ox, oy = offsets[idx_o % len(offsets)]
            ha_o = "left" if ox >= 0 else "right"
            va_o = "bottom" if oy >= 0 else "top"
            ax_2d_dsa.annotate(
                str(w_num), (dsa_v, ci_v),
                textcoords="offset points", xytext=(ox, oy),
                ha=ha_o, va=va_o,
                fontsize=6.1, color="#7f1d1d", fontweight="semibold", zorder=8,
            )
            ax_2d_dsa_hi.annotate(
                str(w_num), (dsa_v, hi_v),
                textcoords="offset points", xytext=(ox, oy),
                ha=ha_o, va=va_o,
                fontsize=6.1, color="#7f1d1d", fontweight="semibold", zorder=8,
            )

    ax_2d_dsa.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa.set_title("Карта: DsA (°) ↔ CI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_dsa.set_xlabel("DsA (°)", fontsize=8.0)
    ax_2d_dsa.set_ylabel("CI", fontsize=8.0)
    ax_2d_dsa.tick_params(labelsize=7.5)
    ax_2d_dsa.grid(True, linestyle="--", alpha=0.3)

    ax_2d_hi.axvline(0.923, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_hi.set_title("Карта: HI ↔ CI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_hi.set_xlabel("HI", fontsize=8.0)
    ax_2d_hi.set_ylabel("CI", fontsize=8.0)
    ax_2d_hi.tick_params(labelsize=7.5)
    ax_2d_hi.grid(True, linestyle="--", alpha=0.3)

    ax_2d_dsa_hi.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa_hi.axhline(0.923, color="#666666", linestyle=":", linewidth=0.9)
    ax_2d_dsa_hi.set_title("Карта: DsA (°) ↔ HI", fontsize=9.5, fontweight="bold", color="#222222", pad=4)
    ax_2d_dsa_hi.set_xlabel("DsA (°)", fontsize=8.0)
    ax_2d_dsa_hi.set_ylabel("HI", fontsize=8.0)
    ax_2d_dsa_hi.tick_params(labelsize=7.5)
    ax_2d_dsa_hi.grid(True, linestyle="--", alpha=0.3)

    if legend_handles:
        ax_2d_hi.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.11),
            ncol=min(7, len(legend_handles)),
            fontsize=6.9,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#dee2e6",
            handlelength=1.2,
            columnspacing=0.9,
            borderpad=0.3,
        )

    # 4. ТРИ ГИСТОГРАММЫ РАСПРЕДЕЛЕНИЯ (CI, DsA, HI)
    hist_specs = [
        (gs[3, 0], drone_stats.ci.values, "Распределение CI", "CI", "#4dabf7", "CI"),
        (gs[3, 1], drone_stats.dsa.values, "Распределение DsA (°)", "Градусы", "#69db7c", "DsA"),
        (gs[3, 2], drone_stats.hi.values, "Распределение HI", "HI", "#ffa94d", "HI"),
    ]
    for subplot_spec, vals, h_title, xlabel, bar_color, idx_key in hist_specs:
        ax_h = fig.add_subplot(subplot_spec)
        if vals:
            bins_cnt = min(12, max(5, len(vals) // 2))
            ax_h.hist(vals, bins=bins_cnt, color=bar_color, edgecolor="#333333", alpha=0.75)
            mean_v = float(np.mean(vals))
            ax_h.axvline(mean_v, color="#d9480f", linestyle="--", linewidth=1.5, label=f"Ср.={mean_v:.2f}")
            if drone is not None and idx_key == "CI" and standard:
                ax_h.axvspan(*standard["target"], color="#2b8a3e", alpha=0.15, label="Ориентир")
            elif drone is None and res.eval_breed and res.eval_breed in BREEDS:
                lo, hi_b = BREEDS[res.eval_breed][idx_key]
                ax_h.axvspan(lo, hi_b, color="#2b8a3e", alpha=0.15, label="Норма")
            ax_h.legend(fontsize=7.0, loc="upper right")
        else:
            ax_h.text(0.5, 0.5, "Нет данных", ha="center", va="center", transform=ax_h.transAxes)
        ax_h.set_title(h_title, fontsize=9.5, fontweight="bold")
        ax_h.set_xlabel(xlabel, fontsize=8.0)
        ax_h.set_ylabel("Крыльев", fontsize=8.0)
        ax_h.tick_params(labelsize=7.5)
        ax_h.grid(True, linestyle="--", alpha=0.3)

    # 5. ПОДВАЛ
    footer_rows = iter((0.019, 0.033, 0.047))
    if qr_matrix is not None:
        fig.text(
            0.5, next(footer_rows), f"ID: {qr_bundle['passport_id']} | pchelovodam.ru/verify",
            ha="center", va="bottom", fontsize=7.0, color="#444444",
        )
    if footer_notes:
        fig.text(
            0.5, next(footer_rows),
            "Особые настройки расчёта: " + "  |  ".join(footer_notes),
            ha="center", va="bottom", fontsize=6.9, color="#1e3a8a", fontweight="semibold",
        )
    scale_caption = (
        "Для оценки семьи нужна проба от 24 крыльев. Баллы малой пробы относятся только к измеренным крыльям."
        if res.assessment_count < MIN_ADVICE_WINGS else
        "Оценка отцовской семьи по кубитальному индексу трутней" if drone is not None else
        "Шкала «Порода по крыльям» v.2.5 (до 18): 17-18 Элита | 15-16 Репродуктор | "
        "10-14 Селекция | 5-9 На мёд | <5 Помесь"
    )
    fig.text(
        0.5, next(footer_rows), scale_caption,
        ha="center", va="bottom", fontsize=7.1, color="#555555",
    )
    fig.text(
        0.5, 0.006,
        f"Стр. 1 из 2  •  На стр. 2 - подробная расшифровка простыми словами  •  {APP_NAME} (NeuroWings) v{APP_VERSION} ({APP_TELEGRAM_LABEL})",
        ha="center", va="bottom", fontsize=7.6, color="#64748b", style="italic",
    )

    return fig


def _plural_ru_wings(n: int) -> str:
    n_abs = abs(int(n))
    n100 = n_abs % 100
    n10 = n_abs % 10
    if 11 <= n100 <= 14:
        return f"{n} крыльев"
    if n10 == 1:
        return f"{n} крыло"
    if 2 <= n10 <= 4:
        return f"{n} крыла"
    return f"{n} крыльев"


def _format_wing_numbers(numbers: List[int]) -> str:
    preview = ", ".join(f"№{n}" for n in numbers[:6])
    return f"{preview} и ещё {len(numbers) - 6}" if len(numbers) > 6 else preview


def _quality_notes(result):
    notes = []
    outliers = getattr(result, "kausche_outliers", None)
    if outliers is not None:
        if isinstance(outliers, (tuple, list, set)):
            count = len(outliers)
            ids = ", ".join(str(n) for n in list(outliers)[:6])
            hint = f" (№ {ids}{', ...' if count > 6 else ''})" if ids else ""
        else:
            count, hint = outliers, ""
        notes.append(f"Угол Кауше: отмечено отклонений - {count}{hint}.")
    summary = (getattr(result, "bimodality", None) or {}).get("summary_ru")
    if summary:
        notes.append(_plain_text(summary, 180))
    span = getattr(result, "wing_span_mm_mean", None)
    if span is not None and np.isfinite(span) and span > 0:
        notes.append(f"Средний размер крыла: {span:.2f} мм.")
    warning = getattr(result, "wing_size_warning", "")
    if warning:
        notes.append(_plain_text(warning, 140) if isinstance(warning, str) else "Проверьте размер крыльев и масштаб скана.")
    return notes


def _biology_notes(result):
    supplied = getattr(result, "breed_biology", None) or {}
    catalog = getattr(constants, "BREED_BIOLOGY_NOTES", {}) or {}
    fallback = catalog.get(result.eval_breed) or _FALLBACK_BIOLOGY.get(result.eval_breed, {})
    notes = []
    for field, title in (("winter_temp", "Зимовка"), ("forage_pollination", "Медосбор"),
                         ("management_tip", "На пасеке")):
        value = supplied.get(field) or fallback.get(field)
        if value:
            notes.append(f"{title}: {_plain_text(value, 175)}")
    return notes


def _build_plain_language_page(
    *,
    res: ColonyAnalysisResult,
    title_str: str,
    date_str: str,
    queen_clean: str,
    tergite_clean: str,
    family_details: tuple[str, ...],
    eff_p4_style: str,
    bg_hex: str,
    border_hex: str,
    caste: str = "worker",
    scutum_width_mm: Optional[float] = None,
    drone_summary: Optional[Dict[str, Any] | DroneColonyResult] = None,
    multivariate_summary: Optional[Dict[str, Any] | ColonyMultivariateResult] = None,
):
    """Построить 2-ю страницу PDF-паспорта: большая и понятная расшифровка для простого пчеловода."""
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch
    from .calculations import P4_STYLE_BALANCED, P4_STYLE_SHORT_LABELS

    fig2 = Figure(figsize=(8.27, 11.69), dpi=150)
    fig2.patch.set_facecolor("#ffffff")
    ax = fig2.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    if caste == "drone" and drone_summary is not None:
        ax.text(.06, .95, "Оценка отцовской семьи", size=18, weight="bold", color=border_hex)
        details = [title_str, f"Дата: {date_str}", "Каста: Трутни", _drone_reference(res, drone_summary)]
        if queen_clean:
            details.append(f"Матка №: {queen_clean}")
        if tergite_clean:
            details.append(f"Тергиты: {tergite_clean}")
        if scutum_width_mm is not None:
            details.append(f"Скутум матки: {scutum_width_mm:.2f} мм")
        details.extend(family_details)
        details.extend(("", "Промеры трутней", f"Средний кубитальный индекс: {(res.drone_result or res).ci.mean:.3f}"))
        details.extend(_passport_extension_lines(drone_summary, multivariate_summary))
        details.extend(("", "Заключение", _drone_conclusion(drone_summary)))
        lines = [textwrap.fill(item, width=75) for item in details]
        ax.text(.06, .90, "\n".join(lines), size=11, linespacing=1.5, va="top")
        ax.text(.94, .04, "Стр. 2 из 2", size=8, ha="right")
        return fig2

    score = int(res.total_score)
    max_score = int(res.max_possible_score or 18)
    total = valid = res.assessment_count
    breed_ru = res.eval_breed_ru or "Помесь / вне стандарта"
    breed_short = BREED_SHORT_NAMES_RU.get(res.eval_breed or "", breed_ru)
    in_target = len(res.wings_in_eval_breed)
    in_target_pct = (100.0 * in_target / total) if total > 0 else 0.0
    wings_out = list(res.wings_out_of_eval_breed or [])
    prob_parts = getattr(res, "breed_prob_parts", None) or {}
    eval_ranges = BREEDS.get(res.eval_breed or "", {})

    # --- Живой итог для новичка ---
    if valid == 0:
        lead_text = (
            "Простыми словами: крыльев в расчёте пока нет. Загрузите скан крыльев в программе "
            "и проверьте, что в таблице стоят галочки напротив размеченных крыльев."
        )
    elif valid < MIN_ADVICE_WINGS:
        lead_text = (
            f"Простыми словами: {res.verdict_title}. Балл {score} из {max_score} относится только "
            "к измеренным крыльям. Для решения о разведении нужна более полная проба."
        )
    elif res.identified == 0 and score < 5:
        lead_text = (
            f"Простыми словами: это пёстрая помесь или Бакфаст ({score} из {max_score} баллов). "
            "Крылья не укладываются в рамки классических чистых пород. Для Бакфаста это абсолютно нормально; "
            "если же вы держите чистую породу - такую семью оставляют на мёд, а в племя не берут."
        )
    elif score >= 17:
        lead_text = (
            f"Простыми словами: редкая эталонная семья породы {breed_ru} ({score} из {max_score} баллов). "
            "Пчёлы ровные, как на подбор, без заметных следов чужой крови. Если семья хорошо зимует, "
            "здорова и носит мёд - это золото для вывода племенных маток и трутней."
        )
    elif score >= 15:
        lead_text = (
            f"Простыми словами: очень крепкая чистопородная семья породы {breed_ru} ({score} из {max_score} баллов). "
            "Пчёлы дружные и уверенно держат стандарт породы. При хорошей зимовке и характере "
            "семья отлично подойдёт для вывода маток."
        )
    elif score >= 10:
        lead_text = (
            f"Простыми словами: хорошая рабочая и племенная семья породы {breed_ru} ({score} из {max_score} баллов). "
            "Основная порода читается уверенно, но есть небольшой разброс или лёгкий след других трутней. "
            "Подойдёт для медосбора, отбора и сохранения хорошей местной линии."
        )
    elif score >= 5:
        lead_text = (
            f"Простыми словами: рабочая семья на мёд (основа - {breed_ru}, но есть заметная примесь, "
            f"{score} из {max_score} баллов). Такие семьи (помеси F1) нередко носят много мёда, но выводить "
            "от них дочек на племя не стоит - в следующем поколении пчёлы могут стать злее и пестрее."
        )
    else:
        lead_text = (
            f"Простыми словами: сильная помесь или Бакфаст ({score} из {max_score} баллов). "
            "Разброс крыльев слишком большой для чистой породы. В племя такую семью не пускают, "
            "а решение о замене матки принимают по её работе в улье (зимовке, мёду и характеру)."
        )

    # --- Блок 1: Из чего сложился балл ---
    b1_bullets: List[str] = []
    if valid < MIN_ADVICE_WINGS:
        b1_bullets.append(
            f"• Проверили {_plural_ru_wings(valid)}. Результат предварительный. Ориентир для пробы - "
            "около 30 крыльев (минимум 24 по Н. И. Кривцову, 1995)."
        )
    elif valid < 30:
        b1_bullets.append(
            f"• Проверили {_plural_ru_wings(valid)}. Проба уже достаточна (минимум 24 по Н. И. Кривцову, 1995). "
            "При желании можно добрать до 30 крыльев."
        )
    else:
        b1_bullets.append(f"• Проверили {_plural_ru_wings(valid)}. Объём пробы достаточен.")

    if prob_parts and res.eval_breed:
        ci_p = prob_parts.get("ci", 0.0) * 100.0
        dsa_p = prob_parts.get("dsa", 0.0) * 100.0
        hi_p = prob_parts.get("hi", 0.0) * 100.0
        weakest_name, weakest_val = min(
            [("пропорция жилок CI", ci_p), ("компас DsA", dsa_p), ("замок чистоты HI", hi_p)],
            key=lambda kv: kv[1],
        )
        weak_hint = (
            f" Сильнее всего процент снижает {weakest_name} ({weakest_val:.0f}%)."
            if weakest_val < 95.0
            else " Все три промера уверенно попадают в стандарт."
        )
        mode_hint = ""
        if getattr(res, "breed_score_mode", "excel_strict") == "excel_strict" and 90.0 <= res.breed_match_pct < 100.0:
            mode_hint = " (По строгой шкале «Порода по крыльям» v.2.5 5 баллов дают только за 100.0%, поэтому 90-99.9% честно получает 4 балла - это отличный результат.)"
        b1_bullets.append(
            f"• Совпадение с породой {breed_short}: в рамки попало {in_target} из {total} крыльев ({in_target_pct:.1f}%). "
            f"Общее совпадение по трём промерам сразу - {res.breed_match_pct:.1f}% "
            f"(CI {ci_p:.0f}% × DsA {dsa_p:.0f}% × HI {hi_p:.0f}%, за это дано {res.breed_score} из 5 б.)."
            f"{weak_hint}{mode_hint}"
        )

    if res.not_identified > 0:
        all_out = res.wings_out_of_all_breeds
        out_hint = f" ({_format_wing_numbers(all_out)})" if all_out else ""
        b1_bullets.append(
            f"• Выбросы за рамками всех чистых пород: {_plural_ru_wings(res.not_identified)}{out_hint} "
            f"({res.not_id_pct:.1f}%, штраф {res.penalty_not_id} б.)."
        )
    else:
        b1_bullets.append(
            "• Выбросов нет (0 штрафов): все проверенные крылья попали в рамки классических пород."
        )
    outside_all = set(res.wings_out_of_all_breeds)
    additional_out = [n for n in wings_out if n not in outside_all]
    if res.eval_breed and additional_out:
        b1_bullets.append(
            f"• Дополнительно за рамками основной породы: {_format_wing_numbers(additional_out)}."
        )

    if valid < MIN_ADVICE_WINGS:
        b1_bullets.append("• Пока нельзя судить об однородности всей семьи по разбросу промеров.")
    elif res.ci_score == 2 and res.hi_score == 2:
        b1_bullets.append(
            f"• Ровность пчёл-сестёр (4 из 4 б.): пчёлы в семье очень похожи друг на друга "
            f"(разброс CI {res.ci.cv:.1f}%, HI {res.hi.cv:.1f}%) - облёт прошёл дружно, без пестроты."
        )
    else:
        bad_spread = []
        if res.ci_score < 2:
            bad_spread.append(f"пропорции CI ({res.ci.cv:.1f}%, {res.ci_score}/2 б.)")
        if res.hi_score < 2:
            bad_spread.append(f"замку HI ({res.hi.cv:.1f}%, {res.hi_score}/2 б.)")
        b1_bullets.append(
            f"• Ровность пчёл-сестёр: есть разброс по {' и '.join(bad_spread)}. "
            "Простыми словами - пчёлы в одном улье заметно отличаются друг от друга, обычно из-за разных трутней при облёте."
        )

    if tergite_clean:
        t_low = tergite_clean.lower()
        if t_low.startswith("o"):
            t_meaning = "тёмное брюшко без жёлтых колец - хороший внешний признак для северных и тёмных пород без явной южной примеси."
        elif "2-3r" in t_low or "1-2r" in t_low or "кольц" in t_low:
            if res.eval_breed == "Ligustica":
                t_meaning = "жёлтые кольца на брюшке - норма для Итальянки, совпадает с крыльями."
            else:
                t_meaning = "жёлтые кольца на брюшке говорят о примеси южных пчёл (Итальянки или Бакфаста) - обязательно учитывайте это при отборе в племя."
        else:
            t_meaning = "небольшие жёлтые уголки или пятна встречаются у части линий Карники/Карпатки и помесей."
        b1_bullets.append(f"• Окрас брюшка (тергиты): указано «{tergite_clean}» - {t_meaning}")

    if eff_p4_style != P4_STYLE_BALANCED:
        b1_bullets.append(
            f"• Особый режим расчёта: выбрана постановка точки 4 «{P4_STYLE_SHORT_LABELS.get(eff_p4_style, eff_p4_style)}»."
        )

    # --- Блок 2: Три промера на пальцах (со светофором) ---
    def _ci_plain_status() -> tuple[str, str, str]:
        ci_m = res.ci.mean
        ci_rng = eval_ranges.get("CI")
        rng_txt = f"норма породы {ci_rng[0]:.2f}..{ci_rng[1]:.2f}" if ci_rng else ""
        if ci_m < 1.95:
            zone = "низкий показатель - типичен для Среднерусской пчелы"
        elif ci_m <= 2.16:
            zone = "верхняя граница Среднерусской или зона Кавказской"
        elif ci_m <= 2.55:
            zone = "средне-высокий - типичен для Карники, Карпатки, Итальянки или Кавказской"
        else:
            zone = "высокий - характерен для южных Карники, Карпатки и Итальянки"
        tot_s = res.ci_score + res.ci_hyb_score
        lvl = "good" if tot_s >= 4 else ("warn" if tot_s >= 2 else "bad")
        body = (
            "Что измеряет: длину двух соседних кусочков жилки на крыле (у северной пчелы цифра маленькая 1.3-1.9, "
            "у южных Карники и Карпатки - большая 2.3-3.5). "
            f"У вашей семьи: {ci_m:.2f} (по Алпатову {res.alpatov_pct:.1f}%"
            f"{(', ' + rng_txt) if rng_txt else ''}) - {zone}; разброс {res.ci.cv:.1f}% ({res.ci_integrity})."
        )
        return "1. Пропорция жилок (CI, кубитальный индекс)", body, lvl

    def _dsa_plain_status() -> tuple[str, str, str]:
        dsa_m = res.dsa.mean
        rutt = res.ruttner or {}
        rutt_total = rutt.get("total") or valid
        if dsa_m < -1.0:
            zone = "уверенный минус - стрелка чётко смотрит на север (Среднерусская)"
        elif dsa_m <= 0.8:
            zone = "около нуля - пограничная зона, которую оценивают вместе с другими промерами"
        else:
            zone = "устойчивый плюс - стрелка смотрит на юг (Карника, Карпатка или Итальянка)"
        lvl = "good" if res.dsa_hyb_score >= 2 else ("warn" if res.dsa_hyb_score >= 1 else "bad")
        body = (
            "Что измеряет: куда сдвинута жилка в крыле. У Среднерусской угол обычно отрицательный, "
            "у Карники, Карпатки и Итальянки чаще положительный. "
            f"У вашей семьи: {dsa_m:+.2f}°. Ниже -0.5° {rutt.get('pct_minus', 0.0):.0f}%, в зоне ±0.5° {rutt.get('zero', 0)} из {rutt_total} ({rutt.get('pct_zero', 0.0):.1f}%), "
            f"выше +0.5° {rutt.get('pct_plus', 0.0):.0f}%. Среднее значение: {zone}."
        )
        return "2. Компас «Север / Юг» (DsA, дискоидальное смещение)", body, lvl

    def _hi_plain_status() -> tuple[str, str, str]:
        hi_m = res.hi.mean
        hi_rng = eval_ranges.get("HI")
        rng_txt = f"норма {hi_rng[0]:.3f}..{hi_rng[1]:.3f}" if hi_rng else ""
        if hi_m < 0.900:
            zone = "ниже порога 0.923 - подходит для северной Среднерусской или Кавказской"
        elif hi_m < 0.923:
            zone = "у самой границы 0.923 - пограничная зона, возможен след соседних пород"
        else:
            zone = "выше порога 0.923 - подтверждает южную группу (Карника / Итальянка)"
        tot_s = res.hi_score + res.hi_hyb_score
        lvl = "good" if tot_s >= 4 else ("warn" if tot_s >= 2 else "bad")
        body = (
            "Что измеряет: самый строгий «замок» скрытых примесей. Главная граница - 0.923: у северной и кавказской "
            "пчелы значение ниже 0.923, у южных (Карника, Итальянка) - выше 0.923. "
            f"У вашей семьи: {hi_m:.3f} (от {res.hi.min_val:.3f} до {res.hi.max_val:.3f}"
            f"{(', ' + rng_txt) if rng_txt else ''}) - {zone}; разброс {res.hi.cv:.1f}% ({res.hi_integrity})."
        )
        return "3. «Замок чистоты» (HI, гантельный индекс)", body, lvl

    index_cards = [_ci_plain_status(), _dsa_plain_status(), _hi_plain_status()]

    # --- Блок 3: Как читать графики на 1-й странице ---
    graph_bullets = [
        "• Цветные прямоугольники на 3 картах - это «домики» (границы стандартов) чистых пород пчёл.",
        "• Зелёные точки - крылья, попавшие в свою породу; красные точки с цифрами - выбросы (цифра = номер крыла в таблице программы).",
        "• Оранжевый крест (×) - центр всей семьи; оранжевый овал - где лежат 95% её пчёл. Чем плотнее кучка в своём «домике», тем чище семья.",
        "• Столбики показывают, сколько крыльев попало в каждый класс. Сравните положение пиков с границами выбранной породы.",
    ]

    quality = _quality_notes(res)
    graph_title = "3. Как читать цветные графики на 1-й странице за 30 секунд"
    if quality:
        graph_title = "3. Графики и качество пробы"
        graph_bullets = [
            "• На картах точка - одно крыло, рамка - диапазон породы. Красные точки лежат за его пределами.",
            "• Крест показывает средние промеры семьи, овал - область 95%. На гистограммах видны частые значения.",
            *("• " + line for line in quality),
        ]

    # --- Блок 4: Практические советы пчеловоду ---
    action_bullets: List[str] = []
    if valid < MIN_ADVICE_WINGS:
        need = _plural_ru_wings(30 - valid)
        action_bullets.append(
            f"• Доберите ещё {need} из этого улья и объедините сканы галочкой «Объединить в 1 семью». В пробе станет 30 крыльев."
        )
    if wings_out and len(wings_out) <= 8:
        nums_str = ", ".join(f"№{n}" for n in wings_out[:6])
        w_out_lbl = "выпадающее крыло" if len(wings_out) == 1 else "выпадающие крылья"
        action_bullets.append(
            f"• Проверьте глазами {w_out_lbl} ({nums_str}): если крыло порвано, точка чуть съехала с жилки или попалась залётная пчела - поправьте точку или снимите галочку."
        )
    if valid < MIN_ADVICE_WINGS:
        action_bullets.append("• Повторите расчёт после пополнения пробы.")
    elif score >= 15:
        action_bullets.append(
            f"• Если семья хорошо зимует, здорова, не болеет и радует медосбором - смело берите от неё личинку на вывод маток и ставьте трутневые рамки для улучшения фона пасеки."
        )
    elif score >= 10:
        action_bullets.append(
            "• Хорошая семья для работы на мёд, отбора и сохранения местной линии. При выводе молодых маток постарайтесь насытить облёт трутнями от ваших лучших семей."
        )
    elif score >= 5:
        action_bullets.append(
            "• Держите семью как рабочий медовик (помеси F1 часто отлично собирают мёд), но на вывод маток лучше взять личинку из более ровной семьи, чтобы не получить злобливость в F2."
        )
    else:
        action_bullets.append(
            "• Если вы держите Бакфаст - просто оценивайте семью по мёду, миролюбию и зимовке. Если же нужна чистая порода - в племя семью не берите, решение по матке принимайте по её работе в улье."
        )
    action_bullets.append(
        "• Обязательно сверяйте этот паспорт с живой работой семьи: зимовкой, чистотой расплода (отсутствием аскосфероза), спокойствием на сотах и количеством товарного мёда."
    )

    # --- Блок 5: Честная памятка на пасеке ---
    wisdom_text = (
        "По 24-30 пчёлам (оптимум 30 крыльев) оценивают облик всей семьи - пару «матка + все трутни облёта» "
        "(в отличие от анализа ДНК по 1-3 пчёлам, который легко может случайно попасть на одного удачного или "
        "неудачного трутня). При этом крылья оценивают только внешний облик (экстерьер), а не хозяйственные качества. "
        "Не торопитесь менять матку и губить хорошую местную зимостойкую, здоровую и медовую семью с 75-90% "
        "совпадения ради «идеальных 100% на бумаге» - потеря зимостойкости и разнокровия обходится пасеке намного "
        "дороже. Всегда принимайте решение в комплексе: крылья + окрас брюшка + зимовка, здоровье и мёд."
    )

    biology = _biology_notes(res)
    wisdom_title = "Важно помнить на пасеке (крылья, зимовка и честный отбор)"
    if biology:
        wisdom_title = "Практические ориентиры породы (зимовка и медосбор)"
        biology.append("При отборе учитывайте и промеры крыльев, и зимовку, здоровье и медосбор самой семьи.")

    # --- Динамическая вёрстка с гарантией отсутствия наложений и выхода за поля ---
    left_x = 0.052
    box_w = 0.896
    pad_x = 0.020

    def _wrap_block(text: str, width_chars: int) -> List[str]:
        return textwrap.wrap(text, width=width_chars, break_on_hyphens=False) or [""]

    def _compute_layout(scale: float):
        fs_body = 8.15 * scale
        fs_head = 9.4 * scale
        fs_sub = 8.3 * scale
        line_h = 0.0136 * scale
        sub_h = 0.0148 * scale
        head_h = 0.0215 * scale
        pad_t = 0.0115 * scale
        pad_b = 0.0105 * scale
        gap = 0.0115 * scale
        item_gap = 0.0042 * scale
        wrap_w = int(round(95 / scale))
        wrap_w_sub = int(round(91 / scale))

        # Шапка стр. 2
        lead_lines = _wrap_block(lead_text, int(round(92 / scale)))
        meta_parts = [f"Дата: {date_str}"]
        if queen_clean:
            meta_parts.append(f"Матка №: {queen_clean}")
        if tergite_clean:
            meta_parts.append(f"Тергиты: {tergite_clean}")
        if caste != "worker":
            caste_labels = {"drone": "Трутни", "queen": "Матка", "worker": "Рабочие пчёлы"}
            meta_parts.append(f"Каста: {caste_labels.get(caste, caste)}")
        if scutum_width_mm is not None:
            meta_parts.append(f"Скутум матки: {float(scutum_width_mm):.2f} мм")
        meta_lines = ["  |  ".join(meta_parts)]
        for detail in family_details:
            meta_lines.extend(textwrap.wrap(detail, width=wrap_w))
        extension_lines = _passport_extension_lines(drone_summary, multivariate_summary)
        for line in extension_lines:
            meta_lines.extend(textwrap.wrap(line, width=wrap_w))
        h_header = pad_t + (0.024 + 0.016 * len(meta_lines) + 0.0145 * len(lead_lines)) * scale + pad_b

        # Блок 1
        b1_wrapped = [_wrap_block(b, wrap_w) for b in b1_bullets]
        b1_lines_n = sum(len(x) for x in b1_wrapped)
        h_b1 = pad_t + head_h + b1_lines_n * line_h + max(0, len(b1_wrapped) - 1) * item_gap + pad_b

        # Блок 2 (3 цветных под-блока)
        b2_wrapped = [(t, _wrap_block(body, wrap_w_sub), lvl) for t, body, lvl in index_cards]
        sub_heights = [0.008 * scale + sub_h + len(lines) * line_h + 0.007 * scale for _, lines, _ in b2_wrapped]
        h_b2 = pad_t + head_h + sum(sub_heights) + 2 * (0.0065 * scale) + pad_b

        # Блок 3
        b3_wrapped = [_wrap_block(b, wrap_w) for b in graph_bullets]
        b3_lines_n = sum(len(x) for x in b3_wrapped)
        h_b3 = pad_t + head_h + b3_lines_n * line_h + max(0, len(b3_wrapped) - 1) * item_gap + pad_b

        # Блок 4
        b4_wrapped = [_wrap_block(b, wrap_w) for b in action_bullets[:4]]
        b4_lines_n = sum(len(x) for x in b4_wrapped)
        h_b4 = pad_t + head_h + b4_lines_n * line_h + max(0, len(b4_wrapped) - 1) * item_gap + pad_b

        # Блок 5 (памятка)
        w_lines = ([line for item in biology for line in _wrap_block(item, wrap_w)]
                   if biology else _wrap_block(wisdom_text, wrap_w))
        h_b5 = pad_t + head_h + len(w_lines) * line_h + pad_b

        total_h = h_header + h_b1 + h_b2 + h_b3 + h_b4 + h_b5 + 5 * gap
        return {
            "scale": scale,
            "total_h": total_h,
            "fs_body": fs_body,
            "fs_head": fs_head,
            "fs_sub": fs_sub,
            "line_h": line_h,
            "sub_h": sub_h,
            "head_h": head_h,
            "pad_t": pad_t,
            "pad_b": pad_b,
            "gap": gap,
            "item_gap": item_gap,
            "lead_lines": lead_lines,
            "meta_lines": meta_lines,
            "h_header": h_header,
            "b1_wrapped": b1_wrapped,
            "h_b1": h_b1,
            "b2_wrapped": b2_wrapped,
            "sub_heights": sub_heights,
            "h_b2": h_b2,
            "b3_wrapped": b3_wrapped,
            "h_b3": h_b3,
            "b4_wrapped": b4_wrapped,
            "h_b4": h_b4,
            "w_lines": w_lines,
            "h_b5": h_b5,
        }

    avail_h = 0.930  # от y=0.968 до y=0.038
    lay = _compute_layout(1.0)
    if lay["total_h"] > avail_h:
        # Плавно поджимаем масштаб, чтобы всё 100% поместилось с запасом
        for cand_scale in (0.95, 0.91, 0.87, 0.83, 0.79, 0.75, 0.71, 0.67):
            lay = _compute_layout(cand_scale)
            if lay["total_h"] <= avail_h:
                break

    def _draw_card(y_top: float, height: float, face: str, edge: str, lw: float = 1.0):
        box = FancyBboxPatch(
            (left_x, y_top - height), box_w, height,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=face, edgecolor=edge, linewidth=lw, zorder=1,
        )
        ax.add_patch(box)

    sc = lay["scale"]
    y_cur = 0.968

    # 1) Шапка страницы 2
    _draw_card(y_cur, lay["h_header"], bg_hex, border_hex, lw=1.5)
    p2_title = f"ПРОСТАЯ РАСШИФРОВКА ПАСПОРТА: «{title_str}»"
    if len(p2_title) > 58:
        p2_title = p2_title[:54].rstrip(" ,;:-.") + "...»"
    p2_tfs = (10.1 if len(p2_title) <= 50 else 9.0) * sc
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"],
        p2_title,
        fontsize=p2_tfs, fontweight="bold", color="#1a1a1a", va="top", zorder=2,
    )
    ax.text(
        left_x + box_w - pad_x, y_cur - lay["pad_t"] - 0.001,
        "Стр. 2 из 2",
        fontsize=8.0 * sc, fontweight="bold", color="#1e3a8a", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#e7f5ff", edgecolor="#74c0fc", linewidth=0.8),
        zorder=3,
    )
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"] - 0.023 * sc,
        "\n".join(lay["meta_lines"]),
        fontsize=7.6 * sc, color="#475569", va="top", linespacing=1.28, zorder=2,
    )
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"] - (0.024 + 0.016 * len(lay["meta_lines"])) * sc,
        "\n".join(lay["lead_lines"]),
        fontsize=8.6 * sc, fontweight="semibold", color="#1e293b", va="top", linespacing=1.28, zorder=2,
    )
    y_cur -= lay["h_header"] + lay["gap"]

    # Хелпер для обычной карточки с буллитами
    def _draw_bullets_card(title: str, wrapped_items: List[List[str]], height: float, face="#ffffff", edge="#dbe3ee", title_color="#1e3a8a"):
        nonlocal y_cur
        _draw_card(y_cur, height, face, edge, lw=1.0)
        ax.text(
            left_x + pad_x, y_cur - lay["pad_t"],
            title,
            fontsize=lay["fs_head"], fontweight="bold", color=title_color, va="top", zorder=2,
        )
        ty = y_cur - lay["pad_t"] - lay["head_h"]
        for lines in wrapped_items:
            ax.text(
                left_x + pad_x, ty,
                "\n".join(lines),
                fontsize=lay["fs_body"], color="#1e293b", va="top", linespacing=1.26, zorder=2,
            )
            ty -= len(lines) * lay["line_h"] + lay["item_gap"]
        y_cur -= height + lay["gap"]

    # 2) Карточка 1: Откуда взялся балл
    _draw_bullets_card(
        f"1. Из чего сложился балл ({score} из {max_score})?",
        lay["b1_wrapped"],
        lay["h_b1"],
        face="#ffffff",
        edge="#cbd5e1",
    )

    # 3) Карточка 2: Три промера на пальцах (со светофором)
    _draw_card(y_cur, lay["h_b2"], "#ffffff", "#cbd5e1", lw=1.0)
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"],
        "2. Три промера крыла на пальцах (простыми словами, без науки)",
        fontsize=lay["fs_head"], fontweight="bold", color="#1e3a8a", va="top", zorder=2,
    )
    sub_palette = {
        "good": ("#f1fbf4", "#8ce99a", "#2b8a3e"),
        "warn": ("#fffbeb", "#ffd43b", "#d97706"),
        "bad": ("#fff5f5", "#ffa8a8", "#c92a2a"),
    }
    sy = y_cur - lay["pad_t"] - lay["head_h"]
    for (s_title, s_lines, lvl), sh in zip(lay["b2_wrapped"], lay["sub_heights"]):
        sf, se, st_col = sub_palette.get(lvl, ("#f8fafc", "#cbd5e1", "#334155"))
        sub_box = FancyBboxPatch(
            (left_x + pad_x * 0.75, sy - sh), box_w - pad_x * 1.5, sh,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=sf, edgecolor=se, linewidth=0.9, zorder=2,
        )
        ax.add_patch(sub_box)
        ax.text(
            left_x + pad_x * 1.35, sy - 0.006 * sc,
            s_title,
            fontsize=lay["fs_sub"], fontweight="bold", color=st_col, va="top", zorder=3,
        )
        ax.text(
            left_x + pad_x * 1.35, sy - 0.006 * sc - lay["sub_h"],
            "\n".join(s_lines),
            fontsize=lay["fs_body"], color="#1e293b", va="top", linespacing=1.24, zorder=3,
        )
        sy -= sh + 0.0065 * sc
    y_cur -= lay["h_b2"] + lay["gap"]

    # 4) Карточка 3: Как читать графики на 1-й странице
    _draw_bullets_card(
        graph_title,
        lay["b3_wrapped"],
        lay["h_b3"],
        face="#f8fafc",
        edge="#cbd5e1",
    )

    # 5) Карточка 4: Что делать пчеловоду на практике
    _draw_bullets_card(
        "4. Что делать пчеловоду с этой семьёй на практике",
        lay["b4_wrapped"],
        lay["h_b4"],
        face="#ffffff",
        edge="#cbd5e1",
        title_color="#14532d",
    )

    # 6) Карточка 5: Честная памятка на пасеке
    _draw_card(y_cur, lay["h_b5"], "#eff6ff", "#93c5fd", lw=1.1)
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"],
        wisdom_title,
        fontsize=lay["fs_head"], fontweight="bold", color="#1e40af", va="top", zorder=2,
    )
    ax.text(
        left_x + pad_x, y_cur - lay["pad_t"] - lay["head_h"],
        "\n".join(lay["w_lines"]),
        fontsize=lay["fs_body"], color="#1e3a5f", va="top", linespacing=1.27, zorder=2,
    )

    # Подвал стр. 2
    fig2.text(
        0.5, 0.010,
        f"Стр. 2 из 2  •  Создано в программе {APP_NAME} (NeuroWings) v{APP_VERSION} ({APP_TELEGRAM_LABEL})",
        ha="center", va="bottom", fontsize=7.8, color="#64748b", style="italic",
    )
    return fig2
