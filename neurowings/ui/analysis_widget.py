#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Виджет анализа результатов исследований (v2.2.0)
"""

import inspect
import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QLabel, QPushButton, QHeaderView, QScrollArea, QFileDialog, QMessageBox,
    QApplication, QFrame, QLineEdit, QComboBox, QCheckBox, QSizePolicy, QSpinBox
)
from PyQt5.QtCore import Qt, QEvent, QSignalBlocker, pyqtSignal
from PyQt5.QtGui import QColor, QFont

from ..core.sample_stats import OVERLAP_NOTE, SAMPLING_NOTE, sample_match
from ..core.constants import (
    BREEDS, BREED_NAMES_RU, COMB_AGE_OPTIONS, TERGITE_COLOR_OPTIONS,
    format_breed_ru, format_comb_age_ru,
)
from ..core.breed_standards import explain_wing_out_of_standard
from ..core.calculations import (
    ci_to_alpatov,
    P4_STYLE_BALANCED,
    P4_STYLE_KARTASHOV,
    P4_STYLE_CBEEWING,
    normalize_p4_style,
)
from ..core.measurement_text import mean_segment_text
from ..core.data_models import ImageData
from ..core.drone_analysis import (
    CASTE_DRONE, CASTE_WORKER, DRONE_BREED_STANDARDS, analyze_drone_colony, normalize_caste,
)
from ..core.colony_analysis import (
    BREED_SCORE_MODE_EXCEL,
    BREED_SCORE_MODE_THRESHOLD_90,
    MIN_ADVICE_WINGS, MIN_FAMILY_WINGS,
    normalize_breed_score_mode,
    ColonyAnalysisService,
)
from ..core.pdf_passport import generate_pdf_passport
from .dialogs import install_russian_dialog_buttons
from .sample_analysis import analyze_sample, prepare_passport_sample


_EXCEL_VALUE_ROLE = Qt.UserRole + 1
_MISSED_INDEX_ROLE = Qt.UserRole + 2


# Мягкая светофорная палитра для ячеек analysis_table: ключ -> (цвет фона, цвет текста)
TRAFFIC_LIGHT_STYLES = {
    "green": ("#d3f9d8", "#1b5e20"),
    "yellow": ("#fff9db", "#7c4d00"),
    "orange": ("#ffe8cc", "#b34700"),
    "red": ("#ffe3e3", "#a61e1e"),
    "gray": ("#f1f3f5", "#495057"),
}


def _verdict_tier_info(total_score: int, identified: int, result=None) -> dict:
    """Определить категорию и визуальное оформление плашки итогового вердикта."""
    if result is not None and (result.assessment_count < MIN_ADVICE_WINGS or result.drone_result is not None):
        title = result.verdict_title
        if 0 < result.assessment_count < MIN_FAMILY_WINGS:
            title = "Мало крыльев. Проба пока НЕ ПРИГОДНА для оценки семьи"
        return {
            "level": "neutral", "status_color": "gray", "bg": "#f8f9fa",
            "border": "#868e96", "title_fg": "#343a40", "badge_bg": "#e9ecef",
            "badge_fg": "#343a40", "title": title,
        }
    if identified <= 0 or total_score < 5:
        return {
            "level": "unfit",
            "status_color": "red",
            "bg": "#fff5f5",
            "border": "#fa5252",
            "title_fg": "#a61e1e",
            "badge_bg": "#ffe3e3",
            "badge_fg": "#a61e1e",
            "title": "🔴 НЕ ПРИГОДНА по шкале промеров",
        }
    if total_score >= 17:
        return {
            "level": "elite",
            "status_color": "green",
            "bg": "#d3f9d8",
            "border": "#2f9e44",
            "title_fg": "#1b5e20",
            "badge_bg": "#b2f2bb",
            "badge_fg": "#1b5e20",
            "title": "🏆 ЭЛИТА по шкале промеров",
        }
    if total_score >= 15:
        return {
            "level": "reproducer",
            "status_color": "green",
            "bg": "#ebfbee",
            "border": "#40c057",
            "title_fg": "#2b8a3e",
            "badge_bg": "#d3f9d8",
            "badge_fg": "#1b5e20",
            "title": "✅ РЕПРОДУКТОР по шкале промеров",
        }
    if total_score >= 10:
        return {
            "level": "selection",
            "status_color": "yellow",
            "bg": "#fff9db",
            "border": "#f59f00",
            "title_fg": "#7c4d00",
            "badge_bg": "#ffec99",
            "badge_fg": "#7c4d00",
            "title": "🟡 СЕЛЕКЦИЯ (пригодна для дальнейшей селекции)",
        }
    return {
        "level": "utility",
        "status_color": "orange",
        "bg": "#fff4e6",
        "border": "#fd7e14",
        "title_fg": "#b34700",
        "badge_bg": "#ffe8cc",
        "badge_fg": "#b34700",
        "title": "🟠 ПОЛЬЗОВАТЕЛЬНАЯ (вывод маток себе и друзьям)",
    }


def _penalty_status_color(penalty: int, total: int) -> str:
    """Цвет светофора для штрафа за неидентифицированные крылья."""
    if total <= 0:
        return "gray"
    if penalty == 0:
        return "green"
    if penalty >= -2:
        return "orange"
    return "red"


def _breed_score_status_color(breed_score: int) -> str:
    """Цвет светофора для баллов за перекрытие диапазонов."""
    if breed_score >= 4:
        return "green"
    if breed_score in (2, 3):
        return "yellow"
    if breed_score in (0, 1):
        return "orange"
    return "red"


def _integrity_status_color(integrity_label: str, score: int) -> str:
    """Цвет светофора для целостности семьи по CI / HI."""
    if not integrity_label or integrity_label == "нет данных":
        return "gray"
    if score >= 2:
        return "green"
    if score == 1:
        return "yellow"
    return "red"


def _hybrid_status_color(hyb_score: int) -> str:
    """Цвет светофора для степени чистопородности (гибридизации)."""
    if hyb_score >= 3:
        return "green"
    if hyb_score == 2:
        return "yellow"
    if hyb_score == 1:
        return "orange"
    return "red"


def _plural_files(n: int) -> str:
    """Склонение слова «файл» для русского языка (1 файл, 2-4 файла, 5-20 файлов)."""
    n_abs = abs(int(n))
    mod100 = n_abs % 100
    mod10 = n_abs % 10
    if 11 <= mod100 <= 14:
        word = "файлов"
    elif mod10 == 1:
        word = "файл"
    elif 2 <= mod10 <= 4:
        word = "файла"
    else:
        word = "файлов"
    return f"{n} {word}"


def _sanitize_filename(name: str, fallback: str = "Сводная_проба") -> str:
    """Очистить строку для безопасного использования в имени файла."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or fallback


def _extract_source_paths(meta: Optional[dict]) -> List[Path]:
    """Извлечь список путей исходных файлов из aggregate_meta."""
    if not isinstance(meta, dict):
        return []
    raw_paths = (
        meta.get("source_paths")
        or meta.get("source_files")
        or meta.get("files")
        or meta.get("paths")
        or []
    )
    paths = [Path(p) for p in raw_paths if p]
    if paths:
        return paths
    wing_sources = meta.get("wing_sources") or []
    seen = []
    seen_set = set()
    for src in wing_sources:
        if not src:
            continue
        p_str = str(src[0])
        if p_str not in seen_set:
            seen_set.add(p_str)
            seen.append(Path(p_str))
    return seen


def _format_aggregate_scope(meta: dict) -> str:
    """Сформировать короткую подпись источника выбора файлов для баннера."""
    for key in ("scope_label", "selection_label", "source_label"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for key in (
        "from_checked", "checked_only", "only_checked",
        "use_checked", "is_checked_selection", "checked_subset",
    ):
        if key in meta and meta[key] is not None:
            return "отмечены ✓" if meta[key] else "все открытые"
    mode = meta.get("scope") or meta.get("selection_mode") or meta.get("mode")
    if isinstance(mode, str) and mode.strip():
        low = mode.strip().lower()
        if low in ("checked", "selected"):
            return "отмечены ✓"
        if low in ("all", "open"):
            return "все открытые"
        return mode.strip()
    return "все открытые"


def _format_source_files_preview(source_paths: List[Path], limit: int = 5) -> str:
    """Сформировать компактный список имён файлов для баннера и подзаголовка."""
    names = [p.name for p in source_paths]
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + "..."


def _call_generate_pdf_passport(
    data,
    path,
    sample_name,
    target_breed,
    analysis_result,
    subtitle: Optional[str] = None,
    queen_number: Optional[str] = None,
    tergite_color: Optional[str] = None,
    p4_style: Optional[str] = None,
    apiary: str = "",
    notes: str = "",
    comb_age: str = "",
):
    """Передать данные семьи в PDF-паспорт."""
    kwargs = {
        "sample_name": sample_name,
        "target_breed": target_breed,
        "analysis_result": analysis_result,
    }
    try:
        params = inspect.signature(generate_pdf_passport).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True
    extensions = {
        "caste": getattr(analysis_result, "caste", getattr(data, "caste", "worker")),
        "scutum_width_mm": getattr(data, "scutum_width_mm", None),
    }
    if getattr(analysis_result, "drone_result", None) is not None:
        extensions["drone_summary"] = analysis_result.drone_result
    if getattr(analysis_result, "multivariate_result", None) is not None:
        extensions["multivariate_summary"] = analysis_result.multivariate_result
    kwargs.update({k: v for k, v in extensions.items() if has_var_kw or k in params})
    if subtitle and (has_var_kw or "subtitle" in params):
        kwargs["subtitle"] = subtitle
    if queen_number and (has_var_kw or "queen_number" in params):
        kwargs["queen_number"] = queen_number
    if tergite_color and (has_var_kw or "tergite_color" in params):
        kwargs["tergite_color"] = tergite_color
    if p4_style and (has_var_kw or "p4_style" in params):
        kwargs["p4_style"] = p4_style
    if apiary and (has_var_kw or "apiary" in params):
        kwargs["apiary"] = apiary
    if notes and (has_var_kw or "notes" in params):
        kwargs["notes"] = notes
    if comb_age and (has_var_kw or "comb_age" in params):
        kwargs["comb_age"] = comb_age
    return generate_pdf_passport(data, path, **kwargs)


class AnalysisWidget(QWidget):
    """Виджет анализа результатов исследований"""

    goto_wing_signal = pyqtSignal(int)
    goto_source_wing_signal = pyqtSignal(str, int)
    merged_name_changed = pyqtSignal(str)
    breed_score_mode_changed = pyqtSignal(str)
    caste_changed = pyqtSignal(str)
    science_mode_changed = pyqtSignal(bool)
    hindwing_changed = pyqtSignal(object, object)
    p4_style_changed = pyqtSignal(str)
    open_breed_standards_requested = pyqtSignal()
    queen_number_changed = pyqtSignal(str)
    tergite_color_changed = pyqtSignal(str)
    comb_age_changed = pyqtSignal(str)
    family_details_changed = pyqtSignal(str, str)
    disable_kausche_outliers_requested = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        install_russian_dialog_buttons()
        self.current_data = None
        self.aggregate_mode = False
        self.aggregate_meta = None
        self._last_auto_merged_name = ""
        self.graphs_widget = None
        self.save_tps_callback = None
        self.target_breed = "auto"
        self.mating_mode = "purebred"
        self.breed_score_mode = BREED_SCORE_MODE_EXCEL
        self.p4_style = P4_STYLE_BALANCED
        self.last_result = None
        self._statistics_revision = 0
        self._current_kausche_outliers = []
        self._setup_ui()

    def _setup_ui(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        scroll_content = QWidget()
        main_layout = QVBoxLayout(scroll_content)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(15)

        header = QHBoxLayout()
        title = QLabel("📊 Анализ результатов исследований")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c5aa0;")
        title.setWordWrap(True)
        header.addWidget(title, 1)

        self.btn_pdf = QPushButton("📄 PDF-Паспорт")
        self.btn_pdf.setToolTip("Сохранить PDF-паспорт пчелосемьи")
        self.btn_pdf.clicked.connect(lambda _checked=False: self._export_to_pdf())
        header.addWidget(self.btn_pdf)

        self.btn_export = QPushButton("📊 Экспорт в Excel")
        self.btn_export.setToolTip("Сохранить таблицу анализа и список крыльев в файл Excel (.xlsx)")
        self.btn_export.clicked.connect(self._export_to_excel)
        header.addWidget(self.btn_export)

        self.btn_best_bees = QPushButton("🏆 Лучшие пчёлы")
        self.btn_best_bees.setToolTip(
            "Найти и выделить золотым самые типичные для этой семьи крылья "
            "(породное ядро, совпадающее сразу по трём промерам: CI, DsA и HI)"
        )
        self.btn_best_bees.clicked.connect(self._highlight_best_bees)
        header.addWidget(self.btn_best_bees)

        self.btn_breed_standards = QPushButton("📚 Эталоны пород")
        self.btn_breed_standards.setToolTip(
            "Посмотреть и отредактировать эталоны CI, DsA и HI, добавить или отключить породы"
        )
        self.btn_breed_standards.clicked.connect(self.open_breed_standards_requested.emit)
        header.addWidget(self.btn_breed_standards)

        main_layout.addLayout(header)

        # Строка 1 настроек: Шкала п.6 + стиль постановки точки 4 (P4)
        score_mode_row = QHBoxLayout()
        score_mode_row.setSpacing(8)
        lbl_score_mode = QLabel("Шкала п.6:")
        lbl_score_mode.setStyleSheet("font-weight: bold; color: #334e68; font-size: 12px;")
        score_mode_row.addWidget(lbl_score_mode)

        self.score_mode_combo = QComboBox()
        self.score_mode_combo.setMinimumWidth(265)
        self.score_mode_combo.setMaximumWidth(330)
        self.score_mode_combo.addItem(
            "По «Порода по крыльям» v.2.5 (5 б. только за 100%)",
            BREED_SCORE_MODE_EXCEL,
        )
        self.score_mode_combo.addItem(
            "Исправленный порог (5 б. от 90%)",
            BREED_SCORE_MODE_THRESHOLD_90,
        )
        self.score_mode_combo.setToolTip(
            "По «Порода по крыльям» v.2.5 (по умолчанию): строгая формула Excel в. 2.5 - 5 баллов только за 100.0%, "
            "90.0-99.9% = 4 б., 80.0-89.9% = 3 б.\n"
            "Исправленный порог: 90.0-100.0% = 5 б., 80.0-89.9% = 4 б., 70.0-79.9% = 3 б., ..., 0% = -5 б."
        )
        self.score_mode_combo.currentIndexChanged.connect(self._on_score_mode_combo_changed)
        score_mode_row.addWidget(self.score_mode_combo)

        lbl_p4_style = QLabel("Точка 4 (P4):")
        lbl_p4_style.setStyleSheet("font-weight: bold; color: #334e68; font-size: 12px; margin-left: 10px;")
        score_mode_row.addWidget(lbl_p4_style)

        self.p4_style_combo = QComboBox()
        self.p4_style_combo.setMinimumWidth(180)
        for style_key, label in (
            (P4_STYLE_BALANCED, "Баланс NeuroWings"),
            (P4_STYLE_KARTASHOV, "По осям жилок"),
            (P4_STYLE_CBEEWING, "Внутренний угол"),
        ):
            self.p4_style_combo.addItem(label, style_key)
        self.p4_style_combo.setToolTip(
            "Выбор школы постановки точки 4 в острой развилке жилок (влияет на гантельный индекс HI):\n"
            "• Стандарт NeuroWings (баланс) - по умолчанию, проверено на макрофото Карники и сканах;\n"
            "• По осям жилок («Порода по крыльям» v.2.5, Рис. 15) - строго в пересечение осей тёмных жилок (чуть длиннее 3-4, ниже HI);\n"
            "• Внутренний угол (CBeeWing) - глубже в угол просвета ячейки (короче 3-4, выше HI).\n"
            "Меняет только автоматически найденные точки 4; ручные правки и загруженные .tps не затрагиваются."
        )
        self.p4_style_combo.currentIndexChanged.connect(self._on_p4_style_combo_changed)
        score_mode_row.addWidget(self.p4_style_combo)

        score_mode_row.addStretch()
        main_layout.addLayout(score_mode_row)

        sample_mode_row = QHBoxLayout()
        sample_mode_row.addWidget(QLabel("Каста:"))
        self.caste_combo = QComboBox()
        self.caste_combo.addItem("Рабочие (♀♀)", CASTE_WORKER)
        self.caste_combo.addItem("Трутни (♂♂)", CASTE_DRONE)
        sample_mode_row.addWidget(self.caste_combo)
        self.science_mode_checkbox = QCheckBox("Наука / НИИ (Махаланобис / CVA)")
        self.science_mode_checkbox.setToolTip(
            "Сравнить средние промеры семьи с породными эталонами по нескольким признакам сразу."
        )
        sample_mode_row.addWidget(self.science_mode_checkbox)
        sample_mode_row.addStretch()
        main_layout.addLayout(sample_mode_row)

        self.hindwing_row = QWidget()
        hindwing_layout = QHBoxLayout(self.hindwing_row)
        hindwing_layout.setContentsMargins(0, 0, 0, 0)
        self.hamuli_input = QLineEdit()
        self.hamuli_input.setPlaceholderText("Зацепки, напр: 20 21 19 22")
        hindwing_layout.addWidget(self.hamuli_input)
        hindwing_layout.addWidget(QLabel("Доп. жилки, шт."))
        self.extra_venation_spin = QSpinBox()
        self.extra_venation_spin.setToolTip("Число задних крыльев с добавочными жилками в этой пробе.")
        hindwing_layout.addWidget(self.extra_venation_spin)
        self.hamuli_input.textChanged.connect(self._hindwing_edited)
        self.hamuli_input.editingFinished.connect(self._hindwing_edited)
        self.extra_venation_spin.valueChanged.connect(self._hindwing_edited)
        self.hindwing_row.hide()
        main_layout.addWidget(self.hindwing_row, alignment=Qt.AlignLeft)
        self.caste_combo.currentIndexChanged.connect(self._on_sample_mode_changed)
        self.science_mode_checkbox.toggled.connect(self._on_sample_mode_changed)

        # Строка 2 настроек: Паспортные данные семьи (№ матки + окрас брюшка / желтизна тергитов)
        passport_meta_row = QHBoxLayout()
        passport_meta_row.setSpacing(8)
        lbl_queen = QLabel("№ матки:")
        lbl_queen.setStyleSheet("font-weight: bold; color: #334e68; font-size: 12px;")
        passport_meta_row.addWidget(lbl_queen)

        self.queen_number_edit = QLineEdit()
        self.queen_number_edit.setPlaceholderText("напр. 21-2026 (в PDF-паспорт)")
        self.queen_number_edit.setMinimumWidth(165)
        self.queen_number_edit.setMaximumWidth(220)
        self.queen_number_edit.setToolTip(
            "Необязательный номер матки - автоматически попадёт в шапку PDF-Паспорта и в Excel"
        )
        self.queen_number_edit.textChanged.connect(self._on_queen_number_edited)
        passport_meta_row.addWidget(self.queen_number_edit)

        lbl_tergite = QLabel("Окрас брюшка (тергиты):")
        lbl_tergite.setStyleSheet("font-weight: bold; color: #334e68; font-size: 12px; margin-left: 10px;")
        passport_meta_row.addWidget(lbl_tergite)

        self.tergite_color_combo = QComboBox()
        self.tergite_color_combo.setMinimumWidth(220)
        self.tergite_color_combo.setMaximumWidth(290)
        for val_key, label_txt in TERGITE_COLOR_OPTIONS:
            self.tergite_color_combo.addItem(label_txt, val_key)
        self.tergite_color_combo.setToolTip(
            "Необязательный полевой признак - желтизна тергитов брюшка пчёл (по Руттнеру: O, e, E, 1-2R, 2-3R).\n"
            "Попадает в шапку PDF-Паспорта, в Excel и помогает ИИ-расшифровке отличать близкие породы "
            "(например, Карнику с тёмным брюшком от Итальянки с жёлтыми кольцами)."
        )
        self.tergite_color_combo.currentIndexChanged.connect(self._on_tergite_color_combo_changed)
        passport_meta_row.addWidget(self.tergite_color_combo)

        passport_meta_row.addStretch()
        main_layout.addLayout(passport_meta_row)

        family_details_row = QHBoxLayout()
        family_details_row.addWidget(QLabel("Сот:"))
        self.comb_age_combo = QComboBox()
        self.comb_age_combo.setMinimumWidth(160)
        self.comb_age_combo.setMaximumWidth(250)
        self.comb_age_combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        for code, label in COMB_AGE_OPTIONS:
            self.comb_age_combo.addItem(label, code)
        self.comb_age_combo.currentIndexChanged.connect(self._on_comb_age_combo_changed)
        family_details_row.addWidget(self.comb_age_combo)
        self.apiary_edit = QLineEdit()
        self.notes_edit = QLineEdit()
        for label, edit, limit, stretch in (
            ("Пасека", self.apiary_edit, 100, 1),
            ("Заметки", self.notes_edit, 300, 2),
        ):
            family_details_row.addWidget(QLabel(label))
            edit.setMaxLength(limit)
            edit.setPlaceholderText("Необязательно")
            edit.setToolTip("Сохраняется в карточке семьи и выводится в PDF-паспорте")
            edit.editingFinished.connect(self._on_family_details_edited)
            family_details_row.addWidget(edit, stretch)
        main_layout.addLayout(family_details_row)

        # Информационный баннер объединённой семьи (над analysis_table, не сдвигает её строки!)
        self.aggregate_banner = QFrame()
        self.aggregate_banner.setObjectName("aggregateBanner")
        self.aggregate_banner.setStyleSheet("""
            QFrame#aggregateBanner {
                background-color: #e7f5ff;
                border: 1px solid #74c0fc;
                border-radius: 6px;
            }
        """)
        banner_layout = QVBoxLayout(self.aggregate_banner)
        banner_layout.setContentsMargins(10, 8, 10, 8)
        banner_layout.setSpacing(6)

        self.lbl_aggregate_info = QLabel("")
        self.lbl_aggregate_info.setWordWrap(True)
        self.lbl_aggregate_info.setStyleSheet("color: #1864ab; font-size: 12px; font-weight: bold;")
        banner_layout.addWidget(self.lbl_aggregate_info)

        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        lbl_merged_name = QLabel("Название семьи:")
        lbl_merged_name.setStyleSheet("color: #1864ab; font-size: 12px; font-weight: bold;")
        name_row.addWidget(lbl_merged_name)

        self.merged_name_edit = QLineEdit()
        self.merged_name_edit.setPlaceholderText("Название объединённой семьи (для PDF-Паспорта и Excel)")
        self.merged_name_edit.setStyleSheet("""
            QLineEdit {
                background-color: #ffffff;
                color: #1a1a1a;
                border: 1px solid #74c0fc;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
            }
        """)
        self.merged_name_edit.textChanged.connect(self._on_merged_name_changed)
        name_row.addWidget(self.merged_name_edit, 1)
        banner_layout.addLayout(name_row)

        self.aggregate_banner.setVisible(False)
        main_layout.addWidget(self.aggregate_banner)

        self.v3_science_label = QLabel()
        self.v3_science_label.setTextFormat(Qt.PlainText)
        self.v3_science_label.setWordWrap(True)
        self.v3_science_label.setStyleSheet(
            "background: #e7f5ff; color: #163e63; padding: 6px 10px; border-radius: 5px;"
        )
        self.v3_science_label.hide()
        main_layout.addWidget(self.v3_science_label)

        # Крупная наглядная цветная плашка итогового вердикта (между aggregate_banner и analysis_table)
        self.verdict_banner = QFrame()
        self.verdict_banner.setObjectName("verdictBanner")
        verdict_layout = QVBoxLayout(self.verdict_banner)
        verdict_layout.setContentsMargins(14, 10, 14, 10)
        verdict_layout.setSpacing(6)

        verdict_top_row = QHBoxLayout()
        verdict_top_row.setSpacing(10)

        self.lbl_verdict_title = QLabel("")
        self.lbl_verdict_title.setWordWrap(True)
        verdict_top_row.addWidget(self.lbl_verdict_title, 1)

        self.lbl_verdict_score = QLabel("")
        self.lbl_verdict_score.setAlignment(Qt.AlignCenter)
        verdict_top_row.addWidget(self.lbl_verdict_score, 0, Qt.AlignRight | Qt.AlignVCenter)
        verdict_layout.addLayout(verdict_top_row)

        self.lbl_verdict_breed = QLabel("")
        self.lbl_verdict_breed.setWordWrap(True)
        verdict_layout.addWidget(self.lbl_verdict_breed)

        self.lbl_verdict_recommendation = QLabel("")
        self.lbl_verdict_recommendation.setWordWrap(True)
        verdict_layout.addWidget(self.lbl_verdict_recommendation)

        self.verdict_banner.setVisible(False)
        main_layout.addWidget(self.verdict_banner)

        self.quality_alerts_frame = QFrame()
        self.quality_alerts_frame.setObjectName("qualityAlertsFrame")
        self.quality_alerts_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.quality_alerts_frame.setStyleSheet(
            "#qualityAlertsFrame { background-color: #fff9db; border: 1px solid #ffd43b; "
            "border-radius: 6px; }"
            "#qualityAlertsFrame QLabel { color: #664d03; }"
        )
        quality_layout = QVBoxLayout(self.quality_alerts_frame)
        quality_layout.setContentsMargins(10, 6, 10, 6)
        self.lbl_quality_alerts = QLabel()
        self.lbl_quality_alerts.setWordWrap(True)
        self.lbl_quality_alerts.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        quality_layout.addWidget(self.lbl_quality_alerts)
        self.btn_disable_kausche = QPushButton("Отключить аномальные по Кауше")
        self.btn_disable_kausche.clicked.connect(
            lambda: self.disable_kausche_outliers_requested.emit(list(self._current_kausche_outliers))
        )
        self.btn_disable_kausche.setVisible(False)
        quality_layout.addWidget(self.btn_disable_kausche, alignment=Qt.AlignLeft)
        self.quality_alerts_frame.setVisible(False)
        main_layout.addWidget(self.quality_alerts_frame)

        self.analysis_table = QTableWidget()
        self.analysis_table.setColumnCount(5)
        self.analysis_table.setHorizontalHeaderLabels([
            "№", "Показатель", "Значение", "Баллы", "Правило расчёта"
        ])
        analysis_header = self.analysis_table.horizontalHeader()
        analysis_header.setSectionResizeMode(0, QHeaderView.Fixed)
        analysis_header.setSectionResizeMode(1, QHeaderView.Stretch)
        analysis_header.setSectionResizeMode(2, QHeaderView.Fixed)
        analysis_header.setSectionResizeMode(3, QHeaderView.Fixed)
        analysis_header.setSectionResizeMode(4, QHeaderView.Stretch)
        self.analysis_table.setColumnWidth(0, 38)
        self.analysis_table.setColumnWidth(2, 160)
        self.analysis_table.setColumnWidth(3, 112)
        self.analysis_table.setTextElideMode(Qt.ElideNone)
        self.analysis_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.analysis_table.setWordWrap(True)
        self.analysis_table.setAlternatingRowColors(True)
        self.analysis_table.setStyleSheet("""
            QTableWidget { background-color: #ffffff; gridline-color: #dddddd; font-size: 12px; color: #1a1a1a; }
            QTableWidget::item { padding: 5px; }
            QHeaderView::section { background-color: #e0e0e0; color: #222222; font-weight: bold; padding: 5px; }
        """)
        self.analysis_table.setMinimumHeight(420)
        main_layout.addWidget(self.analysis_table)

        wings_label = QLabel("📋 Результаты по крыльям (клик по строке приблизит крыло на скане)")
        wings_label.setStyleSheet("font-weight: bold; font-size: 14px; margin-top: 10px; color: #222222;")
        main_layout.addWidget(wings_label)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(7)
        self.results_table.setHorizontalHeaderLabels([
            "№", "Кубит. индекс", "% Алпатова", "Дискоид. смещ.",
            "Гантел. индекс", "Порода", "Статус"
        ])
        self._configure_results_table_headers(7)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.cellClicked.connect(self._on_table_clicked)
        self.results_table.setMinimumHeight(350)
        main_layout.addWidget(self.results_table)

        # Итоговый статистический мини-блок под results_table (не меняет rowCount results_table!)
        self.results_stats_frame = QFrame()
        self.results_stats_frame.setObjectName("resultsStatsFrame")
        self.results_stats_frame.setStyleSheet("""
            QFrame#resultsStatsFrame {
                background-color: #f8f9fa;
                border: 1px solid #ced4da;
                border-radius: 6px;
            }
        """)
        stats_layout = QVBoxLayout(self.results_stats_frame)
        stats_layout.setContentsMargins(8, 6, 8, 6)
        stats_layout.setSpacing(4)

        self.lbl_results_stats_title = QLabel("📐 Сводка по измеренным крыльям (среднее ± 1.96 стандартного отклонения)")
        self.lbl_results_stats_title.setStyleSheet("font-size: 12px; font-weight: bold; color: #2c5aa0;")
        stats_layout.addWidget(self.lbl_results_stats_title)

        self.results_stats_table = QTableWidget(4, 6)
        self.results_stats_table.setHorizontalHeaderLabels([
            "Показатель", "Среднее", "Отклонение (СКО)", "Разброс % (Kvar)", "Диапазон от", "Диапазон до"
        ])
        stats_col_tips = [
            "Название промера крыла",
            "Среднее значение по всем измеренным крыльям семьи",
            "Насколько сильно отдельные крылья отличаются от среднего (СКО)",
            "Разброс в процентах от среднего (Kvar): чем меньше, тем ровнее семья",
            "Нижняя граница расчётного диапазона",
            "Верхняя граница расчётного диапазона",
        ]
        for col_idx, tip_txt in enumerate(stats_col_tips):
            hdr_item = self.results_stats_table.horizontalHeaderItem(col_idx)
            if hdr_item is not None:
                hdr_item.setToolTip(tip_txt)
        self.results_stats_table.verticalHeader().setVisible(False)
        self.results_stats_table.verticalHeader().setDefaultSectionSize(28)
        self.results_stats_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_stats_table.setSelectionMode(QTableWidget.SingleSelection)
        self.results_stats_table.setAlternatingRowColors(True)
        self.results_stats_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results_stats_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        stats_header = self.results_stats_table.horizontalHeader()
        stats_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, 6):
            stats_header.setSectionResizeMode(col, QHeaderView.Stretch)
        self.results_stats_table.setStyleSheet("""
            QTableWidget { background-color: #ffffff; gridline-color: #dee2e6; font-size: 12px; color: #1a1a1a; }
            QTableWidget::item { padding: 3px 6px; }
            QHeaderView::section { background-color: #e9ecef; color: #212529; font-weight: bold; padding: 4px 6px; }
        """)
        self.results_stats_table.setFixedHeight(146)
        stats_layout.addWidget(self.results_stats_table)

        self.results_stats_frame.setVisible(False)
        main_layout.addWidget(self.results_stats_frame)

        main_layout.addStretch()
        scroll.setWidget(scroll_content)
        self._scroll_area = scroll
        for combo in scroll_content.findChildren(QComboBox):
            combo.installEventFilter(self)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel and isinstance(watched, QComboBox):
            # Прокрутка над закрытым списком должна двигать страницу, сохраняя выбор.
            QApplication.sendEvent(self._scroll_area.viewport(), event)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def set_graphs_widget(self, widget):
        """Установить связанный виджет графиков"""
        self.graphs_widget = widget

    def _configure_results_table_headers(self, col_count: int):
        """Настроить режимы ширины колонок таблицы крыльев."""
        header = self.results_table.horizontalHeader()
        for col in (0, 1, 2, 3, 4, 6):
            if col < col_count:
                header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        if col_count > 5:
            header.setSectionResizeMode(5, QHeaderView.Stretch)
        if col_count > 7:
            header.setSectionResizeMode(7, QHeaderView.Stretch)

    def _on_merged_name_changed(self, text: str):
        """Синхронизировать название объединённой семьи в метаданных и уведомить слушателей."""
        cleaned = (text or "").strip()
        if isinstance(self.aggregate_meta, dict):
            self.aggregate_meta["sample_name"] = cleaned
        self.merged_name_changed.emit(cleaned)

    def _on_table_clicked(self, row, col):
        """Переход к крылу по клику"""
        if getattr(self, "aggregate_mode", False):
            wing_sources = (
                self.aggregate_meta.get("wing_sources")
                if isinstance(self.aggregate_meta, dict)
                else None
            )
            if wing_sources and 0 <= row < len(wing_sources):
                src_path, _src_name, local_idx = wing_sources[row]
                self.goto_source_wing_signal.emit(str(src_path), int(local_idx))
            return
        self.goto_wing_signal.emit(row)

    def _get_aggregate_sample_name(self) -> str:
        """Вернуть актуальное название объединённой семьи (с учётом ручной правки)."""
        edited = self.merged_name_edit.text().strip() if hasattr(self, "merged_name_edit") else ""
        if edited:
            return edited
        if isinstance(self.aggregate_meta, dict):
            meta_name = (self.aggregate_meta.get("sample_name") or "").strip()
            if meta_name:
                return meta_name
        return "Сводная проба"

    def _get_aggregate_default_dir(self) -> Path:
        """Вернуть папку по умолчанию рядом с объединёнными сканами."""
        if isinstance(self.aggregate_meta, dict):
            raw_dir = self.aggregate_meta.get("default_dir")
            if raw_dir:
                return Path(raw_dir)
            source_paths = _extract_source_paths(self.aggregate_meta)
            if source_paths:
                return source_paths[0].parent
        return Path.cwd()

    def _update_aggregate_banner(self, wings_count: int):
        """Показать или скрыть информационный баннер объединённой семьи."""
        if not (self.aggregate_mode and isinstance(self.aggregate_meta, dict)):
            self.aggregate_banner.setVisible(False)
            self._last_auto_merged_name = ""
            return

        source_paths = _extract_source_paths(self.aggregate_meta)
        n_files = len(source_paths) or int(self.aggregate_meta.get("files_count", 0) or 0)
        scope_text = _format_aggregate_scope(self.aggregate_meta)
        files_preview = _format_source_files_preview(source_paths, limit=5)

        files_label = _plural_files(n_files)
        if files_preview:
            info_text = (
                f"🔗 Объединено в 1 семью: {files_label} ({scope_text}), "
                f"{wings_count} крыльев - {files_preview}"
            )
        else:
            info_text = f"🔗 Объединено в 1 семью: {files_label} ({scope_text}), {wings_count} крыльев"
        self.lbl_aggregate_info.setText(info_text)

        auto_name = (self.aggregate_meta.get("sample_name") or "").strip()
        if auto_name != self._last_auto_merged_name or not self.merged_name_edit.text().strip():
            prev_block = self.merged_name_edit.blockSignals(True)
            try:
                self.merged_name_edit.setText(auto_name)
            finally:
                self.merged_name_edit.blockSignals(prev_block)
            self._last_auto_merged_name = auto_name

        self.aggregate_banner.setVisible(True)

    def _update_verdict_banner(self, res):
        """Показать или скрыть крупную цветную плашку итогового вердикта."""
        if res is None or getattr(res, "total", 0) <= 0 or self.get_caste() == CASTE_DRONE:
            self.verdict_banner.setVisible(False)
            return

        tier = _verdict_tier_info(res.total_score, res.identified, res)
        self.verdict_banner.setStyleSheet(f"""
            QFrame#verdictBanner {{
                background-color: {tier['bg']};
                border: 2px solid {tier['border']};
                border-radius: 8px;
            }}
        """)
        self.lbl_verdict_title.setText(tier["title"])
        self.lbl_verdict_title.setStyleSheet(
            f"font-size: 15px; font-weight: bold; color: {tier['title_fg']}; background: transparent;"
        )

        max_score = getattr(res, "max_possible_score", 18)
        self.lbl_verdict_score.setText(
            f"Балл: {res.total_score} из {max_score}" if res.assessment_count else "Нет оценки"
        )
        self.lbl_verdict_score.setStyleSheet(
            f"font-size: 13px; font-weight: bold; color: {tier['badge_fg']}; "
            f"background-color: {tier['badge_bg']}; border: 1px solid {tier['border']}; "
            f"border-radius: 6px; padding: 4px 10px;"
        )

        match = sample_match(res)
        if match:
            breed_line = (
                f"{res.eval_breed_ru}   ·   В эталоне {match.matched} из {match.n} ({match.pct:.1f}%)"
                f"   ·   Интервал Уилсона 95%   {match.low:.1f}-{match.high:.1f}%"
                f"   ·   Перекрытие {match.overlap:.1f}%"
            )
        else:
            breed_line = ("Выберите эталон во вкладке «Интерпретация»." if res.assessment_count
                          else "Нет полных промеров.")
        self.lbl_verdict_breed.setTextFormat(Qt.PlainText)
        self.lbl_verdict_breed.setToolTip(SAMPLING_NOTE + "\n" + OVERLAP_NOTE if match else "")
        self.lbl_verdict_breed.setText(breed_line)
        self.lbl_verdict_breed.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #212529; background: transparent;"
        )

        recommendation = (getattr(res, "verdict_recommendation", "") or "").strip()
        self.lbl_verdict_recommendation.setText(recommendation)
        self.lbl_verdict_recommendation.setStyleSheet(
            "font-size: 12px; color: #343a40; background: transparent;"
        )
        self.lbl_verdict_recommendation.setVisible(bool(recommendation))
        self.verdict_banner.setVisible(True)

    def _update_results_stats_footer(self, res):
        """Заполнить или скрыть компактную сводную статистику под таблицей крыльев."""
        if res is None or res.assessment_count <= 0:
            self.results_stats_table.clearContents()
            self.results_stats_frame.setVisible(False)
            return

        self.lbl_results_stats_title.setText(
            f"📐 Сводка по измеренным крыльям: N = {res.assessment_count} (среднее ± 1.96 стандартного отклонения)"
        )

        stats = res.drone_result or res
        rows_spec = [
            ("Кубитальный индекс (CI)", stats.ci, "ci"),
            ("% Алпатова", res.alpatov, "alpatov"),
            ("Дискоидальное смещение (DsA °)", stats.dsa, "dsa"),
            ("Гантельный индекс (HI)", stats.hi, "hi"),
        ]

        bold_font = QFont("Arial", 11, QFont.Bold)
        normal_font = QFont("Arial", 11)

        for row_idx, (label, stat, kind) in enumerate(rows_spec):
            values = getattr(stat, "values", None) or []
            if values:
                std_r = round(stat.std, 3)
                ci95_lo = stat.mean - 1.96 * std_r
                ci95_hi = stat.mean + 1.96 * std_r
                if kind == "alpatov":
                    mean_txt = f"{stat.mean:.1f}%"
                    std_txt = f"{std_r:.2f}%"
                    cv_txt = f"{stat.cv:.1f}%"
                    lo_txt = f"{ci95_lo:.1f}%"
                    hi_txt = f"{ci95_hi:.1f}%"
                    actual_range = f"{stat.min_val:.1f}% .. {stat.max_val:.1f}%"
                elif kind == "dsa":
                    mean_txt = f"{stat.mean:+.3f}°"
                    std_txt = f"{std_r:.3f}°"
                    cv_txt = f"{stat.cv:.1f}%" if abs(stat.mean) >= 0.5 else "-"
                    lo_txt = f"{ci95_lo:+.3f}°"
                    hi_txt = f"{ci95_hi:+.3f}°"
                    actual_range = f"{stat.min_val:+.3f}° .. {stat.max_val:+.3f}°"
                else:
                    mean_txt = f"{stat.mean:.3f}"
                    std_txt = f"{std_r:.3f}"
                    cv_txt = f"{stat.cv:.1f}%"
                    lo_txt = f"{ci95_lo:.3f}"
                    hi_txt = f"{ci95_hi:.3f}"
                    actual_range = f"{stat.min_val:.3f} .. {stat.max_val:.3f}"

                tooltip = (
                    f"{label} (измерено крыльев: {len(values)})\n"
                    f"Самое маленькое и самое большое крыло в пробе: {actual_range}\n"
                    f"Расчётный диапазон (среднее ± 1.96 * СКО): {lo_txt} .. {hi_txt}"
                )
                if kind == "dsa" and abs(stat.mean) < 0.5:
                    tooltip += f"\nРазброс % (Kvar) не показывается, когда среднее близко к 0° (расчётное: {stat.cv:.1f}%)"
                cells = [label, mean_txt, std_txt, cv_txt, lo_txt, hi_txt]
            else:
                tooltip = f"{label}: нет валидных данных"
                cells = [label, "-", "-", "-", "-", "-"]

            for col_idx, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tooltip)
                item.setForeground(QColor("#1a1a1a"))
                if col_idx == 0:
                    item.setFont(bold_font)
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                elif col_idx == 1:
                    item.setFont(bold_font)
                    item.setTextAlignment(Qt.AlignCenter)
                else:
                    item.setFont(normal_font)
                    item.setTextAlignment(Qt.AlignCenter)
                self.results_stats_table.setItem(row_idx, col_idx, item)

        self.results_stats_frame.setVisible(True)

    def _apply_analysis_row_decor(
        self,
        row: int,
        item_param: QTableWidgetItem,
        item_value: QTableWidgetItem,
        item_score: QTableWidgetItem,
        score,
        rule: str = "",
        status_color: Optional[str] = None,
        tooltip: str = "",
    ):
        """Оформить 5-ю колонку правила, светофорную подсветку (col 2 и col 3) и подсказки."""
        if status_color and status_color in TRAFFIC_LIGHT_STYLES:
            bg_hex, fg_hex = TRAFFIC_LIGHT_STYLES[status_color]
            bg_color = QColor(bg_hex)
            fg_color = QColor(fg_hex)
            item_value.setBackground(bg_color)
            item_value.setForeground(fg_color)
            if score != "":
                item_score.setBackground(bg_color)
                item_score.setForeground(fg_color)
                item_score.setFont(QFont("Arial", 11, QFont.Bold))

        item_rule = QTableWidgetItem(str(rule) if rule else "")
        item_rule.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        item_rule.setForeground(QColor("#495057"))
        item_rule.setFont(QFont("Arial", 10))
        self.analysis_table.setItem(row, 4, item_rule)

        tip_text = (tooltip or "").strip()
        if tip_text:
            for item in (item_param, item_value, item_score, item_rule):
                item.setToolTip(tip_text)
        elif rule:
            item_rule.setToolTip(str(rule))

    def _add_row(
        self,
        num,
        param,
        value,
        score="",
        rule: str = "",
        status_color: Optional[str] = None,
        tooltip: str = "",
    ):
        row = self.analysis_table.rowCount()
        self.analysis_table.insertRow(row)

        item_num = QTableWidgetItem(str(num) if num else "")
        item_num.setTextAlignment(Qt.AlignCenter)
        item_num.setForeground(QColor("#1a1a1a"))
        self.analysis_table.setItem(row, 0, item_num)

        item_param = QTableWidgetItem(param)
        item_param.setForeground(QColor("#1a1a1a"))
        font_b = QFont("Arial", 11, QFont.Bold) if num else QFont("Arial", 11)
        item_param.setFont(font_b)
        self.analysis_table.setItem(row, 1, item_param)

        item_value = QTableWidgetItem(str(value))
        item_value.setTextAlignment(Qt.AlignCenter)
        item_value.setForeground(QColor("#1a1a1a"))
        self.analysis_table.setItem(row, 2, item_value)

        item_score = QTableWidgetItem(str(score) if score != "" else "")
        item_score.setTextAlignment(Qt.AlignCenter)
        if score != "" and isinstance(score, (int, float)):
            if score > 0:
                item_score.setForeground(QColor("#2b8a3e"))
            elif score < 0:
                item_score.setForeground(QColor("#c92a2a"))
            else:
                item_score.setForeground(QColor("#444444"))
        else:
            item_score.setForeground(QColor("#444444"))
        self.analysis_table.setItem(row, 3, item_score)

        self._apply_analysis_row_decor(
            row,
            item_param,
            item_value,
            item_score,
            score,
            rule=rule,
            status_color=status_color,
            tooltip=tooltip,
        )
        return row

    def _add_subrow(
        self,
        param,
        value,
        score="",
        rule: str = "",
        status_color: Optional[str] = None,
        tooltip: str = "",
    ):
        row = self.analysis_table.rowCount()
        self.analysis_table.insertRow(row)

        self.analysis_table.setItem(row, 0, QTableWidgetItem(""))

        item_param = QTableWidgetItem(f"  • {param}")
        item_param.setForeground(QColor("#444444"))
        self.analysis_table.setItem(row, 1, item_param)

        item_value = QTableWidgetItem(str(value))
        item_value.setTextAlignment(Qt.AlignCenter)
        item_value.setForeground(QColor("#1a1a1a"))
        self.analysis_table.setItem(row, 2, item_value)

        item_score = QTableWidgetItem(str(score) if score != "" else "")
        item_score.setTextAlignment(Qt.AlignCenter)
        if score != "" and isinstance(score, (int, float)):
            if score > 0:
                item_score.setForeground(QColor("#2b8a3e"))
            elif score < 0:
                item_score.setForeground(QColor("#c92a2a"))
            else:
                item_score.setForeground(QColor("#444444"))
        else:
            item_score.setForeground(QColor("#444444"))
        self.analysis_table.setItem(row, 3, item_score)

        self._apply_analysis_row_decor(
            row,
            item_param,
            item_value,
            item_score,
            score,
            rule=rule,
            status_color=status_color,
            tooltip=tooltip,
        )
        return row

    @staticmethod
    def calculate_analysis_results(image_data: ImageData, target_breed: str = None):
        """Рассчитать результаты анализа без обновления UI (через единый ColonyAnalysisService)."""
        if not image_data or not getattr(image_data, "wings", None):
            return None
        return ColonyAnalysisService.analyze_image(image_data, target_breed=target_breed, reanalyze_wings=True)

    def _on_queen_number_edited(self, text: str):
        cleaned = (text or "").strip()
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            self.aggregate_meta["queen_number"] = cleaned
        elif self.current_data is not None and hasattr(self.current_data, "queen_number"):
            self.current_data.queen_number = cleaned
        self.queen_number_changed.emit(cleaned)

    def get_queen_number(self) -> str:
        if hasattr(self, "queen_number_edit"):
            txt = (self.queen_number_edit.text() or "").strip()
            if txt:
                return txt
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            return str(self.aggregate_meta.get("queen_number") or "").strip()
        if self.current_data is not None:
            return str(getattr(self.current_data, "queen_number", "") or "").strip()
        return ""

    def _sync_queen_number_edit(self):
        if not hasattr(self, "queen_number_edit"):
            return
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            val = str(self.aggregate_meta.get("queen_number") or "")
        elif self.current_data is not None:
            val = str(getattr(self.current_data, "queen_number", "") or "")
        else:
            val = ""
        if self.queen_number_edit.text() != val:
            self.queen_number_edit.blockSignals(True)
            self.queen_number_edit.setText(val)
            self.queen_number_edit.blockSignals(False)

    def _family_details(self):
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            return self.aggregate_meta.get("apiary", ""), self.aggregate_meta.get("notes", "")
        return getattr(self.current_data, "apiary", ""), getattr(self.current_data, "notes", "")

    def _sync_family_details(self):
        apiary, notes = self._family_details()
        self.apiary_edit.setEnabled(self.current_data is not None)
        self.notes_edit.setEnabled(self.current_data is not None)
        self.apiary_edit.setText(apiary or "")
        self.notes_edit.setText(notes or "")

    def _on_family_details_edited(self):
        apiary = self.apiary_edit.text().strip()
        notes = self.notes_edit.text().strip()
        if (apiary, notes) == self._family_details():
            return
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            self.aggregate_meta.update(apiary=apiary, notes=notes)
        elif self.current_data is not None and not self.aggregate_mode:
            self.current_data.apiary = apiary
            self.current_data.notes = notes
        else:
            return
        self.family_details_changed.emit(apiary, notes)

    def _on_tergite_color_combo_changed(self, _index: int):
        val = str(self.tergite_color_combo.currentData() or "").strip()
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            self.aggregate_meta["tergite_color"] = val
        elif self.current_data is not None and hasattr(self.current_data, "tergite_color"):
            self.current_data.tergite_color = val
        self.tergite_color_changed.emit(val)

    def get_tergite_color(self) -> str:
        if hasattr(self, "tergite_color_combo"):
            val = str(self.tergite_color_combo.currentData() or "").strip()
            if val:
                return val
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            return str(self.aggregate_meta.get("tergite_color") or "").strip()
        if self.current_data is not None:
            return str(getattr(self.current_data, "tergite_color", "") or "").strip()
        return ""

    def _sync_tergite_color_combo(self):
        if not hasattr(self, "tergite_color_combo"):
            return
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            val = str(self.aggregate_meta.get("tergite_color") or "").strip()
        elif self.current_data is not None:
            val = str(getattr(self.current_data, "tergite_color", "") or "").strip()
        else:
            val = ""
        idx = self.tergite_color_combo.findData(val)
        if idx < 0:
            idx = 0
        if idx != self.tergite_color_combo.currentIndex():
            self.tergite_color_combo.blockSignals(True)
            self.tergite_color_combo.setCurrentIndex(idx)
            self.tergite_color_combo.blockSignals(False)

    def _on_comb_age_combo_changed(self, _index: int):
        age = self.get_comb_age()
        if isinstance(self.aggregate_meta, dict):
            self.aggregate_meta["comb_age"] = age
        elif isinstance(self.current_data, ImageData):
            self.current_data.comb_age = age
        self.comb_age_changed.emit(age)

    def get_comb_age(self) -> str:
        return str(self.comb_age_combo.currentData() or "")

    def _sync_comb_age_combo(self):
        if isinstance(self.aggregate_meta, dict):
            age = self.aggregate_meta.get("comb_age", "")
        else:
            age = getattr(self.current_data, "comb_age", "")
        index = max(0, self.comb_age_combo.findData(age or ""))
        blocked = self.comb_age_combo.blockSignals(True)
        try:
            self.comb_age_combo.setCurrentIndex(index)
        finally:
            self.comb_age_combo.blockSignals(blocked)

    def _analyze_current_sample(self, mating_mode: str, *, reanalyze_wings: bool = False):
        return analyze_sample(
            self.current_data, self.aggregate_meta,
            caste=self.get_caste(), science_mode=self.is_science_mode(),
            mating_mode=mating_mode, target_breed=self.target_breed,
            breed_score_mode=self.breed_score_mode, comb_age=self.get_comb_age(),
            reanalyze_wings=reanalyze_wings,
        )

    def get_caste(self) -> str:
        return self.caste_combo.currentData()

    def set_caste(self, caste: str, refresh: bool = True):
        index = self.caste_combo.findData(normalize_caste(caste))
        if index != self.caste_combo.currentIndex():
            with QSignalBlocker(self.caste_combo):
                self.caste_combo.setCurrentIndex(index)
            if refresh:
                self._refresh_sample_mode()

    def is_science_mode(self) -> bool:
        return self.science_mode_checkbox.isChecked()

    def set_science_mode(self, enabled: bool, refresh: bool = True):
        if self.is_science_mode() != bool(enabled):
            with QSignalBlocker(self.science_mode_checkbox):
                self.science_mode_checkbox.setChecked(bool(enabled))
            if refresh:
                self._refresh_sample_mode()

    def _on_sample_mode_changed(self, _value):
        # Главное окно может пересчитать пробу в обработчике сигнала.
        # Для пустой пробы last_result останется None даже после пересчёта.
        revision = self._statistics_revision
        if self.sender() is self.caste_combo:
            self.caste_changed.emit(self.get_caste())
        else:
            self.science_mode_changed.emit(self.is_science_mode())
        if self._statistics_revision == revision:
            self._refresh_sample_mode()

    def _refresh_sample_mode(self):
        self.update_statistics(self.current_data, aggregate_meta=self.aggregate_meta)

    def _sync_hindwing_inputs(self):
        self.hindwing_row.setVisible(self.get_caste() == CASTE_DRONE)
        self.hindwing_row.setEnabled(self.current_data is not None and not self.aggregate_mode)
        self.hindwing_row.setToolTip("Введите промеры для каждого скана отдельно." if self.aggregate_mode else "")
        if self.aggregate_mode:
            meta = self.aggregate_meta or {}
            counts = meta.get("hamuli_counts", [])
            flags = meta.get("extra_venation_flags", [])
        else:
            counts = getattr(self.current_data, "hamuli_counts", [])
            flags = getattr(self.current_data, "extra_venation_flags", [])
        counts = counts or []
        flags = flags or []
        with QSignalBlocker(self.hamuli_input):
            self.hamuli_input.setText(" ".join(map(str, counts)))
        positive = self._set_venation_count(counts, sum(flag == 1 for flag in flags))
        if flags and len(flags) != len(counts):
            normalized = [i < positive for i in range(len(counts))]
            if self.aggregate_mode:
                self.aggregate_meta["extra_venation_flags"] = normalized
            else:
                self.current_data.extra_venation_flags = normalized
        self.hamuli_input.setToolTip("")
        self.hamuli_input.setStyleSheet("")
        self.extra_venation_spin.setEnabled(True)

    def _set_venation_count(self, counts, positive):
        with QSignalBlocker(self.extra_venation_spin):
            self.extra_venation_spin.setMaximum(len(counts) or 1000)
            self.extra_venation_spin.setValue(positive)
        return self.extra_venation_spin.value()

    def _hamuli_values(self):
        counts = []
        for token in filter(None, re.split(r"[\s,;]+", self.hamuli_input.text())):
            if not re.fullmatch(r"\d+", token):
                return None
            try:
                count = int(token)
            except ValueError:
                return None
            if not 1 <= count <= 60:
                return None
            counts.append(count)
        return counts

    def _hindwing_edited(self, value=None):
        if self.current_data is None or self.aggregate_mode or self.get_caste() != CASTE_DRONE:
            return
        counts = self._hamuli_values()
        message = "Введите число зацепок для каждого крыла: целое число от 1 до 60." if counts is None else ""
        self.hamuli_input.setToolTip(message)
        self.hamuli_input.setStyleSheet("border: 1px solid #b91c1c;" if message else "")
        self.extra_venation_spin.setEnabled(counts is not None)
        if counts is None:
            self.v3_science_label.setText(message)
            self.v3_science_label.show()
            return
        # При наборе "999" первый символ корректен, но сохранять его как замер нельзя.
        if isinstance(value, str) and self.hamuli_input.isModified():
            self._update_science_label(self.last_result)
            return
        positive = self._set_venation_count(counts, self.extra_venation_spin.value())
        flags = [i < positive for i in range(len(counts))]
        if counts == self.current_data.hamuli_counts and flags == self.current_data.extra_venation_flags:
            self._update_science_label(self.last_result)
            return
        self.current_data.hamuli_counts = counts
        self.current_data.extra_venation_flags = flags
        drone_result = None
        if self.last_result is not None:
            wings = [wing for wing in self.current_data.wings if not wing.template_points_pending]
            drone_result = analyze_drone_colony(
                wings, target_breed=self.last_result.eval_breed, hamuli_counts=counts,
                auto_reference=self.target_breed not in DRONE_BREED_STANDARDS,
                extra_venation_flags=self.current_data.extra_venation_flags, image_dpi=self.current_data.dpi,
            )
            self.last_result.drone_result = drone_result
        self._update_science_label(self.last_result)
        self.hindwing_changed.emit(self.current_data, drone_result)

    def _update_science_label(self, res):
        lines = []
        if self.get_caste() == CASTE_DRONE:
            drone = getattr(res, "drone_result", None)
            if drone is None:
                lines.append("Трутни. Для оценки отцовской семьи нужны промеры крыльев.")
            else:
                lines.append(f"Трутни. {drone.verdict_title}. {drone.reference_label}.")
                if drone.valid_count < MIN_ADVICE_WINGS and drone.recommendations:
                    lines.append(drone.recommendations[0])
                if drone.valid_count:
                    lines.append(f"Ниже 11 класса (кубитальный индекс < 1.40): {drone.below_class_11_pct:.1f}% "
                                 f"({drone.below_class_11_count} из {drone.valid_count}).")
                hindwing = drone.hindwing
                if hindwing is None or hindwing.mean_hamuli is None:
                    lines.append("Зацепки на заднем крыле: нет замеров.")
                else:
                    lo, hi = hindwing.hamuli_range
                    lines.append(f"Зацепки на заднем крыле: в среднем {hindwing.mean_hamuli:.1f}, "
                                 f"обычный диапазон {lo}-{hi}.")
                if hindwing is not None and hindwing.extra_venation_pct is not None:
                    lines.append(f"Добавочные жилки: {hindwing.extra_venation_count} из "
                                 f"{hindwing.extra_venation_total} крыльев ({hindwing.extra_venation_pct:.1f}%).")
            if not self.hamuli_input.text().strip() and self.extra_venation_spin.value() > 0:
                lines.append("Для расчёта доли добавочных жилок введите зацепки задних крыльев.")
        if self.is_science_mode():
            science = getattr(res, "multivariate_result", None)
            centroid = science.centroid_result if science is not None else None
            if science is not None:
                lines.append(f"В научном расчёте учтено крыльев: {science.valid_wing_count} из {res.valid_count}.")
            if science is None and res is not None:
                lines.append("Наука / НИИ. Не удалось сравнить промеры с породными эталонами.")
            elif centroid is None:
                lines.append("Наука / НИИ. Нет пригодных крыльев для сравнения с эталонами.")
            elif centroid.is_outlier:
                lines.append("Наука / НИИ. Промеры сильно отличаются даже от ближайшего эталона. Проверьте точки.")
            else:
                ranked = []
                for rank, breed in enumerate((centroid.best_breed, centroid.second_breed), 1):
                    if breed:
                        ranked.append(f"{rank}. {format_breed_ru(breed, short=True)} "
                                      f"{centroid.posteriors_pct[breed]:.1f}% "
                                      f"(расстояние Махаланобиса {centroid.distances[breed]:.2f})")
                lines.append("Наука / НИИ. Вероятности по средним промерам семьи: " + ", ".join(ranked) + ".")
            cva = getattr(science, "cva_summary", None)
            if cva:
                axes = []
                ratios = cva.get("cva_explained_variance", ())
                for index, axis in enumerate(("CV1", "CV2")):
                    if cva.get(axis) is not None:
                        share = f" ({ratios[index]:.1%} дисперсии)" if index < len(ratios) else ""
                        axes.append(f"{axis} = {cva[axis]:.2f}{share}")
                if axes:
                    lines.append("CVA: " + ", ".join(axes))
        self.v3_science_label.setText("\n".join(lines))
        self.v3_science_label.setVisible(bool(lines))

    def _update_quality_alerts(self, res):
        self._current_kausche_outliers = list(res.kausche_outliers) if res is not None else []
        messages = []
        if self._current_kausche_outliers:
            numbers = ", ".join(map(str, self._current_kausche_outliers))
            messages.append(
                f"Угол Кауше вне 145-157° у крыльев № {numbers}. "
                "Проверьте, не повреждено ли крыло, не сложено ли оно и точно ли стоят точки 5-7."
            )
        if res is not None:
            summary = (res.bimodality or {}).get("summary_ru")
            if summary:
                messages.append(summary)
            if res.wing_span_mm_mean is not None:
                messages.append(mean_segment_text(res.wing_span_mm_mean))
            if res.wing_size_warning:
                messages.append(res.wing_size_warning)
        self.lbl_quality_alerts.setText("\n".join(messages))
        self.btn_disable_kausche.setVisible(bool(self._current_kausche_outliers))
        self.quality_alerts_frame.setVisible(bool(messages))

    def _on_p4_style_combo_changed(self, _index: int):
        style = normalize_p4_style(self.p4_style_combo.currentData())
        if style == self.p4_style:
            return
        self.p4_style = style
        self.p4_style_changed.emit(style)

    def set_p4_style(self, style: str):
        norm = normalize_p4_style(style)
        self.p4_style = norm
        if hasattr(self, "p4_style_combo"):
            idx = self.p4_style_combo.findData(norm)
            if idx >= 0 and idx != self.p4_style_combo.currentIndex():
                self.p4_style_combo.blockSignals(True)
                self.p4_style_combo.setCurrentIndex(idx)
                self.p4_style_combo.blockSignals(False)

    def _on_score_mode_combo_changed(self, _index: int):
        mode = normalize_breed_score_mode(self.score_mode_combo.currentData())
        if mode == self.breed_score_mode:
            return
        self.breed_score_mode = mode
        revision = self._statistics_revision
        self.breed_score_mode_changed.emit(mode)
        if self._statistics_revision == revision and self.current_data is not None:
            self.update_statistics(
                self.current_data,
                target_breed=self.target_breed,
                aggregate_meta=self.aggregate_meta,
                mating_mode=self.mating_mode,
                breed_score_mode=self.breed_score_mode,
            )

    def set_breed_score_mode(self, mode: str, refresh: bool = False):
        norm = normalize_breed_score_mode(mode)
        self.breed_score_mode = norm
        if hasattr(self, "score_mode_combo"):
            idx = self.score_mode_combo.findData(norm)
            if idx >= 0 and idx != self.score_mode_combo.currentIndex():
                self.score_mode_combo.blockSignals(True)
                self.score_mode_combo.setCurrentIndex(idx)
                self.score_mode_combo.blockSignals(False)
        if refresh and self.current_data is not None:
            self.update_statistics(
                self.current_data,
                target_breed=self.target_breed,
                aggregate_meta=self.aggregate_meta,
                mating_mode=self.mating_mode,
                breed_score_mode=self.breed_score_mode,
            )

    def update_statistics(
        self,
        image_data,
        target_breed: str = None,
        aggregate_meta: Optional[dict] = None,
        mating_mode: Optional[str] = None,
        breed_score_mode: Optional[str] = None,
    ):
        """Обновить статистику для изображения или списка крыльев."""
        self._statistics_revision += 1
        if target_breed is not None:
            self.target_breed = target_breed
        if mating_mode is not None:
            self.mating_mode = mating_mode
        if breed_score_mode is not None:
            self.set_breed_score_mode(breed_score_mode, refresh=False)
        effective_mating_mode = self.mating_mode
        if mating_mode is None and isinstance(aggregate_meta, dict) and aggregate_meta.get("mating_mode"):
            effective_mating_mode = str(aggregate_meta.get("mating_mode"))
        is_free_mated = (effective_mating_mode == "free_mated")
        effective_score_mode = normalize_breed_score_mode(self.breed_score_mode)

        self.current_data = image_data
        self.aggregate_mode = isinstance(image_data, list)
        self.aggregate_meta = aggregate_meta if self.aggregate_mode else None
        self._sync_hindwing_inputs()
        self._sync_queen_number_edit()
        self._sync_tergite_color_combo()
        self._sync_comb_age_combo()
        self._sync_family_details()

        self.analysis_table.setRowCount(0)
        self.results_table.setRowCount(0)

        wings = image_data if self.aggregate_mode else getattr(image_data, "wings", None)
        self._update_aggregate_banner(len(wings) if wings else 0)

        if not wings:
            self.last_result = None
            self._update_science_label(None)
            self._update_verdict_banner(None)
            self._update_quality_alerts(None)
            self._update_results_stats_footer(None)
            self.results_table.setColumnCount(7)
            self.results_table.setHorizontalHeaderLabels([
                "№", "Кубит. индекс", "% Алпатова", "Дискоид. смещ.",
                "Гантел. индекс", "Порода", "Статус"
            ])
            self._configure_results_table_headers(7)
            if self.graphs_widget:
                self.graphs_widget.clear_graphs("Нет данных")
            return

        res = self._analyze_current_sample(effective_mating_mode, reanalyze_wings=True)
        self.last_result = res
        self._update_science_label(res)
        self._update_quality_alerts(res)

        # Обновляем крупную цветную плашку вердикта над analysis_table
        self._update_verdict_banner(res)

        # Заполняем таблицу анализа (строка 0, колонка 2 строго = число крыльев!)
        wings_info = str(res.assessment_count)
        if res.total > res.assessment_count:
            wings_info += f" (без промеров: {res.total - res.assessment_count})"
        if res.disabled_wings_count > 0:
            wings_info += f" (отключено: {res.disabled_wings_count})"
        self._add_row(
            1,
            "Количество крыльев в расчёте",
            wings_info,
            rule="С полными промерами (минимум 24, ориентир 30)",
            tooltip=(
                f"Всего крыльев: {res.total_wings_all}, учтено: {res.assessment_count}, "
                f"отключено: {res.disabled_wings_count}. Для оценки семьи нужно 24-30 крыльев."
            ),
        )

        drone = res.drone_result
        if not res.assessment_count:
            self._add_row(2, "Заключение", "Нет пригодных крыльев", status_color="gray")
        elif drone is not None:
            self._add_drone_rows(drone)
        else:
            self._add_worker_rows(res, is_free_mated, effective_score_mode)

        self._update_measurement_tables(res, wings)

    def _add_drone_rows(self, drone):
        standard = DRONE_BREED_STANDARDS.get(drone.target_breed)
        rule = "Выберите породу" if not standard else f"Средний CI от {standard['min_mean_ci']:.2f}"
        self._add_row(2, "Трутни. Средний кубитальный индекс (CI)", f"{drone.ci.mean:.3f}",
                      rule=f"{rule}. {drone.reference_label}.")
        self._add_row(3, "Ниже 11 класса (CI < 1.40)", drone.below_class_11_count,
                      rule=f"{drone.below_class_11_pct:.1f}% измеренных крыльев")
        if drone.breed_fit_pct is not None:
            self._add_row(4, "Прошли индивидуальный порог", f"{drone.breed_fit_pct:.1f}%",
                          rule=f"CI от {standard['min_wing_ci']:.2f}" if standard else "")
        for title, stats in (("Дискоидальное смещение (DsA)", drone.dsa), ("Гантельный индекс (HI)", drone.hi)):
            self._add_subrow(title, f"{stats.mean:.3f}" if stats.values else "-", rule="Для справки")
        self._add_row(5, "Заключение об отцовской семье", drone.verdict_title,
                      rule=" ".join(drone.recommendations), status_color="gray")

    def _add_worker_rows(self, res, is_free_mated, effective_score_mode):
        self._add_row(
            2,
            "Крылья вне учитываемых эталонов",
            f"{res.not_identified} ({res.not_id_pct:.1f}%)",
            res.penalty_not_id,
            rule="-1 балл за каждые 5% (округление)",
            status_color=_penalty_status_color(res.penalty_not_id, res.assessment_count),
            tooltip=(
                "Крылья, которые по сочетанию CI, DsA и HI не попали ни в один стандарт чистых пород.\n"
                "Правило «Порода по крыльям» v.2.5: -1 балл за каждые 5% таких крыльев (с округлением).\n"
                "0 б. = зелёный, -1..-2 б. = оранжевый, <= -3 б. = красный."
            ),
        )

        self._add_row(
            3,
            "Главные промеры крыла (среднее ± точность):",
            "",
            rule="Среднее ± точность среднего (SE)",
        )
        self._add_subrow(
            "кубитальный индекс (CI)",
            f"{res.ci.mean:.3f} ± {res.ci.sem:.3f}",
            f"{res.alpatov_pct:.1f}% Алпатов",
            rule="CI = dist(5,6)/dist(6,7); % Алпатова (v.2.5)",
            tooltip=(
                f"Кубитальный индекс (CI): среднее = {res.ci.mean:.3f}, СКО = {res.ci.std:.3f}, "
                f"Kvar = {res.ci.cv:.1f}%, факт. диапазон = {res.ci.min_val:.3f}..{res.ci.max_val:.3f}.\n"
                f"Классический % Алпатова (100 / CI) = {res.alpatov_classic_pct:.1f}%."
            ),
        )
        rutt = res.ruttner
        rutt_badge = f"-:{rutt.get('minus', 0)} / 0:{rutt.get('zero', 0)} / +:{rutt.get('plus', 0)}"
        self._add_subrow(
            "дискоидальное смещение (DsA)",
            f"{res.dsa.mean:+.3f}° ± {res.dsa.sem:.3f}°",
            rutt_badge,
            rule="Классы Руттнера: - (< -0.5°), около 0° (-0.5..+0.5°), + (> +0.5°)",
            tooltip=(
                f"Дискоидальное смещение (DsA): среднее = {res.dsa.mean:+.3f}°, СКО = {res.dsa.std:.3f}°, "
                f"факт. диапазон = {res.dsa.min_val:+.3f}°..{res.dsa.max_val:+.3f}°.\n"
                f"По Руттнеру: отр. {rutt.get('pct_minus', 0.0):.1f}%, нейтр. {rutt.get('pct_zero', 0.0):.1f}%, "
                f"полож. {rutt.get('pct_plus', 0.0):.1f}%.\n"
                "Класс 0 - около 0° (-0.5..+0.5°). Сюда попадают и крылья "
                "с отрицательным смещением от -0.5° до 0.0° у Среднерусской породы."
            ),
        )
        self._add_subrow(
            "гантельный индекс (HI)",
            f"{res.hi.mean:.3f} ± {res.hi.sem:.3f}",
            rule="HI = dist(5,7) / dist(3,4)",
            tooltip=(
                f"Гантельный индекс (HI): среднее = {res.hi.mean:.3f}, СКО = {res.hi.std:.3f}, "
                f"Kvar = {res.hi.cv:.1f}%, факт. диапазон = {res.hi.min_val:.3f}..{res.hi.max_val:.3f}."
            ),
        )

        self._add_row(
            4,
            "Распределение крыльев по породам:",
            "",
            rule="Эталоны могут пересекаться. Одно крыло может подходить нескольким.",
        )
        for breed_name in BREEDS:
            br = BREEDS[breed_name]
            observed = sample_match(res, breed_name)
            rule = (f"Доля {observed.pct:.1f}%   ·   Перекрытие {observed.overlap:.1f}%"
                    if observed else "Нет полных промеров")
            self._add_subrow(
                format_breed_ru(breed_name),
                res.breed_counts.get(breed_name, 0),
                rule=rule,
                tooltip=(
                    f"Эталон {format_breed_ru(breed_name)}: "
                    f"CI {br['CI'][0]:.2f}..{br['CI'][1]:.2f}, "
                    f"DsA {br['DsA'][0]:+.2f}°..{br['DsA'][1]:+.2f}°, "
                    f"HI {br['HI'][0]:.3f}..{br['HI'][1]:.3f}.\n"
                    + (f"Интервал Уилсона 95% от {observed.low:.1f}% до {observed.high:.1f}%.\n"
                       + SAMPLING_NOTE if observed else rule)
                ),
            )

        dominant_rule = "Порода с наибольшим числом крыльев (при равенстве - по совпадению)"
        if res.eval_breed and res.dominant_breed and res.eval_breed != res.dominant_breed:
            dominant_rule = f"Оценка по выбранной породе: {res.eval_breed_ru}"
        self._add_row(
            5,
            "Основная порода",
            res.dominant_breed_ru if res.dominant_breed else "Нет совпадений",
            rule=dominant_rule,
        )

        id_pct_display = round(res.breed_match_pct, 1)
        max_score_hint = getattr(res, "max_possible_score", 18)
        has_90_pct_hint = (90.0 <= res.breed_match_pct < 100.0 and id_pct_display < 100.0)
        prob_parts = getattr(res, "breed_prob_parts", None) or {}
        parts_inline = ""
        parts_tip_line = ""
        if prob_parts:
            p_ci = prob_parts.get("ci", 0.0) * 100.0
            p_dsa = prob_parts.get("dsa", 0.0) * 100.0
            p_hi = prob_parts.get("hi", 0.0) * 100.0
            parts_inline = f"CI {p_ci:.0f}% × DsA {p_dsa:.0f}% × HI {p_hi:.0f}%"
            parts_tip_line = (
                f"\nПерекрытие по промерам: "
                f"CI {p_ci:.1f}% × DsA {p_dsa:.1f}% × HI {p_hi:.1f}% = {id_pct_display:.1f}%."
            )

        if effective_score_mode == BREED_SCORE_MODE_THRESHOLD_90:
            breed_match_rule = (
                f"{parts_inline} | +5 от 90%, -1 за 10% (испр. порог)"
                if parts_inline
                else "+5 от 90%, +4 от 80%, -1 за каждые 10% вниз (испр. порог)"
            )
            breed_match_tooltip = (
                f"{OVERLAP_NOTE}{parts_tip_line}\n"
                "Включён исправленный порог п.6: 90.0-100.0% = +5 б., 80.0-89.9% = +4 б., "
                "70.0-79.9% = +3 б., 60.0-69.9% = +2 б., 50.0-59.9% = +1 б., 40.0-49.9% = 0 б., 0% = -5 б."
            )
            if has_90_pct_hint:
                breed_match_tooltip += (
                    f"\n\nДля справки: по строгому Excel «Порода по крыльям» v.2.5 за {id_pct_display:.1f}% "
                    f"ставится +4 б. (итого {res.total_score - 1} из {max_score_hint})."
                )
        else:
            hint_90_text = (
                f"В «Порода по крыльям» v.2.5 5 баллов дают только за ровно 100%; "
                f"при учёте >90% как 5 б. будет +5 (итого {res.total_score + 1} из {max_score_hint})"
            )
            breed_match_rule = (
                f"{parts_inline} | +5 за 100%, -1 за 10%"
                if parts_inline
                else "+5 за 100%, -1 за каждые 10% вниз"
            )
            if has_90_pct_hint:
                breed_match_rule = f"{breed_match_rule} ({hint_90_text})"
            breed_match_tooltip = (
                f"{OVERLAP_NOTE}{parts_tip_line}\n"
                "Формула «Порода по крыльям» v.2.5: 100% = +5 б., 90-99.9% = +4 б., 80-89.9% = +3 б., "
                "70-79.9% = +2 б., 60-69.9% = +1 б., 50-59.9% = 0 б., <50% = отрицательный балл."
            )
            if has_90_pct_hint:
                breed_match_tooltip += f"\n\n{hint_90_text}."
        self._add_row(
            6,
            "Перекрытие диапазонов",
            f"{id_pct_display:.1f}%" if res.eval_breed else "-",
            res.breed_score,
            rule=breed_match_rule if res.eval_breed else "Нет выбранного эталона",
            status_color=_breed_score_status_color(res.breed_score),
            tooltip=breed_match_tooltip,
        )

        match = sample_match(res)
        if match:
            self._add_subrow(
                "В эталоне по трём промерам", f"{match.matched} из {match.n}",
                rule=f"Доля {match.pct:.1f}% без дополнительных допусков",
                tooltip="В знаменателе только активные крылья с тремя промерами.",
            )
            self._add_subrow(
                "Интервал Уилсона 95%", f"{match.low:.1f}-{match.high:.1f}%",
                rule="Для доли при случайном отборе разных пчёл",
                tooltip=SAMPLING_NOTE,
            )
            if is_free_mated and len(res.wings_in_eval_breed) != match.matched:
                self._add_subrow(
                    "С допуском режима", f"{len(res.wings_in_eval_breed)} из {match.n}",
                    rule="Допуск не меняет долю по исходному эталону",
                )

        self._add_row(
            7,
            "Однородность семьи (ровность признаков) по:",
            "",
            rule="По разбросу крыльев (Kvar = СКО / среднее)",
        )
        if is_free_mated:
            ci_int_rule = "<12.5% = 2 б., 12.5-20% = 1 б., >20% = 0 б. (x1.15)"
            ci_int_tip = (
                f"Насколько ровные крылья в семье по CI (разброс Kvar = {res.ci.cv:.1f}%).\n"
                "Режим свободноспаренной матки (допуск x1.15): "
                "<14.4% = идеальная (2 б.), 14.4-23.0% = нормальная (1 б.), "
                ">23.0% = большой разброс (неоднородна) (0 б.)."
            )
            hi_int_rule = "<6.5% = 2 б., 6.5-7.5% = 1 б., >7.5% = 0 б. (x1.15)"
            hi_int_tip = (
                f"Насколько ровные крылья в семье по HI (разброс Kvar = {res.hi.cv:.1f}%).\n"
                "Режим свободноспаренной матки (допуск x1.15): "
                "<7.5% = идеальная (2 б.), 7.5-8.6% = нормальная (1 б.), "
                ">8.6% = большой разброс (неоднородна) (0 б.)."
            )
        else:
            ci_int_rule = "<12.5% = 2 б., 12.5-20% = 1 б., >20% = 0 б."
            ci_int_tip = (
                f"Насколько ровные крылья в семье по CI (разброс Kvar = {res.ci.cv:.1f}%).\n"
                "Пороги «Порода по крыльям» v.2.5: <12.5% = идеальная (2 б.), "
                "12.5-20.0% = нормальная (1 б.), >20.0% = большой разброс (неоднородна) (0 б.)."
            )
            hi_int_rule = "<6.5% = 2 б., 6.5-7.5% = 1 б., >7.5% = 0 б."
            hi_int_tip = (
                f"Насколько ровные крылья в семье по HI (разброс Kvar = {res.hi.cv:.1f}%).\n"
                "Пороги «Порода по крыльям» v.2.5: <6.5% = идеальная (2 б.), "
                "6.5-7.5% = нормальная (1 б.), >7.5% = большой разброс (неоднородна) (0 б.)."
            )

        self._add_subrow(
            "кубитальному индексу",
            f"{res.ci_integrity} (разброс {res.ci.cv:.1f}%)",
            res.ci_score,
            rule=ci_int_rule,
            status_color=_integrity_status_color(res.ci_integrity, res.ci_score),
            tooltip=ci_int_tip,
        )
        self._add_subrow(
            "дискоидальному смещению",
            f"{res.dsa_integrity} (разброс {res.dsa.cv:.1f}%)",
            rule="Для справки (в баллах не оценивается)",
            status_color="gray",
            tooltip=(
                f"Разброс по DsA = {res.dsa.cv:.1f}% (показатель для справки, в итоговый балл не входит).\n"
                "Когда среднее DsA близко к 0° (от -0.5° до +0.5°), процентный разброс не оценивается."
            ),
        )
        self._add_subrow(
            "гантельному индексу",
            f"{res.hi_integrity} (разброс {res.hi.cv:.1f}%)",
            res.hi_score,
            rule=hi_int_rule,
            status_color=_integrity_status_color(res.hi_integrity, res.hi_score),
            tooltip=hi_int_tip,
        )

        hyb_mode_note = (
            " (для 1-го ранга применён допуск x1.15: <=8.6% / <=17.25%)"
            if is_free_mated
            else ""
        )
        self._add_row(
            8,
            "Отклонения от эталона по:",
            "",
            rule="Выход за границы эталона (1-й и 2-й ранг, 0-3 б.)",
            tooltip=(
                "Показывает, есть ли в семье крылья, вышедшие за границы стандарта породы.\n"
                "1-й ранг = крылья чуть вышли за границу на 1-3 шага; "
                "2-й ранг = выход более чем на 3 шага. Проверьте разметку."
            ),
        )
        hyb_rule = "3 балла без отклонений, 0 при превышении порога"

        def _hyb_tooltip(idx_name: str) -> str:
            return (
                f"Проверка отклонений по {idx_name} (методика «Порода по крыльям» v.2.5){hyb_mode_note}:\n"
                "1-й ранг = крылья чуть вышли за границу на 1-3 шага;\n"
                "2-й ранг = выход более чем на 3 шага. Проверьте разметку.\n\n"
                "Как ставятся баллы:\n"
                "• Нет отклонений (3 б.): 1-й ранг = 0% и 2-й ранг = 0%\n"
                "• Незначительные (2 б.): 1-й ранг <= 7.5% и 2-й ранг <= 1%\n"
                "• В допуске (1 б.): 1-й ранг <= 15% и 2-й ранг <= 2%\n"
                "• Порог превышен (0 б.) (1-й ранг > 15% или 2-й ранг > 2%)."
            )

        self._add_subrow(
            "кубитальному индексу",
            res.ci_hybrid,
            res.ci_hyb_score,
            rule=hyb_rule,
            status_color=_hybrid_status_color(res.ci_hyb_score),
            tooltip=_hyb_tooltip("кубитальному индексу (CI)"),
        )
        self._add_subrow(
            "дискоидальному смещению",
            res.dsa_hybrid,
            res.dsa_hyb_score,
            rule=hyb_rule,
            status_color=_hybrid_status_color(res.dsa_hyb_score),
            tooltip=_hyb_tooltip("дискоидальному смещению (DsA)"),
        )
        self._add_subrow(
            "гантельному индексу",
            res.hi_hybrid,
            res.hi_hyb_score,
            rule=hyb_rule,
            status_color=_hybrid_status_color(res.hi_hyb_score),
            tooltip=_hyb_tooltip("гантельному индексу (HI)"),
        )

        tier = _verdict_tier_info(res.total_score, res.identified, res)
        max_score = getattr(res, "max_possible_score", 18)
        total_tooltip = (
            f"Итоговый балл = штраф ({res.penalty_not_id}) + порода ({res.breed_score}) + "
            f"однородность CI ({res.ci_score}) + однородность HI ({res.hi_score}) + "
            f"отклонения CI ({res.ci_hyb_score}) + отклонения DsA ({res.dsa_hyb_score}) + "
            f"отклонения HI ({res.hi_hyb_score}) = {res.total_score} из {max_score}."
        )
        row = self._add_row(
            9,
            "ИТОГО БАЛЛОВ",
            f"{res.total_score} из {max_score}",
            res.total_score,
            rule=f"Сумма 7 критериев (макс. {max_score} баллов)",
            status_color=tier["status_color"],
            tooltip=total_tooltip,
        )
        item_total_val = self.analysis_table.item(row, 2)
        if item_total_val:
            item_total_val.setData(_EXCEL_VALUE_ROLE, res.total_score)
            item_total_val.setFont(QFont("Arial", 13, QFont.Bold))
        item_total_score = self.analysis_table.item(row, 3)
        if item_total_score:
            item_total_score.setFont(QFont("Arial", 13, QFont.Bold))

        elite_label = (
            f"родоначальница линии (17-{max_score} из {max_score})"
            if max_score > 17
            else f"родоначальница линии (17 из {max_score})"
        )
        self._add_row(
            10,
            "Заключение о пригодности семьи:",
            res.verdict_title,
            rule=("Нужно от 24 крыльев" if res.assessment_count < MIN_ADVICE_WINGS else
                  "Элита 17-18 | Репр. 15-16 | Селекц. 10-14 | Себе 5-9"),
            status_color=tier["status_color"],
            tooltip=res.verdict_recommendation,
        )
        if res.assessment_count >= MIN_ADVICE_WINGS:
            for label, threshold in (
                (elite_label, 17),
                ("вывод племенных маток (≥15 баллов)", 15),
                ("для селекции (≥10 баллов)", 10),
                ("пользовательная на мёд (≥5 баллов)", 5),
            ):
                fits = res.total_score >= threshold
                self._add_subrow(
                    label, "✅ пригодна" if fits else "❌ не пригодна",
                    rule=f"Требуется >= {threshold} баллов",
                    status_color="green" if fits else "red",
                )

    def _update_measurement_tables(self, res, wings):
        drone = res.drone_result
        self.analysis_table.resizeRowsToContents()

        # Обновляем графики (лениво, если вкладка графиков сейчас не открыта)
        if self.graphs_widget:
            self.graphs_widget.schedule_update(
                res.ci.values, res.dsa.values, res.hi.values, res.wing_numbers_valid,
                analysis_breed=res.eval_breed or "", caste=res.caste,
            )

        # Таблица результатов по крыльям (все крылья и в обычном, и в объединённом режиме)
        wing_sources = None
        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            raw_sources = self.aggregate_meta.get("wing_sources")
            if isinstance(raw_sources, (list, tuple)) and len(raw_sources) == len(wings) and len(raw_sources) > 0:
                wing_sources = raw_sources

        base_headers = [
            "№", "Кубит. индекс", "% Алпатова", "Дискоид. смещ.",
            "Гантел. индекс", "Порода", "Статус"
        ]
        if wing_sources is not None:
            col_count = 8
            self.results_table.setColumnCount(8)
            self.results_table.setHorizontalHeaderLabels(base_headers + ["Источник"])
        else:
            col_count = 7
            self.results_table.setColumnCount(7)
            self.results_table.setHorizontalHeaderLabels(base_headers)
        self._configure_results_table_headers(col_count)

        self.results_table.setRowCount(len(wings))
        for i, wing in enumerate(wings):
            enabled = getattr(wing, "is_enabled", True)
            a = wing.analysis
            self.results_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))

            src_item = None
            if wing_sources is not None:
                src_path, src_name, local_idx = wing_sources[i]
                src_path_str = str(src_path)
                src_file_name = str(src_name) if src_name else Path(src_path_str).name
                src_item = QTableWidgetItem(f"{src_file_name} (№{int(local_idx) + 1})")
                src_item.setToolTip(src_path_str)

            if not a:
                for col in range(1, 6):
                    self.results_table.setItem(i, col, QTableWidgetItem("-"))
                status_item = QTableWidgetItem("❌")
                bg = QColor("#ffebee")
                self.results_table.setItem(i, 6, status_item)
                if src_item is not None:
                    self.results_table.setItem(i, 7, src_item)
                for col in range(col_count):
                    it = self.results_table.item(i, col)
                    if it:
                        it.setBackground(bg)
                        it.setForeground(QColor("#1a1a1a"))
                continue

            alpatov = ci_to_alpatov(a.CI) * 100.0 if a.CI > 0 else 0.0
            ci_item = QTableWidgetItem(f"{a.CI:.3f}")
            alp_item = QTableWidgetItem(f"{alpatov:.1f}%")
            dsa_item = QTableWidgetItem(f"{a.DsA:.3f}")
            hi_item = QTableWidgetItem(f"{a.HI:.3f}")

            out_info = None
            if drone is not None:
                breeds_text = "Трутень" if a.is_valid else (a.invalid_reason or "-")
            elif a.breeds:
                breeds_text = format_breed_ru(a.breeds, short=True)
            elif a.is_valid:
                out_info = explain_wing_out_of_standard(
                    a.CI, a.DsA, a.HI, preferred_breed=res.eval_breed
                )
                breeds_text = out_info["short_reason"]
            else:
                breeds_text = a.invalid_reason or "-"

            breed_item = QTableWidgetItem(breeds_text)
            if out_info is not None:
                breed_item.setToolTip(out_info["detail_tooltip"])

            self.results_table.setItem(i, 1, ci_item)
            self.results_table.setItem(i, 2, alp_item)
            self.results_table.setItem(i, 3, dsa_item)
            self.results_table.setItem(i, 4, hi_item)
            self.results_table.setItem(i, 5, breed_item)

            if not enabled:
                status = "⏸ Откл."
                bg = QColor("#f1f3f5")
            elif drone is not None and a.is_valid and a.CI > 0:
                status, bg = "Измерен", QColor("#e7f5ff")
            elif a.is_identified:
                status = "✅"
                bg = QColor("#e8f5e9")
            else:
                status = "❌"
                bg = QColor("#ffebee")

            status_item = QTableWidgetItem(status)
            if a.invalid_reason:
                status_item.setToolTip(a.invalid_reason)
            elif out_info is not None:
                status_item.setToolTip(out_info["detail_tooltip"])
            elif getattr(a, "orientation_warning", ""):
                status_item.setToolTip(a.orientation_warning)
            if getattr(a, "kausche_warning", ""):
                status_item.setToolTip("\n".join(filter(None, (status_item.toolTip(), a.kausche_warning))))

            self.results_table.setItem(i, 6, status_item)
            if src_item is not None:
                self.results_table.setItem(i, 7, src_item)

            for col in range(col_count):
                it = self.results_table.item(i, col)
                if it:
                    it.setBackground(bg)
                    it.setForeground(QColor("#1a1a1a"))

            # Подсвечиваем конкретную ячейку провинившегося индекса (напр. HI 0.922 < 0.923 на -0.001)
            if out_info is not None and enabled:
                missed_map = {"CI": ci_item, "DsA": dsa_item, "HI": hi_item}
                for idx_name in out_info.get("missed_indices") or []:
                    bad_cell = missed_map.get(idx_name)
                    if bad_cell is not None:
                        bad_cell.setData(_MISSED_INDEX_ROLE, True)
                        bad_cell.setBackground(QColor("#ffc9c9"))
                        bad_cell.setForeground(QColor("#a61e1e"))
                        f_bold = bad_cell.font()
                        f_bold.setBold(True)
                        bad_cell.setFont(f_bold)
                        bad_cell.setToolTip(out_info["detail_tooltip"])
                breed_item.setForeground(QColor("#8b1e24"))

        # Обновляем компактный статистический мини-блок под results_table
        self._update_results_stats_footer(res)

        self.analysis_table.update()
        self.results_table.update()
        self.results_stats_table.update()

    def _export_to_pdf(self, mating_mode: Optional[str] = None):
        """Сохранить PDF-паспорт семьи."""
        if not isinstance(mating_mode, str):
            mating_mode = None
        wings = self.current_data if self.aggregate_mode else getattr(self.current_data, "wings", None)
        if not self.current_data or not wings or (self.last_result and not self.last_result.assessment_count):
            QMessageBox.warning(self, "PDF-Паспорт", "Нет пригодных крыльев. Проверьте разметку и галочки.")
            return

        subtitle = None
        if self.aggregate_mode:
            if isinstance(self.aggregate_meta, dict):
                sample_name = self._get_aggregate_sample_name()
                safe_name = _sanitize_filename(sample_name, fallback="Паспорт_пчелосемьи")
                default_dir = self._get_aggregate_default_dir()
                default_path = str(default_dir / f"{safe_name}_паспорт.pdf")
                source_paths = _extract_source_paths(self.aggregate_meta)
                if source_paths:
                    names_preview = _format_source_files_preview(source_paths, limit=5)
                    subtitle = f"Объединено {_plural_files(len(source_paths))}: {names_preview}"
            else:
                default_path = "Паспорт_пчелосемьи.pdf"
                sample_name = "Сводная проба"
        else:
            default_path = str(self.current_data.path.with_name(f"{self.current_data.path.stem}_паспорт.pdf"))
            sample_name = self.current_data.path.stem

        default_path = self._with_working_folder(default_path)
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить PDF-Паспорт пчелосемьи", default_path, "PDF Документ (*.pdf)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return

        try:
            meta = self.aggregate_meta if isinstance(self.aggregate_meta, dict) else {}
            data, analysis_res = prepare_passport_sample(
                self.current_data, meta, None if mating_mode else self.last_result,
                caste=self.get_caste(), science_mode=self.is_science_mode(),
                mating_mode=mating_mode or meta.get("mating_mode") or self.mating_mode,
                target_breed=self.target_breed, breed_score_mode=self.breed_score_mode,
                comb_age=self.get_comb_age(),
            )
            _call_generate_pdf_passport(
                data,
                path,
                sample_name=sample_name,
                target_breed=self.target_breed,
                analysis_result=analysis_res,
                subtitle=subtitle,
                queen_number=self.get_queen_number(),
                tergite_color=self.get_tergite_color(),
                p4_style=self.p4_style,
                apiary=self.apiary_edit.text().strip(),
                notes=self.notes_edit.text().strip(),
                comb_age=self.get_comb_age(),
            )
            self._remember_export_folder(path)
            QMessageBox.information(self, "PDF-Паспорт готов", f"PDF-Паспорт пчелосемьи успешно сохранён:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка создания PDF", str(exc))

    def _highlight_best_bees(self):
        """Подсветить «лучших пчёл» семьи в таблице результатов (тройная фильтрация CI→DsA→HI)."""
        wings = self.current_data if self.aggregate_mode else getattr(self.current_data, "wings", None)
        if not wings:
            QMessageBox.information(self, "Лучшие пчёлы", "Нет данных для анализа.")
            return
        from ..core.colony_analysis import find_best_bees
        best = find_best_bees(wings, peak_width=2)
        if not best:
            QMessageBox.information(self, "Лучшие пчёлы", "Не удалось определить лучших пчёл (мало данных).")
            return
        highlight_note = ""
        if self.get_caste() != CASTE_DRONE:
            # Остальные строки уже имеют нужный фон. При смене пробы таблица строится заново.
            gold = QColor("#fff3bf")
            row_count = min(self.results_table.rowCount(), len(wings))
            for row in best:
                if not 0 <= row < row_count or not getattr(wings[row], "is_enabled", True):
                    continue
                for col in range(self.results_table.columnCount()):
                    item = self.results_table.item(row, col)
                    if item is not None and not item.data(_MISSED_INDEX_ROLE):
                        item.setBackground(gold)
            highlight_note = "\n\nОни выделены золотистым цветом в таблице."
        best_wings = [wings[i] for i in best if 0 <= i < len(wings) and wings[i].analysis]
        mean_ci = float(np.mean([w.analysis.CI for w in best_wings])) if best_wings else 0.0
        mean_dsa = float(np.mean([w.analysis.DsA for w in best_wings])) if best_wings else 0.0
        mean_hi = float(np.mean([w.analysis.HI for w in best_wings])) if best_wings else 0.0
        best_nums = [str(i + 1) for i in best]
        QMessageBox.information(
            self, "🏆 Лучшие пчёлы семьи",
            f"Самые типичные крылья семьи (тройной отбор по CI→DsA→HI):\n\n"
            f"Крылья №: {', '.join(best_nums)}\n"
            f"Всего: {len(best)} из {len(wings)}\n\n"
            f"Породное ядро семьи (средние по лучшим крыльям):\n"
            f"• CI: {mean_ci:.3f}\n"
            f"• DsA: {mean_dsa:+.2f}°\n"
            f"• HI: {mean_hi:.3f}{highlight_note}"
        )

    def _export_to_excel(self):
        """Export the displayed analysis without changing the project or TPS."""
        if self.aggregate_mode:
            if not self.current_data:
                QMessageBox.warning(self, "Ошибка", "Нет данных для экспорта")
                return
            if isinstance(self.aggregate_meta, dict):
                sample_name = self._get_aggregate_sample_name()
                safe_name = _sanitize_filename(sample_name, fallback="aggregate")
                default_dir = self._get_aggregate_default_dir()
                default = str(default_dir / f"{safe_name}_объединённый.xlsx")
            else:
                default = "aggregate.xlsx"
        else:
            if not self.current_data:
                QMessageBox.warning(self, "Ошибка", "Нет данных для экспорта")
                return
            default = str(self.current_data.path.with_suffix('.xlsx'))

        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт анализа", self._with_working_folder(default), "Excel (*.xlsx)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if not path:
            return
        try:
            self._do_export(path)
            self._remember_export_folder(path)
            QMessageBox.information(self, "Успех", f"Экспортировано:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    def _with_working_folder(self, pathname: str) -> str:
        get_folder = getattr(self.window(), "_get_dialog_dir", None)
        return str(get_folder() / Path(pathname).name) if get_folder is not None else pathname

    def _remember_export_folder(self, pathname: str) -> None:
        set_folder = getattr(self.window(), "_remember_dialog_dir", None)
        if set_folder is not None:
            set_folder(Path(pathname).parent)

    def _do_export(self, path):
        """Выполнить экспорт в Excel (атомарная запись через временный файл)."""
        try:
            import openpyxl
            from openpyxl.styles import Font
        except ImportError:
            raise ImportError("pip install openpyxl")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Анализ"

        ws.cell(1, 1, "Анализ результатов исследований").font = Font(bold=True, size=14)
        titles = ("№", "Показатель", "Значение", "Баллы", "Правило расчёта",
                  "Точность среднего (SE)", "Доля вне стандарта", "Отключено крыльев")
        for col, title in enumerate(titles, 1):
            ws.cell(2, col, title).font = Font(bold=True)

        def write_cell(sheet, row, col, value, *, metric=False):
            cell = sheet.cell(row, col, value)
            if not metric:
                cell.data_type = "s"
                return
            match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(%|°|% Алпатов)?", value.strip())
            if not match:
                cell.data_type = "s"
                return
            number, unit = match.groups()
            decimals = len(number.partition(".")[2])
            fmt = "0" if decimals == 0 else "0." + "0" * decimals
            if unit and unit.startswith("%"):
                cell.value = float(number) / 100.0
                cell.number_format = fmt + "%"
            else:
                cell.value = float(number) if decimals else int(number)
                cell.number_format = fmt + ('"°"' if unit == "°" else "")

        for row in range(self.analysis_table.rowCount()):
            for col in range(self.analysis_table.columnCount()):
                item = self.analysis_table.item(row, col)
                if not item:
                    continue
                value = item.text()
                if col == 2:
                    if " ± " in value and re.fullmatch(r"[+-]?\d+\.\d+°? ± \d+\.\d+°?", value):
                        value, sem = value.split(" ± ", 1)
                        write_cell(ws, row + 3, 6, sem, metric=True)
                    elif (outliers := re.fullmatch(r"(\d+) \((\d+\.\d+%)\)", value)):
                        value, pct = outliers.groups()
                        write_cell(ws, row + 3, 7, pct, metric=True)
                    elif row == 0 and self.last_result is not None:
                        value = str(self.last_result.assessment_count)
                        write_cell(ws, row + 3, 8, str(self.last_result.disabled_wings_count), metric=True)
                    elif (active := re.fullmatch(r"(\d+) \(отключено: (\d+)\)", value)):
                        value, disabled = active.groups()
                        write_cell(ws, row + 3, 8, disabled, metric=True)
                    elif (excel_value := item.data(_EXCEL_VALUE_ROLE)) is not None:
                        value = str(excel_value)
                write_cell(ws, row + 3, col + 1, value, metric=col in (0, 2, 3))

        extra_row = self.analysis_table.rowCount() + 4
        queen_num = self.get_queen_number()
        if queen_num:
            ws.cell(extra_row, 1, "Номер матки:").font = Font(bold=True)
            write_cell(ws, extra_row, 2, queen_num)
            extra_row += 1
        tergite_val = self.get_tergite_color()
        if tergite_val:
            ws.cell(extra_row, 1, "Окрас брюшка (тергиты):").font = Font(bold=True)
            write_cell(ws, extra_row, 2, tergite_val)
            extra_row += 1
        comb_age_label = format_comb_age_ru(self.get_comb_age())
        if comb_age_label:
            ws.cell(extra_row, 1, "Возраст сота:").font = Font(bold=True)
            write_cell(ws, extra_row, 2, comb_age_label)
            extra_row += 1
        if self.last_result is not None and self.last_result.wing_span_mm_mean is not None:
            ws.cell(extra_row, 1, "Среднее между точками 1 и 2, мм").font = Font(bold=True)
            size = ws.cell(extra_row, 2, self.last_result.wing_span_mm_mean)
            size.number_format = "0.00"
            extra_row += 1

        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            source_paths = _extract_source_paths(self.aggregate_meta)
            sample_name = self._get_aggregate_sample_name()
            if source_paths:
                files_list = ", ".join(p.name for p in source_paths)
                note_text = f"Объединённая семья «{sample_name}» ({_plural_files(len(source_paths))}): {files_list}"
            else:
                note_text = f"Объединённая семья «{sample_name}»"
            ws.cell(extra_row, 1, "Примечание:").font = Font(bold=True)
            write_cell(ws, extra_row, 2, note_text)

        ws2 = wb.create_sheet("Крылья")
        col_count = self.results_table.columnCount()
        full_headers = [
            "№", "Кубитальный индекс", "% Алпатова", "Дискоидальное смещение",
            "Гантельный индекс", "Порода", "Статус", "Источник"
        ]
        headers = []
        for col in range(col_count):
            if col < len(full_headers):
                headers.append(full_headers[col])
            else:
                h_item = self.results_table.horizontalHeaderItem(col)
                headers.append(h_item.text() if (h_item and h_item.text()) else f"Колонка {col + 1}")
        for col, h in enumerate(headers, 1):
            cell = ws2.cell(1, col, h)
            cell.font = Font(bold=True)

        for row in range(self.results_table.rowCount()):
            for col in range(col_count):
                item = self.results_table.item(row, col)
                if item:
                    write_cell(ws2, row + 2, col + 1, item.text(), metric=col < 5)

        if self.last_result is not None:
            from .sample_excel import add_reference_sheet
            add_reference_sheet(wb, self.last_result)
        target = Path(path)
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix='.xlsx')
        os.close(fd)
        try:
            wb.save(temporary)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
