#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Виджет сводной таблицы по пасеке (v2.5.0)
"""

import os
import tempfile
from collections import Counter
from copy import copy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QLabel, QPushButton, QHeaderView, QFileDialog, QMessageBox,
    QFrame, QComboBox, QSpinBox,
)
from PyQt5.QtGui import QColor, QFont

from ..core.constants import (
    APP_NAME, APP_TELEGRAM_LABEL, APP_VERSION,
    BREEDS, BREED_COLORS_HEX, format_breed_ru, format_comb_age_ru,
)
from ..core.data_models import ImageData
from ..core.sample_stats import OVERLAP_NOTE, SAMPLING_NOTE, sample_match
from ..core.colony_analysis import (
    BREED_SCORE_MODE_EXCEL,
    BREED_SCORE_MODE_THRESHOLD_90,
    MIN_ADVICE_WINGS, MIN_FAMILY_WINGS,
    normalize_breed_score_mode,
    ColonyAnalysisService,
)


_INCOMPLETE_SAMPLE = "Мало крыльев"
_PRELIMINARY_SAMPLE = "Предварительно"
_NO_DATA = "Нет данных"
_DRONE_SAMPLE = "Трутни"
_IDENTIFIED_NOTE = (
    "Крылья, которые подошли хотя бы под один из учитываемых эталонов. "
    "Для выбранного эталона число может отличаться."
)
_MATCH_NOTE = (
    "Учитываем крылья с тремя промерами (CI, DsA и HI). "
    "Все три должны попасть в границы одного эталона без расширения."
)
_SAMPLE_SHEET = "Крылья в эталоне"

SUITABILITY_CATEGORIES: Tuple[str, ...] = (
    "Элита",
    "Репродуктор",
    "Селекция",
    "Себе и друзьям",
    "Не пригодна",
    _INCOMPLETE_SAMPLE, _PRELIMINARY_SAMPLE, _NO_DATA, _DRONE_SAMPLE,
)

_SUITABILITY_COLORS_HEX: Dict[str, Tuple[str, str]] = {
    # категория: (цвет фона ячейки/бейджа, цвет текста/столбца)
    "Элита": ("#d3f9d8", "#1b7a3d"),
    "Репродуктор": ("#e8f5e9", "#2f9e44"),
    "Селекция": ("#f4fce3", "#5c940d"),
    "Себе и друзьям": ("#fff3bf", "#d97706"),
    "Не пригодна": ("#ffe3e3", "#c92a2a"),
    _INCOMPLETE_SAMPLE: ("#f1f3f5", "#495057"),
    _PRELIMINARY_SAMPLE: ("#f1f3f5", "#495057"),
    _NO_DATA: ("#f1f3f5", "#495057"),
}

_ALL_BREEDS_LABEL = "Все породы"
_HYBRID_BREED_LABEL = "Помесь / вне стандарта"
_MAX_PNG_ROWS = 60


def _score_to_suitability(score: int, identified: int, total: Optional[int] = None) -> str:
    """Классифицировать пригодность семьи по 18-балльной шкале «Порода по крыльям» v.2.5 (5 категорий)."""
    if total is not None and total < MIN_ADVICE_WINGS:
        if total <= 0:
            return _NO_DATA
        return _INCOMPLETE_SAMPLE if total < MIN_FAMILY_WINGS else _PRELIMINARY_SAMPLE
    if int(identified) <= 0:
        return "Не пригодна"
    s = int(score)
    if s >= 17:
        return "Элита"
    if s >= 15:
        return "Репродуктор"
    if s >= 10:
        return "Селекция"
    if s >= 5:
        return "Себе и друзьям"
    return "Не пригодна"


def _set_drone_result(row, result):
    """У трутней свой порог по CI. Не присваиваем им категорию рабочих пчёл."""
    if result.drone_result is not None:
        row["drone"] = True
        row["verdict"] = result.drone_result.verdict_title
        row["mean_ci"] = result.drone_result.ci.mean
        if row["total"] >= MIN_ADVICE_WINGS:
            row["suitability"] = _DRONE_SAMPLE


def _worker_scores(rows):
    return [r for r in rows if r.get("total") and not r.get("drone")]


def _has_overlap(row):
    # В старых сохранённых сводках есть перекрытие, но нет данных для подсчёта доли.
    return (row.get("breed_match_pct") is not None
            and ("eval_breed" not in row or row["eval_breed"] not in (None, "", "-"))
            and ("sample" not in row or row["sample"] is not None))


def _reference_label(row, short=False):
    """Эталон для перекрытия. Преобладающая порода нужна отдельно для фильтра и диаграммы."""
    if "sample" in row and row["sample"] is None:
        return "Нет эталона"
    if "eval_breed" in row:
        key = row["eval_breed"]
        if not key or key == "-":
            return "Нет эталона"
        return format_breed_ru(key, short=short)
    # В прежних сводках может быть только полное название эталона или породы.
    return str(row.get("eval_breed_ru") or (short and row.get("breed_short")) or row.get("breed", ""))


def _overlaps(worker_rows):
    return [float(r["breed_match_pct"]) for r in worker_rows if _has_overlap(r)]


def _sample_text(row):
    m = row.get("sample")
    if not m:
        return ""
    return (
        f"Эталон {row['eval_breed_ru']} | Без расширения границ подходят {m.matched} из {m.n} "
        f"({m.pct:.1f}%) | Интервал Уилсона 95% {m.low:.1f}-{m.high:.1f}% | "
        f"Перекрытие {m.overlap:.1f}%"
    )


def _truncate_text(text: str, max_len: int) -> str:
    """Аккуратно сократить длинную строку с многоточием."""
    s = str(text or "")
    if len(s) <= max_len:
        return s
    return s[: max(1, max_len - 3)].rstrip() + "..."


class BatchResultsWidget(QWidget):
    """Виджет сводной таблицы по всем файлам (пасеке)."""

    export_apiary_pdf_requested = pyqtSignal()

    _score_to_suitability = staticmethod(_score_to_suitability)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.batch_results: Dict[str, Dict[str, Any]] = {}
        self._raw_rows: List[Dict[str, Any]] = []
        self._merged_row: Optional[Dict[str, Any]] = None
        self._sort_col: Optional[int] = None
        self._sort_order: Qt.SortOrder = Qt.AscendingOrder
        self._refresh_callback = None
        self._pdf_export_callback = None
        self.breed_score_mode = BREED_SCORE_MODE_EXCEL
        self.mating_mode = "purebred"
        self.target_breed = "auto"
        self._setup_ui()

    def set_breed_score_mode(self, mode: str):
        self.breed_score_mode = normalize_breed_score_mode(mode)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        # Заголовок и кнопки действий
        header = QHBoxLayout()
        title = QLabel("📋 Сводная таблица по пасеке")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c5aa0;")
        header.addWidget(title)
        header.addStretch()

        self.btn_refresh = QPushButton("🔄 Обновить")
        self.btn_refresh.clicked.connect(self._request_refresh)
        header.addWidget(self.btn_refresh)

        self.btn_export_all = QPushButton("💾 Экспорт в Excel")
        self.btn_export_all.setToolTip(f"Доли и интервалы по семьям на листе «{_SAMPLE_SHEET}».")
        self.btn_export_all.clicked.connect(self._export_batch_excel)
        header.addWidget(self.btn_export_all)

        self.btn_export_png = QPushButton("📸 Сохранить сводку (PNG)")
        self.btn_export_png.clicked.connect(self._on_export_png_clicked)
        header.addWidget(self.btn_export_png)

        self.btn_export_pdf_book = QPushButton("📚 PDF-Паспорта пасеки")
        self.btn_export_pdf_book.setStyleSheet("font-size: 12px; padding: 4px 6px;")
        self.btn_export_pdf_book.setToolTip(
            "Сохранить PDF-паспорта всех семей пасеки одной книгой."
        )
        self.btn_export_pdf_book.clicked.connect(self._request_pdf_export)
        header.addWidget(self.btn_export_pdf_book)

        layout.addLayout(header)

        # 1. Сводная шапка по всей пасеке (скрыта, когда нет отдельных семей)
        self.apiary_summary_frame = QFrame()
        self.apiary_summary_frame.setObjectName("apiarySummaryFrame")
        self.apiary_summary_frame.setStyleSheet(
            "QFrame#apiarySummaryFrame {"
            "  background-color: #f0f6fc;"
            "  border: 1px solid #bcd4eb;"
            "  border-radius: 6px;"
            "}"
        )
        summary_layout = QVBoxLayout(self.apiary_summary_frame)
        summary_layout.setContentsMargins(10, 7, 10, 7)
        summary_layout.setSpacing(3)

        self.apiary_kpi_label = QLabel("")
        self.apiary_kpi_label.setWordWrap(True)
        self.apiary_kpi_label.setStyleSheet(
            "font-size: 12px; font-weight: bold; color: #1a3a5c; background: transparent; border: none;"
        )
        summary_layout.addWidget(self.apiary_kpi_label)

        self.apiary_metrics_label = QLabel("")
        self.apiary_metrics_label.setWordWrap(True)
        self.apiary_metrics_label.setStyleSheet(
            "font-size: 12px; color: #23394d; background: transparent; border: none;"
        )
        summary_layout.addWidget(self.apiary_metrics_label)

        self.apiary_suitability_label = QLabel("")
        self.apiary_suitability_label.setWordWrap(True)
        self.apiary_suitability_label.setStyleSheet(
            "font-size: 12px; color: #2b3e50; background: transparent; border: none;"
        )
        summary_layout.addWidget(self.apiary_suitability_label)

        self.apiary_summary_frame.setVisible(False)
        layout.addWidget(self.apiary_summary_frame)

        # 2. Компактная панель фильтров над таблицей
        filter_bar = QHBoxLayout()
        filter_bar.setContentsMargins(0, 0, 0, 0)
        filter_bar.setSpacing(8)

        lbl_filter = QLabel("Преобладающая порода")
        lbl_filter.setStyleSheet("font-weight: bold; color: #334e68;")
        filter_bar.addWidget(lbl_filter)

        self.combo_breed_filter = QComboBox()
        self.combo_breed_filter.setMinimumWidth(180)
        self.combo_breed_filter.addItems([_ALL_BREEDS_LABEL, _HYBRID_BREED_LABEL])
        self.combo_breed_filter.currentIndexChanged.connect(self._render_batch_table)
        filter_bar.addWidget(self.combo_breed_filter)

        self.spin_min_score = QSpinBox()
        self.spin_min_score.setRange(-20, 18)
        self.spin_min_score.setValue(-20)
        self.spin_min_score.setSpecialValueText("Любой балл")
        self.spin_min_score.setPrefix("Балл >= ")
        self.spin_min_score.setMinimumWidth(120)
        self.spin_min_score.valueChanged.connect(self._render_batch_table)
        filter_bar.addWidget(self.spin_min_score)

        self.btn_reset_filters = QPushButton("✖ Сбросить")
        self.btn_reset_filters.clicked.connect(self._reset_filters)
        filter_bar.addWidget(self.btn_reset_filters)

        filter_bar.addStretch()
        layout.addLayout(filter_bar)

        # 3. Таблица семей (setSortingEnabled строго False - ручная сортировка в _render_batch_table)
        self.batch_table = QTableWidget()
        self.batch_table.setStyleSheet("QTableWidget, QHeaderView { font-size: 13px; }")
        self.batch_table.setSortingEnabled(False)
        self.batch_table.setColumnCount(10)
        self.batch_table.setHorizontalHeaderLabels([
            "Файл", "Кр.", "Ид.", "Перекрытие",
            "CI", "% Алп.", "DsA", "HI",
            "Эталон", "Баллы (из 18)"
        ])
        col_tips = [
            "Название файла или пчелосемьи",
            "Сколько крыльев учтено в расчёте",
            _IDENTIFIED_NOTE,
            OVERLAP_NOTE + "\nВыберите строку, чтобы увидеть долю крыльев в эталоне.",
            "Кубитальный индекс (CI) - средний по семье (главный промер жилок крыла)",
            "Кубитальный индекс по Алпатову (в %)",
            "Дискоидальное смещение (DsA) - угол смещения жилки в градусах",
            "Гантельный индекс (HI) - соотношение длины ячеек крыла",
            "Эталон, по которому рассчитаны перекрытие и баллы",
            "Итоговый балл по «Порода по крыльям» v.2.5 (из 18): учитывает совпадение с породой, чистоту и насколько ровные промеры крыльев",
        ]
        for idx, tip in enumerate(col_tips):
            hdr_item = self.batch_table.horizontalHeaderItem(idx)
            if hdr_item is not None:
                hdr_item.setToolTip(tip)
        table_header = self.batch_table.horizontalHeader()
        table_header.setMinimumSectionSize(38)
        table_header.setDefaultSectionSize(180)
        table_header.setSectionResizeMode(QHeaderView.ResizeToContents)
        table_header.setSectionResizeMode(0, QHeaderView.Stretch)
        table_header.setSectionsClickable(True)
        table_header.setSortIndicatorShown(True)
        table_header.setSortIndicator(-1, Qt.AscendingOrder)
        table_header.sectionClicked.connect(self._on_header_clicked)
        self.batch_table.setAlternatingRowColors(True)
        layout.addWidget(self.batch_table)

        self.sample_label = QLabel()
        self.sample_label.setTextFormat(Qt.PlainText)
        self.sample_label.setWordWrap(True)
        self.sample_label.setStyleSheet(
            "background: #f0f6fc; color: #1a3a5c; padding: 6px; font-size: 12px;"
        )
        self.sample_label.setToolTip(_MATCH_NOTE + "\n" + SAMPLING_NOTE + "\n" + OVERLAP_NOTE)
        self.sample_label.hide()
        layout.addWidget(self.sample_label)
        self.batch_table.currentCellChanged.connect(self._update_sample_label)

        self.info_label = QLabel("Откройте папку со сканами или перетащите файлы крыльев в окно")
        self.info_label.setStyleSheet("color: #444444; font-style: italic;")
        layout.addWidget(self.info_label)

    def _adjust_file_column_width(self):
        """Гарантировать читаемую ширину колонки «Файл» без выталкивания «Баллы (из 18)» на 1280x720/1366x768."""
        if not self.isVisible():
            return
        table_header = self.batch_table.horizontalHeader()
        vp_w = self.batch_table.viewport().width()
        if vp_w <= 0:
            return
        other_w = sum(
            max(self.batch_table.columnWidth(c), self.batch_table.sizeHintForColumn(c))
            for c in range(1, self.batch_table.columnCount())
        )
        base_min = 145 if vp_w < 1200 else 200
        min_file_w = min(max(base_min, self.batch_table.sizeHintForColumn(0) + 10), 280 if vp_w < 1200 else 340)
        free_w = vp_w - other_w
        if free_w >= base_min:
            if table_header.sectionResizeMode(0) != QHeaderView.Stretch:
                table_header.setSectionResizeMode(0, QHeaderView.Stretch)
        else:
            if table_header.sectionResizeMode(0) != QHeaderView.Interactive:
                table_header.setSectionResizeMode(0, QHeaderView.Interactive)
            self.batch_table.setColumnWidth(0, min_file_w)

    def showEvent(self, event):
        super().showEvent(event)
        self._adjust_file_column_width()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._adjust_file_column_width()

    def set_refresh_callback(self, callback):
        """Установить callback для обновления"""
        self._refresh_callback = callback

    def _request_refresh(self):
        """Запросить обновление"""
        if self._refresh_callback:
            self._refresh_callback()

    def set_pdf_export_callback(self, callback):
        """Установить обработчик сохранения PDF-паспортов пасеки."""
        self._pdf_export_callback = callback

    def _request_pdf_export(self):
        """Запросить экспорт один раз через обработчик или сигнал."""
        if self._pdf_export_callback is not None:
            self._pdf_export_callback()
        else:
            self.export_apiary_pdf_requested.emit()

    def _reset_filters(self):
        """Сбросить фильтр по породе и минимальному баллу."""
        self.combo_breed_filter.blockSignals(True)
        self.spin_min_score.blockSignals(True)
        self.combo_breed_filter.setCurrentIndex(0)
        self.spin_min_score.setValue(self.spin_min_score.minimum())
        self.combo_breed_filter.blockSignals(False)
        self.spin_min_score.blockSignals(False)
        self._render_batch_table()

    def _on_header_clicked(self, col: int):
        """Обработчик клика по заголовку колонки: переключить сортировку без встроенного Qt-sorting."""
        if col < 0 or col >= self.batch_table.columnCount():
            return
        if self._sort_col == col:
            self._sort_order = (
                Qt.DescendingOrder
                if self._sort_order == Qt.AscendingOrder
                else Qt.AscendingOrder
            )
        else:
            self._sort_col = col
            if col in (0, 8):
                self._sort_order = Qt.AscendingOrder
            else:
                self._sort_order = Qt.DescendingOrder
        self.batch_table.horizontalHeader().setSortIndicator(self._sort_col, self._sort_order)
        self._render_batch_table()

    def _populate_breed_filter_options(self):
        """Обновить список доступных пород в выпадающем фильтре, сохраняя текущий выбор."""
        prev_choice = self.combo_breed_filter.currentText()
        unique_breeds = sorted({
            str(r["breed"])
            for r in self._raw_rows
            if r.get("breed") and r["breed"] != _HYBRID_BREED_LABEL
        })
        items = [_ALL_BREEDS_LABEL] + unique_breeds + [_HYBRID_BREED_LABEL]

        self.combo_breed_filter.blockSignals(True)
        self.combo_breed_filter.clear()
        self.combo_breed_filter.addItems(items)
        idx = self.combo_breed_filter.findText(prev_choice)
        self.combo_breed_filter.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_breed_filter.blockSignals(False)

    def _is_filter_active(self) -> bool:
        breed_choice = self.combo_breed_filter.currentText()
        min_score = self.spin_min_score.value()
        return (
            (bool(breed_choice) and breed_choice != _ALL_BREEDS_LABEL)
            or (min_score > self.spin_min_score.minimum())
        )

    def _get_filtered_sorted_rows(self) -> List[Dict[str, Any]]:
        """Отфильтровать и отсортировать self._raw_rows строго по числовым/текстовым ключам."""
        breed_choice = self.combo_breed_filter.currentText()
        min_score = self.spin_min_score.value()
        score_filter_on = min_score > self.spin_min_score.minimum()

        filtered: List[Dict[str, Any]] = []
        for r in self._raw_rows:
            if breed_choice and breed_choice != _ALL_BREEDS_LABEL:
                if breed_choice == _HYBRID_BREED_LABEL:
                    if r.get("breed") != _HYBRID_BREED_LABEL:
                        continue
                else:
                    if (
                        r.get("breed") != breed_choice
                        and r.get("breed_short") != breed_choice
                        and r.get("breed_key") != breed_choice
                    ):
                        continue
            if score_filter_on and int(r.get("score", 0)) < min_score:
                continue
            filtered.append(r)

        return self._sort_rows(filtered)

    def _sort_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Отсортировать список строк по текущему столбцу (числа для 1..7, 9; текст для 0, 8)."""
        if self._sort_col is None or not rows:
            return list(rows)

        col = self._sort_col
        reverse = (self._sort_order == Qt.DescendingOrder)

        def _key(r: Dict[str, Any]):
            if col == 0:
                return str(r.get("filename", "")).casefold()
            if col == 1:
                return int(r.get("total", 0))
            if col == 2:
                return int(r.get("identified", 0))
            if col == 3:
                return float(r["breed_match_pct"]) if _has_overlap(r) else -1.0
            if col == 4:
                return float(r.get("mean_ci", 0.0))
            if col == 5:
                return float(r.get("alpatov_pct", 0.0))
            if col == 6:
                return float(r.get("mean_dsa", 0.0))
            if col == 7:
                return float(r.get("mean_hi", 0.0))
            if col == 8:
                return _reference_label(r).casefold()
            if col == 9:
                return int(r.get("score", 0))
            return str(r.get("filename", "")).casefold()

        return sorted(rows, key=_key, reverse=reverse)

    @staticmethod
    def _compute_apiary_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Рассчитать сводную статистику по списку отдельных семей (без __merged__)."""
        n = len(rows)
        if n == 0:
            return {
                "count": 0,
                "total_wings": 0,
                "breed_counts": [],
                "match_mean": 0.0,
                "match_min": 0.0,
                "match_max": 0.0,
                "score_mean": 0.0,
                "score_min": 0,
                "score_max": 0,
                "suitability_counts": {cat: 0 for cat in SUITABILITY_CATEGORIES},
            }

        total_wings = sum(int(r.get("total", 0)) for r in rows)
        scored = _worker_scores(rows)
        match_vals = _overlaps(scored)
        score_vals = [int(r.get("score", 0)) for r in scored] or [0]

        breed_counter: Counter = Counter()
        suit_counter: Counter = Counter()
        for r in rows:
            b_short = r.get("breed_short")
            if not b_short:
                b_key = r.get("breed_key")
                if b_key in BREEDS:
                    b_short = format_breed_ru(b_key, short=True)
                else:
                    b_short = _HYBRID_BREED_LABEL
            if r.get("total") and not r.get("drone"):
                breed_counter[b_short] += 1

            suit = r.get("suitability") or _score_to_suitability(
                int(r.get("score", 0)), int(r.get("identified", 0)), int(r.get("total", 0))
            )
            suit_counter[suit] += 1

        breed_counts = sorted(breed_counter.items(), key=lambda kv: (-kv[1], kv[0]))
        suitability_counts = {cat: int(suit_counter.get(cat, 0)) for cat in SUITABILITY_CATEGORIES}

        return {
            "count": n,
            "total_wings": total_wings,
            "breed_counts": breed_counts,
            "match_mean": float(np.mean(match_vals)) if match_vals else None,
            "match_min": min(match_vals, default=None),
            "match_max": max(match_vals, default=None),
            "score_mean": float(np.mean(score_vals)),
            "score_min": int(np.min(score_vals)),
            "score_max": int(np.max(score_vals)),
            "suitability_counts": suitability_counts,
        }

    def _update_apiary_summary(self, shown_count: int):
        """Обновить сводную KPI-шапку по всей пасеке (строго по self._raw_rows, без __merged__)."""
        n_total = len(self._raw_rows)
        if n_total == 0:
            self.apiary_summary_frame.setVisible(False)
            self.apiary_kpi_label.setText("")
            self.apiary_metrics_label.setText("")
            self.apiary_suitability_label.setText("")
            return

        stats = self._compute_apiary_stats(self._raw_rows)
        filter_active = self._is_filter_active()

        if filter_active:
            families_part = f"Семей: {n_total} (показано {shown_count} из {n_total})"
        else:
            families_part = f"Семей: {n_total}"

        breed_parts = []
        for b_name, cnt in stats["breed_counts"]:
            pct = round(100.0 * cnt / n_total)
            breed_parts.append(f"{b_name}: {cnt} ({pct}%)")
        breeds_str = ", ".join(breed_parts) if breed_parts else "-"

        self.apiary_kpi_label.setText(
            f"📊 Пасека - {families_part} | Крыльев: {stats['total_wings']} | Преобладающие породы: {breeds_str}"
        )
        overlap_text = (
            f"Перекрытие диапазонов в ср. {stats['match_mean']:.1f}% "
            f"(мин {stats['match_min']:.1f}% .. макс {stats['match_max']:.1f}%)"
            if stats["match_mean"] is not None else "Перекрытие не рассчитано"
        )
        self.apiary_metrics_label.setText(
            f"{overlap_text} | "
            f"Баллы (из 18): ср. {stats['score_mean']:.1f} "
            f"(мин {stats['score_min']} .. макс {stats['score_max']})"
        )

        if not _worker_scores(self._raw_rows):
            self.apiary_metrics_label.setText("Нет промеров рабочих пчёл для расчёта баллов.")
        sc = stats["suitability_counts"]
        self.apiary_suitability_label.setText(
            "Пригодность: "
            f"<span style='color:#1b7a3d; font-weight:bold;'>Элита: {sc['Элита']}</span> | "
            f"<span style='color:#2f9e44; font-weight:bold;'>Репродуктор: {sc['Репродуктор']}</span> | "
            f"<span style='color:#5c940d; font-weight:bold;'>Селекция: {sc['Селекция']}</span> | "
            f"<span style='color:#b35c00; font-weight:bold;'>Себе: {sc['Себе и друзьям']}</span> | "
            f"<span style='color:#c92a2a; font-weight:bold;'>Не пригодна: {sc['Не пригодна']}</span> | "
            f"{_INCOMPLETE_SAMPLE}: {sc[_INCOMPLETE_SAMPLE]} | "
            f"{_PRELIMINARY_SAMPLE}: {sc[_PRELIMINARY_SAMPLE]} | {_NO_DATA}: {sc[_NO_DATA]} | "
            f"{_DRONE_SAMPLE}: {sc[_DRONE_SAMPLE]}"
        )
        self.apiary_summary_frame.setVisible(True)

    @staticmethod
    def _row_bg_color(score: int, identified: int, total: int) -> QColor:
        suit = _score_to_suitability(score, identified, total)
        if suit in (_INCOMPLETE_SAMPLE, _PRELIMINARY_SAMPLE, _NO_DATA):
            return QColor("#f1f3f5")
        if suit == "Элита":
            return QColor("#d3f9d8")
        if suit in ("Репродуктор", "Селекция"):
            return QColor("#e8f5e9")
        if suit == "Себе и друзьям":
            return QColor("#fff8e1")
        return QColor("#ffebee")

    def _write_table_row(self, table_row: int, data: Dict[str, Any], is_merged: bool = False):
        """Записать одну строку в batch_table с форматированием и подсветкой."""
        values = [
            str(data["filename"]),
            str(int(data["total"])),
            str(int(data["identified"])),
            f"{float(data['breed_match_pct']):.1f}%" if _has_overlap(data) else "-",
            f"{float(data['mean_ci']):.3f}",
            f"{float(data['alpatov_pct']):.1f}%",
            f"{float(data['mean_dsa']):.2f}",
            f"{float(data['mean_hi']):.3f}",
            _reference_label(data),
            str(int(data["score"])),
        ]

        if not data["total"]:
            values[2:] = ["-"] * 6 + [_NO_DATA, "-"]
        elif data.get("drone"):
            values[2:4] = ["-", "-"]
            values[8:] = [f"Трутни. {data['verdict']}", "-"]
        elif data.get("suitability") in (_INCOMPLETE_SAMPLE, _PRELIMINARY_SAMPLE):
            values[8] += f" ({data['suitability'].lower()})"

        if is_merged:
            bg_color = QColor("#e7f5ff")
            fg_color = QColor("#1a1a1a")
            row_font = QFont()
            row_font.setBold(True)
        else:
            bg_color = (QColor("#f1f3f5") if data.get("drone") else
                        self._row_bg_color(int(data["score"]), int(data["identified"]), int(data["total"])))
            fg_color = QColor("#1a1a1a")
            row_font = None

        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            if col == 0:
                item.setData(Qt.UserRole, data.get("path"))
                item.setToolTip(text)
            elif col == 3:
                sample_text = _sample_text(data)
                item.setData(Qt.UserRole, sample_text)
                item.setToolTip(sample_text)
            elif col == 8 and data.get("suitability") == _INCOMPLETE_SAMPLE:
                item.setToolTip(f"Мало крыльев для оценки семьи ({data['total']} шт.). Соберите 24-30 крыльев.")
            elif col == 8 and data.get("verdict"):
                item.setToolTip(data["verdict"])
            item.setBackground(bg_color)
            item.setForeground(fg_color)
            if row_font is not None:
                item.setFont(row_font)
            if col in (0, 8):
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            else:
                item.setTextAlignment(Qt.AlignCenter | Qt.AlignVCenter)
            self.batch_table.setItem(table_row, col, item)

    def _update_sample_label(self):
        row = self.batch_table.currentRow()
        cell = self.batch_table.item(row, 3) if row >= 0 else None
        text = cell.data(Qt.UserRole) if cell else ""
        if text:
            name = self.batch_table.item(row, 0).text()
            text = f"{_truncate_text(name, 50)} | {text}\n{SAMPLING_NOTE}"
        self.sample_label.setText(text)
        self.sample_label.setVisible(bool(text))

    def _render_batch_table(self, *_args):
        """Единый рендер таблицы: фильтры, сортировка, закрепление __merged__ в строке 0, KPI-шапка."""
        has_merged = self._merged_row is not None
        filtered_rows = self._get_filtered_sorted_rows()

        if not self._raw_rows and not has_merged:
            self.batch_table.setRowCount(0)
            self._update_sample_label()
            self._update_apiary_summary(0)
            self.info_label.setText("Нет данных")
            return

        old_item = self.batch_table.item(self.batch_table.currentRow(), 0)
        selected_path = old_item.data(Qt.UserRole) if old_item else None
        selected_row = 0
        total_rows = (1 if has_merged else 0) + len(filtered_rows)
        self.batch_table.setRowCount(total_rows)

        row_offset = 0
        if has_merged and self._merged_row is not None:
            self._write_table_row(0, self._merged_row, is_merged=True)
            row_offset = 1

        for idx, row_data in enumerate(filtered_rows):
            self._write_table_row(row_offset + idx, row_data, is_merged=False)
            if selected_path is not None and row_data.get("path") == selected_path:
                selected_row = row_offset + idx

        if total_rows and self.batch_table.currentRow() != selected_row:
            self.batch_table.setCurrentCell(selected_row, max(0, self.batch_table.currentColumn()))
        self._update_sample_label()
        self._update_apiary_summary(len(filtered_rows))

        filter_active = self._is_filter_active()
        mode_suffix = (
            " | Шкала п.6: 5 б. от 90%"
            if self.breed_score_mode == BREED_SCORE_MODE_THRESHOLD_90
            else ""
        )
        if has_merged and self._merged_row is not None:
            m_files = int(self._merged_row.get("files_count", len(self._raw_rows)))
            m_total = int(self._merged_row.get("total", 0))
            if filter_active:
                self.info_label.setText(
                    f"Объединённая семья: {m_files} ф. ({m_total} кр.) | "
                    f"Показано семей: {len(filtered_rows)} из {len(self._raw_rows)}{mode_suffix}"
                )
            else:
                self.info_label.setText(
                    f"Объединённая семья: {m_files} ф. ({m_total} кр.) | "
                    f"Отдельных сканов: {len(self._raw_rows)}{mode_suffix}"
                )
        else:
            if filter_active:
                self.info_label.setText(
                    f"Показано проб (семей): {len(filtered_rows)} из {len(self._raw_rows)}{mode_suffix}"
                )
            else:
                self.info_label.setText(f"Проб (семей): {len(self._raw_rows)}{mode_suffix}")

        self._adjust_file_column_width()

    def update_batch_results(
        self,
        images: Dict[str, ImageData],
        merged_entry: Optional[dict] = None,
        breed_score_mode: Optional[str] = None,
        mating_mode: Optional[str] = None,
        target_breed: Optional[str] = None,
    ):
        """Обновить результаты по всем изображениям через единый ColonyAnalysisService."""
        if breed_score_mode is not None:
            self.set_breed_score_mode(breed_score_mode)
        if mating_mode is not None:
            self.mating_mode = mating_mode
        if target_breed is not None:
            self.target_breed = target_breed
        score_mode = normalize_breed_score_mode(self.breed_score_mode)
        self.batch_results = {}
        self._raw_rows = []
        self._merged_row = None

        with_wings = [(path, img) for path, img in (images or {}).items() if img and img.wings]
        has_merged = bool(isinstance(merged_entry, dict) and merged_entry.get("wings"))

        if not with_wings and not has_merged:
            self._populate_breed_filter_options()
            self._render_batch_table()
            return

        # Сначала считаем каждый скан с его размерами и направлением оси Y.
        # В объединённой пробе используем уже готовые промеры этих же крыльев.
        for path, img_data in with_wings:
            res = ColonyAnalysisService.analyze_image(
                img_data,
                target_breed=self.target_breed,
                reanalyze_wings=True,
                mating_mode=self.mating_mode,
                breed_score_mode=score_mode,
            )
            analysis_results = img_data.analysis_results

            total = res.assessment_count
            identified = int(analysis_results.get("identified", res.identified))
            mean_ci = float(analysis_results.get("mean_ci", res.ci.mean))
            alpatov_pct = float(analysis_results.get("alpatov_pct", res.alpatov_pct))
            mean_dsa = float(analysis_results.get("mean_dsa", res.dsa.mean))
            mean_hi = float(analysis_results.get("mean_hi", res.hi.mean))
            breed_key = analysis_results.get("breed", res.dominant_breed_str)
            if res.dominant_breed:
                breed_display = format_breed_ru(res.dominant_breed)
                breed_short = format_breed_ru(res.dominant_breed, short=True)
            elif breed_key in BREEDS:
                breed_display = format_breed_ru(breed_key)
                breed_short = format_breed_ru(breed_key, short=True)
            else:
                breed_display = _HYBRID_BREED_LABEL
                breed_short = _HYBRID_BREED_LABEL
            score = int(analysis_results.get("score", res.total_score))

            row_data = {
                "path": str(path),
                "filename": Path(path).name,
                "total": total,
                "identified": identified,
                "breed_match_pct": res.breed_match_pct,
                "eval_breed": res.eval_breed,
                "eval_breed_ru": res.eval_breed_ru,
                "sample": sample_match(res),
                "mean_ci": mean_ci,
                "alpatov_pct": alpatov_pct,
                "mean_dsa": mean_dsa,
                "mean_hi": mean_hi,
                "breed": breed_display,
                "breed_short": breed_short,
                "breed_key": breed_key,
                "score": score,
                "suitability": _score_to_suitability(score, identified, total),
                "verdict": res.verdict_title,
                "queen_number": getattr(img_data, "queen_number", ""),
                "tergite_color": getattr(img_data, "tergite_color", ""),
                "comb_age": getattr(img_data, "comb_age", ""),
                "kausche_count": len(getattr(res, "kausche_outliers", []) or []),
            }
            _set_drone_result(row_data, res)
            self._raw_rows.append(row_data)
            self.batch_results[path] = row_data

        if has_merged:
            m_wings = list(merged_entry.get("wings") or [])
            for w in m_wings:
                if getattr(w, "analysis", None) is None and hasattr(w, "analyze"):
                    w.analyze()
            m_target_breed = merged_entry.get("target_breed", self.target_breed)
            m_res = ColonyAnalysisService.analyze_wings(
                m_wings,
                target_breed=m_target_breed,
                caste=merged_entry.get("caste", "worker"),
                mating_mode=self.mating_mode,
                breed_score_mode=score_mode,
            )

            m_name = (merged_entry.get("name") or "Сводная проба").strip()
            m_files = int(merged_entry.get("files_count") or len(with_wings) or 0)
            merged_title = f"🔗 ИТОГО: {m_name} ({m_files} ф.)"
            if m_res.dominant_breed:
                m_breed_display = format_breed_ru(m_res.dominant_breed)
                m_breed_short = format_breed_ru(m_res.dominant_breed, short=True)
            else:
                m_breed_display = _HYBRID_BREED_LABEL
                m_breed_short = _HYBRID_BREED_LABEL

            merged_data = {
                "path": "__merged__",
                "filename": merged_title,
                "files_count": m_files,
                "total": m_res.assessment_count,
                "identified": int(m_res.identified),
                "breed_match_pct": m_res.breed_match_pct,
                "eval_breed": m_res.eval_breed,
                "eval_breed_ru": m_res.eval_breed_ru,
                "sample": sample_match(m_res),
                "mean_ci": float(m_res.ci.mean),
                "alpatov_pct": float(m_res.alpatov_pct),
                "mean_dsa": float(m_res.dsa.mean),
                "mean_hi": float(m_res.hi.mean),
                "breed": m_breed_display,
                "breed_short": m_breed_short,
                "breed_key": m_res.dominant_breed_str,
                "score": int(m_res.total_score),
                "suitability": _score_to_suitability(m_res.total_score, m_res.identified, m_res.assessment_count),
                "verdict": m_res.verdict_title,
                "queen_number": merged_entry.get("queen_number", ""),
                "tergite_color": merged_entry.get("tergite_color", ""),
                "comb_age": merged_entry.get("comb_age", ""),
                "kausche_count": len(getattr(m_res, "kausche_outliers", []) or []),
            }
            _set_drone_result(merged_data, m_res)
            self._merged_row = merged_data
            self.batch_results = {"__merged__": merged_data, **self.batch_results}

        self._populate_breed_filter_options()
        self._render_batch_table()

    def _default_export_dir(self) -> Path:
        """Вернуть папку первого загруженного скана (или текущий каталог)."""
        get_folder = getattr(self.window(), "_get_start_folder", None)
        if get_folder is not None:
            return get_folder()
        for row in self._raw_rows:
            p_str = row.get("path")
            if p_str and p_str != "__merged__":
                parent = Path(p_str).parent
                if str(parent) and str(parent) != ".":
                    return parent
        for key in self.batch_results:
            if key != "__merged__":
                parent = Path(key).parent
                if str(parent) and str(parent) != ".":
                    return parent
        return Path.cwd()

    def _collect_export_rows(self) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Собрать строки для экспорта (merged_row, individual_rows) с резервом на batch_results."""
        merged_row = self._merged_row
        indiv_rows = list(self._raw_rows)

        if not indiv_rows and merged_row is None and self.batch_results:
            for key, raw in self.batch_results.items():
                entry = dict(raw)
                entry.setdefault("path", str(key))
                b_key = entry.get("breed_key")
                if "breed_short" not in entry:
                    if b_key in BREEDS:
                        entry["breed_short"] = format_breed_ru(b_key, short=True)
                    else:
                        entry["breed_short"] = _HYBRID_BREED_LABEL
                entry["suitability"] = entry.get("suitability") or _score_to_suitability(
                    int(entry.get("score", 0)), int(entry.get("identified", 0)), int(entry.get("total", 0))
                )
                if key == "__merged__":
                    merged_row = entry
                else:
                    indiv_rows.append(entry)

        if self._sort_col is not None and indiv_rows:
            indiv_rows = self._sort_rows(indiv_rows)

        return merged_row, indiv_rows

    def export_batch_to_excel(self, path: Union[str, Path]) -> Path:
        """
        Экспортировать сводную таблицу пасеки в Excel (.xlsx) с селекционными колонками
        (ММ п%, ММ Б (из 18), Пригодность) и 3 итоговыми строками Ср. / Мин. / Макс.
        """
        merged_row, indiv_rows = self._collect_export_rows()
        if not indiv_rows and merged_row is None:
            raise ValueError("Нет данных для экспорта")

        import openpyxl
        from openpyxl.comments import Comment
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

        def _write_excel_cell(sheet, row: int, column: int, value: Any):
            cell = sheet.cell(row, column)
            cell.value = value
            if isinstance(value, str):
                # Текст пользователя не должен превращаться в формулу Excel.
                # Сохраняем исходную строку, включая пробелы и символы =, +, -, @.
                cell.data_type = "s"
            return cell

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Сводная таблица"

        headers = [
            "Файл",
            "Крыльев",
            "Идент.",
            "Перекрытие, %",
            "Кубитальный индекс",
            "% Алпатова",
            "Дискоид. смещение",
            "Гантельный индекс",
            "Эталон для расчёта",
            "Баллы (из 18)",
            "ММ п%",
            "ММ Б (из 18)",
            "Пригодность",
        ]

        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1a5276", end_color="1a5276", fill_type="solid")
        thin_side = Side(style="thin", color="d0d7de")
        med_top = Side(style="medium", color="2c5aa0")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        summary_top_border = Border(left=thin_side, right=thin_side, top=med_top, bottom=thin_side)

        for col, h in enumerate(headers, 1):
            cell = _write_excel_cell(ws, 1, col, h)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 24
        ws.freeze_panes = "A2"
        detail_rows = ([merged_row] if merged_row is not None else []) + indiv_rows
        has_samples = any(r.get("sample") for r in detail_rows)
        note = OVERLAP_NOTE
        if has_samples:
            note += f" Доля крыльев и её интервал на листе «{_SAMPLE_SHEET}»."
        ws["C1"].comment = Comment(_IDENTIFIED_NOTE, APP_NAME)
        for key in ("D1", "K1"):
            ws[key].comment = Comment(note, APP_NAME, width=320, height=136)

        num_formats = {
            2: "0",
            3: "0",
            4: "0.0",
            5: "0.000",
            6: "0.0",
            7: "0.00",
            8: "0.000",
            10: "0",
            11: "0.00",
            12: "0",
        }

        def _write_excel_data_row(row_idx: int, data: Dict[str, Any], is_merged: bool = False):
            total = int(data.get("total", 0))
            identified = int(data.get("identified", 0))
            match_pct = round(float(data["breed_match_pct"]), 2) if _has_overlap(data) else 0.0
            mean_ci = round(float(data.get("mean_ci", 0.0)), 3)
            alpatov_pct = round(float(data.get("alpatov_pct", 0.0)), 2)
            mean_dsa = round(float(data.get("mean_dsa", 0.0)), 2)
            mean_hi = round(float(data.get("mean_hi", 0.0)), 3)
            score = int(data.get("score", 0))
            suitability = _score_to_suitability(score, identified, total)

            row_vals = [
                str(data.get("filename", "")),
                total,
                identified,
                match_pct,
                mean_ci,
                alpatov_pct,
                mean_dsa,
                mean_hi,
                _reference_label(data),
                score,
                match_pct,
                score,
                suitability,
            ]

            if not total:
                row_vals[2:12] = [None] * 10
            elif data.get("drone"):
                row_vals[2:4] = [None, None]
                row_vals[8:] = [_DRONE_SAMPLE, None, None, None, data["verdict"]]
                suitability = _DRONE_SAMPLE
            merged_fill = PatternFill(start_color="e7f5ff", end_color="e7f5ff", fill_type="solid")
            suit_bg_hex, suit_fg_hex = _SUITABILITY_COLORS_HEX.get(suitability, ("#ffffff", "#1a1a1a"))
            suit_fill = PatternFill(
                start_color=suit_bg_hex.lstrip("#"),
                end_color=suit_bg_hex.lstrip("#"),
                fill_type="solid",
            )

            for col_idx, val in enumerate(row_vals, 1):
                c = _write_excel_cell(ws, row_idx, col_idx, val)
                c.border = cell_border
                if col_idx in num_formats:
                    c.number_format = num_formats[col_idx]
                    c.alignment = Alignment(horizontal="right", vertical="center")
                    if col_idx in (4, 11) and val is not None and not _has_overlap(data) and total and not data.get("drone"):
                        # Для совместимости со старыми книгами оставляем числовой ноль, в Excel показываем пропуск.
                        c.number_format = '0.0;-0.0;"-"'
                        c.comment = Comment("Эталон не определён. Перекрытие не рассчитано.", APP_NAME)
                elif col_idx == 13:
                    c.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    c.alignment = Alignment(horizontal="left", vertical="center")

                if is_merged:
                    c.fill = merged_fill
                    c.font = Font(bold=True, color="1a1a1a")
                elif col_idx in (10, 12, 13):
                    c.fill = suit_fill
                    c.font = Font(bold=True, color=suit_fg_hex.lstrip("#"))

        current_row = 2
        if merged_row is not None:
            _write_excel_data_row(current_row, merged_row, is_merged=True)
            current_row += 1

        for row_data in indiv_rows:
            _write_excel_data_row(current_row, row_data, is_merged=False)
            current_row += 1

        # 3 итоговые строки: Ср., Мин., Макс. строго по отдельным семьям (без дублирования __merged__)
        stats_rows = indiv_rows if indiv_rows else ([merged_row] if merged_row is not None else [])
        stats_rows = _worker_scores(stats_rows)
        if stats_rows:
            summary_fill = PatternFill(start_color="e7f5ff", end_color="e7f5ff", fill_type="solid")
            summary_font = Font(bold=True, color="1a1a1a")

            overlaps = _overlaps(stats_rows)
            cols_data = {
                2: [int(r.get("total", 0)) for r in stats_rows],
                3: [int(r.get("identified", 0)) for r in stats_rows],
                4: overlaps,
                5: [float(r.get("mean_ci", 0.0)) for r in stats_rows],
                6: [float(r.get("alpatov_pct", 0.0)) for r in stats_rows],
                7: [float(r.get("mean_dsa", 0.0)) for r in stats_rows],
                8: [float(r.get("mean_hi", 0.0)) for r in stats_rows],
                10: [int(r.get("score", 0)) for r in stats_rows],
                11: overlaps,
                12: [int(r.get("score", 0)) for r in stats_rows],
            }
            summary_specs = [
                ("Ср.", lambda vals, c_idx: round(float(np.mean(vals)), 3 if c_idx in (5, 8) else (1 if c_idx in (2, 3) else 2))),
                ("Мин.", lambda vals, c_idx: int(np.min(vals)) if c_idx in (2, 3, 10, 12) else round(float(np.min(vals)), 3 if c_idx in (5, 8) else 2)),
                ("Макс.", lambda vals, c_idx: int(np.max(vals)) if c_idx in (2, 3, 10, 12) else round(float(np.max(vals)), 3 if c_idx in (5, 8) else 2)),
            ]

            for s_idx, (label, agg_fn) in enumerate(summary_specs):
                r_idx = current_row + s_idx
                border_to_use = summary_top_border if s_idx == 0 else cell_border
                for c_idx in range(1, len(headers) + 1):
                    if c_idx == 1:
                        val: Any = label
                    elif cols_data.get(c_idx):
                        val = agg_fn(cols_data[c_idx], c_idx)
                    else:
                        val = ""
                    cell = _write_excel_cell(ws, r_idx, c_idx, val)
                    cell.fill = summary_fill
                    cell.font = summary_font
                    cell.border = border_to_use
                    if c_idx == 1:
                        cell.alignment = Alignment(horizontal="left", vertical="center")
                    elif c_idx in cols_data:
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                        if label == "Ср." and c_idx in (2, 3, 10, 12):
                            cell.number_format = "0.0" if c_idx in (2, 3) else "0.00"
                        elif c_idx in num_formats:
                            cell.number_format = num_formats[c_idx]
                    else:
                        cell.alignment = Alignment(horizontal="center", vertical="center")

        for col_cells in ws.columns:
            max_length = max(len(str(cell.value if cell.value is not None else "")) for cell in col_cells)
            col_letter = col_cells[0].column_letter
            ws.column_dimensions[col_letter].width = min(max(max_length + 3, 10), 42)

        details_ws = wb.copy_worksheet(ws)
        details_ws.title = "Детали пасеки"
        details_ws.freeze_panes = ws.freeze_panes
        detail_headers = ["№ матки", "Окрас брюшка", "Возраст сота", "Аномалий Кауше"]
        for col_idx, title in enumerate(detail_headers, 14):
            cell = _write_excel_cell(details_ws, 1, col_idx, title)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border

        for row_idx, data in enumerate(detail_rows, 2):
            detail_values = [
                str(data.get("queen_number", "") or ""),
                str(data.get("tergite_color", "") or ""),
                format_comb_age_ru(data.get("comb_age", "")),
                int(data.get("kausche_count", 0) or 0),
            ]
            for col_idx, value in enumerate(detail_values, 14):
                cell = _write_excel_cell(details_ws, row_idx, col_idx, value)
                cell.border = cell_border
                cell.alignment = Alignment(
                    horizontal="right" if col_idx == 17 else "left", vertical="center"
                )
                if col_idx == 17:
                    cell.number_format = "0"
                if merged_row is not None and row_idx == 2:
                    cell.fill = copy(details_ws.cell(row_idx, 1).fill)
                    cell.font = copy(details_ws.cell(row_idx, 1).font)

        for col_idx in range(14, 18):
            col_cells = list(details_ws.iter_cols(min_col=col_idx, max_col=col_idx))[0]
            max_length = max(len(str(cell.value if cell.value is not None else "")) for cell in col_cells)
            details_ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_length + 3, 10), 42)

        # Первые два листа остаются на своих местах с прежними 13 и 17 колонками.
        # Не выводим доли по числу «Ид.» и не усредняем интервалы разных семей.
        if has_samples:
            samples = wb.create_sheet(_SAMPLE_SHEET)
            samples.freeze_panes = "B2"
            samples.row_dimensions[1].height = 32
            sample_headers = (
                ("Файл", 35), ("Эталон для расчёта", 33), ("В эталоне, шт.", 15),
                ("С тремя промерами, шт.", 16), ("Доля в эталоне, %", 16),
                ("Уилсон 95%\nНиз, %", 16), ("Уилсон 95%\nВерх, %", 16), ("Перекрытие, %", 18),
            )
            for col_idx, (title, width) in enumerate(sample_headers, 1):
                cell = _write_excel_cell(samples, 1, col_idx, title)
                samples.column_dimensions[cell.column_letter].width = width
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = cell_border

            for row_idx, data in enumerate(detail_rows, 2):
                m = data.get("sample")
                vals = [str(data.get("filename", ""))]
                if m:
                    vals.extend([data["eval_breed_ru"], m.matched, m.n, m.pct, m.low, m.high, m.overlap])
                else:
                    vals.extend([_DRONE_SAMPLE if data.get("drone") else _NO_DATA] + [None] * 6)
                for col_idx, value in enumerate(vals, 1):
                    cell = _write_excel_cell(samples, row_idx, col_idx, value)
                    cell.border = cell_border
                    if col_idx >= 5:
                        cell.number_format = "0.0"
                    if data is merged_row:
                        cell.fill = copy(ws.cell(row_idx, 1).fill)
                        cell.font = copy(ws.cell(row_idx, 1).font)
            for row_idx, note in enumerate((_MATCH_NOTE, SAMPLING_NOTE, OVERLAP_NOTE), len(detail_rows) + 3):
                samples.merge_cells(start_row=row_idx, start_column=1, end_row=row_idx, end_column=8)
                cell = _write_excel_cell(samples, row_idx, 1, note)
                cell.alignment = Alignment(wrap_text=True, vertical="center")
                samples.row_dimensions[row_idx].height = 34

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.stem + "_", suffix=".xlsx")
        os.close(fd)
        try:
            wb.save(temporary)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

        return target

    def _confirmed_export_path(self, selected: str, suffix: str) -> Optional[Path]:
        """Диалог уже проверил выбранный путь, но не имя с добавленным расширением."""
        if not selected:
            return None
        if selected.lower().endswith(suffix):
            return Path(selected)
        target = Path(selected + suffix)
        if os.path.lexists(target) and QMessageBox.question(
            self, "Замена файла", f"Файл «{target.name}» уже существует. Заменить его?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return None
        return target

    def _export_batch_excel(self):
        """Диалог сохранения сводной таблицы в Excel."""
        if not self._raw_rows and self._merged_row is None and not self.batch_results:
            QMessageBox.warning(self, "Ошибка", "Нет данных для экспорта")
            return

        default_path = str(self._default_export_dir() / "сводная_таблица.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить сводную таблицу",
            default_path,
            "Excel Files (*.xlsx)",
        )
        target = self._confirmed_export_path(path, ".xlsx")
        if target is None:
            return

        try:
            saved = self.export_batch_to_excel(target)
            set_folder = getattr(self.window(), "_set_current_folder", None)
            if set_folder is not None:
                set_folder(saved.parent)
            QMessageBox.information(self, "Успех", f"Сохранено:\n{saved}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка: {str(e)}")

    def _export_batch_to_excel(self):
        """Обратная совместимость со старым именем слота экспорта Excel."""
        self._export_batch_excel()

    def export_summary_to_png(self, path: Union[str, Path], dpi: int = 200) -> Path:
        """
        Сгенерировать чистую PNG-инфографику сводной таблицы морфометрии пасеки
        для публикации в MAX/Telegram (matplotlib Agg, без обрезки скроллом).
        """
        merged_row, indiv_rows = self._collect_export_rows()
        rows = indiv_rows if indiv_rows else ([merged_row] if merged_row is not None else [])
        if not rows:
            raise ValueError("Нет данных для экспорта")

        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import FancyBboxPatch
        from matplotlib.ticker import MaxNLocator

        stats = self._compute_apiary_stats(rows)
        n_all = len(rows)

        # Защитный лимит: если семей > 60, выводим топ-60 по баллу и перекрытию.
        if n_all > _MAX_PNG_ROWS:
            display_rows = sorted(
                rows,
                key=lambda r: (
                    -int(r.get("score", 0)),
                    -float(r["breed_match_pct"]) if _has_overlap(r) else 1.0,
                    str(r.get("filename", "")).casefold(),
                ),
            )[:_MAX_PNG_ROWS]
            hidden_count = n_all - _MAX_PNG_ROWS
        else:
            display_rows = list(rows)
            hidden_count = 0

        show_charts = n_all >= 2

        # Геометрия листа в дюймах (динамическая высота без сжатия и наложений)
        fig_w = 13.0
        pad_top = 0.28
        header_h = 1.62
        gap_header = 0.24
        charts_h = 2.20 if show_charts else 0.0
        gap_charts = 0.24 if show_charts else 0.0

        table_row_h = 0.31
        header_row_h = 0.38
        summary_row_h = 0.33
        table_h = header_row_h + len(display_rows) * table_row_h + 3 * summary_row_h
        note_h = 0.32 if hidden_count > 0 else 0.0
        gap_footer = 0.20
        footer_h = 0.56
        pad_bottom = 0.18

        fig_h = (
            pad_top
            + header_h
            + gap_header
            + charts_h
            + gap_charts
            + table_h
            + note_h
            + gap_footer
            + footer_h
            + pad_bottom
        )

        def _y_norm(y_in: float) -> float:
            return y_in / fig_h

        def _h_norm(h_in: float) -> float:
            return h_in / fig_h

        rc_overrides = {
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
        }

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_png = tempfile.mkstemp(dir=target.parent, prefix=target.stem + "_", suffix=".png")
        os.close(fd)

        try:
            with matplotlib.rc_context(rc_overrides):
                fig = Figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#ffffff")
                FigureCanvasAgg(fig)

                left_m = 0.032
                full_w = 1.0 - 2 * left_m

                # Расчёт вертикальных координат сверху вниз
                cursor_top = fig_h - pad_top

                # --- 1. ШАПКА + 4 KPI-КАРТОЧКИ ---
                header_bottom = cursor_top - header_h
                ax_hdr = fig.add_axes([left_m, _y_norm(header_bottom), full_w, _h_norm(header_h)])
                ax_hdr.set_xlim(0.0, 1.0)
                ax_hdr.set_ylim(0.0, 1.0)
                ax_hdr.axis("off")

                # Верхняя тёмно-синяя полоса заголовка
                banner = FancyBboxPatch(
                    (0.0, 0.59), 1.0, 0.40,
                    boxstyle="round,pad=0.0,rounding_size=0.012",
                    facecolor="#1a5276",
                    edgecolor="none",
                    transform=ax_hdr.transAxes,
                )
                ax_hdr.add_patch(banner)
                ax_hdr.text(
                    0.02, 0.79,
                    "СВОДНАЯ ТАБЛИЦА МОРФОМЕТРИИ ПАСЕКИ",
                    color="#ffffff",
                    fontsize=14.5,
                    fontweight="bold",
                    va="center",
                    ha="left",
                    transform=ax_hdr.transAxes,
                )
                date_str = datetime.now().strftime("%d.%m.%Y")
                ax_hdr.text(
                    0.98, 0.79,
                    f"Дата: {date_str}",
                    color="#dceefb",
                    fontsize=10.5,
                    fontweight="bold",
                    va="center",
                    ha="right",
                    transform=ax_hdr.transAxes,
                )

                # 4 KPI-карточки под синей полосой
                sc = stats["suitability_counts"]
                plem_cnt = sc["Элита"] + sc["Репродуктор"]
                plem_pct = (100.0 * plem_cnt / n_all) if n_all > 0 else 0.0

                kpi_cards = [
                    (
                        "Обследовано",
                        f"{n_all} сем. / {stats['total_wings']} кр.",
                        f"Ср. {stats['total_wings'] / n_all:.1f} крыльев на семью",
                        "#1a5276",
                    ),
                    (
                        "Перекрытие диапазонов",
                        f"ср. {stats['match_mean']:.1f}%" if stats["match_mean"] is not None else "-",
                        (f"мин {stats['match_min']:.1f}% .. макс {stats['match_max']:.1f}%"
                         if stats["match_mean"] is not None else "Нет данных по эталону"),
                        "#1971c2",
                    ),
                    (
                        "Баллы v.2.5 (из 18)",
                        f"ср. {stats['score_mean']:.1f} из 18",
                        f"мин {stats['score_min']} .. макс {stats['score_max']}",
                        "#2b8a3e" if stats["score_mean"] >= 10 else ("#d97706" if stats["score_mean"] >= 5 else "#c92a2a"),
                    ),
                    (
                        "Племенное ядро (15-18 б.)",
                        f"{plem_cnt} из {n_all} ({plem_pct:.0f}%)",
                        f"Элита: {sc['Элита']} | Репр.: {sc['Репродуктор']} | Сел.: {sc['Селекция']}",
                        "#1b7a3d",
                    ),
                ]

                card_gap = 0.014
                card_w = (1.0 - 3 * card_gap) / 4.0
                for idx, (k_title, k_val, k_sub, accent) in enumerate(kpi_cards):
                    cx = idx * (card_w + card_gap)
                    box = FancyBboxPatch(
                        (cx, 0.02), card_w, 0.50,
                        boxstyle="round,pad=0.0,rounding_size=0.010",
                        facecolor="#f4f8fc",
                        edgecolor="#c5d9ed",
                        linewidth=1.0,
                        transform=ax_hdr.transAxes,
                    )
                    ax_hdr.add_patch(box)
                    ax_hdr.text(
                        cx + 0.014, 0.41,
                        k_title,
                        color="#495057",
                        fontsize=8.3,
                        fontweight="bold",
                        va="center",
                        ha="left",
                        transform=ax_hdr.transAxes,
                    )
                    ax_hdr.text(
                        cx + 0.014, 0.23,
                        k_val,
                        color=accent,
                        fontsize=12.5,
                        fontweight="bold",
                        va="center",
                        ha="left",
                        transform=ax_hdr.transAxes,
                    )
                    ax_hdr.text(
                        cx + 0.014, 0.09,
                        k_sub,
                        color="#5c6b7a",
                        fontsize=7.7,
                        va="center",
                        ha="left",
                        transform=ax_hdr.transAxes,
                    )

                cursor_top = header_bottom - gap_header

                # --- 2. ВЕРХНЯЯ ПОЛОСА 1x2 МИНИ-ДИАГРАММ (если >= 2 семей) ---
                if show_charts:
                    charts_bottom = cursor_top - charts_h
                    # Внутренние отступы для подписей осей Y и заголовков
                    ch_pad_y = 0.24
                    ch_inner_h = charts_h - ch_pad_y - 0.16
                    ch_y = charts_bottom + 0.16

                    # Левая диаграмма: Распределение пород
                    ax_b = fig.add_axes([
                        left_m + 0.14,
                        _y_norm(ch_y),
                        full_w * 0.47 - 0.15,
                        _h_norm(ch_inner_h),
                    ])
                    breed_items = stats["breed_counts"]
                    b_labels = [_truncate_text(name, 22) for name, _ in breed_items][::-1]
                    b_counts = [cnt for _, cnt in breed_items][::-1]
                    short_to_hex = {
                        format_breed_ru(k, short=True): col_hex
                        for k, col_hex in BREED_COLORS_HEX.items()
                    }
                    b_colors = [
                        short_to_hex.get(name, "#868e96")
                        for name, _ in breed_items
                    ][::-1]

                    y_pos_b = np.arange(len(b_labels))
                    bars_b = ax_b.barh(y_pos_b, b_counts, height=0.58, color=b_colors, edgecolor="none")
                    ax_b.set_yticks(y_pos_b)
                    ax_b.set_yticklabels(b_labels, fontsize=8.5, color="#1a1a1a")
                    max_b = max(b_counts) if b_counts else 1
                    ax_b.set_xlim(0, max_b * 1.38)
                    ax_b.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax_b.xaxis.grid(True, linestyle="--", alpha=0.35, color="#adb5bd")
                    ax_b.set_axisbelow(True)
                    ax_b.spines["top"].set_visible(False)
                    ax_b.spines["right"].set_visible(False)
                    ax_b.spines["left"].set_color("#ced4da")
                    ax_b.spines["bottom"].set_color("#ced4da")
                    ax_b.tick_params(axis="x", labelsize=7.8, colors="#495057")
                    ax_b.set_title(
                        "Преобладающие породы в семьях",
                        fontsize=9.8,
                        fontweight="bold",
                        color="#1a3a5c",
                        loc="left",
                        pad=6,
                    )
                    for bar, cnt in zip(bars_b, b_counts):
                        pct = 100.0 * cnt / n_all
                        ax_b.text(
                            bar.get_width() + max_b * 0.03,
                            bar.get_y() + bar.get_height() / 2.0,
                            f"{cnt} ({pct:.0f}%)",
                            va="center",
                            ha="left",
                            fontsize=8.2,
                            fontweight="bold",
                            color="#212529",
                        )

                    # Правая диаграмма: Категории пригодности
                    ax_s = fig.add_axes([
                        left_m + full_w * 0.51 + 0.135,
                        _y_norm(ch_y),
                        full_w * 0.49 - 0.14,
                        _h_norm(ch_inner_h),
                    ])
                    suit_display = [
                        ("Элита (17-18)", sc["Элита"], "#1b7a3d"),
                        ("Репродуктор (15-16)", sc["Репродуктор"], "#40c057"),
                        ("Селекция (10-14)", sc["Селекция"], "#74b816"),
                        ("Себе и друзьям (5-9)", sc["Себе и друзьям"], "#f59f00"),
                        ("Не пригодна (<5)", sc["Не пригодна"], "#e03131"),
                        ("Предварительно", sc[_PRELIMINARY_SAMPLE], "#868e96"),
                        ("Мало или нет данных", sc[_NO_DATA] + sc[_INCOMPLETE_SAMPLE], "#adb5bd"),
                        ("Трутни", sc[_DRONE_SAMPLE], "#868e96"),
                    ][::-1]
                    s_labels = [x[0] for x in suit_display]
                    s_counts = [x[1] for x in suit_display]
                    s_colors = [x[2] for x in suit_display]

                    y_pos_s = np.arange(len(s_labels))
                    bars_s = ax_s.barh(y_pos_s, s_counts, height=0.60, color=s_colors, edgecolor="none")
                    ax_s.set_yticks(y_pos_s)
                    ax_s.set_yticklabels(s_labels, fontsize=8.3, color="#1a1a1a")
                    max_s = max(max(s_counts), 1)
                    ax_s.set_xlim(0, max_s * 1.38)
                    ax_s.xaxis.set_major_locator(MaxNLocator(integer=True))
                    ax_s.xaxis.grid(True, linestyle="--", alpha=0.35, color="#adb5bd")
                    ax_s.set_axisbelow(True)
                    ax_s.spines["top"].set_visible(False)
                    ax_s.spines["right"].set_visible(False)
                    ax_s.spines["left"].set_color("#ced4da")
                    ax_s.spines["bottom"].set_color("#ced4da")
                    ax_s.tick_params(axis="x", labelsize=7.8, colors="#495057")
                    ax_s.set_title(
                        "Пригодность семей (шкала v.2.5)",
                        fontsize=9.8,
                        fontweight="bold",
                        color="#1a3a5c",
                        loc="left",
                        pad=6,
                    )
                    for bar, cnt in zip(bars_s, s_counts):
                        pct = 100.0 * cnt / n_all
                        ax_s.text(
                            bar.get_width() + max_s * 0.03,
                            bar.get_y() + bar.get_height() / 2.0,
                            f"{cnt} ({pct:.0f}%)",
                            va="center",
                            ha="left",
                            fontsize=8.2,
                            fontweight="bold",
                            color="#212529",
                        )

                    cursor_top = charts_bottom - gap_charts

                # --- 3. ТАБЛИЦА СЕМЕЙ + 3 ИТОГОВЫЕ СТРОКИ (Ср., Мин., Макс.) ---
                table_bottom = cursor_top - table_h
                ax_tbl = fig.add_axes([left_m, _y_norm(table_bottom), full_w, _h_norm(table_h)])
                ax_tbl.axis("off")

                col_labels = [
                    "№",
                    "Семья / Файл",
                    "Кр.",
                    "Ид.",
                    "Перекр.%",
                    "CI",
                    "Алп.%",
                    "DsA",
                    "HI",
                    "Эталон",
                    "Балл",
                    "Пригодность",
                ]
                col_widths = [
                    0.035,
                    0.215,
                    0.048,
                    0.048,
                    0.072,
                    0.065,
                    0.068,
                    0.064,
                    0.065,
                    0.130,
                    0.055,
                    0.135,
                ]

                cell_texts: List[List[str]] = []
                row_suits: List[Optional[str]] = []

                for idx, r in enumerate(display_rows, 1):
                    total_i = int(r.get("total", 0))
                    ident_i = int(r.get("identified", 0))
                    score_i = int(r.get("score", 0))
                    suit_i = _score_to_suitability(score_i, ident_i, total_i)
                    b_short = _reference_label(r, short=True) or "-"
                    if b_short == _HYBRID_BREED_LABEL:
                        b_short_cell = "Помесь"
                    else:
                        b_short_cell = _truncate_text(b_short, 16)

                    cell_texts.append([
                        str(idx),
                        _truncate_text(str(r.get("filename", "")), 34),
                        str(total_i),
                        str(ident_i),
                        f"{float(r['breed_match_pct']):.1f}%" if _has_overlap(r) else "-",
                        f"{float(r.get('mean_ci', 0.0)):.3f}",
                        f"{float(r.get('alpatov_pct', 0.0)):.1f}%",
                        f"{float(r.get('mean_dsa', 0.0)):.2f}",
                        f"{float(r.get('mean_hi', 0.0)):.3f}",
                        b_short_cell,
                        str(score_i),
                        suit_i,
                    ])
                    if not total_i:
                        cell_texts[-1][3:11] = ["-"] * 8
                    elif r.get("drone"):
                        cell_texts[-1][3:5] = ["-", "-"]
                        suit_i = _DRONE_SAMPLE
                        cell_texts[-1][9:] = [_DRONE_SAMPLE, "-", _truncate_text(r["verdict"], 18)]
                    row_suits.append(suit_i)

                # Итоговые строки (строго по всем отдельным семьям rows)
                scored = _worker_scores(rows)
                summary_rows_cells = []
                if scored:
                    v_tot = [int(r.get("total", 0)) for r in scored]
                    v_id = [int(r.get("identified", 0)) for r in scored]
                    v_mp = _overlaps(scored)
                    v_ci = [float(r.get("mean_ci", 0.0)) for r in scored]
                    v_al = [float(r.get("alpatov_pct", 0.0)) for r in scored]
                    v_ds = [float(r.get("mean_dsa", 0.0)) for r in scored]
                    v_hi = [float(r.get("mean_hi", 0.0)) for r in scored]
                    v_sc = [int(r.get("score", 0)) for r in scored]

                    summary_rows_cells = [
                        [
                            "",
                            "Ср.",
                            f"{np.mean(v_tot):.1f}",
                            f"{np.mean(v_id):.1f}",
                            f"{np.mean(v_mp):.1f}%" if v_mp else "-",
                            f"{np.mean(v_ci):.3f}",
                            f"{np.mean(v_al):.1f}%",
                            f"{np.mean(v_ds):.2f}",
                            f"{np.mean(v_hi):.3f}",
                            "",
                            f"{np.mean(v_sc):.1f}",
                            "",
                        ],
                        [
                            "",
                            "Мин.",
                            f"{int(np.min(v_tot))}",
                            f"{int(np.min(v_id))}",
                            f"{np.min(v_mp):.1f}%" if v_mp else "-",
                            f"{np.min(v_ci):.3f}",
                            f"{np.min(v_al):.1f}%",
                            f"{np.min(v_ds):.2f}",
                            f"{np.min(v_hi):.3f}",
                            "",
                            f"{int(np.min(v_sc))}",
                            "",
                        ],
                        [
                            "",
                            "Макс.",
                            f"{int(np.max(v_tot))}",
                            f"{int(np.max(v_id))}",
                            f"{np.max(v_mp):.1f}%" if v_mp else "-",
                            f"{np.max(v_ci):.3f}",
                            f"{np.max(v_al):.1f}%",
                            f"{np.max(v_ds):.2f}",
                            f"{np.max(v_hi):.3f}",
                            "",
                            f"{int(np.max(v_sc))}",
                            "",
                        ],
                    ]
                cell_texts.extend(summary_rows_cells)
                row_suits.extend([None, None, None])

                tbl = ax_tbl.table(
                    cellText=cell_texts,
                    colLabels=col_labels,
                    colWidths=col_widths,
                    cellLoc="center",
                    loc="center",
                    bbox=[0.0, 0.0, 1.0, 1.0],
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(8.3)

                n_data = len(display_rows)
                for (r_idx, c_idx), cell in tbl.get_celld().items():
                    cell.set_edgecolor("#d0d7de")
                    cell.set_linewidth(0.6)
                    if r_idx == 0:
                        cell.set_facecolor("#1a5276")
                        cell.set_text_props(color="#ffffff", fontweight="bold", fontsize=8.4)
                        cell.set_edgecolor("#154360")
                    elif r_idx <= n_data:
                        base_bg = "#ffffff" if (r_idx % 2 == 1) else "#f8fafc"
                        suit_val = row_suits[r_idx - 1]
                        if c_idx in (10, 11) and suit_val in _SUITABILITY_COLORS_HEX:
                            s_bg, s_fg = _SUITABILITY_COLORS_HEX[suit_val]
                            cell.set_facecolor(s_bg)
                            cell.set_text_props(color=s_fg, fontweight="bold", fontsize=8.3)
                        else:
                            cell.set_facecolor(base_bg)
                            cell.set_text_props(color="#1a1a1a", fontsize=8.2)
                        if c_idx in (1, 9):
                            cell.get_text().set_ha("left")
                            cell.PAD = 0.04
                    else:
                        cell.set_facecolor("#e7f5ff")
                        cell.set_text_props(color="#1a3a5c", fontweight="bold", fontsize=8.4)
                        if r_idx == n_data + 1:
                            cell.set_edgecolor("#74a9d8")
                            cell.set_linewidth(0.9)
                        if c_idx == 1:
                            cell.get_text().set_ha("left")
                            cell.PAD = 0.04

                cursor_top = table_bottom

                # Примечание при усечении > 60 семей
                if hidden_count > 0:
                    note_y = cursor_top - note_h * 0.60
                    fig.text(
                        0.5,
                        _y_norm(note_y),
                        f"... и ещё {hidden_count} семей, полная таблица в Excel",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        style="italic",
                        color="#495057",
                    )
                    cursor_top -= note_h

                # --- 4. ПОДВАЛ ---
                footer_top = cursor_top - gap_footer
                fig.text(
                    0.5,
                    _y_norm(footer_top - 0.14),
                    "Шкала «Порода по крыльям» v.2.5 (макс. 18): 17-18 Элита  |  15-16 Репродуктор  |  "
                    "10-14 Селекция  |  5-9 Себе и друзьям  |  <5 Не пригодна",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="#495057",
                )
                fig.text(
                    0.5,
                    _y_norm(footer_top - 0.38),
                    f"Создано в программе {APP_NAME} (NeuroWings) v{APP_VERSION} | {APP_TELEGRAM_LABEL}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    style="italic",
                    color="#6c757d",
                )

                fig.savefig(temp_png, format="png", dpi=dpi, facecolor="#ffffff")
            os.replace(temp_png, target)
        finally:
            if os.path.exists(temp_png):
                os.unlink(temp_png)

        return target

    def _on_export_png_clicked(self):
        """Диалог сохранения сводной PNG-инфографики по пасеке."""
        if not self._raw_rows and self._merged_row is None and not self.batch_results:
            QMessageBox.warning(self, "Ошибка", "Нет данных для экспорта")
            return

        default_path = str(self._default_export_dir() / "сводка_пасеки.png")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить сводку пасеки (PNG)",
            default_path,
            "PNG Image (*.png)",
        )
        target = self._confirmed_export_path(path, ".png")
        if target is None:
            return

        try:
            saved = self.export_summary_to_png(target, dpi=200)
            set_folder = getattr(self.window(), "_set_current_folder", None)
            if set_folder is not None:
                set_folder(saved.parent)
            QMessageBox.information(self, "Успех", f"Сводка сохранена:\n{saved}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка экспорта PNG: {str(e)}")
