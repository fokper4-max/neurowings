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
from types import SimpleNamespace
from typing import List, Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QLabel, QPushButton, QHeaderView, QScrollArea, QFileDialog, QMessageBox,
    QApplication, QFrame, QLineEdit
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal
from PyQt5.QtGui import QColor, QFont

from ..core.constants import BREEDS, BREED_NAMES_RU, format_breed_ru
from ..core.calculations import ci_to_alpatov
from ..core.data_models import ImageData
from ..core.colony_analysis import ColonyAnalysisService, analyze_colony
from ..core.pdf_passport import generate_pdf_passport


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


def _call_generate_pdf_passport(data, path, sample_name, target_breed, analysis_result, subtitle: Optional[str] = None):
    """Вызвать generate_pdf_passport с поддержкой опционального аргумента subtitle."""
    kwargs = {
        "sample_name": sample_name,
        "target_breed": target_breed,
        "analysis_result": analysis_result,
    }
    if subtitle:
        try:
            params = inspect.signature(generate_pdf_passport).parameters
            accepts_subtitle = (
                "subtitle" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_subtitle = True
        if accepts_subtitle:
            kwargs["subtitle"] = subtitle
    return generate_pdf_passport(data, path, **kwargs)


class AnalysisWidget(QWidget):
    """Виджет анализа результатов исследований"""

    goto_wing_signal = pyqtSignal(int)
    goto_source_wing_signal = pyqtSignal(str, int)
    merged_name_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_data = None
        self.aggregate_mode = False
        self.aggregate_meta = None
        self._last_auto_merged_name = ""
        self.graphs_widget = None
        self.save_tps_callback = None
        self.target_breed = "auto"
        self.last_result = None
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
        header.addWidget(title)
        header.addStretch()

        self.btn_pdf = QPushButton("📄 PDF-Паспорт")
        self.btn_pdf.setToolTip("Сохранить одностраничный сертификат (паспорт) пчелосемьи в PDF")
        self.btn_pdf.clicked.connect(lambda _checked=False: self._export_to_pdf())
        header.addWidget(self.btn_pdf)

        self.btn_export = QPushButton("📊 Экспорт в Excel")
        self.btn_export.clicked.connect(self._export_to_excel)
        header.addWidget(self.btn_export)

        self.btn_best_bees = QPushButton("🏆 Лучшие пчёлы")
        self.btn_best_bees.setToolTip("Выделить крылья, наиболее соответствующие породе (тройная фильтрация по CI→DsA→HI)")
        self.btn_best_bees.clicked.connect(self._highlight_best_bees)
        header.addWidget(self.btn_best_bees)

        main_layout.addLayout(header)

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

        self.analysis_table = QTableWidget()
        self.analysis_table.setColumnCount(4)
        self.analysis_table.setHorizontalHeaderLabels(["№", "Показатель", "Значение", "Баллы"])
        self.analysis_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.analysis_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.analysis_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.analysis_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.analysis_table.setColumnWidth(0, 40)
        score_header_item = self.analysis_table.horizontalHeaderItem(3)
        if score_header_item is not None:
            score_header_item.setSizeHint(QSize(150, 0))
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

        main_layout.addStretch()
        scroll.setWidget(scroll_content)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)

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

    def _add_row(self, num, param, value, score=""):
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
        return row

    def _add_subrow(self, param, value, score=""):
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
        return row

    @staticmethod
    def calculate_analysis_results(image_data: ImageData, target_breed: str = None):
        """Рассчитать результаты анализа без обновления UI (через единый ColonyAnalysisService)."""
        if not image_data or not getattr(image_data, "wings", None):
            return None
        return ColonyAnalysisService.analyze_image(image_data, target_breed=target_breed, reanalyze_wings=True)

    def update_statistics(self, image_data, target_breed: str = None, aggregate_meta: Optional[dict] = None):
        """Обновить статистику для изображения или списка крыльев."""
        if target_breed is not None:
            self.target_breed = target_breed
        self.current_data = image_data
        self.aggregate_mode = isinstance(image_data, list)
        self.aggregate_meta = aggregate_meta if self.aggregate_mode else None
        if self.aggregate_mode:
            image_data_obj = SimpleNamespace(
                wings=image_data, analysis_results={}, analyze_all_wings=lambda: None
            )
        else:
            image_data_obj = image_data

        self.analysis_table.setRowCount(0)
        self.results_table.setRowCount(0)

        wings_raw = getattr(image_data_obj, "wings", None) if image_data_obj else None
        self._update_aggregate_banner(len(wings_raw) if wings_raw else 0)

        if not image_data_obj or not wings_raw or len(wings_raw) == 0:
            self.last_result = None
            self.results_table.setColumnCount(7)
            self.results_table.setHorizontalHeaderLabels([
                "№", "Кубит. индекс", "% Алпатова", "Дискоид. смещ.",
                "Гантел. индекс", "Порода", "Статус"
            ])
            self._configure_results_table_headers(7)
            if self.graphs_widget:
                self.graphs_widget.clear_graphs("Нет данных")
            return

        if not self.aggregate_mode and hasattr(image_data_obj, "analyze_all_wings"):
            image_data_obj.analyze_all_wings()

        res = analyze_colony(
            image_data_obj.wings,
            target_breed=self.target_breed,
            reanalyze_wings=False,
        )
        self.last_result = res
        if hasattr(image_data_obj, "analysis_results") and isinstance(image_data_obj.analysis_results, dict):
            image_data_obj.analysis_results.update(res.to_summary_dict())

        # Заполняем таблицу анализа
        wings_info = str(res.total)
        if res.disabled_wings_count > 0:
            wings_info = f"{res.total} (отключено: {res.disabled_wings_count})"
        self._add_row(1, "Количество крыльев в расчёте", wings_info)

        self._add_row(
            2,
            "Неидентифицированные крылья (вне стандартов)",
            f"{res.not_identified} ({res.not_id_pct:.1f}%)",
            res.penalty_not_id,
        )

        self._add_row(3, "Морфометрические показатели (среднее ± ошибка):", "")
        self._add_subrow(
            "кубитальный индекс (CI)",
            f"{res.ci.mean:.3f} ± {res.ci.sem:.3f}",
            f"{res.alpatov_pct:.1f}% Алпатов",
        )
        rutt = res.ruttner
        rutt_badge = f"−:{rutt.get('minus', 0)} / 0:{rutt.get('zero', 0)} / +:{rutt.get('plus', 0)}"
        self._add_subrow(
            "дискоидальное смещение (DsA)",
            f"{res.dsa.mean:+.3f}° ± {res.dsa.sem:.3f}°",
            rutt_badge,
        )
        self._add_subrow(
            "гантельный индекс (HI)",
            f"{res.hi.mean:.3f} ± {res.hi.sem:.3f}",
        )

        self._add_row(4, "Распределение крыльев по породам:", "")
        for breed_name in BREEDS:
            self._add_subrow(
                format_breed_ru(breed_name),
                res.breed_counts.get(breed_name, 0),
            )

        self._add_row(
            5,
            "Преобладающая порода",
            res.dominant_breed_ru if res.dominant_breed else "Помесь / Бакфаст (вне стандарта)",
        )

        id_pct_display = round(res.breed_match_pct, 1)
        self._add_row(
            6,
            "Вероятностная оценка соответствия породе",
            f"{id_pct_display:.1f}%",
            res.breed_score,
        )

        self._add_row(7, "Однородность (целостность) семьи по:", "")
        self._add_subrow(
            "кубитальному индексу",
            f"{res.ci_integrity} (разброс {res.ci.cv:.1f}%)",
            res.ci_score,
        )
        self._add_subrow(
            "дискоидальному смещению",
            f"{res.dsa_integrity} (разброс {res.dsa.cv:.1f}%)",
        )
        self._add_subrow(
            "гантельному индексу",
            f"{res.hi_integrity} (разброс {res.hi.cv:.1f}%)",
            res.hi_score,
        )

        self._add_row(8, "Степень чистопородности (отсутствие гибридизации) по:", "")
        self._add_subrow("кубитальному индексу", res.ci_hybrid, res.ci_hyb_score)
        self._add_subrow("дискоидальному смещению", res.dsa_hybrid, res.dsa_hyb_score)
        self._add_subrow("гантельному индексу", res.hi_hybrid, res.hi_hyb_score)

        row = self._add_row(9, "ИТОГО БАЛЛОВ", f"{res.total_score} из {res.max_possible_score}", res.total_score)
        item = self.analysis_table.item(row, 2)
        if item:
            item.setFont(QFont("Arial", 13, QFont.Bold))
            item.setForeground(QColor("#2c5aa0"))

        max_score = getattr(res, "max_possible_score", 18)
        elite_label = (
            f"родоначальница линии (17-{max_score} из {max_score})"
            if max_score > 17
            else f"родоначальница линии (17 из {max_score})"
        )
        self._add_row(10, "Заключение о пригодности семьи:", res.verdict_title)
        self._add_subrow(elite_label, "✅ пригодна" if res.total_score >= 17 else "❌ не пригодна")
        self._add_subrow("вывод племенных маток (≥15 баллов)", "✅ пригодна" if res.total_score >= 15 else "❌ не пригодна")
        self._add_subrow("для селекции (≥10 баллов)", "✅ пригодна" if res.total_score >= 10 else "❌ не пригодна")
        self._add_subrow("пользовательная на мёд (≥5 баллов)", "✅ пригодна" if res.total_score >= 5 else "❌ не пригодна")

        # Обновляем графики (лениво, если вкладка графиков сейчас не открыта)
        if self.graphs_widget:
            self.graphs_widget.schedule_update(
                res.ci.values, res.dsa.values, res.hi.values, res.wing_numbers_valid
            )

        # Таблица результатов по крыльям (все крылья и в обычном, и в объединённом режиме)
        wings = image_data_obj.wings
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
            self.results_table.setItem(i, 1, QTableWidgetItem(f"{a.CI:.3f}"))
            self.results_table.setItem(i, 2, QTableWidgetItem(f"{alpatov:.1f}%"))
            self.results_table.setItem(i, 3, QTableWidgetItem(f"{a.DsA:.3f}"))
            self.results_table.setItem(i, 4, QTableWidgetItem(f"{a.HI:.3f}"))
            breeds_text = format_breed_ru(a.breeds, short=True) if a.breeds else "-"
            self.results_table.setItem(i, 5, QTableWidgetItem(breeds_text))

            if not enabled:
                status = "⏸ Откл."
                bg = QColor("#f1f3f5")
            elif a.is_identified:
                status = "✅"
                bg = QColor("#e8f5e9")
            else:
                status = "❌"
                bg = QColor("#ffebee")

            status_item = QTableWidgetItem(status)
            if a.invalid_reason:
                status_item.setToolTip(a.invalid_reason)
            elif getattr(a, "orientation_warning", ""):
                status_item.setToolTip(a.orientation_warning)

            self.results_table.setItem(i, 6, status_item)
            if src_item is not None:
                self.results_table.setItem(i, 7, src_item)

            for col in range(col_count):
                it = self.results_table.item(i, col)
                if it:
                    it.setBackground(bg)
                    it.setForeground(QColor("#1a1a1a"))

        self.analysis_table.update()
        self.results_table.update()

    def _export_to_pdf(self, mating_mode: Optional[str] = None):
        """Экспорт одностраничного PDF-Паспорта семьи."""
        if not isinstance(mating_mode, str):
            mating_mode = None
        wings = self.current_data if self.aggregate_mode else getattr(self.current_data, "wings", None)
        if not self.current_data or not wings:
            QMessageBox.warning(self, "PDF-Паспорт", "Нет данных для формирования PDF-Паспорта.")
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

        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить PDF-Паспорт пчелосемьи", default_path, "PDF Документ (*.pdf)"
        )
        if not path:
            return

        analysis_res = self.last_result
        if mating_mode:
            if hasattr(ColonyAnalysisService, "analyze_colony"):
                analysis_res = ColonyAnalysisService.analyze_colony(
                    self.current_data,
                    target_breed=self.target_breed,
                    reanalyze_wings=False,
                    mating_mode=mating_mode,
                )
            else:
                analysis_res = analyze_colony(
                    self.current_data,
                    target_breed=self.target_breed,
                    reanalyze_wings=False,
                    mating_mode=mating_mode,
                )

        try:
            _call_generate_pdf_passport(
                self.current_data,
                path,
                sample_name=sample_name,
                target_breed=self.target_breed,
                analysis_result=analysis_res,
                subtitle=subtitle,
            )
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
        # Подсветить строки в results_table, сохраняя статусную заливку остальных строк (включая aggregate_mode)
        gold = QColor("#fff3bf")  # золотистый фон
        best_set = set(best)
        for row in range(min(self.results_table.rowCount(), len(wings))):
            wing = wings[row]
            enabled = getattr(wing, "is_enabled", True)
            a = wing.analysis
            if row in best_set:
                bg = gold
            elif not enabled:
                bg = QColor("#f1f3f5")
            elif a and a.is_identified:
                bg = QColor("#e8f5e9")
            else:
                bg = QColor("#ffebee")
            for col in range(self.results_table.columnCount()):
                item = self.results_table.item(row, col)
                if item:
                    item.setBackground(bg)
        best_wings = [wings[i] for i in best if 0 <= i < len(wings) and wings[i].analysis]
        mean_ci = float(np.mean([w.analysis.CI for w in best_wings])) if best_wings else 0.0
        mean_dsa = float(np.mean([w.analysis.DsA for w in best_wings])) if best_wings else 0.0
        mean_hi = float(np.mean([w.analysis.HI for w in best_wings])) if best_wings else 0.0
        best_nums = [str(i + 1) for i in best]
        QMessageBox.information(
            self, "🏆 Лучшие пчёлы семьи",
            f"Наиболее породные крылья (тройная фильтрация CI→DsA→HI):\n\n"
            f"Крылья №: {', '.join(best_nums)}\n"
            f"Всего: {len(best)} из {len(wings)}\n\n"
            f"Породное ядро семьи (средние по лучшим крыльям):\n"
            f"• CI: {mean_ci:.3f}\n"
            f"• DsA: {mean_dsa:+.2f}°\n"
            f"• HI: {mean_hi:.3f}\n\n"
            f"Они выделены золотистым цветом в таблице."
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

        path, _ = QFileDialog.getSaveFileName(self, "Экспорт анализа", default, "Excel (*.xlsx)")
        if not path:
            return
        try:
            self._do_export(path)
            QMessageBox.information(self, "Успех", f"Экспортировано:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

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

        for row in range(self.analysis_table.rowCount()):
            for col in range(self.analysis_table.columnCount()):
                item = self.analysis_table.item(row, col)
                if item:
                    ws.cell(row + 3, col + 1, item.text())

        if self.aggregate_mode and isinstance(self.aggregate_meta, dict):
            source_paths = _extract_source_paths(self.aggregate_meta)
            sample_name = self._get_aggregate_sample_name()
            note_row = self.analysis_table.rowCount() + 4
            if source_paths:
                files_list = ", ".join(p.name for p in source_paths)
                note_text = f"Объединённая семья «{sample_name}» ({_plural_files(len(source_paths))}): {files_list}"
            else:
                note_text = f"Объединённая семья «{sample_name}»"
            ws.cell(note_row, 1, "Примечание:").font = Font(bold=True)
            ws.cell(note_row, 2, note_text)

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
                    ws2.cell(row + 2, col + 1, item.text())

        target = Path(path)
        fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix='.xlsx')
        os.close(fd)
        try:
            wb.save(temporary)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
