#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Виджет графиков (2D-карта породности + 4 варианта визуала графиков CI, DsA, HI,
включая точный вид 1:1 как в Excel «Порода по крыльям» v.2.5,
стиль программы «Порода пчел» с круговыми диаграммами и экспорт видимых графиков в PNG 200 DPI).
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea, QSizePolicy,
    QComboBox, QPushButton, QFileDialog, QMessageBox,
)
from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QPixmap

from ..core.constants import (
    BREEDS, CLASSIC_BREEDS, BREED_NAMES_RU, BREED_COLORS_HEX, BREED_SHORT_NAMES_RU
)
from ..core.breed_standards import get_active_primary_breeds
from ..core.calculations import (
    identify_breed,
    calculate_breed_distance,
    calculate_breed_probability,
    KARTASHOV_CI_BOUNDS,
    KARTASHOV_DSA_BOUNDS,
    KARTASHOV_HI_BOUNDS,
)

try:
    from ..core.calculations import analyze_ruttner_ci_distribution
except ImportError:
    analyze_ruttner_ci_distribution = None

# Проверка matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Ellipse
    from matplotlib.ticker import MultipleLocator
    from matplotlib.transforms import Bbox
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Эталонные цвета 4 классических пород из Excel «Порода по крыльям» v.2.5
KARTASHOV_BREED_COLORS = {
    "Mellifera": "#0033CC",   # Синий
    "Caucasica": "#993300",   # Коричневый
    "Ligustica": "#FFCC00",   # Жёлтый
    "Carnica":   "#008000",   # Зелёный
    "Carpatica": "#008000",   # Зелёный (для регионального экотипа)
    "Macedonica": "#0ca678",
}

# Яркая различимая палитра для круговых диаграмм в стиле «Порода пчел»
PIE_BREED_COLORS = {
    "Mellifera": "#1971c2",   # Синий (Среднерусская)
    "Caucasica": "#d9480f",   # Терракотово-оранжевый (Кавказская)
    "Ligustica": "#fab005",   # Насыщенный жёлтый (Итальянская)
    "Carnica":   "#2b8a3e",   # Сочный зелёный (Карника)
    "Other":     "#868e96",   # Нейтральный серый (Вне стандарта / помесь)
}

# Шкалы классов CI (1..26), DsA (6..35) и HI (6..37)
CI_CLASS_BOUNDS: Tuple[float, ...] = KARTASHOV_CI_BOUNDS[1:27]    # 26 классов (1..26)
DSA_CLASS_BOUNDS: Tuple[float, ...] = KARTASHOV_DSA_BOUNDS[1:31]  # 30 классов (6..35)
HI_CLASS_BOUNDS: Tuple[float, ...] = KARTASHOV_HI_BOUNDS[1:33]    # 32 класса (6..37)

DEFAULT_UI_DPI = 115
DEFAULT_EXPORT_DPI = 200


class ScalableGraphLabel(QLabel):
    """QLabel с автомасштабированием изображения внутри contentsRect без подрезки рамкой."""

    def __init__(self, text="", parent=None, min_height: int = 420):
        super().__init__(text, parent)
        self._pixmap = None
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)

    def setPixmap(self, pixmap):
        self._pixmap = pixmap
        self._update_scaled_pixmap()

    def setText(self, text):
        self._pixmap = None
        super().setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self):
        if self._pixmap and not self._pixmap.isNull():
            rect = self.contentsRect()
            w = rect.width() if rect.width() > 2 else self.width()
            h = rect.height() if rect.height() > 2 else self.height()
            target_w = max(1, w - 2)
            target_h = max(1, h - 2)
            scaled = self._pixmap.scaled(
                target_w,
                target_h,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            super().setPixmap(scaled)


class GraphsWidget(QWidget):
    """Виджет с 2D-картой породности семьи, 4 стилями графиков CI/DsA/HI, круговыми и PNG-экспортом."""

    wing_clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.wing_data = []
        self._pending_data = None
        self._graphs_dirty = False
        self._map_cache = {}
        self._index_cache = {}
        self._shown_map = None
        self._shown_indices = None
        self._export_save_dir: Optional[Path] = None
        self._export_sample_name: str = ""
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        scroll_content = QWidget()
        layout = QVBoxLayout(scroll_content)
        layout.setSpacing(18)

        card_style = (
            "background-color: #ffffff; border: 1px solid #cccccc; "
            "border-radius: 5px; color: #222222;"
        )

        # Компактный 2-строчный тулбар, чтобы все элементы помещались на 1280x720 и 1366x768 без обрезки
        toolbar_layout = QVBoxLayout()
        toolbar_layout.setSpacing(6)
        toolbar_layout.setContentsMargins(0, 0, 0, 2)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        lbl_style = QLabel("📈 <b>Вид графиков:</b>")
        lbl_style.setStyleSheet("color: #222222;")
        row1.addWidget(lbl_style)

        self.combo_chart_style = QComboBox()
        self.combo_chart_style.addItems([
            "📊 Классические гистограммы",
            "📉 Гистограммы с плавной линией",
            "📊 Как в Excel «Порода по крыльям» v.2.5",
            "🥧 Как в программе «Порода пчел»",
        ])
        self.combo_chart_style.setCurrentIndex(2)
        self.combo_chart_style.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_chart_style.setMinimumContentsLength(22)
        self.combo_chart_style.setMaximumWidth(580)
        self.combo_chart_style.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_chart_style.setToolTip(
            "Выберите вариант отображения графиков:\n"
            "1) Классические столбчатые гистограммы\n"
            "2) Столбики + плавная линия распределения\n"
            "3) Точный вид как в Excel-программе «Порода по крыльям» v.2.5 "
            "(матрица 2x2 + частотные графики по классам с зелёными и красными границами)\n"
            "4) Стиль программы «Порода пчел»: 3 линейных графика по классам "
            "и 2 круговые диаграммы породного состава"
        )
        self.combo_chart_style.currentIndexChanged.connect(self._on_chart_options_changed)
        row1.addWidget(self.combo_chart_style, 3)

        lbl_breed = QLabel("🐝 <b>Порода для границ:</b>")
        lbl_breed.setStyleSheet("color: #222222; margin-left: 6px;")
        row1.addWidget(lbl_breed)

        self.combo_excel_breed = QComboBox()
        self.refresh_breed_combo()
        self.combo_excel_breed.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_excel_breed.setMinimumContentsLength(14)
        self.combo_excel_breed.setMaximumWidth(300)
        self.combo_excel_breed.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_excel_breed.setToolTip(
            "Порода, для которой на графиках показаны зелёные вертикальные границы стандарта "
            "и красные линии края допустимой примеси (±3 класса)"
        )
        self.combo_excel_breed.currentIndexChanged.connect(self._on_chart_options_changed)
        row1.addWidget(self.combo_excel_breed, 2)
        row1.addStretch(0)

        row2 = QHBoxLayout()
        row2.setSpacing(8)

        lbl_map = QLabel("🗺 <b>Верхняя панель:</b>")
        lbl_map.setStyleSheet("color: #222222;")
        row2.addWidget(lbl_map)

        self.combo_2d_mode = QComboBox()
        self.combo_2d_mode.addItems([
            "Авто (Матрица 2×2 v.2.5 / Двойная 2D-карта)",
            "Крупно: Дискоидальное смещение (DsA) ↔ Кубитальный индекс (CI)",
            "Крупно: Гантельный индекс (HI) ↔ Кубитальный индекс (CI)",
            "Скрыть верхнюю карту (только графики индексов)",
        ])
        self.combo_2d_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_2d_mode.setMinimumContentsLength(22)
        self.combo_2d_mode.setMaximumWidth(580)
        self.combo_2d_mode.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.combo_2d_mode.currentIndexChanged.connect(self._on_chart_options_changed)
        row2.addWidget(self.combo_2d_mode, 1)
        row2.addStretch(0)

        self.btn_save_png = QPushButton("📸 Сохранить графики (PNG)")
        self.btn_save_png.setEnabled(False)
        self.btn_save_png.setCursor(Qt.PointingHandCursor)
        self.btn_save_png.setToolTip(
            "Сохранить все отображаемые сейчас графики в один чёткий PNG-файл (200 DPI) "
            "для отправки в MAX / Telegram или вставки в отчёт"
        )
        self.btn_save_png.setStyleSheet(
            "QPushButton {"
            "  background-color: #1971c2; color: #ffffff; font-weight: bold;"
            "  border: 1px solid #1864ab; border-radius: 4px; padding: 5px 12px;"
            "}"
            "QPushButton:hover { background-color: #1864ab; }"
            "QPushButton:pressed { background-color: #14538d; }"
            "QPushButton:disabled {"
            "  background-color: #e9ecef; color: #868e96; border: 1px solid #ced4da;"
            "}"
        )
        self.btn_save_png.clicked.connect(self._on_save_png_clicked)
        row2.addWidget(self.btn_save_png)

        toolbar_layout.addLayout(row1)
        toolbar_layout.addLayout(row2)
        layout.addLayout(toolbar_layout)

        self.graph_map_2d = ScalableGraphLabel(
            "2D-КАРТА ПОРОДНОСТИ СЕМЬИ (DsA ↔ CI и HI ↔ CI)\n\nДанные не загружены",
            min_height=560,
        )
        self.graph_map_2d.setAlignment(Qt.AlignCenter)
        self.graph_map_2d.setStyleSheet(card_style)
        layout.addWidget(self.graph_map_2d)

        self.graph_ci = ScalableGraphLabel("КУБИТАЛЬНЫЙ ИНДЕКС\n\nДанные не загружены")
        self.graph_ci.setAlignment(Qt.AlignCenter)
        self.graph_ci.setStyleSheet(card_style)
        layout.addWidget(self.graph_ci)

        self.graph_dsa = ScalableGraphLabel("ДИСКОИДАЛЬНОЕ СМЕЩЕНИЕ\n\nДанные не загружены")
        self.graph_dsa.setAlignment(Qt.AlignCenter)
        self.graph_dsa.setStyleSheet(card_style)
        layout.addWidget(self.graph_dsa)

        self.graph_hi = ScalableGraphLabel("ГАНТЕЛЬНЫЙ ИНДЕКС\n\nДанные не загружены")
        self.graph_hi.setAlignment(Qt.AlignCenter)
        self.graph_hi.setStyleSheet(card_style)
        layout.addWidget(self.graph_hi)

        self.graph_pies = ScalableGraphLabel(
            "ПОРОДНЫЙ СОСТАВ (КРУГОВЫЕ ДИАГРАММЫ)\n\nДанные не загружены",
            min_height=420,
        )
        self.graph_pies.setAlignment(Qt.AlignCenter)
        self.graph_pies.setStyleSheet(card_style)
        self.graph_pies.setVisible(False)
        layout.addWidget(self.graph_pies)

        layout.addStretch()
        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)

    def set_export_context(self, save_dir: Optional[Path], sample_name: str = ""):
        """Задать папку и имя пробы по умолчанию для экспорта графиков в PNG."""
        self._export_save_dir = Path(save_dir) if save_dir is not None else None
        self._export_sample_name = str(sample_name or "").strip()

    @staticmethod
    def _sanitize_filename(name: str) -> str:
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name or "").strip())
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
        return cleaned

    def _has_valid_data(self) -> bool:
        if self._pending_data is None:
            return False
        ci_v, dsa_v, hi_v, _ = self._pending_data
        return bool(ci_v and dsa_v and hi_v)

    def _should_show_2d_map(self) -> bool:
        mode_idx = self.combo_2d_mode.currentIndex() if hasattr(self, "combo_2d_mode") else 0
        style_idx = self.combo_chart_style.currentIndex() if hasattr(self, "combo_chart_style") else 2
        if mode_idx == 3:
            return False
        if style_idx == 3 and mode_idx == 0:
            return False
        return True

    def _sync_panel_visibility(self):
        style_idx = self.combo_chart_style.currentIndex() if hasattr(self, "combo_chart_style") else 2
        self.graph_map_2d.setVisible(self._should_show_2d_map())
        self.graph_pies.setVisible(style_idx == 3)

    def set_target_breed(self, breed_key: str):
        """Установить породу для вертикальных границ стандарта на графиках."""
        idx = self.combo_excel_breed.findData(breed_key or "auto")
        if idx >= 0 and idx != self.combo_excel_breed.currentIndex():
            self.combo_excel_breed.setCurrentIndex(idx)

    def refresh_breed_combo(self):
        """Обновить список границ и запланировать отрисовку с новыми эталонами."""
        combo = self.combo_excel_breed
        selected = combo.currentData()
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem("Авто (определённая порода)", "auto")
            for key, name in BREED_NAMES_RU.items():
                combo.addItem(name, key)
            combo.setCurrentIndex(max(0, combo.findData(selected)))
        self._invalidate_graph_cache()
        self._graphs_dirty = self._pending_data is not None

    def _invalidate_graph_cache(self):
        self._map_cache.clear()
        self._index_cache.clear()
        self._shown_map = None
        self._shown_indices = None

    def clear_graphs(self, message: str = "Нет данных"):
        self._pending_data = None
        self._graphs_dirty = False
        self.wing_data = []
        self._invalidate_graph_cache()
        if hasattr(self, "btn_save_png"):
            self.btn_save_png.setEnabled(False)
        for graph in (self.graph_map_2d, self.graph_ci, self.graph_dsa, self.graph_hi, self.graph_pies):
            graph.setText(message)
        self._sync_panel_visibility()

    def schedule_update(self, ci_values, dsa_values, hi_values, wing_numbers=None, force: bool = False):
        """Отложенное (ленивое) обновление графиков: рендерит сразу только если вкладка открыта или force=True."""
        data = (
            list(ci_values or []),
            list(dsa_values or []),
            list(hi_values or []),
            list(wing_numbers) if wing_numbers else None,
        )
        if data != self._pending_data:
            self._pending_data = data
            self._invalidate_graph_cache()
            self._graphs_dirty = True
        if hasattr(self, "btn_save_png"):
            self.btn_save_png.setEnabled(MATPLOTLIB_AVAILABLE and self._has_valid_data())
        if force or self.isVisible():
            self.flush_pending()

    def flush_pending(self):
        """Отрисовать отложенные графики, если они помечены как устаревшие."""
        if not self._graphs_dirty or self._pending_data is None:
            return
        self._graphs_dirty = False
        self._draw_pending_graphs()

    @staticmethod
    def _bin_kartashov_frequency(values: Sequence[float], bounds: Sequence[float]) -> List[int]:
        """
        Точный подсчёт частот значений по шкалам классов:
        - CI:  KARTASHOV_CI_BOUNDS[1:27]  (26 классов 1..26)
        - DsA: KARTASHOV_DSA_BOUNDS[1:31] (30 классов 6..35)
        - HI:  KARTASHOV_HI_BOUNDS[1:33]  (32 класса 6..37)
        Каждое значение попадает в первый класс с верхней границей >= val.
        """
        n_bins = len(bounds)
        counts = [0] * n_bins
        if n_bins == 0 or not values:
            return counts

        for raw_val in values:
            if raw_val is None:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue
            placed = False
            for i, upper in enumerate(bounds):
                if val <= upper + 1e-9:
                    counts[i] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
        return counts

    @staticmethod
    def _apply_png_to_label(label_widget: Optional[ScalableGraphLabel], png_bytes: bytes):
        if label_widget is None or not png_bytes:
            return
        pixmap = QPixmap()
        pixmap.loadFromData(png_bytes)
        label_widget.setPixmap(pixmap)

    @staticmethod
    def _encode_figure(fig, dpi: Optional[int], padding: float = 0.20) -> bytes:
        # Для экрана хватает полей, заданных при построении. Длинные легенды и экспорт требуют обрезки по содержимому.
        tight = dpi is not None or len(BREEDS) > 7 or any(len(name) > 24 for name in BREED_SHORT_NAMES_RU.values())
        buf = BytesIO()
        try:
            fig.savefig(
                buf, format='png', facecolor='#ffffff',
                bbox_inches='tight' if tight else None, pad_inches=padding,
                pil_kwargs={'compress_level': 2},
            )
            return buf.getvalue()
        finally:
            plt.close(fig)

    @staticmethod
    def _add_confidence_ellipse(ax, x_vals, y_vals, color="#d9480f"):
        import numpy as np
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
        width, height = 2.0 * 2.4477 * np.sqrt(vals)
        ell = Ellipse(
            xy=(float(np.mean(x)), float(np.mean(y))),
            width=float(width),
            height=float(height),
            angle=theta,
            edgecolor=color,
            facecolor=color,
            alpha=0.14,
            linewidth=2.0,
            linestyle="--",
            label="Область семьи (95% крыльев)",
            zorder=4,
        )
        ax.add_patch(ell)

    def _render_kartashov_2x2_matrix(
        self,
        ci_values,
        dsa_values,
        hi_values,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        """
        Отрисовать сводную матрицу 2x2 (Графики 1, 2, 3, 4 с листа «Графики»)
        1:1 как в Excel-программе «Порода по крыльям» v.2.5.
        """
        import numpy as np

        n_pts = min(len(ci_values), len(dsa_values), len(hi_values))
        if n_pts == 0:
            if apply_to_widget:
                self.graph_map_2d.setText("2D-КАРТА ПОРОДНОСТИ СЕМЬИ\n\nДанные не загружены")
            return None

        ci_arr = np.asarray(ci_values[:n_pts], dtype=float)
        dsa_arr = np.asarray(dsa_values[:n_pts], dtype=float)
        hi_arr = np.asarray(hi_values[:n_pts], dtype=float)
        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI

        fig, ((ax_g1, ax_g3), (ax_g2, ax_g4)) = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=render_dpi)
        fig.patch.set_facecolor('#ffffff')
        fig.suptitle(
            "СВОДНЫЕ ГРАФИКИ ИДЕНТИФИКАЦИИ ПОРОДЫ (МЕТОДИКА «ПОРОДА ПО КРЫЛЬЯМ» v.2.5)",
            fontsize=14.0, color='#1a1a1a', fontweight='bold', y=0.97
        )

        # --- График 1 (0, 0): 1. Фактическое и прогнозное распределение пчел по породам ---
        ax_g1.set_facecolor('#ffffff')
        active_primary = get_active_primary_breeds()
        actual_counts: Dict[str, float] = {b: 0.0 for b in active_primary}
        other_count = 0
        for i in range(n_pts):
            found, _ = identify_breed(float(ci_arr[i]), float(dsa_arr[i]), float(hi_arr[i]))
            classic_hits = [b for b in active_primary if b in found]
            if classic_hits:
                weight = 1.0 / len(classic_hits)
                for b in classic_hits:
                    actual_counts[b] += weight
            else:
                other_count += 1

        actual_shares = {b: 100.0 * actual_counts[b] / float(n_pts) for b in active_primary}

        probs_raw = {
            b: calculate_breed_probability(list(ci_arr), list(dsa_arr), list(hi_arr), b)
            for b in active_primary
        }
        sum_probs = sum(probs_raw.values())
        if sum_probs > 1e-9:
            pred_shares = {b: 100.0 * probs_raw[b] / sum_probs for b in active_primary}
        else:
            pred_shares = dict(actual_shares)

        x_bars = [0, 1]
        bottom_act = 0.0
        bottom_pred = 0.0
        for b in active_primary:
            val_act = actual_shares[b]
            val_pred = pred_shares[b]
            b_col = KARTASHOV_BREED_COLORS.get(b, BREED_COLORS_HEX.get(b, '#6c757d'))
            b_label = f"{BREED_SHORT_NAMES_RU.get(b, b)}\n({b})"
            ax_g1.bar(
                0, val_act, bottom=bottom_act, width=0.42,
                color=b_col, edgecolor='#000000', linewidth=0.9, label=b_label, zorder=3
            )
            ax_g1.bar(
                1, val_pred, bottom=bottom_pred, width=0.42,
                color=b_col, edgecolor='#000000', linewidth=0.9, zorder=3
            )
            if val_act >= 7.0:
                txt_col = '#000000' if b == 'Ligustica' else '#ffffff'
                ax_g1.text(
                    0, bottom_act + val_act * 0.5, f"{val_act:.0f}%",
                    ha='center', va='center', fontsize=8.5, fontweight='bold', color=txt_col, zorder=5
                )
            if val_pred >= 7.0:
                txt_col = '#000000' if b == 'Ligustica' else '#ffffff'
                ax_g1.text(
                    1, bottom_pred + val_pred * 0.5, f"{val_pred:.0f}%",
                    ha='center', va='center', fontsize=8.5, fontweight='bold', color=txt_col, zorder=5
                )
            bottom_act += val_act
            bottom_pred += val_pred

        if other_count:
            ax_g1.bar(
                0, 100.0 * other_count / float(n_pts), bottom=bottom_act, width=0.42,
                color=PIE_BREED_COLORS['Other'], edgecolor='#000000', linewidth=0.9,
                label='Вне стандарта / помесь', zorder=3,
            )

        ax_g1.set_title("1. Фактическое и прогнозное распределение пчел по породам", fontsize=10.5, fontweight='bold')
        ax_g1.set_xticks(x_bars)
        ax_g1.set_xticklabels(["Исследованная\nпроба пчел", "Прогноз\nпо всей семье"], fontsize=9.0, fontweight='bold')
        ax_g1.set_ylim(0, 100)
        ax_g1.set_yticks(range(0, 101, 10))
        ax_g1.set_yticklabels([f"{y}%" for y in range(0, 101, 10)], fontsize=8.5)
        ax_g1.grid(True, axis='y', color='#888888', linestyle='-', linewidth=0.6, alpha=0.6, zorder=0)
        ax_g1.legend(
            fontsize=7.6, loc='center left', bbox_to_anchor=(1.015, 0.5),
            frameon=True, facecolor='#ffffff', edgecolor='#888888', framealpha=0.92,
            labelspacing=0.6, handlelength=1.4, borderpad=0.4
        )

        # Статистика семьи (МО ± 1.96 * СКО) для красного прямоугольника
        ci_mean = float(np.mean(ci_arr))
        dsa_mean = float(np.mean(dsa_arr))
        hi_mean = float(np.mean(hi_arr))
        ci_sd = round(float(np.std(ci_arr, ddof=1)), 3) if n_pts > 1 else 0.0
        dsa_sd = round(float(np.std(dsa_arr, ddof=1)), 3) if n_pts > 1 else 0.0
        hi_sd = round(float(np.std(hi_arr, ddof=1)), 3) if n_pts > 1 else 0.0

        fam_bounds = {
            "CI": (ci_mean - 1.96 * ci_sd, ci_mean + 1.96 * ci_sd),
            "DsA": (dsa_mean - 1.96 * dsa_sd, dsa_mean + 1.96 * dsa_sd),
            "HI": (hi_mean - 1.96 * hi_sd, hi_mean + 1.96 * hi_sd),
        }
        means_map = {"CI": ci_mean, "DsA": dsa_mean, "HI": hi_mean}
        arrs_map = {"CI": ci_arr, "DsA": dsa_arr, "HI": hi_arr}

        def _draw_2d_subplot(ax, x_key: str, y_key: str, title: str):
            ax.set_facecolor('#ffffff')
            # Штриховые контуры активных основных пород (без заливки)
            for b in active_primary:
                if b not in BREEDS:
                    continue
                bx0, bx1 = BREEDS[b][x_key]
                by0, by1 = BREEDS[b][y_key]
                rect_b = Rectangle(
                    (bx0, by0), bx1 - bx0, by1 - by0,
                    facecolor='none', edgecolor=KARTASHOV_BREED_COLORS.get(b, BREED_COLORS_HEX.get(b, '#6c757d')),
                    linestyle='--', linewidth=2.2, label=b, zorder=3
                )
                ax.add_patch(rect_b)

            # Сплошной красный прямоугольник доверительного интервала семьи (МО ± 1.96*СКО)
            fx0, fx1 = fam_bounds[x_key]
            fy0, fy1 = fam_bounds[y_key]
            rect_fam = Rectangle(
                (fx0, fy0), max(1e-4, fx1 - fx0), max(1e-4, fy1 - fy0),
                facecolor='none', edgecolor='#FF0000',
                linestyle='-', linewidth=2.2, label='Интервал семьи (95%)', zorder=5
            )
            ax.add_patch(rect_fam)

            # Точки крыльев (тёмно-бордовые квадратики) и центроид семьи (крупный синий ромбик)
            ax.scatter(
                arrs_map[x_key], arrs_map[y_key],
                marker='s', color='#800000', s=18, label='Крылья', zorder=6
            )
            ax.scatter(
                [means_map[x_key]], [means_map[y_key]],
                marker='D', color='#0000FF', edgecolors='#ffffff', linewidth=0.8,
                s=55, label='Среднее семьи (центр)', zorder=8
            )

            if y_key == "DsA":
                ax.axhline(0.0, color='#000000', linestyle='-', linewidth=1.3, zorder=2)

            ax.set_title(title, fontsize=10.5, fontweight='bold')
            ax.set_xlabel(x_key, fontsize=9.5, fontweight='bold', labelpad=4)
            ax.set_ylabel(y_key, fontsize=9.5, fontweight='bold', labelpad=4)

            if x_key == "CI":
                ax.set_xlim(min(0.5, float(np.min(ci_arr)) - 0.1), max(6.0, float(np.max(ci_arr)) + 0.2))
                ax.xaxis.set_major_locator(MultipleLocator(0.5))
            elif x_key == "HI":
                ax.set_xlim(min(0.6, float(np.min(hi_arr)) - 0.02), max(1.5, float(np.max(hi_arr)) + 0.02))
                ax.xaxis.set_major_locator(MultipleLocator(0.1))

            if y_key == "HI":
                ax.set_ylim(min(0.6, float(np.min(hi_arr)) - 0.02), max(1.5, float(np.max(hi_arr)) + 0.02))
                ax.yaxis.set_major_locator(MultipleLocator(0.1))
            elif y_key == "DsA":
                ax.set_ylim(min(-16.0, float(np.min(dsa_arr)) - 1.0), max(12.0, float(np.max(dsa_arr)) + 1.0))
                ax.yaxis.set_major_locator(MultipleLocator(2.0))

            ax.tick_params(labelsize=8.5)
            ax.grid(True, color='#888888', linestyle='-', linewidth=0.5, alpha=0.55, zorder=0)

        _draw_2d_subplot(ax_g3, "CI", "HI", "3. Распределение HI / CI")
        _draw_2d_subplot(ax_g2, "CI", "DsA", "2. Распределение DsA / CI")
        _draw_2d_subplot(ax_g4, "HI", "DsA", "4. Распределение DsA / HI")

        # Нижний правый угол ax_g3 (CI 3.0..6.0, HI 0.60..0.90) свободен от всех 4 породных рамок
        ax_g3.legend(
            fontsize=7.5,
            loc='lower right',
            ncol=2,
            frameon=True,
            facecolor='#ffffff',
            edgecolor='#888888',
            framealpha=0.85,
            columnspacing=0.9,
            handletextpad=0.5,
            borderpad=0.4,
        )

        fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09, hspace=0.35, wspace=0.36)
        png_bytes = self._encode_figure(fig, dpi, padding=0.22)

        if apply_to_widget:
            self._apply_png_to_label(self.graph_map_2d, png_bytes)
        return png_bytes

    def _render_2d_map(
        self,
        ci_values,
        dsa_values,
        hi_values,
        wing_numbers,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        import numpy as np

        mode_idx = self.combo_2d_mode.currentIndex() if hasattr(self, "combo_2d_mode") else 0
        style_idx = self.combo_chart_style.currentIndex() if hasattr(self, "combo_chart_style") else 2

        if not self._should_show_2d_map():
            if apply_to_widget:
                self.graph_map_2d.setVisible(False)
            return None

        if apply_to_widget:
            self.graph_map_2d.setVisible(True)

        if not (ci_values and dsa_values and hi_values):
            if apply_to_widget:
                self.graph_map_2d.setText("2D-КАРТА ПОРОДНОСТИ СЕМЬИ\n\nДанные не загружены")
            return None

        if style_idx == 2 and mode_idx == 0:
            return self._render_kartashov_2x2_matrix(
                ci_values, dsa_values, hi_values, dpi=dpi, apply_to_widget=apply_to_widget
            )

        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI

        if mode_idx == 1:
            fig, ax1 = plt.subplots(1, 1, figsize=(12.5, 5.6), dpi=render_dpi)
            ax2 = None
            axes_list = [ax1]
        elif mode_idx == 2:
            fig, ax2 = plt.subplots(1, 1, figsize=(12.5, 5.6), dpi=render_dpi)
            ax1 = None
            axes_list = [ax2]
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=render_dpi)
            axes_list = [ax1, ax2]

        fig.patch.set_facecolor('#ffffff')
        fig.suptitle(
            "2D-КАРТА ПОРОДНОСТИ СЕМЬИ (ГРАНИЦЫ ПОРОД И ОБЛАСТЬ 95% КРЫЛЬЕВ)",
            fontsize=15, color='#222222', fontweight='bold', y=0.97
        )

        for ax in axes_list:
            ax.set_facecolor('#f9f9f9')
            for spine in ax.spines.values():
                spine.set_edgecolor('#cccccc')

        for breed, ranges in BREEDS.items():
            color = BREED_COLORS_HEX.get(breed, '#888888')
            label_ru = BREED_SHORT_NAMES_RU.get(breed, breed)
            dsa_lo, dsa_hi = ranges['DsA']
            ci_lo, ci_hi = ranges['CI']
            hi_lo, hi_hi = ranges['HI']

            if ax1 is not None:
                r1 = Rectangle(
                    (dsa_lo, ci_lo), dsa_hi - dsa_lo, ci_hi - ci_lo,
                    facecolor=color, edgecolor=color, alpha=0.12, linewidth=1.4,
                    label=label_ru, zorder=1
                )
                ax1.add_patch(r1)

            if ax2 is not None:
                r2 = Rectangle(
                    (hi_lo, ci_lo), hi_hi - hi_lo, ci_hi - ci_lo,
                    facecolor=color, edgecolor=color, alpha=0.12, linewidth=1.4,
                    label=label_ru, zorder=1
                )
                ax2.add_patch(r2)

        n_pts = min(len(ci_values), len(dsa_values), len(hi_values))
        numbers = []
        colors = []
        for idx in range(n_pts):
            numbers.append(wing_numbers[idx] if wing_numbers and idx < len(wing_numbers) else idx + 1)
            breeds_found, _ = identify_breed(ci_values[idx], dsa_values[idx], hi_values[idx])
            colors.append('#2b8a3e' if breeds_found else '#e03131')

        panels = [(ax, values[:n_pts]) for ax, values in ((ax1, dsa_values), (ax2, hi_values)) if ax is not None]
        for ax, x_values in panels:
            ax.scatter(x_values, ci_values[:n_pts], c=colors, s=42, edgecolors='white', linewidth=0.8, zorder=5)

        mean_ci = float(np.mean(ci_values[:n_pts]))
        mean_dsa = float(np.mean(dsa_values[:n_pts]))
        mean_hi = float(np.mean(hi_values[:n_pts]))

        if ax1 is not None:
            self._add_confidence_ellipse(ax1, dsa_values[:n_pts], ci_values[:n_pts], color="#d9480f")
            ax1.scatter(
                [mean_dsa], [mean_ci], c='#d9480f', marker='X', s=110,
                edgecolors='black', linewidth=1.0,
                label=f'Средняя точка семьи ({mean_dsa:+.2f}°, {mean_ci:.2f})', zorder=7
            )
            ax1.axvline(0.0, color='#666666', linestyle=':', linewidth=1.2)
            ax1.set_title("Дискоидальное смещение (DsA) ↔ Кубитальный индекс (CI)", fontsize=11.5, fontweight='bold')
            ax1.set_xlabel("Дискоидальное смещение DsA (°)", fontsize=10.5)
            ax1.set_ylabel("Кубитальный индекс CI", fontsize=10.5)
            ax1.set_xlim(min(-16.0, min(dsa_values[:n_pts]) - 1.5), max(13.5, max(dsa_values[:n_pts]) + 1.5))
            ax1.set_ylim(min(0.7, min(ci_values[:n_pts]) - 0.2), max(5.8, max(ci_values[:n_pts]) + 0.3))
            ax1.grid(True, alpha=0.3, linestyle='--')
            ax1.legend(fontsize=8.0, loc='upper left', ncol=2, facecolor='#ffffff', framealpha=0.88)

        if ax2 is not None:
            self._add_confidence_ellipse(ax2, hi_values[:n_pts], ci_values[:n_pts], color="#d9480f")
            ax2.scatter(
                [mean_hi], [mean_ci], c='#d9480f', marker='X', s=110,
                edgecolors='black', linewidth=1.0,
                label=f'Средняя точка семьи ({mean_hi:.3f}, {mean_ci:.2f})', zorder=7
            )
            ax2.set_title("Гантельный индекс (HI) ↔ Кубитальный индекс (CI)", fontsize=11.5, fontweight='bold')
            ax2.set_xlabel("Гантельный индекс HI", fontsize=10.5)
            ax2.set_ylabel("Кубитальный индекс CI", fontsize=10.5)
            ax2.set_xlim(min(0.58, min(hi_values[:n_pts]) - 0.05), max(1.45, max(hi_values[:n_pts]) + 0.05))
            ax2.set_ylim(min(0.7, min(ci_values[:n_pts]) - 0.2), max(5.8, max(ci_values[:n_pts]) + 0.3))
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.legend(fontsize=8.0, loc='upper left', ncol=2, facecolor='#ffffff', framealpha=0.88)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.12, wspace=0.20)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, x_values in panels:
            self._place_wing_labels(ax, renderer, x_values, ci_values[:n_pts], numbers)
        png_bytes = self._encode_figure(fig, dpi, padding=0.20)

        if apply_to_widget:
            self._apply_png_to_label(self.graph_map_2d, png_bytes)
        return png_bytes

    @staticmethod
    def _place_wing_labels(ax, renderer, x_values, y_values, numbers):
        """Разместить номера в свободном месте возле точки. Все маркеры остаются на карте."""
        offsets = ((9, 7), (-9, 7), (9, -7), (-9, -7), (0, 13), (0, -13),
                   (19, 0), (-19, 0), (17, 16), (-17, 16), (17, -16), (-17, -16),
                   (0, 23), (0, -23), (28, 4), (-28, 4))
        radius = renderer.points_to_pixels(3.5)
        points = list(zip(x_values, y_values))
        occupied = [ax.get_legend().get_window_extent(renderer)]
        for x, y in ax.transData.transform(points):
            occupied.append(Bbox.from_bounds(x - radius, y - radius, 2 * radius, 2 * radius))
        for point, number in zip(points, numbers):
            label = ax.annotate(
                f"№{number}", point, textcoords="offset points", xytext=offsets[0],
                ha='center', va='center', fontsize=8, color='#222222', fontweight='bold', zorder=6,
            )
            for offset in offsets:
                label.set_position(offset)
                box = label.get_window_extent(renderer).padded(1.0)
                if (ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max)
                        and not any(box.overlaps(other) for other in occupied)):
                    occupied.append(box)
                    break
            else:
                label.remove()

    def _on_chart_options_changed(self, _index: int):
        self._sync_panel_visibility()
        if self._has_valid_data():
            self._graphs_dirty = True
            if self.isVisible():
                self.flush_pending()

    def _resolve_active_breed(self, ci_values, dsa_values, hi_values) -> str:
        """Определить превалирующую / выбранную породу для отрисовки зелёных и красных границ."""
        selected = self.combo_excel_breed.currentData() if hasattr(self, "combo_excel_breed") else "auto"
        if selected and selected != "auto" and selected in BREEDS:
            return selected

        if not (ci_values and dsa_values and hi_values):
            return "Carnica"

        import numpy as np
        n_pts = min(len(ci_values), len(dsa_values), len(hi_values))
        counts = {b: 0 for b in BREEDS}
        for i in range(n_pts):
            found, _ = identify_breed(float(ci_values[i]), float(dsa_values[i]), float(hi_values[i]))
            for b in found:
                if b in counts:
                    counts[b] += 1

        mean_ci = float(np.mean(ci_values[:n_pts]))
        mean_dsa = float(np.mean(dsa_values[:n_pts]))
        mean_hi = float(np.mean(hi_values[:n_pts]))

        active_primary = get_active_primary_breeds()
        if active_primary:
            classic_best = max(
                active_primary,
                key=lambda b: (counts.get(b, 0), -calculate_breed_distance(mean_ci, mean_dsa, mean_hi, b))
            )
            if counts.get(classic_best, 0) > 0:
                return classic_best

        if not BREEDS:
            return "Carnica"
        all_best = max(
            BREEDS.keys(),
            key=lambda b: (counts.get(b, 0), -calculate_breed_distance(mean_ci, mean_dsa, mean_hi, b))
        )
        return all_best

    @staticmethod
    def _smooth_catmull_rom(x_vals: List[float], y_vals: List[float], points_per_seg: int = 12):
        """Построить сглаженную огибающую кривую по точкам (x_vals, y_vals) с ограничением >= 0."""
        import numpy as np
        pts_x = np.asarray(x_vals, dtype=float)
        pts_y = np.asarray(y_vals, dtype=float)
        n = len(pts_x)
        if n < 2:
            return pts_x, pts_y

        out_x = []
        out_y = []
        for i in range(n - 1):
            p0_y = pts_y[max(0, i - 1)]
            p1_y = pts_y[i]
            p2_y = pts_y[i + 1]
            p3_y = pts_y[min(n - 1, i + 2)]
            x1, x2 = pts_x[i], pts_x[i + 1]
            ts = np.linspace(0.0, 1.0, points_per_seg, endpoint=(i == n - 2))
            for t in ts:
                t2 = t * t
                t3 = t2 * t
                val_y = 0.5 * (
                    (2.0 * p1_y)
                    + (-p0_y + p2_y) * t
                    + (2.0 * p0_y - 5.0 * p1_y + 4.0 * p2_y - p3_y) * t2
                    + (-p0_y + 3.0 * p1_y - 3.0 * p2_y + p3_y) * t3
                )
                if p1_y == 0.0 and p2_y == 0.0:
                    val_y = 0.0
                out_x.append(x1 + (x2 - x1) * t)
                out_y.append(max(0.0, float(val_y)))
        return np.asarray(out_x), np.asarray(out_y)

    @staticmethod
    def _bound_to_pos(val: float, class_nums: List[int], upper_bounds: Sequence[float]) -> float:
        """Перевести численное значение границы породы в координату на оси классов."""
        n = len(upper_bounds)
        if n == 0:
            return 0.0
        for i, b in enumerate(upper_bounds):
            if abs(val - b) < 1e-6:
                return float(class_nums[i])
            if val < b:
                if i == 0:
                    step = (upper_bounds[1] - upper_bounds[0]) if n > 1 else 1.0
                    return float(class_nums[0]) - (b - val) / max(1e-6, step)
                prev_b = upper_bounds[i - 1]
                frac = (val - prev_b) / max(1e-6, b - prev_b)
                return float(class_nums[i - 1]) + frac * (class_nums[i] - class_nums[i - 1])
        return float(class_nums[-1])

    @staticmethod
    def _compute_rank1_positions(active_breed: str, x_min_green: float, x_max_green: float) -> List[float]:
        """Позиции красных линий 1-го ранга гибридизации (±3 класса от границ породы)."""
        if active_breed == "Mellifera":
            return [x_max_green + 3.0]
        if active_breed in ("Carnica", "Carpatica"):
            return [x_min_green - 3.0]
        return [x_min_green - 3.0, x_max_green + 3.0]

    @staticmethod
    def _compute_y_axis_top(max_count: int, headroom_ratio: float = 1.15) -> int:
        """Вычислить верхнюю границу оси Y с запасом не менее +15% от max_count."""
        if max_count <= 0:
            return 6
        target = max(6.0, max_count * headroom_ratio + 1.0)
        step = 5.0 if target <= 50.0 else 10.0
        y_top = int(math.ceil(target / step) * step)
        if y_top < max_count * headroom_ratio:
            y_top += int(step)
        return max(6, y_top)

    @staticmethod
    def _draw_ci_diagnostics(ax, ci_values: List[float], active_breed: str):
        """Показать границу Руттнера и предупреждение о двух пиках CI."""
        if active_breed in ('Carnica', 'Mellifera'):
            ax.axvline(15.5, color='#495057', linestyle='--', linewidth=1.4, zorder=6)
            ax.annotate(
                '2,00', xy=(15.5, 0.98), xycoords=ax.get_xaxis_transform(),
                xytext=(4, -2), textcoords='offset points',
                ha='left', va='top', fontsize=8.0, color='#343a40',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5),
                zorder=7,
            )
        if analyze_ruttner_ci_distribution is None:
            return
        result = analyze_ruttner_ci_distribution(ci_values, eval_breed=active_breed)
        is_bimodal = result.get('is_bimodal', False) if isinstance(result, dict) else getattr(result, 'is_bimodal', False)
        if is_bimodal:
            # Отдельная строка под легендой оставляет кривую полностью видимой.
            ax.text(
                0.99, -0.34, '2 пика CI: проверьте облетник', transform=ax.transAxes,
                ha='right', va='top', fontsize=9.0, color='#7c4700', clip_on=False,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3bf', edgecolor='#e0b34a'),
            )

    def _render_excel_kartashov_chart(
        self,
        values: List[float],
        wing_numbers: Optional[List[int]],
        title: str,
        index_key: str,
        full_bounds: Tuple[float, ...],
        slice_start: int,
        slice_end: int,
        class_num_start: int,
        active_breed: str,
        label_widget: ScalableGraphLabel,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        """
        Отрисовать частотный график индекса (Графики 5, 6, 7 из «Порода по крыльям в. 2.5»):
        - Нижняя ось X: номера классов (1..26 для CI, 6..35 для DsA, 6..37 для HI)
        - Верхняя ось X: верхние численные границы каждого класса (вертикально 90°, через запятую)
        - Узкие бордово-коричневые столбики (#993300) + красная сглаженная огибающая кривая (#FF0000)
        - Зелёные вертикальные границы превалирующей породы (#00B050) и красные границы 1-го ранга (±3 класса, #FF0000)
        - Горизонтальная легенда под осью X, без перекрытия данных.
        """
        if not values:
            if apply_to_widget and label_widget is not None:
                label_widget.setText(f"{title}\n\nНет данных")
            return None

        upper_bounds = tuple(full_bounds[slice_start:slice_end])
        counts = self._bin_kartashov_frequency(values, upper_bounds)
        n_bins = len(upper_bounds)
        class_nums = [class_num_start + i for i in range(n_bins)]
        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI

        fig, ax = plt.subplots(figsize=(13.4, 5.7), dpi=render_dpi)
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#ffffff')

        max_count = max(counts) if counts else 0
        y_top = self._compute_y_axis_top(max_count, headroom_ratio=1.15)
        major_step = 5 if y_top <= 50 else 10
        minor_step = 1 if y_top <= 50 else 2

        ax.set_xlim(class_nums[0] - 0.6, class_nums[-1] + 0.6)
        ax.set_ylim(0, y_top)
        ax.set_xticks(class_nums)
        ax.set_xticklabels([str(c) for c in class_nums], fontsize=9.0, fontweight='bold', color='#000000')
        ax.yaxis.set_major_locator(MultipleLocator(major_step))
        ax.yaxis.set_minor_locator(MultipleLocator(minor_step))
        ax.grid(True, which='major', axis='both', color='#777777', linestyle='-', linewidth=0.75, alpha=0.7, zorder=0)
        ax.grid(True, which='minor', axis='y', color='#bbbbbb', linestyle='-', linewidth=0.45, alpha=0.6, zorder=0)

        # Узкие бордово-коричневые столбики (#993300 с чёрной рамкой)
        ax.bar(
            class_nums, counts, width=0.38,
            color='#993300', edgecolor='#000000', linewidth=1.0,
            label='Частота (шт.)', zorder=3
        )

        # Ярко-красная сглаженная огибающая кривая по вершинам столбиков
        sx, sy = self._smooth_catmull_rom(class_nums, counts, points_per_seg=14)
        ax.plot(sx, sy, color='#FF0000', linewidth=2.4, label='Огибающая кривая', zorder=5)

        # Вертикальные зелёные линии границ породы и красные линии 1-го ранга гибридизации (±3 класса)
        if active_breed in BREEDS:
            vmin, vmax = BREEDS[active_breed][index_key]
            x_min_green = self._bound_to_pos(vmin, class_nums, upper_bounds)
            x_max_green = self._bound_to_pos(vmax, class_nums, upper_bounds)
            breed_ru = BREED_SHORT_NAMES_RU.get(active_breed, active_breed)

            ax.axvline(
                x_min_green, color='#00B050', linestyle='-', linewidth=2.5,
                label=f'Границы породы ({breed_ru})', zorder=6
            )
            ax.axvline(x_max_green, color='#00B050', linestyle='-', linewidth=2.5, zorder=6)

            red_positions = self._compute_rank1_positions(active_breed, x_min_green, x_max_green)
            for r_idx, rx in enumerate(red_positions):
                if class_nums[0] - 0.5 <= rx <= class_nums[-1] + 0.5:
                    ax.axvline(
                        rx, color='#FF0000', linestyle='-', linewidth=2.2,
                        label='Край допустимой примеси (±3 кл.)' if r_idx == 0 else None,
                        zorder=6
                    )

        if index_key == 'CI':
            self._draw_ci_diagnostics(ax, values, active_breed)

        # Верхняя ось X: верхние численные границы каждого класса (вертикально 90°, с запятой)
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        ax_top.set_xticks(class_nums)
        fmt_precision = 3 if index_key == "HI" else 2
        top_labels = [f"{b:.{fmt_precision}f}".replace(".", ",") for b in upper_bounds]
        ax_top.set_xticklabels(top_labels, rotation=90, fontsize=8.2, color='#111111')
        ax_top.tick_params(axis='x', pad=2, length=3)

        ax.set_xlabel("Классы", fontsize=10.5, fontweight='bold', color='#000000', labelpad=6)
        ax.set_ylabel("Кол-во, шт.", fontsize=10.5, fontweight='bold', color='#000000')
        ax.set_title(title, fontsize=12.5, fontweight='bold', color='#000000', pad=38)
        ax.legend(
            fontsize=8.6,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.17),
            ncol=4,
            frameon=True,
            facecolor='#ffffff',
            edgecolor='#888888',
        )

        for spine in ax.spines.values():
            spine.set_edgecolor('#000000')
            spine.set_linewidth(1.0)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.22)
        png_bytes = self._encode_figure(fig, dpi, padding=0.20)

        if apply_to_widget:
            self._apply_png_to_label(label_widget, png_bytes)
        return png_bytes

    def _render_poroda_pchel_line_chart(
        self,
        values: List[float],
        title: str,
        index_key: str,
        upper_bounds: Tuple[float, ...],
        class_num_start: int,
        x_axis_label: str,
        active_breed: str,
        label_widget: ScalableGraphLabel,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        """
        Отрисовать линейный частотный график индекса в стиле программы «Порода пчел»:
        - Нижняя ось X: номера классов по соответствующему индексу.
        - Верхняя ось X (twiny): верхние числовые границы классов
        - Синяя ломаная линия с маркерами точек + мягкая полупрозрачная заливка (alpha=0.14)
        - Вертикальные зелёные линии границ целевой/превалирующей породы и красные линии 1-го ранга (±3 класса)
        - Горизонтальная легенда под графиком.
        """
        import numpy as np

        if not values:
            if apply_to_widget and label_widget is not None:
                label_widget.setText(f"{title}\n\nНет данных")
            return None

        counts = self._bin_kartashov_frequency(values, upper_bounds)
        n_bins = len(upper_bounds)
        class_nums = [class_num_start + i for i in range(n_bins)]
        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI

        # Определяем границы целевой/превалирующей породы и 1-го ранга на полной шкале
        x_min_green: Optional[float] = None
        x_max_green: Optional[float] = None
        red_positions: List[float] = []
        if active_breed in BREEDS:
            vmin, vmax = BREEDS[active_breed][index_key]
            x_min_green = self._bound_to_pos(vmin, class_nums, upper_bounds)
            x_max_green = self._bound_to_pos(vmax, class_nums, upper_bounds)
            red_positions = self._compute_rank1_positions(active_breed, x_min_green, x_max_green)

        # Выбираем осмысленный диапазон классов вокруг данных, границ породы и 1-го ранга
        interesting_indices: List[int] = [i for i, c in enumerate(counts) if c > 0]
        if index_key == 'CI' and active_breed in ('Carnica', 'Mellifera'):
            interesting_indices.extend(i for i, c in enumerate(class_nums) if c in (15, 16))
        for pos in ([x_min_green, x_max_green] + red_positions):
            if pos is None:
                continue
            idx_approx = int(round(pos - class_num_start))
            if 0 <= idx_approx < n_bins:
                interesting_indices.append(idx_approx)

        if interesting_indices:
            lo_idx = max(0, min(interesting_indices) - 2)
            hi_idx = min(n_bins - 1, max(interesting_indices) + 2)
            min_window = min(16, n_bins)
            if hi_idx - lo_idx + 1 < min_window:
                need = min_window - (hi_idx - lo_idx + 1)
                add_left = need // 2
                add_right = need - add_left
                lo_idx = max(0, lo_idx - add_left)
                hi_idx = min(n_bins - 1, hi_idx + add_right)
                if hi_idx - lo_idx + 1 < min_window:
                    lo_idx = max(0, hi_idx - min_window + 1)
                    hi_idx = min(n_bins - 1, lo_idx + min_window - 1)
        else:
            lo_idx, hi_idx = 0, n_bins - 1

        vis_classes = class_nums[lo_idx : hi_idx + 1]
        vis_bounds = upper_bounds[lo_idx : hi_idx + 1]
        vis_counts = counts[lo_idx : hi_idx + 1]

        fig, ax = plt.subplots(figsize=(13.4, 5.6), dpi=render_dpi)
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#ffffff')

        max_count = max(vis_counts) if vis_counts else 0
        y_top = self._compute_y_axis_top(max_count, headroom_ratio=1.20)
        major_step = 5 if y_top <= 50 else 10
        minor_step = 1 if y_top <= 50 else 2

        ax.set_xlim(vis_classes[0] - 0.6, vis_classes[-1] + 0.6)
        ax.set_ylim(0, y_top)
        ax.set_xticks(vis_classes)
        ax.set_xticklabels([str(c) for c in vis_classes], fontsize=9.2, fontweight='bold', color='#1a1a1a')
        ax.yaxis.set_major_locator(MultipleLocator(major_step))
        ax.yaxis.set_minor_locator(MultipleLocator(minor_step))
        ax.grid(True, which='major', axis='both', color='#adb5bd', linestyle='-', linewidth=0.75, alpha=0.65, zorder=0)
        ax.grid(True, which='minor', axis='y', color='#dee2e6', linestyle='--', linewidth=0.5, alpha=0.65, zorder=0)

        # Вертикальные границы целевой породы (зелёные) и 1-го ранга (красные)
        if x_min_green is not None and x_max_green is not None:
            breed_ru = BREED_SHORT_NAMES_RU.get(active_breed, active_breed)
            ax.axvspan(x_min_green, x_max_green, color='#2b8a3e', alpha=0.06, zorder=1)
            ax.axvline(
                x_min_green, color='#00B050', linestyle='-', linewidth=2.4,
                label=f'Границы породы ({breed_ru})', zorder=5
            )
            ax.axvline(x_max_green, color='#00B050', linestyle='-', linewidth=2.4, zorder=5)

            red_labeled = False
            for rx in red_positions:
                if vis_classes[0] - 0.5 <= rx <= vis_classes[-1] + 0.5:
                    ax.axvline(
                        rx, color='#e03131', linestyle='--', linewidth=2.1,
                        label='Край допустимой примеси (±3 кл.)' if not red_labeled else None,
                        zorder=5
                    )
                    red_labeled = True

        # Синяя ломаная линия с маркерами точек + полупрозрачная заливка под кривой
        ax.fill_between(vis_classes, vis_counts, 0, color='#1971c2', alpha=0.14, zorder=2)
        ax.plot(
            vis_classes, vis_counts,
            color='#1971c2', linewidth=2.5,
            marker='o', markersize=5.8,
            markerfacecolor='#ffffff', markeredgecolor='#1971c2', markeredgewidth=1.8,
            label='Распределение крыльев (шт.)', zorder=4
        )

        # Подписи ненулевых частот над точками для быстрой визуальной оценки
        y_offset = max(0.28, y_top * 0.025)
        for cx, cy in zip(vis_classes, vis_counts):
            if cy > 0:
                ax.text(
                    cx, cy + y_offset, str(cy),
                    ha='center', va='bottom', fontsize=8.4, fontweight='bold',
                    color='#1864ab', zorder=6
                )

        if index_key == 'CI':
            self._draw_ci_diagnostics(ax, values, active_breed)

        # Верхняя ось X: числовые границы классов
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        ax_top.set_xticks(vis_classes)
        fmt_precision = 3 if index_key == "HI" else 2
        top_labels = [f"{b:.{fmt_precision}f}".replace(".", ",") for b in vis_bounds]
        ax_top.set_xticklabels(top_labels, rotation=90, fontsize=8.3, color='#343a40')
        ax_top.tick_params(axis='x', pad=2, length=3)

        valid_vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        mean_val = float(np.mean(valid_vals)) if valid_vals else 0.0
        mean_fmt = f"{mean_val:.3f}" if index_key == "HI" else f"{mean_val:.2f}"
        full_title = f"{title} (n={len(valid_vals)}, среднее={mean_fmt})"

        ax.set_xlabel(x_axis_label, fontsize=10.5, fontweight='bold', color='#1a1a1a', labelpad=6)
        ax.set_ylabel("Количество крыльев, шт.", fontsize=10.5, fontweight='bold', color='#1a1a1a')
        ax.set_title(full_title, fontsize=12.0, fontweight='bold', color='#1a1a1a', pad=38)

        ax.legend(
            fontsize=8.6,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            frameon=True,
            facecolor='#ffffff',
            edgecolor='#ced4da',
        )

        for spine in ax.spines.values():
            spine.set_edgecolor('#495057')
            spine.set_linewidth(1.0)

        fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.22)
        png_bytes = self._encode_figure(fig, dpi, padding=0.20)

        if apply_to_widget:
            self._apply_png_to_label(label_widget, png_bytes)
        return png_bytes

    def _render_poroda_pchel_pies(
        self,
        ci_values: List[float],
        dsa_values: List[float],
        hi_values: List[float],
        label_widget: ScalableGraphLabel,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        """
        Отрисовать 2 круговые диаграммы породного состава как в программе «Порода пчел»:
        - Слева: «Породный состав исследованного образца» (фактический % по классическим породам + вне стандарта)
        - Справа: «Породный состав семьи по вероятностной оценке» (calculate_breed_probability, нормированный к 100%)
        """
        n_pts = min(len(ci_values), len(dsa_values), len(hi_values))
        if n_pts == 0:
            if apply_to_widget and label_widget is not None:
                label_widget.setText("ПОРОДНЫЙ СОСТАВ (КРУГОВЫЕ ДИАГРАММЫ)\n\nДанные не загружены")
            return None

        ci_list = [float(v) for v in ci_values[:n_pts]]
        dsa_list = [float(v) for v in dsa_values[:n_pts]]
        hi_list = [float(v) for v in hi_values[:n_pts]]
        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI

        # 1. Фактический состав образца по основным породам + «Вне стандарта / помесь»
        active_primary = get_active_primary_breeds()
        actual_counts: Dict[str, float] = {b: 0.0 for b in active_primary}
        other_count = 0
        for i in range(n_pts):
            found, _ = identify_breed(ci_list[i], dsa_list[i], hi_list[i])
            classic_hits = [b for b in active_primary if b in found]
            if classic_hits:
                weight = 1.0 / len(classic_hits)
                for b in classic_hits:
                    actual_counts[b] += weight
            else:
                other_count += 1

        total_actual = float(n_pts)
        left_entries: List[Tuple[str, str, float, str]] = []
        if total_actual > 0:
            for b in active_primary:
                pct = 100.0 * actual_counts[b] / total_actual
                if pct > 0.01:
                    left_entries.append((
                        b,
                        BREED_NAMES_RU.get(b, b),
                        pct,
                        PIE_BREED_COLORS.get(b, BREED_COLORS_HEX.get(b, "#6c757d")),
                    ))
            if other_count > 0:
                pct_other = 100.0 * other_count / total_actual
                left_entries.append((
                    "Other",
                    "Вне стандарта / помесь",
                    pct_other,
                    PIE_BREED_COLORS["Other"],
                ))
        if not left_entries:
            left_entries.append(("Other", "Вне стандарта / помесь", 100.0, PIE_BREED_COLORS["Other"]))

        # 2. Вероятностный состав семьи по calculate_breed_probability (нормированный к 100%, защита от нулевой суммы)
        probs_raw: Dict[str, float] = {}
        for b in active_primary:
            val = calculate_breed_probability(ci_list, dsa_list, hi_list, b)
            probs_raw[b] = float(val) if (val is not None and math.isfinite(float(val)) and float(val) > 0.0) else 0.0

        sum_probs = sum(probs_raw.values())
        right_entries: List[Tuple[str, str, float, str]] = []
        if sum_probs > 1e-9:
            for b in active_primary:
                pct = 100.0 * probs_raw[b] / sum_probs
                if pct > 0.01:
                    right_entries.append((
                        b,
                        BREED_NAMES_RU.get(b, b),
                        pct,
                        PIE_BREED_COLORS.get(b, BREED_COLORS_HEX.get(b, "#6c757d")),
                    ))
        if not right_entries:
            right_entries.append((
                "Other",
                "Вне стандарта / нет совпадения",
                100.0,
                PIE_BREED_COLORS["Other"],
            ))

        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=render_dpi)
        fig.patch.set_facecolor('#ffffff')
        fig.suptitle(
            f"ПОРОДНЫЙ СОСТАВ СЕМЬИ (ПРОБА ИЗ {n_pts} КРЫЛЬЕВ)",
            fontsize=13.5, fontweight='bold', color='#1a1a1a', y=0.97
        )

        def _draw_pie(ax, entries: List[Tuple[str, str, float, str]], subtitle: str):
            ax.set_facecolor('#ffffff')
            # Сортируем по убыванию доли, чтобы лидирующая порода всегда была первой
            ordered = sorted(entries, key=lambda item: item[2], reverse=True)
            keys = [e[0] for e in ordered]
            labels = [e[1] for e in ordered]
            values_pct = [e[2] for e in ordered]
            colors = [e[3] for e in ordered]

            explode = [0.055 if (i == 0 and len(values_pct) > 1) else 0.0 for i in range(len(values_pct))]

            wedges, _texts, autotexts = ax.pie(
                values_pct,
                explode=explode,
                colors=colors,
                startangle=90,
                counterclock=False,
                pctdistance=0.68,
                autopct=lambda p: f"{p:.1f}%" if p >= 7.0 else "",
                wedgeprops=dict(edgecolor='#ffffff', linewidth=2.0),
                textprops=dict(fontsize=9.2, fontweight='bold'),
            )

            for key, auto_txt in zip(keys, autotexts):
                auto_txt.set_color('#1a1a1a' if key == "Ligustica" else '#ffffff')

            ax.set_aspect('equal')
            ax.set_title(subtitle, fontsize=11.0, fontweight='bold', color='#1a1a1a', pad=10)

            legend_labels = [f"{lbl} - {pct:.1f}%" for lbl, pct in zip(labels, values_pct)]
            ax.legend(
                wedges,
                legend_labels,
                loc='upper center',
                bbox_to_anchor=(0.5, -0.04),
                ncol=1,
                fontsize=8.9,
                frameon=True,
                facecolor='#f8f9fa',
                edgecolor='#dee2e6',
            )

        _draw_pie(ax_left, left_entries, "Породный состав исследованного образца")
        _draw_pie(ax_right, right_entries, "Прогноз по всей семье (породный состав)")

        fig.subplots_adjust(left=0.04, right=0.96, top=0.84, bottom=0.25, wspace=0.18)
        png_bytes = self._encode_figure(fig, dpi, padding=0.22)

        if apply_to_widget:
            self._apply_png_to_label(label_widget, png_bytes)
        return png_bytes

    def _render_classic_or_kde_histogram(
        self,
        values: List[float],
        wing_numbers: Optional[List[int]],
        title: str,
        xlabel: str,
        breed_ranges: Dict[str, Tuple[float, float]],
        label_widget: ScalableGraphLabel,
        color: str,
        with_density_curve: bool = False,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> Optional[bytes]:
        """Отрисовать классическую столбчатую гистограмму (Вариант 1) или гистограмму с плавной кривой плотности (Вариант 2)."""
        import numpy as np

        if not values:
            if apply_to_widget and label_widget is not None:
                label_widget.setText(f"{title}\n\nНет данных")
            return None

        render_dpi = int(dpi) if dpi is not None else DEFAULT_UI_DPI
        fig, ax = plt.subplots(figsize=(12.5, 5.3), dpi=render_dpi)
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#f9f9f9')

        fig.suptitle(title, fontsize=15, color='#222222', fontweight='bold', y=0.97)

        n, bins, patches = ax.hist(values, bins=15, color=color, edgecolor='#333333', alpha=0.72)

        bin_wings = {i: [] for i in range(len(bins) - 1)}
        for wing_idx, val in enumerate(values):
            for i in range(len(bins) - 1):
                if bins[i] <= val < bins[i + 1] or (i == len(bins) - 2 and val == bins[i + 1]):
                    bin_wings[i].append(
                        wing_numbers[wing_idx] if wing_numbers and wing_idx < len(wing_numbers) else wing_idx + 1
                    )
                    break

        for i, (count, patch) in enumerate(zip(n, patches)):
            if count > 0 and bin_wings[i]:
                wings_str = ','.join(map(str, bin_wings[i][:5]))
                if len(bin_wings[i]) > 5:
                    wings_str += f'...+{len(bin_wings[i]) - 5}'
                ax.annotate(
                    f'№{wings_str}',
                    xy=(patch.get_x() + patch.get_width() / 2, count),
                    ha='center', va='bottom', fontsize=9.5, color='#cc6600',
                    rotation=35, fontweight='bold'
                )

        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        max_bar = float(np.max(n)) if len(n) > 0 else 1.0
        max_curve = 0.0
        if with_density_curve and len(values) >= 2 and std > 1e-9:
            data_min, data_max = min(values), max(values)
            span = max(1e-6, data_max - data_min)
            xs = np.linspace(data_min - 0.2 * span, data_max + 0.2 * span, 200)
            bin_w = (bins[-1] - bins[0]) / max(1, len(bins) - 1)
            bw = max(std * (len(values) ** (-0.2)), span * 0.08, 1e-4)
            vals_arr = np.asarray(values, dtype=float)[:, None]
            kernels = np.exp(-0.5 * ((xs[None, :] - vals_arr) / bw) ** 2) / (bw * math.sqrt(2.0 * math.pi))
            ys = kernels.mean(axis=0) * len(values) * bin_w
            max_curve = float(np.max(ys)) if len(ys) > 0 else 0.0
            ax.plot(xs, ys, color='#1864ab', linewidth=2.6, label='Плавная линия', zorder=5)
            ax.fill_between(xs, ys, 0, color='#1864ab', alpha=0.10, zorder=2)

        ax.set_ylim(0, max(max_bar, max_curve, 1.0) * 1.24 + 0.4)

        ax.axvline(
            mean, color='#ff8800', linestyle='--', linewidth=2,
            label=f'Среднее = {mean:.3f}'
        )

        for breed, (vmin, vmax) in breed_ranges.items():
            label_ru = f"{BREED_SHORT_NAMES_RU.get(breed, breed)} ({breed})"
            ax.axvspan(
                vmin, vmax, alpha=0.14,
                color=BREED_COLORS_HEX.get(breed, 'gray'),
                label=label_ru
            )

        data_min, data_max = min(values), max(values)
        data_range = data_max - data_min
        margin = data_range * 0.12 if data_range > 0 else 0.5
        ax.set_xlim(data_min - margin, data_max + margin)

        ax.set_xlabel(xlabel, fontsize=11.5, color='#222222')
        ax.set_ylabel('Количество крыльев', fontsize=11.5, color='#222222')
        ax.tick_params(colors='#222222', labelsize=10)
        ax.legend(
            fontsize=8.8, loc='upper center', bbox_to_anchor=(0.5, -0.17),
            ncol=4, facecolor='#ffffff', edgecolor='#cccccc'
        )
        ax.grid(True, alpha=0.3, linestyle='--', color='#999999')

        for spine in ax.spines.values():
            spine.set_edgecolor('#cccccc')

        fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.22)
        png_bytes = self._encode_figure(fig, dpi, padding=0.20)

        if apply_to_widget:
            self._apply_png_to_label(label_widget, png_bytes)
        return png_bytes

    def _render_index_charts(
        self,
        ci_values,
        dsa_values,
        hi_values,
        wing_numbers=None,
        dpi: Optional[int] = None,
        apply_to_widget: bool = True,
    ) -> List[bytes]:
        """Отрисовать графики индексов CI, DsA, HI (и круговые диаграммы в стиле 3)."""
        style_idx = self.combo_chart_style.currentIndex() if hasattr(self, "combo_chart_style") else 2
        if apply_to_widget:
            self.graph_pies.setVisible(style_idx == 3)

        rendered: List[bytes] = []

        if style_idx == 2:
            active_breed = self._resolve_active_breed(ci_values, dsa_values, hi_values)
            # График 5: CI - 26 классов (1..26), границы KARTASHOV_CI_BOUNDS[1:27] (0.76 .. 5.67)
            b_ci = self._render_excel_kartashov_chart(
                ci_values, wing_numbers,
                "5. Распределение частоты CI по классам", "CI",
                KARTASHOV_CI_BOUNDS, 1, 27, 1,
                active_breed, self.graph_ci,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            # График 6: DsA - 30 классов (6..35), границы KARTASHOV_DSA_BOUNDS[1:31] (-15.31 .. +12.39)
            b_dsa = self._render_excel_kartashov_chart(
                dsa_values, wing_numbers,
                "6. Распределение частоты DsA по классам", "DsA",
                KARTASHOV_DSA_BOUNDS, 1, 31, 6,
                active_breed, self.graph_dsa,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            # График 7: HI - 32 класса (6..37), границы KARTASHOV_HI_BOUNDS[1:33] (0.616 .. 1.420)
            b_hi = self._render_excel_kartashov_chart(
                hi_values, wing_numbers,
                "7. Распределение частоты HI по классам", "HI",
                KARTASHOV_HI_BOUNDS, 1, 33, 6,
                active_breed, self.graph_hi,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            for item in (b_ci, b_dsa, b_hi):
                if item:
                    rendered.append(item)
        elif style_idx == 3:
            active_breed = self._resolve_active_breed(ci_values, dsa_values, hi_values)
            b_ci = self._render_poroda_pchel_line_chart(
                ci_values,
                "Кубитальный индекс (CI) - классы Руттнера", "CI",
                CI_CLASS_BOUNDS, 1, "Классы Руттнера",
                active_breed, self.graph_ci,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            b_dsa = self._render_poroda_pchel_line_chart(
                dsa_values,
                "Дискоидальное смещение (DsA)", "DsA",
                DSA_CLASS_BOUNDS, 6, "Классы DsA",
                active_breed, self.graph_dsa,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            b_hi = self._render_poroda_pchel_line_chart(
                hi_values,
                "Гантельный индекс (HI)", "HI",
                HI_CLASS_BOUNDS, 6, "Классы HI",
                active_breed, self.graph_hi,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            b_pies = self._render_poroda_pchel_pies(
                ci_values, dsa_values, hi_values, self.graph_pies,
                dpi=dpi, apply_to_widget=apply_to_widget,
            )
            for item in (b_ci, b_dsa, b_hi, b_pies):
                if item:
                    rendered.append(item)
        else:
            with_kde = (style_idx == 1)
            ci_ranges = {b: r['CI'] for b, r in BREEDS.items()}
            b_ci = self._render_classic_or_kde_histogram(
                ci_values, wing_numbers,
                'КУБИТАЛЬНЫЙ ИНДЕКС (CI)', 'Кубитальный индекс (CI)',
                ci_ranges, self.graph_ci, '#5dade2',
                with_density_curve=with_kde, dpi=dpi, apply_to_widget=apply_to_widget,
            )

            dsa_ranges = {b: r['DsA'] for b, r in BREEDS.items()}
            b_dsa = self._render_classic_or_kde_histogram(
                dsa_values, wing_numbers,
                'ДИСКОИДАЛЬНОЕ СМЕЩЕНИЕ (DsA)', 'Градусы (°)',
                dsa_ranges, self.graph_dsa, '#58d68d',
                with_density_curve=with_kde, dpi=dpi, apply_to_widget=apply_to_widget,
            )

            hi_ranges = {b: r['HI'] for b, r in BREEDS.items()}
            b_hi = self._render_classic_or_kde_histogram(
                hi_values, wing_numbers,
                'ГАНТЕЛЬНЫЙ ИНДЕКС (HI)', 'Гантельный индекс (HI)',
                hi_ranges, self.graph_hi, '#f5b041',
                with_density_curve=with_kde, dpi=dpi, apply_to_widget=apply_to_widget,
            )
            for item in (b_ci, b_dsa, b_hi):
                if item:
                    rendered.append(item)

        return rendered

    def save_visible_graphs_png(self, target_path: Union[Path, str], dpi: int = DEFAULT_EXPORT_DPI) -> Path:
        """
        Отрендерить все видимые сейчас графики в высоком разрешении (по умолчанию 200 DPI),
        склеить их вертикально на белом фоне с отступами и атомарно сохранить в target_path.
        """
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("matplotlib не установлен")
        if not self._has_valid_data():
            raise ValueError("Нет данных для сохранения графиков")

        from PIL import Image, ImageDraw

        export_dpi = max(72, int(dpi))
        dest_path = Path(target_path)
        ci_v, dsa_v, hi_v, w_nums = self._pending_data

        plt.style.use('default')
        png_blocks: List[bytes] = []

        if self._should_show_2d_map():
            map_bytes = self._render_2d_map(
                ci_v, dsa_v, hi_v, w_nums, dpi=export_dpi, apply_to_widget=False
            )
            if map_bytes:
                png_blocks.append(map_bytes)

        index_blocks = self._render_index_charts(
            ci_v, dsa_v, hi_v, w_nums, dpi=export_dpi, apply_to_widget=False
        )
        png_blocks.extend(index_blocks)

        if not png_blocks:
            raise ValueError("Нет видимых графиков для сохранения")

        images: List[Image.Image] = []
        try:
            for block in png_blocks:
                with Image.open(BytesIO(block)) as img_raw:
                    images.append(img_raw.convert("RGB"))

            pad_x = max(20, int(round(export_dpi * 0.16)))
            pad_y = max(20, int(round(export_dpi * 0.16)))
            gap_y = max(18, int(round(export_dpi * 0.14)))

            max_w = max(im.width for im in images)
            canvas_w = max_w + 2 * pad_x
            canvas_h = sum(im.height for im in images) + 2 * pad_y + gap_y * max(0, len(images) - 1)

            canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)

            cur_y = pad_y
            for idx, im in enumerate(images):
                offset_x = (canvas_w - im.width) // 2
                canvas.paste(im, (offset_x, cur_y))
                cur_y += im.height
                if idx < len(images) - 1:
                    sep_y = cur_y + gap_y // 2
                    draw.line(
                        [(pad_x, sep_y), (canvas_w - pad_x, sep_y)],
                        fill=(226, 232, 240),
                        width=max(1, export_dpi // 150),
                    )
                    cur_y += gap_y

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(dest_path.parent),
                prefix=f".{dest_path.stem}_",
                suffix=".tmp.png",
            )
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                canvas.save(str(tmp_path), format="PNG", dpi=(export_dpi, export_dpi), compress_level=2)
                os.replace(str(tmp_path), str(dest_path))
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            finally:
                canvas.close()
        finally:
            for im in images:
                try:
                    im.close()
                except Exception:
                    pass

        return dest_path

    def _on_save_png_clicked(self):
        if not self._has_valid_data():
            QMessageBox.information(self, "Сохранение графиков", "Нет данных для сохранения графиков.")
            return

        safe_name = self._sanitize_filename(self._export_sample_name)
        default_filename = f"{safe_name}_графики.png" if safe_name else "графики.png"
        if self._export_save_dir is not None and self._export_save_dir.exists():
            base_dir = self._export_save_dir
        else:
            base_dir = Path.home()
        default_path = str(base_dir / default_filename)

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить графики (PNG)",
            default_path,
            "PNG изображения (*.png);;Все файлы (*)",
        )
        if not file_path:
            return

        target = Path(file_path)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")

        try:
            saved = self.save_visible_graphs_png(target, dpi=DEFAULT_EXPORT_DPI)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Ошибка сохранения графиков",
                f"Не удалось сохранить графики в PNG:\n{exc}",
            )
            return

        QMessageBox.information(
            self,
            "Графики сохранены",
            f"Графики успешно сохранены в высоком качестве (200 DPI):\n{saved}",
        )

    def update_graphs(self, ci_values, dsa_values, hi_values, wing_numbers=None, **kwargs):
        """Обновить 2D-карту породности, графики индексов и круговые диаграммы по данным крыльев."""
        self.schedule_update(ci_values, dsa_values, hi_values, wing_numbers, force=True)

    def _draw_pending_graphs(self):
        if not self._has_valid_data():
            self.clear_graphs()
            return

        if not MATPLOTLIB_AVAILABLE:
            self.graph_ci.setText("matplotlib не установлен")
            return

        ci_values, dsa_values, hi_values, wing_numbers = self._pending_data
        style = self.combo_chart_style.currentIndex()
        mode = self.combo_2d_mode.currentIndex()
        self._sync_panel_visibility()
        self.wing_data = []
        if wing_numbers:
            for i, (ci, dsa, hi) in enumerate(zip(ci_values, dsa_values, hi_values)):
                self.wing_data.append((wing_numbers[i] if i < len(wing_numbers) else i + 1, ci, dsa, hi))

        try:
            plt.style.use('default')
            map_key = (mode, mode == 0 and style == 2)
            if self._should_show_2d_map() and map_key != self._shown_map:
                if map_key not in self._map_cache:
                    self._map_cache[map_key] = self._render_2d_map(*self._pending_data, apply_to_widget=False)
                self._apply_png_to_label(self.graph_map_2d, self._map_cache[map_key])
                self._shown_map = map_key

            breed = self.combo_excel_breed.currentData() if style in (2, 3) else None
            index_key = (style, breed)
            if index_key != self._shown_indices:
                if index_key not in self._index_cache:
                    if len(self._index_cache) >= 8:
                        self._index_cache.pop(next(iter(self._index_cache)))
                    self._index_cache[index_key] = self._render_index_charts(*self._pending_data, apply_to_widget=False)
                panels = (self.graph_ci, self.graph_dsa, self.graph_hi, self.graph_pies)
                for label, png in zip(panels, self._index_cache[index_key]):
                    self._apply_png_to_label(label, png)
                self._shown_indices = index_key

        except Exception as e:
            self._invalidate_graph_cache()
            for graph in (self.graph_map_2d, self.graph_ci, self.graph_dsa, self.graph_hi, self.graph_pies):
                graph.setText(f"Ошибка построения графиков: {e}")
