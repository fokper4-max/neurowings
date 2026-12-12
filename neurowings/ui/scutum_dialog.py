"""Фото матки, калибровочный круг и ручной замер ширины грудки."""

import math
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..core.scutum_caliper import (
    OPALITH_DEFAULT_MM, OPALITH_YEAR_COLORS, ScutumMeasurement,
    compute_scutum_measurement, detect_opalith_disc, estimate_scutum_span,
)

from PyQt5.QtCore import QPointF, QRectF, QSettings, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

class ScutumCanvas(QWidget):
    """Все координаты замера хранятся в пикселях исходного фото."""

    geometry_changed = pyqtSignal()
    user_adjusted = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = None
        self._qimage = None
        self.opalith_center = (0.0, 0.0)
        self.opalith_radius_px = 2.0
        self.left_point = (0.0, 0.0)
        self.right_point = (1.0, 0.0)
        self._drag = None
        self._drag_offset = (0.0, 0.0)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_image(self, image):
        self.image = np.ascontiguousarray(image).copy()
        rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        self._qimage = QImage(rgb.data, width, height, rgb.strides[0],
                              QImage.Format_RGB888).copy()
        radius = max(2.0, min(width, height) / 10.0)
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        self.set_geometry((cx, cy), radius,
                          (max(0.0, cx - 2.1 * radius), cy),
                          (min(width - 1.0, cx + 2.1 * radius), cy))

    def set_geometry(self, center, radius, left, right):
        self.opalith_center = tuple(map(float, center))
        self.opalith_radius_px = float(radius)
        self.left_point, self.right_point = tuple(left), tuple(right)
        self.update()
        self.geometry_changed.emit()

    def image_rect(self):
        if self.image is None:
            return QRectF()
        height, width = self.image.shape[:2]
        scale = min(self.width() / width, self.height() / height)
        return QRectF((self.width() - width * scale) / 2,
                      (self.height() - height * scale) / 2,
                      width * scale, height * scale)

    def image_to_widget(self, point):
        rect = self.image_rect()
        if self.image is None:
            return QPointF()
        scale = rect.width() / self.image.shape[1]
        return QPointF(rect.left() + point[0] * scale,
                       rect.top() + point[1] * scale)

    def widget_to_image(self, point):
        rect = self.image_rect()
        scale = rect.width() / self.image.shape[1]
        height, width = self.image.shape[:2]
        return (float(np.clip((point.x() - rect.left()) / scale, 0, width - 1)),
                float(np.clip((point.y() - rect.top()) / scale, 0, height - 1)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#252b32"))
        if self._qimage is None:
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Откройте фото матки сверху")
            return
        painter.setRenderHint(QPainter.Antialiasing)
        painter.drawImage(self.image_rect(), self._qimage)
        scale = self.image_rect().width() / self.image.shape[1]
        center = self.image_to_widget(self.opalith_center)
        radius = self.opalith_radius_px * scale
        painter.setPen(QPen(QColor("#00ffff"), 2))
        painter.drawEllipse(center, radius, radius)
        painter.drawLine(center + QPointF(-5, 0), center + QPointF(5, 0))
        painter.drawLine(center + QPointF(0, -5), center + QPointF(0, 5))
        painter.setBrush(QColor("#00ffff"))
        painter.drawEllipse(center + QPointF(radius, 0), 5, 5)
        left, right = self.image_to_widget(self.left_point), self.image_to_widget(self.right_point)
        painter.setPen(QPen(QColor("#ffb347"), 2))
        painter.drawLine(left, right)
        painter.setBrush(QColor("#ffb347"))
        for point, label in ((left, "Л"), (right, "П")):
            painter.drawEllipse(point, 6, 6)
            painter.drawText(point + QPointF(8, -8), label)

    def mousePressEvent(self, event):
        if (self.image is None or event.button() != Qt.LeftButton
                or not self.image_rect().contains(event.localPos())):
            return
        pos = event.localPos()
        for name, point in (("left", self.left_point), ("right", self.right_point)):
            target = self.image_to_widget(point)
            if math.hypot(pos.x() - target.x(), pos.y() - target.y()) <= 10:
                self._drag = name
                return
        center = self.image_to_widget(self.opalith_center)
        distance = math.hypot(pos.x() - center.x(), pos.y() - center.y())
        radius = self.opalith_radius_px * self.image_rect().width() / self.image.shape[1]
        if abs(distance - radius) <= 9:
            self._drag = "radius"
        elif distance < radius:
            self._drag = "center"
            point = self.widget_to_image(pos)
            self._drag_offset = (self.opalith_center[0] - point[0],
                                 self.opalith_center[1] - point[1])

    def mouseMoveEvent(self, event):
        if self._drag is None or self.image is None:
            return
        point = self.widget_to_image(event.localPos())
        if self._drag == "left":
            self.left_point = point
        elif self._drag == "right":
            self.right_point = point
        elif self._drag == "center":
            height, width = self.image.shape[:2]
            self.opalith_center = (
                float(np.clip(point[0] + self._drag_offset[0], 0, width - 1)),
                float(np.clip(point[1] + self._drag_offset[1], 0, height - 1)),
            )
        elif self._drag == "radius":
            self.opalith_radius_px = self._bounded_radius(math.hypot(
                point[0] - self.opalith_center[0], point[1] - self.opalith_center[1]))
        self.update()
        self.user_adjusted.emit()
        self.geometry_changed.emit()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag = None

    def _bounded_radius(self, radius):
        return float(np.clip(radius, 1.01, max(2, min(self.image.shape[:2]) / 2)))

    def set_radius(self, radius):
        if self.image is not None:
            self.opalith_radius_px = self._bounded_radius(radius)
            self.update()
            self.user_adjusted.emit()
            self.geometry_changed.emit()

    def wheelEvent(self, event):
        if self.image is None:
            return
        self.set_radius(self.opalith_radius_px * 1.05 ** (event.angleDelta().y() / 120))
        event.accept()


class ScutumCaliperDialog(QDialog):
    """Замер без изменения фото. Сохранение передаётся владельцу карточки сигналом."""

    measurement_accepted = pyqtSignal(dict)

    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle("Скутум-калибр живой матки (калибровка по метке 2.0 мм)")
        self.resize(1020, 640)
        self._settings = settings if settings is not None else QSettings("NeuroWings", "ScutumCaliper")
        self.current_folder = str(self._settings.value(
            "current_folder", str(getattr(parent, "current_folder", "") or "")))
        self._measurement: Optional[ScutumMeasurement] = None
        self._has_valid_measurement: bool = False
        self._auto_detected = False
        self._detected_color = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        tools = QHBoxLayout()
        self.open_button = QPushButton("Открыть фото матки...")
        self.auto_button = QPushButton("Автопоиск метки 2.0 мм")
        self.auto_button.setEnabled(False)
        tools.addWidget(self.open_button)
        tools.addWidget(self.auto_button)
        tools.addStretch()
        outer.addLayout(tools)
        body = QHBoxLayout()
        self.canvas = ScutumCanvas()
        body.addWidget(self.canvas, 1)
        panel = QWidget()
        panel.setFixedWidth(310)
        side = QVBoxLayout(panel)
        side.setContentsMargins(4, 0, 0, 0)
        form = QFormLayout()
        self.diameter_spin = QDoubleSpinBox()
        self.diameter_spin.setRange(0.50, 5.00)
        self.diameter_spin.setSingleStep(0.05)
        self.diameter_spin.setSuffix(" мм")
        try:
            diameter = float(self._settings.value("diameter_mm", OPALITH_DEFAULT_MM))
            if not math.isfinite(diameter):
                diameter = OPALITH_DEFAULT_MM
        except (TypeError, ValueError):
            diameter = OPALITH_DEFAULT_MM
        self.diameter_spin.setValue(diameter)
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(1.01, 100000)
        self.radius_spin.setSingleStep(0.5)
        self.radius_spin.setSuffix(" пикс.")
        self.radius_spin.setEnabled(False)
        self.color_combo = QComboBox()
        self.color_combo.addItem("Любой цвет (авто)", "")
        for code, label in OPALITH_YEAR_COLORS.items():
            self.color_combo.addItem(label, code)
        self.color_combo.setCurrentIndex(max(0, self.color_combo.findData(
            str(self._settings.value("color", "")))))
        self.queen_number_edit = QLineEdit()
        self.queen_number_edit.setPlaceholderText("Например, М-12")
        form.addRow("Диаметр метки:", self.diameter_spin)
        form.addRow("Радиус на фото:", self.radius_spin)
        form.addRow("Цвет метки:", self.color_combo)
        form.addRow("№ матки:", self.queen_number_edit)
        side.addLayout(form)
        self.width_label = QLabel("Ширина грудки: нет замера")
        self.width_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.scale_label = QLabel("Масштаб: нет калибровки")
        self.grade_label = QLabel("")
        self.advice_label = QLabel("Снимайте матку сверху. Укажите настоящий диаметр метки.")
        for label in (self.width_label, self.scale_label, self.grade_label, self.advice_label):
            label.setWordWrap(True)
            side.addWidget(label)
        hint = QLabel("Голубой круг: двигайте центр или край. Колесо меняет радиус. "
                      "Оранжевые точки: поставьте по краям грудки поперёк тела.")
        hint.setWordWrap(True)
        side.addWidget(hint)
        side.addStretch()
        body.addWidget(panel)
        outer.addLayout(body, 1)
        self.status_label = QLabel("Откройте фото и проверьте круг и обе границы грудки.")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.save_button = QPushButton("Сохранить в карточку матки")
        self.btn_save = self.save_button
        self.save_button.setEnabled(False)
        self.close_button = QPushButton("Закрыть")
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.close_button)
        outer.addLayout(buttons)
        self.open_button.clicked.connect(self._choose_photo)
        self.auto_button.clicked.connect(self.run_auto_detect)
        self.save_button.clicked.connect(self.accept)
        self.close_button.clicked.connect(self.reject)
        self.canvas.geometry_changed.connect(self._geometry_changed)
        self.canvas.user_adjusted.connect(self._manual_adjustment)
        self.radius_spin.valueChanged.connect(self.canvas.set_radius)
        self.diameter_spin.valueChanged.connect(self._preferences_changed)
        self.color_combo.currentIndexChanged.connect(self._preferences_changed)
        self.queen_number_edit.textChanged.connect(self._recompute)
        self._recompute()

    def _save_preferences(self):
        self._settings.setValue("current_folder", self.current_folder)
        self._settings.setValue("diameter_mm", self.diameter_spin.value())
        self._settings.setValue("color", self.color_combo.currentData())
        self._settings.sync()

    def _preferences_changed(self, *_):
        self._save_preferences()
        self._recompute()

    def _choose_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Фото матки сверху", self.current_folder,
            "Фото (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;Все файлы (*)")
        if path:
            self.load_image(path)

    def load_image(self, path_or_bgr):
        """Загрузить фото; ошибки выводятся в строке состояния без модальных окон."""
        path = None
        try:
            if isinstance(path_or_bgr, (str, os.PathLike)):
                path = Path(path_or_bgr)
                data = np.fromfile(path, dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            else:
                image = path_or_bgr
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.ndim != 3 or image.shape[2] != 3
                    or min(image.shape[:2]) <= 2):
                raise ValueError("Нужно цветное фото с 8-битными каналами")
        except (OSError, ValueError, cv2.error) as exc:
            self.status_label.setText(f"Не удалось открыть фото: {exc}")
            return False
        self._auto_detected, self._detected_color = False, ""
        self._has_valid_measurement = False
        self.radius_spin.blockSignals(True)
        self.radius_spin.setMaximum(max(2, min(image.shape[:2]) / 2))
        self.radius_spin.blockSignals(False)
        self.canvas.set_image(image)
        self.radius_spin.setEnabled(True)
        self.auto_button.setEnabled(True)
        if path is not None:
            self.current_folder = str(path.resolve().parent)
            self._save_preferences()
        self.status_label.setText("Фото открыто. Запустите автопоиск или настройте круг и точки вручную.")
        return True

    def run_auto_detect(self):
        if self.canvas.image is None:
            self.status_label.setText("Сначала откройте фото матки.")
            return False
        detection = detect_opalith_disc(self.canvas.image, self.color_combo.currentData() or None)
        if detection is None:
            self._has_valid_measurement = False
            self._auto_detected = False
            self._detected_color = ""
            self._recompute()
            self.status_label.setText("Метка не найдена. Выберите другой цвет или настройте круг вручную.")
            return False
        center = (detection.center_x, detection.center_y)
        left, right = estimate_scutum_span(self.canvas.image, center, detection.radius_px)
        self._detected_color = detection.color_code
        self._auto_detected = True
        self._has_valid_measurement = True
        self.canvas.set_geometry(center, detection.radius_px, left, right)
        self.status_label.setText("Метка найдена. Проверьте круг и обе оранжевые точки перед сохранением.")
        return True

    def _geometry_changed(self):
        self.radius_spin.blockSignals(True)
        self.radius_spin.setValue(self.canvas.opalith_radius_px)
        self.radius_spin.blockSignals(False)
        self._recompute()

    def _manual_adjustment(self):
        self._auto_detected = False
        self._has_valid_measurement = True

    def _recompute(self, *_):
        self._measurement = None
        if self._has_valid_measurement and self.canvas.image is not None:
            try:
                self._measurement = compute_scutum_measurement(
                    self.canvas.left_point, self.canvas.right_point,
                    self.canvas.opalith_radius_px, self.diameter_spin.value(),
                    self.queen_number_edit.text().strip(),
                    self.color_combo.currentData() or self._detected_color,
                    self._auto_detected)
            except ValueError as exc:
                self._has_valid_measurement = False
                self.status_label.setText(str(exc))
        self.save_button.setEnabled(self._measurement is not None)
        if self._measurement is None:
            self.width_label.setText("Нет валидного замера (запустите автопоиск или подведите метку вручную)")
            self.scale_label.setText("Масштаб: нет калибровки")
            self.grade_label.clear()
            self.advice_label.setText("Проверьте круг и раздвиньте точки по краям грудки.")
            return
        measurement = self._measurement
        self.width_label.setText(f"Ширина грудки: {measurement.scutum_width_mm:.2f} мм")
        self.scale_label.setText(f"Масштаб: {measurement.px_per_mm:.2f} px/мм (пикселей на мм)")
        self.grade_label.setText(measurement.quality_label_ru)
        self.advice_label.setText(measurement.advice_ru)

    def get_measurement(self) -> Optional[ScutumMeasurement]:
        return self._measurement if self._has_valid_measurement else None

    def accept(self):
        self._recompute()
        if self.get_measurement() is None:
            self.status_label.setText("Сначала откройте фото и задайте круг и границы грудки.")
            return
        self._save_preferences()
        self.measurement_accepted.emit(self._measurement.to_dict())
        super().accept()
