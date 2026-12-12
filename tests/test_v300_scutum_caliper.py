"""Автопоиск метки, безопасное чтение фото и живые действия в диалоге."""

import hashlib
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from neurowings.core.scutum_caliper import (
    OPALITH_DEFAULT_MM, OPALITH_YEAR_COLORS, analyze_queen_photo,
    compute_scutum_measurement, detect_opalith_disc, estimate_scutum_span,
)

from PyQt5.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PyQt5.QtGui import QMouseEvent, QWheelEvent
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QApplication, QDialog

from neurowings.ui.scutum_dialog import ScutumCaliperDialog


def queen_photo(color="yellow"):
    """40 пикселей на мм: метка 80 пикселей, грудка 180 пикселей."""
    image = np.full((360, 480, 3), (150, 175, 195), dtype=np.uint8)
    cv2.ellipse(image, (240, 180), (90, 125), 0, 0, 360, (30, 35, 40), -1)
    colors = {"yellow": (0, 240, 250), "red": (15, 15, 245),
              "blue": (245, 100, 15), "green": (30, 215, 30),
              "white": (245, 245, 245)}
    cv2.circle(image, (240, 180), 40, colors[color], -1)
    return image


class TestScutumCaliperCore(unittest.TestCase):
    def test_defaults_and_five_year_cycle(self):
        self.assertEqual(OPALITH_DEFAULT_MM, 2.0)
        self.assertEqual(list(OPALITH_YEAR_COLORS), ["white", "yellow", "red", "green", "blue"])
        for code, endings in (("white", (1, 6)), ("yellow", (2, 7)),
                              ("red", (3, 8)), ("green", (4, 9)), ("blue", (5, 0))):
            for ending in endings:
                self.assertIn(str(ending), OPALITH_YEAR_COLORS[code])

    def test_detect_all_colors_and_measure(self):
        for color in OPALITH_YEAR_COLORS:
            with self.subTest(color=color):
                image = queen_photo(color)
                original = image.copy()
                for expected in (None, color):
                    detection = detect_opalith_disc(image, expected)
                    self.assertIsNotNone(detection)
                    self.assertEqual(detection.color_code, color)
                    self.assertLess(math.hypot(detection.center_x - 240,
                                               detection.center_y - 180), 2)
                    self.assertLess(abs(detection.radius_px - 40) / 40, 0.05)
                    self.assertGreater(detection.confidence, 0)
                    measurement = compute_scutum_measurement(
                        (150, 180), (330, 180), detection.radius_px,
                        queen_number="М-12", opalith_color=color, auto_detected=True)
                    self.assertAlmostEqual(measurement.scutum_width_mm, 4.50, delta=0.05)
                    self.assertEqual(measurement.quality_grade, "good")
                    self.assertEqual(measurement.to_dict()["queen_number"], "М-12")
                np.testing.assert_array_equal(image, original)

    def test_red_hue_wraparound(self):
        image = queen_photo("red")
        high_red = cv2.cvtColor(np.uint8([[[178, 240, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.circle(image, (240, 180), 40, tuple(map(int, high_red)), -1)
        self.assertIsNotNone(detect_opalith_disc(image, "red"))

    def test_span_and_photo_pipeline(self):
        for color in ("yellow", "red", "blue"):
            with self.subTest(color=color):
                image = queen_photo(color)
                left, right = estimate_scutum_span(image, (240, 180), 40)
                self.assertAlmostEqual(left[0], 150, delta=4)
                self.assertAlmostEqual(right[0], 330, delta=4)
                result = analyze_queen_photo(image, expected_color=color, queen_number="17")
                self.assertTrue(result.auto_detected)
                self.assertEqual(result.queen_number, "17")
                self.assertEqual(result.quality_grade, "good")
                self.assertAlmostEqual(result.scutum_width_mm, 4.5, delta=0.12)

    def test_fallback_on_uniform_or_dark_background(self):
        for value in (15, 170):
            image = np.full((360, 480, 3), value, dtype=np.uint8)
            left, right = estimate_scutum_span(image, (240, 180), 40)
            self.assertEqual(left, (156.0, 180.0))
            self.assertEqual(right, (324.0, 180.0))
        left, right = estimate_scutum_span(image, (5, 5), 40)
        self.assertEqual(left[0], 0)
        self.assertLess(right[0], image.shape[1])

    def test_grade_boundaries(self):
        for width, grade in ((3.99, "small"), (4.0, "borderline"),
                             (4.29, "borderline"), (4.30, "good"),
                             (4.59, "good"), (4.60, "elite"), (5.2, "elite")):
            with self.subTest(width=width):
                result = compute_scutum_measurement((0, 0), (width * 40, 0), 40)
                self.assertAlmostEqual(result.scutum_width_mm, width)
                self.assertEqual(result.quality_grade, grade)
                self.assertTrue(result.quality_label_ru)
                self.assertIn("фото", result.advice_ru)

    def test_distance_and_nondefault_calibration(self):
        result = compute_scutum_measurement((0, 0), (30, 40), 20, 1)
        self.assertEqual(result.scutum_width_px, 50)
        self.assertEqual(result.px_per_mm, 40)
        self.assertEqual(result.scutum_width_mm, 1.25)

    def test_invalid_calibration_and_points(self):
        for radius in (0, 1, -4, float("nan"), float("inf")):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                compute_scutum_measurement((0, 0), (180, 0), radius)
        for diameter in (0, 0.2, -1, float("nan"), float("inf")):
            with self.subTest(diameter=diameter), self.assertRaises(ValueError):
                compute_scutum_measurement((0, 0), (180, 0), 40, diameter)
        for left, right in (((0, 0), (0, 0)), ((float("nan"), 0), (180, 0)),
                            ((0, 0, 0), (180, 0))):
            with self.assertRaises(ValueError):
                compute_scutum_measurement(left, right, 40)

    def test_no_detection_and_invalid_photo(self):
        self.assertIsNone(detect_opalith_disc(np.zeros((100, 100, 3), np.uint8)))
        self.assertIsNone(detect_opalith_disc(queen_photo("yellow"), "red"))
        self.assertIsNone(analyze_queen_photo(np.zeros((10, 10), np.uint8)))
        self.assertIsNone(analyze_queen_photo("/no-such-photo/матка.png"))
        with self.assertRaises(ValueError):
            detect_opalith_disc(queen_photo(), "purple")
        # Прямоугольник не должен выдаваться за круглую метку.
        image = np.zeros((360, 480, 3), np.uint8)
        cv2.rectangle(image, (100, 130), (290, 155), (0, 255, 255), -1)
        self.assertIsNone(detect_opalith_disc(image))

    def test_unicode_path_read_does_not_change_photo_or_tps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Матка 12.png"
            cv2.imencode(".png", queen_photo())[1].tofile(path)
            fixture = Path(__file__).parent / "fixtures" / "tpsdig2_manual_sample.tps"
            sidecar = path.with_suffix(".tps")
            sidecar.write_bytes(fixture.read_bytes())
            before = [hashlib.sha256(p.read_bytes()).digest() for p in (path, sidecar)]
            self.assertIsNotNone(analyze_queen_photo(path))
            self.assertEqual(before, [hashlib.sha256(p.read_bytes()).digest() for p in (path, sidecar)])
            self.assertEqual(len(list(Path(folder).iterdir())), 2)


class TestScutumCaliperDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.settings_path = str(Path(self.sandbox.name) / "caliper.ini")
        self.dialog = self.new_dialog()

    def new_dialog(self):
        dialog = ScutumCaliperDialog(settings=QSettings(self.settings_path, QSettings.IniFormat))
        self.addCleanup(dialog.close)
        return dialog

    def show_photo(self):
        self.dialog.show()
        self.app.processEvents()
        self.assertTrue(self.dialog.load_image(queen_photo()))
        self.assertTrue(self.dialog.run_auto_detect())
        self.app.processEvents()
        return self.dialog.canvas

    def drag(self, canvas, start, end):
        start_widget = canvas.image_to_widget(start).toPoint()
        end_widget = canvas.image_to_widget(end)
        QTest.mousePress(canvas, Qt.LeftButton, pos=start_widget)
        move = QMouseEvent(QEvent.MouseMove, end_widget, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(canvas, move)
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=end_widget.toPoint())
        self.app.processEvents()

    def test_array_auto_measurement_and_accept_signal(self):
        self.show_photo()
        result = self.dialog.get_measurement()
        self.assertIsNotNone(result)
        self.assertTrue(result.auto_detected)
        self.assertEqual(result.opalith_color, "yellow")
        self.assertAlmostEqual(result.scutum_width_mm, 4.5, delta=0.12)
        self.dialog.queen_number_edit.setText("М-9")
        spy = QSignalSpy(self.dialog.measurement_accepted)
        self.dialog.accept()
        self.assertEqual(len(spy), 1)
        self.assertEqual(spy[0][0]["queen_number"], "М-9")
        self.assertEqual(self.dialog.result(), QDialog.Accepted)

    def test_drag_both_points_center_and_radius(self):
        canvas = self.show_photo()
        before = self.dialog.get_measurement().scutum_width_mm
        self.drag(canvas, canvas.left_point, (140, 180))
        self.assertGreater(self.dialog.get_measurement().scutum_width_mm, before)
        self.assertFalse(self.dialog.get_measurement().auto_detected)
        self.drag(canvas, canvas.right_point, (340, 180))
        self.assertAlmostEqual(self.dialog.get_measurement().scutum_width_mm, 5, delta=0.06)
        self.drag(canvas, canvas.opalith_center, (250, 185))
        self.assertAlmostEqual(canvas.opalith_center[0], 250, delta=1)
        self.assertAlmostEqual(canvas.opalith_center[1], 185, delta=1)
        cx, cy = canvas.opalith_center
        self.drag(canvas, (cx + canvas.opalith_radius_px, cy), (cx + 50, cy))
        self.assertAlmostEqual(canvas.opalith_radius_px, 50, delta=1)
        self.assertAlmostEqual(self.dialog.get_measurement().scutum_width_mm, 4, delta=0.06)
        self.assertIn("мм", self.dialog.width_label.text())

    def test_spinboxes_color_number_wheel_and_save_button(self):
        canvas = self.show_photo()
        before = self.dialog.get_measurement().scutum_width_mm
        self.dialog.diameter_spin.setValue(1)
        self.assertAlmostEqual(self.dialog.get_measurement().scutum_width_mm, before / 2)
        self.dialog.radius_spin.setValue(50)
        self.assertEqual(canvas.opalith_radius_px, 50)
        self.dialog.color_combo.setCurrentIndex(self.dialog.color_combo.findData("blue"))
        self.assertEqual(self.dialog.get_measurement().opalith_color, "blue")
        self.dialog.queen_number_edit.setText("33")
        self.assertEqual(self.dialog.get_measurement().queen_number, "33")
        wheel = QWheelEvent(QPointF(200, 200), QPointF(200, 200), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(canvas, wheel)
        self.assertAlmostEqual(canvas.opalith_radius_px, 52.5)
        self.assertAlmostEqual(self.dialog.radius_spin.value(), 52.5)
        spy = QSignalSpy(self.dialog.measurement_accepted)
        QTest.mouseClick(self.dialog.save_button, Qt.LeftButton)
        self.assertEqual(len(spy), 1)

    def test_programmatic_errors_no_modal_windows(self):
        spy = QSignalSpy(self.dialog.measurement_accepted)
        self.assertFalse(self.dialog.run_auto_detect())
        self.dialog.accept()
        self.assertEqual(len(spy), 0)
        self.assertFalse(self.dialog.load_image("/no-such-photo.png"))
        self.assertFalse(self.dialog.load_image(np.zeros((10, 10))))
        self.assertIsNone(self.dialog.get_measurement())
        self.assertTrue(self.dialog.load_image(np.full((360, 480, 3), 15, np.uint8)))
        self.assertFalse(self.dialog.run_auto_detect())
        self.assertIn("вручную", self.dialog.status_label.text())
        self.assertIsNone(self.dialog.get_measurement())
        self.assertFalse(self.dialog.save_button.isEnabled())
        self.dialog.accept()
        self.assertEqual(len(spy), 0)

    def test_photo_picker_and_cold_restart_preserve_preferences_and_originals(self):
        path = Path(self.sandbox.name) / "Матка.png"
        cv2.imencode(".png", queen_photo())[1].tofile(path)
        sidecar = path.with_suffix(".tps")
        fixture = Path(__file__).parent / "fixtures" / "tpsdig2_manual_sample.tps"
        sidecar.write_bytes(fixture.read_bytes())
        before = [hashlib.sha256(p.read_bytes()).digest() for p in (path, sidecar)]
        self.dialog.show()
        self.app.processEvents()
        with patch("neurowings.ui.scutum_dialog.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            QTest.mouseClick(self.dialog.open_button, Qt.LeftButton)
        QTest.mouseClick(self.dialog.auto_button, Qt.LeftButton)
        self.assertTrue(self.dialog.get_measurement().auto_detected)
        self.dialog.diameter_spin.setValue(2.35)
        self.dialog.color_combo.setCurrentIndex(self.dialog.color_combo.findData("yellow"))
        QTest.mouseClick(self.dialog.close_button, Qt.LeftButton)
        restored = self.new_dialog()
        self.assertEqual(Path(restored.current_folder).resolve(), Path(self.sandbox.name).resolve())
        self.assertAlmostEqual(restored.diameter_spin.value(), 2.35)
        self.assertEqual(restored.color_combo.currentData(), "yellow")
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).digest() for p in (path, sidecar)])

    def test_compact_layout_and_aspect_ratio(self):
        canvas = self.show_photo()
        self.assertLessEqual(self.dialog.width(), 1366)
        self.assertLessEqual(self.dialog.height(), 700)
        self.assertLessEqual(self.dialog.minimumSizeHint().height(), 700)
        self.assertLessEqual(self.dialog.minimumSizeHint().width(), 1366)
        rect = canvas.image_rect()
        self.assertAlmostEqual(rect.width() / rect.height(), 480 / 360)
        original_point = (75, 210)
        mapped = canvas.widget_to_image(canvas.image_to_widget(original_point))
        np.testing.assert_allclose(mapped, original_point)
        # Рисование всех элементов тоже проходит в живом окне offscreen.
        self.assertFalse(self.dialog.grab().isNull())


class TestScutumSourcePolicy(unittest.TestCase):
    def test_no_long_or_medium_dashes(self):
        root = Path(__file__).resolve().parents[1]
        for relative in ("neurowings/core/scutum_caliper.py", "neurowings/ui/scutum_dialog.py",
                         "tests/test_v300_scutum_caliper.py"):
            text = (root / relative).read_text(encoding="utf-8")
            with self.subTest(file=relative):
                self.assertNotIn(chr(0x2014), text)
                self.assertNotIn(chr(0x2013), text)


if __name__ == "__main__":
    unittest.main()
