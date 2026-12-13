"""Повторный поиск на копиях снимков, форматы и малые экраны."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin
from test_v300_ui_smoke import UiSmokeCase, QFileDialog, QScrollArea, QMessageBox
from neurowings.core.data_models import Wing, WingPoint, BBox
from neurowings.core.landmarks19 import load_drawwing_dw


def embedded_photo(path, raw=None):
    row = raw or ' '.join(f'{i + 1} {i * i % 31}' for i in range(19))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("IdentiFly", f"landmarks:{row};resolution:94488.000000;")
    Image.new("RGB", (100, 50)).save(path, pnginfo=meta)


class ScanUiTests(UiSmokeCase):
    def test_eco_restart(self):
        first = self._window()
        tps = self._open_sample(first)
        before = hashlib.sha256(tps.read_bytes()).digest()
        first.combo_power_mode.setCurrentIndex(first.combo_power_mode.findData("eco"))
        self._close(first)
        second = self._window()
        self.assertEqual(second.current_folder, tps.parent)
        self.assertEqual(second.combo_power_mode.currentData(), "eco")
        self.assertEqual(second.compute_profile.mode, "eco")
        self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), before)

    def test_small_window_header(self):
        window = self._window()
        self._open_sample(window)
        window.resize(1024, 680)
        window.tab_widget.setCurrentWidget(window.analysis_widget)
        self.app.processEvents()
        area = window.analysis_widget.findChild(QScrollArea)
        self.assertEqual(area.horizontalScrollBar().maximum(), 0)
        self.assertTrue(window.analysis_widget.btn_breed_standards.isVisible())

    def test_combining_files_requires_confirmation(self):
        from neurowings.core.landmarks19 import save_identifly_csv
        self._activate_lab()
        window = self._window()
        src = self.home / 'крыло.dw.png'
        embedded_photo(src)
        rec, = load_drawwing_dw(src)
        table = self.home / "сборная.csv"
        save_identifly_csv([rec, dict(rec, image="второе.dw.png")], table)
        before = table.read_bytes()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(table), "")), \
                patch.object(QMessageBox, "question", side_effect=[QMessageBox.No, QMessageBox.Yes]):
            action = self._action(window, "Импорт 19 точек")
            action.trigger()
            self.assertIsNone(window.current_image)
            action.trigger()
            self.assertEqual(len(window.current_image.wings), 2)
        self.assertEqual(before, table.read_bytes())

    def test_recovered_image_visible_on_restart(self):
        window = self._window()
        path = self.home / "снимок.jpg"
        Image.new("RGB", (200, 80)).save(path)
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path)], "")):
            window._open_files()
        from neurowings.workers.scan_recovery import scan_with_retries
        image = np.eye(80, 200, dtype=np.uint8)
        frame = np.stack([image] * 3, axis=-1)
        wings = scan_with_retries(frame, lambda a: [] if a is frame else [FrameTests._wing()])
        window._on_finished({str(path): wings})
        angle = wings[0].analysis.DsA
        self.assertTrue(window.current_image.is_mirrored)
        self.assertIn("Проверьте", window.file_list.item(0).toolTip())
        self._close(window)
        restored = self._window()
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path)], "")):
            restored._open_files()
        self.assertTrue(restored.current_image.is_mirrored)
        self.assertAlmostEqual(restored.current_image.wings[0].analysis.DsA, angle)
        self.assertIn("Проверьте", restored.file_list.item(0).toolTip())

    def test_identifly_embedded_readonly(self):
        self._activate_lab()
        window = self._window()
        path = self.home / "крыло.dw.png"
        embedded_photo(path)
        before = path.read_bytes()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            window._import_19pt_action()
        self.app.processEvents()
        self.assertIsNotNone(window.current_image)
        self.assertEqual(window.current_image.landmark_mode, 19)
        self.assertEqual(window.current_image.wings[0].points_19[0].y, 50)
        rec, = load_drawwing_dw(path)
        self.assertEqual(rec["points_19"][1], (2, 49))
        self.assertAlmostEqual(rec["dpi"], 94488 * 0.0254)
        self.assertEqual(path.read_bytes(), before)
        embedded_photo(path, " ".join(["90 45"] * 18 + ["100 48"]))
        with self.assertRaises(ValueError):
            load_drawwing_dw(path)


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((80, 200, 3), dtype=np.uint8)
        self.img[20:30, 40:60] = 255

    @staticmethod
    def _wing(offset=0):
        pts = [(20, 10), (120, 25), (77, 27), (45, 17),
               (88, 34), (97, 43), (110, 49), (65, 58)]
        def points():
            return [WingPoint(x + offset, y + offset) for x, y in pts]
        return Wing(points=points(), points_yolo=points(), points_stage1=points(),
                    points_stage2=points(), bbox=BBox(1, 1, 160, 64))

    def test_mirrored_reanalysis_and_sources(self):
        from neurowings.workers.scan_recovery import scan_with_retries
        original = self._wing()
        original.analyze(80, 200)
        calls = []
        def detect(frame):
            calls.append(frame.shape)
            if len(calls) == 1:
                return []
            np.testing.assert_array_equal(frame, self.img[:, ::-1])
            return [self._wing()]
        wing, = scan_with_retries(self.img, detect)
        self.assertTrue(wing.is_mirrored)
        self.assertAlmostEqual(wing.analysis.DsA, original.analysis.DsA)
        for source in (wing.points, wing.points_yolo, wing.points_stage1, wing.points_stage2):
            self.assertEqual((source[0].x, source[0].y), (179, 10))
        self.assertEqual(wing.bbox, BBox(40, 1, 199, 64))
        self.assertEqual(len(calls), 2)

    def test_border_and_invalid_padding(self):
        from neurowings.workers.scan_recovery import scan_with_retries
        def detect(frame):
            return [] if frame.shape == self.img.shape else [self._wing(24)]
        wing, = scan_with_retries(self.img, detect)
        self.assertEqual(wing.get_active_points(), self._wing().get_active_points())
        self.assertEqual(wing.bbox, BBox(0, 0, 136, 40))
        self.assertFalse(wing.is_mirrored)
        self.assertEqual(scan_with_retries(self.img, lambda a: [] if a.shape == self.img.shape
                                           else [self._wing()]), [])

    def test_stop_blank_and_success_do_not_retry(self):
        from neurowings.workers.scan_recovery import scan_with_retries
        from unittest.mock import Mock
        success = Mock(return_value=[self._wing()])
        scan_with_retries(self.img, success)
        success.assert_called_once()
        blank = Mock(return_value=[])
        self.assertEqual(scan_with_retries(self.img * 0, blank), [])
        blank.assert_called_once()
        stop = Mock(return_value=[])
        self.assertEqual(scan_with_retries(self.img, stop, should_stop=lambda: True), [])
        stop.assert_not_called()
