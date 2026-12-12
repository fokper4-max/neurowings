"""Проверка прав на запись новой разметки через команды окна."""

from unittest.mock import Mock, patch

from test_v300_ui_smoke import UiSmokeCase

from neurowings.core.licensing import LicenseManager
from neurowings.workers.split import SplitWorker


class DerivedTpsLicenseTests(UiSmokeCase):
    def setUp(self):
        super().setUp()
        self.window = self._window()
        self.source, _ = self._open_scan19(self.window, owned=False)
        self.scan = self.window.current_image.path
        self.original = self.source.read_bytes()
        self.original_scan = self.scan.read_bytes()
        self.assertEqual(self.window.current_image.landmark_mode, 19)

    def _assert_originals_intact(self):
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertEqual(self.scan.read_bytes(), self.original_scan)
        self.assertFalse(self.source.with_suffix(".nw.json").exists())

    def _request_split(self):
        window = self.window
        window.act_mode_split.trigger()
        window._on_split_region_created(0, 0, window.current_image.width, window.current_image.height)
        window.chk_split_auto_process.setChecked(False)
        window.btn_split_apply.click()

    def _choose_mirror_copy(self, dialog):
        copy_button = Mock()
        dialog.addButton.side_effect = [copy_button, Mock(), Mock()]
        dialog.clickedButton.return_value = copy_button

    def test_free_split_stops_before_creating_images(self):
        with patch.object(SplitWorker, "start", autospec=True) as start:
            self._request_split()
        start.assert_not_called()
        self.assertIn("Lab", self.window.statusBar().currentMessage())
        self.assertFalse(list(self.scan.parent.glob(self.scan.stem + "_*")))
        self._assert_originals_intact()

    def test_split_rechecks_lab_after_worker_starts(self):
        self._activate_lab()
        with patch.object(SplitWorker, "start", autospec=True) as start:
            self._request_split()
        worker = self.window.split_worker
        start.assert_called_once()
        LicenseManager().clear_key()
        worker.run()
        child, = self.scan.parent.glob(self.scan.stem + "_*.png")
        self.assertFalse(child.with_suffix(".tps").exists())
        self.assertFalse(child.with_suffix(".nw.json").exists())
        self.assertIn("Lab", self.window.statusBar().currentMessage())
        self._assert_originals_intact()

    def test_free_mirror_copy_stops_before_choice(self):
        with patch("neurowings.ui.main_window.QMessageBox") as boxes:
            self._action(self.window, "Отразить скан по горизонтали").trigger()
        boxes.assert_not_called()
        self.assertIn("Lab", self.window.statusBar().currentMessage())
        self.assertFalse(list(self.scan.parent.glob("*_mirror*")))
        self._assert_originals_intact()

    def test_mirror_copy_rechecks_lab_after_choice(self):
        self._activate_lab()
        with patch("neurowings.ui.main_window.QMessageBox") as boxes:
            dialog = boxes.return_value
            self._choose_mirror_copy(dialog)
            dialog.exec_.side_effect = LicenseManager().clear_key
            self._action(self.window, "Отразить скан по горизонтали").trigger()
            dialog.exec_.assert_called_once()
        self.assertFalse(list(self.scan.parent.glob("*_mirror*")))
        self.assertIn("Lab", self.window.statusBar().currentMessage())
        self._assert_originals_intact()

    def test_lab_mirror_copy_writes_new_tps19(self):
        from neurowings.core.landmarks19 import load_tps19

        self._activate_lab()
        with patch("neurowings.ui.main_window.QMessageBox") as boxes:
            self._choose_mirror_copy(boxes.return_value)
            self._action(self.window, "Отразить скан по горизонтали").trigger()
        copy = self.window.current_image
        self.assertNotEqual(copy.path, self.scan)
        self.assertTrue(copy.is_mirrored)
        self.assertEqual(len(load_tps19(copy.path.with_suffix(".tps"))[0]["points_19"]), 19)
        self._assert_originals_intact()
