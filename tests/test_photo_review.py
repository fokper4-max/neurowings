"""Сценарий папки со сканами, проектами с правками и графиком."""
from unittest.mock import patch
from test_v300_ui_smoke import UiSmokeCase, QTest, QFileDialog, Qt, Image
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QTableWidget

from neurowings.core.data_models import WingPoint


class PhotoReviewTests(UiSmokeCase):
    def test_folder_does_not_mix_export_with_wings(self):
        window = self._window()
        tps = self._open_sample(window)
        chart = tps.parent / "Семья_графики.png"
        Image.new("RGB", (200, 350)).save(chart)
        content = chart.read_bytes()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(tps.parent)):
            self._action(window, "Открыть папку со сканами").trigger()
        self.assertEqual(window.file_list.count(), 1)
        self.assertIn("график", window.statusBar().currentMessage().lower())
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(chart)], "")):
            window._open_files()
        self.assertEqual(window.current_image.path, chart)
        self.assertEqual(chart.read_bytes(), content)

    def test_review_opens_selected_photo_without_touching_edits(self):
        window = self._window()
        tps = self._open_sample(window, 2)
        second = list(window.images.values())[1]
        wing = second.wings[0]
        wing.points_stage2 = [WingPoint(x, y) for x, y in wing.get_active_points()]
        wing.points_stage2[0].x += 11
        wing.points_stage2[5].x += 5
        enabled = wing.get_active_points()
        path = second.path.with_suffix(".tps")
        before = (tps.read_bytes(), path.read_bytes())
        window.file_list.item(1).setCheckState(Qt.Checked)
        seen = []
        def inspect():
            modal = self.app.activeModalWidget()
            if modal is None:
                return
            try:
                table = modal.findChild(QTableWidget)
                seen.append((table.rowCount(), table.item(0, 0).text(), table.item(0, 4).text()))
                QTest.mouseClick(modal.open_photo, Qt.LeftButton)
            finally:
                modal.close()
        action = self._action(window, "Сравнить с авторазметкой")
        QTimer.singleShot(0, inspect)
        action.trigger()
        self.assertEqual(seen, [(1, second.path.name, "1")])
        self.assertIs(window.current_image, second)
        self.assertEqual(wing.get_active_points(), enabled)
        self.assertEqual(before, (tps.read_bytes(), path.read_bytes()))
