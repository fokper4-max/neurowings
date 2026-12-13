"""Сравнение отдельных проб в живом окне. Никаких изменений исходников."""
from hashlib import sha256
from unittest.mock import Mock, patch

from openpyxl import load_workbook
from PyQt5.QtCore import QTimer
from test_v300_ui_smoke import QMessageBox, QTest, Qt, UiSmokeCase
from test_sample_stats import measured


class FamilySamplesTest(UiSmokeCase):
    def test_three_measures_on_screen_and_in_excel(self):
        window = self._window()
        wings = [measured() for _ in range(19)] + [measured(1.84, -2) for _ in range(4)]
        analysis = window.analysis_widget
        analysis.update_statistics(wings, target_breed="Caucasica")
        self.assertIn("4 из 23", analysis.lbl_verdict_breed.text())
        self.assertIn("7.0-37.1%", analysis.lbl_verdict_breed.text())
        view = window.interpretation_widget
        view.update_data(wings, target_breed="Caucasica")
        text = view.text_edit.toPlainText()
        self.assertIn("7.0-37.1%", text)
        self.assertIn("Перекрытие", text)
        self.assertNotIn("Вероятность соответствия породе", text)
        output = self.home / "analysis.xlsx"
        analysis._do_export(output)
        book = load_workbook(output)
        try:
            rows = list(book["Эталоны"].values)
            row = next(r for r in rows if r[0] == "Caucasica")
            self.assertEqual(row[2:4], (4, 23))
            self.assertAlmostEqual(row[4], 4 / 23)
            self.assertAlmostEqual(row[5], .06979, places=4)
            self.assertAlmostEqual(row[6], .37138, places=4)
            self.assertAlmostEqual(row[7], analysis.last_result.breed_match_pct / 100)
        finally:
            book.close()
        analysis.update_statistics([], target_breed="Caucasica")
        self.assertTrue(analysis.verdict_banner.isHidden())

    def test_checked_samples_comparison_and_restart(self):
        window = self._window()
        tps = self._open_sample(window, 3)
        files = list(tps.parent.glob('*.tps')) + list(tps.parent.glob('*.jpg'))
        before = [sha256(f.read_bytes()).digest() for f in files]
        images = list(window.images.values())
        images[1].wings[0].is_enabled = False
        images[0].queen_number = "Q11"
        images[1].queen_number = "Q11"
        images[2].queen_number = "Q12"
        for i in range(3):
            window.file_list.item(i).setCheckState(Qt.Checked)
        finished = []

        def interact():
            dialog = self.app.activeModalWidget()
            try:
                self.assertEqual(dialog.table.rowCount(), 3)
                self.assertIn("из 1", dialog.table.item(1, 2).text())
                self.assertIn("мат", dialog.warning.text().lower())
                self.assertEqual(dialog.table.item(2, 6).text(), "-")
                QTest.keyClick(dialog.breed, Qt.Key_End)
                self.assertEqual(dialog.breed.currentIndex(), dialog.breed.count()-1)
                QTest.keyClick(dialog.reference, Qt.Key_Down)
                self.assertEqual(dialog.reference.currentIndex(), 1)
                self.assertEqual(dialog.table.item(1, 6).text(), "База")
                self.assertIn("п.", dialog.table.item(0, 6).text())
                finished.append(True)
            finally:
                if dialog:
                    QTest.mouseClick(dialog.close_button, Qt.LeftButton)

        action = self._action(window, "Сравнить пробы одной семьи")
        QTimer.singleShot(0, interact)
        action.trigger()
        self.assertEqual(finished, [True], str(self.qt_errors))
        self.assertFalse(images[1].wings[0].is_enabled)
        self.assertEqual(images[1].queen_number, "Q11")
        self._close(window)
        self.assertEqual(self._window().current_folder, tps.parent)
        self.assertEqual(before, [sha256(f.read_bytes()).digest() for f in files])

    def test_block_incomplete_selection_workers_and_drones(self):
        window = self._window()
        action = self._action(window, "Сравнить пробы одной семьи")
        with patch.object(QMessageBox, 'information') as info:
            action.trigger()
            info.assert_called_once()
        self._open_sample(window, 2)
        window.file_list.item(0).setCheckState(Qt.Checked)
        window.file_list.item(1).setCheckState(Qt.Checked)
        with patch.object(window, 'worker', Mock(isRunning=lambda: True), create=True), patch.object(QMessageBox, 'warning') as msg:
            action.trigger()
            msg.assert_called_once()
        list(window.images.values())[1].caste = 'drone'
        with patch.object(QMessageBox, 'information') as info:
            action.trigger()
            info.assert_called_once()
