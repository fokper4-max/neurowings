"""Проверка явного выбора и подтверждения разметки в настоящем окне Qt."""
from contextlib import closing
import hashlib
import sqlite3
from unittest.mock import Mock, patch

from test_v300_ui_smoke import QMessageBox, QTest, Qt, UiSmokeCase
from PyQt5.QtCore import QTimer

from neurowings.ui.correction_dialog import CorrectionDialog


class CorrectionDialogTests(UiSmokeCase):
    def run_dialog(self, window, actions):
        seen = []

        def use_dialog():
            dialog = self.app.activeModalWidget()
            if dialog is None:
                return
            try:
                self.assertIsInstance(dialog, CorrectionDialog)
                actions(dialog)
                seen.append(True)
            finally:
                if isinstance(dialog, CorrectionDialog) and dialog.job is None:
                    dialog.reject()

        QTimer.singleShot(0, use_dialog)
        with patch.object(QMessageBox, "information") as info:
            self._action(window, "Сохранить проверенные точки").trigger()
        self.assertEqual(seen, [True], str(self.qt_errors))
        return info

    def test_review_checked_and_current_with_confirmation_and_cold_restart(self):
        window = self._window()
        tps = self._open_sample(window, 2)
        key = list(window.images)[1]
        window.images[key].wings[0].is_enabled = False
        files = [img.path for img in window.images.values()]
        files += [p.with_suffix(".tps") for p in files]
        before = [hashlib.sha256(p.read_bytes()).digest() for p in files]
        db = self.home / ".neurowings" / "corrections.sqlite3"
        window.file_list.item(1).setCheckState(Qt.Checked)

        def cancel(dialog):
            self.assertEqual(dialog.scope.currentData(), "checked")
            self.assertFalse(dialog.save_button.isEnabled())
            QTest.mouseClick(dialog.confirm, Qt.LeftButton)
            self.assertFalse(dialog.save_button.isEnabled())
            QTest.keyClicks(dialog.group, "P3-S7")
            self.assertFalse(dialog.confirm.isChecked())
            QTest.mouseClick(dialog.cancel_button, Qt.LeftButton)

        self.run_dialog(window, cancel).assert_not_called()
        self.assertFalse(db.exists())

        def checked(dialog):
            QTest.keyClicks(dialog.group, "P3-S7")
            QTest.keyClick(dialog.caste, Qt.Key_End)
            self.assertEqual(dialog.caste.currentData(), "drone")
            QTest.mouseClick(dialog.confirm, Qt.LeftButton)
            self.assertTrue(dialog.save_button.isEnabled())
            QTest.mouseClick(dialog.save_button, Qt.LeftButton)

        info = self.run_dialog(window, checked)
        self.assertIn("Добавлено крыльев: 1", info.call_args.args[2])
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(conn.execute("SELECT wing_number FROM corrections").fetchall(), [(2,)])
            self.assertEqual(conn.execute("SELECT group_code,caste FROM scans").fetchall(), [("P3-S7", "drone")])

        def current(dialog):
            QTest.keyClicks(dialog.group, "P3-S7")
            QTest.keyClick(dialog.caste, Qt.Key_End)
            QTest.mouseClick(dialog.confirm, Qt.LeftButton)
            QTest.keyClick(dialog.scope, Qt.Key_End)
            self.assertEqual(dialog.scope.currentData(), "current")
            self.assertFalse(dialog.save_button.isEnabled())
            QTest.mouseClick(dialog.confirm, Qt.LeftButton)
            QTest.mouseClick(dialog.save_button, Qt.LeftButton)

        # Два снимка в учебной папке побайтно одинаковы. Одно крыло уже записано.
        info = self.run_dialog(window, current)
        self.assertIn("Повторов: 1", info.call_args.args[2])
        self._close(window)
        self.assertEqual(self._window().current_folder, tps.parent)
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).digest() for p in files])
        with closing(sqlite3.connect(db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM corrections").fetchone()[0], 2)

    def test_blocks_during_processing_and_when_empty(self):
        window = self._window()
        action = self._action(window, "Сохранить проверенные точки")
        with patch.object(QMessageBox, "information") as info:
            action.trigger()
            info.assert_called_once()
        self._open_sample(window)
        running = Mock()
        running.isRunning.return_value = True
        for attr in ("worker", "split_worker"):
            with patch.object(window, attr, running, create=True), patch.object(QMessageBox, "warning") as warning:
                action.trigger()
                warning.assert_called_once()
        self.assertFalse((self.home / ".neurowings" / "corrections.sqlite3").exists())
