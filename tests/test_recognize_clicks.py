"""Живые клики по кнопкам. Подменяем только запуск тяжёлых моделей и ответы в диалогах."""

from hashlib import sha256
from unittest.mock import patch

from test_v300_ui_smoke import (
    QApplication, QEvent, QFileDialog, QMessageBox, QMouseEvent, QPoint, QTest, Qt, UiSmokeCase,
)
from PyQt5.QtCore import QPointF

from neurowings.core.data_models import Wing, WingPoint
from neurowings.workers.processing import ProcessingWorker


class RecognitionClickTests(UiSmokeCase):
    def setUp(self):
        super().setUp()
        self.window = self._window()
        self.tps = self._open_sample(self.window)
        self.image = self.window.current_image
        self.original = self._hashes()
        self.window.model_det = self.window.model_pose = object()
        launch = patch.object(ProcessingWorker, "start")
        self.launch = launch.start()
        self.addCleanup(launch.stop)
        self.button = self.window.btn_reprocess_fresh
        self.assertTrue(self.button.isVisible())
        self.base = self.image.wings[0].get_active_points()

    def _hashes(self):
        return [sha256(p.read_bytes()).digest() for p in (self.image.path, self.tps)]

    def _click(self):
        QTest.mouseClick(self.button, Qt.LeftButton)
        self.app.processEvents()

    def _done(self, offset):
        result = Wing(points=[WingPoint(x + offset, y) for x, y in self.base])
        self.window.worker.finished.emit({str(self.image.path): [result]})
        self.app.processEvents()
        return result

    def _move(self):
        point = self.image.wings[0].points[0]
        self.window.view.point_moved.emit(0, 0, point.x + 17, point.y)
        self.assertTrue(self.image.is_modified)
        return self.image.wings[0].get_active_points()

    def test_selecting_a_point_is_not_an_edit_but_a_drag_is(self):
        view = self.window.view
        view.resetTransform()
        view.scale(2, 2)
        view.centerOn(*self.base[0])
        self.app.processEvents()
        pt = view.mapFromScene(QPointF(*self.base[0])) + QPoint(2, 0)
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=pt)
        self.assertEqual(self.window.selected_wing_idx, 0)
        self.assertFalse(self.image.is_modified)
        self.assertFalse(self.window._undo_stack)
        end = pt + QPoint(30, 12)
        QTest.mousePress(view.viewport(), Qt.LeftButton, pos=pt)
        QApplication.sendEvent(view.viewport(), QMouseEvent(
            QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
        ))
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)
        changed = self.image.wings[0].get_active_points()
        self.assertNotEqual(changed, self.base)
        self.assertTrue(self.image.is_modified)
        self._action(self.window, "Отменить изменение").trigger()
        self.assertEqual(self.image.wings[0].get_active_points(), self.base)
        self._action(self.window, "Повторить изменение").trigger()
        self.assertEqual(self.image.wings[0].get_active_points(), changed)
        self.assertEqual(self._hashes(), self.original)

    def test_one_click_shows_real_progress_and_blocks_reentry_until_error_or_result(self):
        self._click()
        self.launch.assert_called_once()
        worker = self.window.worker
        self.assertTrue(worker.fresh_recognition)
        self.assertEqual(worker.image_paths, [self.image.path])
        self.assertFalse(self.button.isEnabled())
        self.assertTrue(self.window.progress_bar.isVisible())
        self.assertIn("Распозна", self.button.text())
        worker.progress.emit(1, 1, "Обработка")
        self.assertEqual(self.window.progress_bar.maximum(), 0)
        self._click()
        self.window._on_space_shortcut()
        self.launch.assert_called_once()
        with patch.object(QMessageBox, "critical") as error:
            worker.error.emit("Сбой распознавания")
            error.assert_called_once()
        self.assertTrue(self.button.isEnabled())
        self.assertFalse(self.window.progress_bar.isVisible())
        self.assertEqual(len(self.image.wings), 2)
        self._click()
        self._done(5)
        self.assertTrue(self.button.isEnabled())
        self.assertEqual(self._hashes(), self.original)

    def test_three_separate_runs_show_new_points_without_claiming_manual_edits(self):
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
            for offset in range(1, 4):
                self._click()
                self.assertEqual(self.launch.call_count, offset)
                result = self._done(offset)
                ask.assert_not_called()
                self.assertEqual(self.image.wings[0].get_active_points(), result.get_active_points())
                self.assertEqual(self._hashes(), self.original)
        self.assertTrue(self.image.is_modified)  # Предложить сохранить перед закрытием.
        self.assertIn("только в окне", self.window.lbl_tps_source_banner.text().lower())
        self.assertIn(self.tps.name, self.window.lbl_tps_source_banner.text())

    def test_real_edit_requires_consent_before_start_and_later_edits_survive(self):
        self._click()
        self._done(3)
        edited = self._move()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
            self._click()
            ask.assert_called_once()
            self.assertIn("фото", ask.call_args.args[2].lower())
            self.assertIn(".tps", ask.call_args.args[2].lower())
            self.launch.assert_called_once()
            self.assertEqual(self.image.wings[0].get_active_points(), edited)
            ask.return_value = QMessageBox.Yes
            self._click()
            self._done(4)
            self.assertEqual(ask.call_count, 2)
            self.assertNotEqual(self.image.wings[0].get_active_points(), edited)
            self._click()
            late_edit = self._move()
            ask.return_value = QMessageBox.No
            self._done(7)
            self.assertEqual(ask.call_count, 3)
            self.assertEqual(self.image.wings[0].get_active_points(), late_edit)
        self.assertEqual(self._hashes(), self.original)

    def test_toolbar_does_not_ask_for_same_edit_twice(self):
        self._move()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as ask:
            self._action(self.window, "⚡ Обработать").trigger()
            self.launch.assert_called_once()
            self._done(6)
            ask.assert_called_once()
            self.assertIn("несохран", ask.call_args.args[2].lower())
        self.assertEqual(self._hashes(), self.original)

    def test_save_shows_actual_copy_name(self):
        self._click()
        self._done(10)
        target = self.home / "Проверка точек.tps"
        with patch("neurowings.ui.main_window.QMessageBox") as boxes, \
                patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
            copy_button = object()
            boxes.return_value.addButton.side_effect = [copy_button, object(), object()]
            boxes.return_value.clickedButton.return_value = copy_button
            self._action(self.window, "Сохранить TPS").trigger()
            boxes.critical.assert_not_called()
        self.assertTrue(target.is_file())
        self.assertIn(target.name, self.window.statusBar().currentMessage())
        self.assertEqual(self._hashes(), self.original)
