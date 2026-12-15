"""Защита разметки и фоновых задач в настоящем окне Qt."""

import hashlib
import json
from unittest.mock import Mock, patch

from test_v300_ui_smoke import Image, QFileDialog, QMessageBox, QTest, Qt, UiSmokeCase
from test_repeat_score import coordinates, wing_from
from PyQt5.QtCore import QEventLoop, QTimer
from PyQt5.QtGui import QCloseEvent

from neurowings.core import BBox, EditMode
from neurowings.core.aek_io import save_aek_from_image
from neurowings.core.image_split import SplitRegion
from neurowings.core.project_io import save_project
from neurowings.ui import correction_dialog
from neurowings.workers import ProcessingWorker
from neurowings.workers.split import SplitWorker


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


class MainWindowSafetyTests(UiSmokeCase):
    def _start(self, window):
        window.model_det = window.model_pose = object()
        with patch.object(ProcessingWorker, "start") as start:
            window.act_reprocess_fresh.trigger()
            start.assert_called_once()
        return window.worker

    def _fresh(self, window):
        worker = self._start(window)
        worker.finished.emit({str(window.current_image.path): [wing_from("stage2")]})

    def _owned(self, window):
        tps = self._open_sample(window)
        self.assertTrue(save_project(window.current_image, tps))
        window._load_file_paths([window.current_image.path])
        self.assertFalse(window.current_image.is_external_tps)
        return tps, tps.with_suffix(".nw.json")

    def test_space_only_on_markup_tab(self):
        window = self._window()
        with patch.object(window, "_process_smart") as process:
            for tab in (window.analysis_widget, window.graphs_widget, window.interpretation_widget):
                window.tab_widget.setCurrentWidget(tab)
                QTest.keyClick(window, Qt.Key_Space)
            process.assert_not_called()
            window.tab_widget.setCurrentIndex(0)
            QTest.keyClick(window, Qt.Key_Space)
            process.assert_called_once()

    def test_pending_after_thread_exit_blocks_files_editing_and_corrections(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        image.wings[0].bbox = BBox(10, 20, 200, 200)
        window.split_regions = [SplitRegion(10, 20, 200, 200)]
        worker = self._start(window)
        self.assertFalse(worker.isRunning())
        with patch.object(window, "_confirm_close", return_value=False) as confirm, \
                patch.object(window, "_check_scan_version", return_value=False) as check, \
                patch.object(QMessageBox, "question", return_value=QMessageBox.No) as question, \
                patch.object(ProcessingWorker, "recognize_wing_in_bbox", return_value=None) as infer, \
                patch.object(QMessageBox, "warning"), patch.object(SplitWorker, "start") as split:
            window._load_file_paths([])
            window._remove_files_from_list([str(image.path)])
            window._transform_current_image_orientation("cw90")
            window._on_bbox_created(1, 2, 300, 400)
            window._on_bbox_changed(0, 10, 10, 300, 400)
            window._on_bbox_recognize_requested(0)
            window._on_point_delete(0, 2)
            window._on_bbox_delete(0)
            self.assertFalse(window._save_tps(image))
            window._apply_split_regions()
            for call in (confirm, check, question, infer, split):
                with self.subTest(call=call._mock_name):
                    call.assert_not_called()
        self.assertTrue(correction_dialog._busy(window))
        self.assertFalse(image.is_modified)
        self.assertEqual(len(image.wings), 2)

    def test_running_thread_still_blocks_bbox_and_save(self):
        window = self._window()
        self._open_sample(window)
        with patch.object(window, "worker", Mock(isRunning=lambda: True), create=True), \
                patch.object(window, "_check_scan_version", return_value=False) as check:
            window.view.bbox_created.emit(10, 20, 150, 200)
            self.assertFalse(window._save_tps(window.current_image))
            check.assert_not_called()
            self.assertEqual(len(window.current_image.wings), 2)

    def test_partial_error_waits_for_nested_result_dialog(self):
        window = self._window()
        self._open_sample(window)
        worker = self._start(window)
        during_dialog = []

        def no_wings(*args):
            loop = QEventLoop()
            QTimer.singleShot(0, lambda: worker.error.emit("Ошибка второго скана"))
            QTimer.singleShot(0, loop.quit)
            loop.exec_()
            during_dialog.append((window._recognition_pending, window.act_process.isEnabled(),
                                  critical.call_count))

        with patch.object(QMessageBox, "critical") as critical, \
                patch.object(QMessageBox, "information", side_effect=no_wings):
            worker.finished.emit({str(window.current_image.path): []})
            self.app.processEvents()
            self.assertEqual(during_dialog, [(True, False, 0)])
            critical.assert_called_once_with(window, "Ошибка", "Ошибка второго скана")
            self.assertFalse(window._recognition_pending)
            self.assertTrue(window.act_process.isEnabled())

    def test_closing_ignores_queued_signals_and_folder_timer(self):
        window = self._window()
        window.current_folder = self.home
        with patch.object(window, "_closing", True), patch.object(window, "_load_file_paths") as load, \
                patch.object(window, "_apply_recognition_results") as apply, \
                patch.object(QMessageBox, "critical") as error, patch.object(QMessageBox, "warning") as warn:
            window.statusBar().showMessage("Закрытие")
            window._on_finished({})
            window._on_error("Сбой")
            window._on_recognition_progress(1, 2, "Скан")
            window._on_split_error("Сбой")
            window._on_split_finished([])
            window._load_folder()
            self.assertEqual(window.statusBar().currentMessage(), "Закрытие")
            for call in (load, apply, error, warn):
                call.assert_not_called()

    def test_split_waits_before_releasing_thread_on_both_paths(self):
        window = self._window()
        for slot, value in ((window._on_split_finished, []), (window._on_split_error, "Сбой")):
            with self.subTest(slot=slot.__name__), patch.object(QMessageBox, "warning"):
                worker = Mock()
                window.split_worker = worker
                retained = []
                worker.wait.side_effect = lambda: retained.append(window.split_worker) or True
                slot(value)
                self.assertEqual(retained, [worker])
                self.assertIsNone(window.split_worker)
                for signal in (worker.progress, worker.finished, worker.error):
                    signal.disconnect.assert_called_once()

    def test_close_does_not_release_a_running_worker_after_timeout(self):
        window = self._window()
        worker = Mock()
        worker.isRunning.return_value = True
        worker.wait.side_effect = lambda timeout=None: timeout is None
        event = QCloseEvent()
        with patch.object(window, "worker", worker, create=True), patch.object(QTimer, "singleShot"):
            window.closeEvent(event)
            worker.stop.assert_called_once()
            worker.wait.assert_called()
            self.assertFalse(event.isAccepted())
            self.assertIs(window.worker, worker)
            for signal in (worker.progress, worker.finished, worker.error):
                signal.disconnect.assert_called_once()

    def test_corrections_require_a_scan_and_wait_before_disposal(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        dialog = correction_dialog.CorrectionDialog(window, [str(image.path)], [])
        for width, height in ((0, 120), (120, 0)):
            with self.subTest(width=width, height=height):
                image.width, image.height = width, height
                dialog._refresh()
                self.assertFalse(dialog.confirm.isEnabled())
        with patch.object(correction_dialog, "CorrectionDialog") as create:
            instance = create.return_value
            instance.exec_.return_value = dialog.Rejected
            order = []
            instance.job.wait.side_effect = lambda: order.append("wait")
            instance.deleteLater.side_effect = lambda: order.append("delete")
            correction_dialog.save_reviewed_points(window)
            self.assertEqual(order, ["wait", "delete"])

    def test_fresh_without_tps_saves_result_and_clears_stale_selection(self):
        window = self._window()
        scan = self.home / "scan.png"
        Image.new("RGB", (900, 600)).save(scan)
        window._load_file_paths([scan])
        image = window.current_image
        image.tps_load_warning = "Старое предупреждение"
        window.selected_wing_idx = 5
        self._fresh(window)
        self.assertFalse(image.ignore_external_tps)
        self.assertFalse(image.is_modified)
        self.assertFalse(image.tps_load_warning)
        self.assertEqual(window.selected_wing_idx, -1)
        self.assertTrue(scan.with_suffix(".tps").is_file())
        window._load_file_paths([scan])
        self.assertEqual(window.current_image.wings[0].get_active_points(), coordinates(0))

    def test_fresh_keeps_owned_project_through_toggle_and_family_edits(self):
        window = self._window()
        tps, project = self._owned(window)
        before = digest(tps), digest(project)
        self._fresh(window)
        self.assertTrue(window.current_image.is_modified)
        self.assertTrue(window.current_image.ignore_external_tps)
        window.wings_table.item(0, 0).setCheckState(Qt.Unchecked)
        self.assertFalse(window.current_image.wings[0].is_enabled)
        window.analysis_widget.queen_number_changed.emit("Q23")
        window.analysis_widget.tergite_color_changed.emit("тёмный")
        self.assertEqual((digest(tps), digest(project)), before)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            window.btn_reload_tps.click()
        self.assertEqual(len(window.current_image.wings), 2)

    def test_imported_aek_keeps_owned_tps_until_explicit_save(self):
        window = self._window()
        tps, project = self._owned(window)
        image = window.current_image
        aek = self.home / "Метки.aek"
        save_aek_from_image(image, aek)
        before = digest(tps), digest(project), digest(aek)
        for attach in (False, True):
            with self.subTest(attach=attach):
                with patch.object(window, "_resolve_aek_image_path", return_value=None if attach else image.path):
                    self.assertTrue(window.import_aek_file(aek, attach_to_current=attach))
                self.assertTrue(image.ignore_external_tps)
                self.assertTrue(window.tps_source_banner.isVisible())
                point = image.wings[0].points[0]
                window.view.point_moved.emit(0, 0, point.x + 12, point.y)
                self.assertTrue(image.is_modified)
                self.assertEqual((digest(tps), digest(project), digest(aek)), before)
                window.analysis_widget.queen_number_changed.emit("A1")
                self.assertTrue(aek.with_name(aek.name + ".nw.json").exists())
                with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                    window._reload_from_tps()

    def test_save_to_main_tps_resets_measurement_and_auto_state(self):
        window = self._window()
        tps = self._open_sample(window)
        image = window.current_image
        aek = self.home / "Метки.aek"
        save_aek_from_image(image, aek)
        self.assertTrue(window.import_aek_file(aek))
        self.assertIsNotNone(image.measurement_source)
        image._unsaved_auto_state = window._recognition_state(image)
        with patch("neurowings.ui.main_window.QMessageBox") as boxes:
            overwrite = object()
            boxes.return_value.addButton.side_effect = [object(), overwrite, object()]
            boxes.return_value.clickedButton.return_value = overwrite
            self.assertTrue(window._save_tps(image))
        self.assertIsNone(image.measurement_source)
        self.assertIsNone(image._unsaved_auto_state)
        window.analysis_widget.queen_number_changed.emit("B1")
        self.assertEqual(json.loads(tps.with_suffix(".nw.json").read_bytes())["queen_number"], "B1")
        self.assertFalse(aek.with_name(aek.name + ".nw.json").exists())

    def test_copy_with_replaced_suffix_requires_consent(self):
        window = self._window()
        original = self._open_sample(window)
        target = self.home / "Копия.tps"
        target.write_bytes(original.read_bytes())
        before = digest(original), digest(target)
        for name in ("Копия", "Копия.txt"):
            with self.subTest(name=name), patch("neurowings.ui.main_window.QMessageBox") as boxes, \
                    patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.home / name), "")):
                button = object()
                boxes.return_value.addButton.side_effect = [button, object(), object()]
                boxes.return_value.clickedButton.return_value = button
                boxes.question.return_value = boxes.No
                self.assertFalse(window._save_tps(window.current_image))
                boxes.question.assert_called_once()
                self.assertIn(target.name, boxes.question.call_args.args[2])
                self.assertEqual((digest(original), digest(target)), before)

    def test_preferences_preserve_invalid_json_and_survive_failed_replace(self):
        window = self._window()
        path = window._calc_prefs_path
        for contents in (b'{"merged_family_meta":', b'[]', b'{"merged_family_meta":{"A":{}}}'):
            with self.subTest(contents=contents):
                path.write_bytes(contents)
                with patch("neurowings.core.project_io.os.replace", side_effect=OSError("Сбой записи")):
                    window._save_calc_prefs()
                self.assertEqual(path.read_bytes(), contents)
        window._save_calc_prefs()
        self.assertEqual(json.loads(path.read_bytes())["merged_family_meta"], {"A": {}})

    def test_reselecting_model_restores_automatic_p4(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        for model in ("yolo", "stage1", "stage2"):
            with self.subTest(model=model):
                wing = wing_from("stage2")
                image.wings = [wing]
                wing.points[3].is_manual = True
                wing.point_sources[3] = "manual"
                window._change_point_sources([image], {3: model})
                self.assertTrue(wing.can_apply_p4_style())
                self.assertTrue(wing.apply_p4_style("kartashov_axes"))

    def test_p4_tracks_only_untouched_auto_results_and_reload_forgets_them(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        self._fresh(window)
        window.analysis_widget.p4_style_changed.emit("kartashov_axes")
        self.assertEqual(image._unsaved_auto_state, window._recognition_state(image))
        with patch.object(QMessageBox, "question") as ask:
            self._fresh(window)
            ask.assert_not_called()
        window.view.point_moved.emit(0, 0, 170, 210)
        window.analysis_widget.p4_style_changed.emit("balanced")
        self.assertNotEqual(image._unsaved_auto_state, window._recognition_state(image))
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            window.btn_reload_tps.click()
        self.assertIsNone(image._unsaved_auto_state)

    def test_revisiting_sample_restores_its_own_modes(self):
        self._activate_lab()
        window = self._window()
        self._open_sample(window, 2)
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        QTest.keyClick(window.file_list, Qt.Key_Down)
        QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
        QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
        for key, expected in ((Qt.Key_Up, ("worker", False)), (Qt.Key_Down, ("drone", True))):
            QTest.keyClick(window.file_list, key)
            self.assertEqual((window.current_image.caste, window.current_image.science_mode), expected)
            self.assertEqual((analysis.caste_combo.currentData(), analysis.science_mode_checkbox.isChecked()), expected)
            self.assertEqual((window.caste, window.science_mode), expected)
        window._toggle_single_wing_mode(True)
        analysis.caste_changed.emit("worker")
        analysis.science_mode_changed.emit(False)
        window._toggle_single_wing_mode(False)
        self.assertEqual((window.current_image.caste, window.current_image.science_mode), ("drone", True))

    def test_folder_skips_summary_exports_unless_paired_with_tps(self):
        window = self._window()
        tps = self._open_sample(window)
        scan = window.current_image.path
        for name in ("СВОДКА_ПАСЕКИ.png", "2026_Сводка.png", "B_сводка.png"):
            Image.new("RGB", (3000, 1800)).save(tps.parent / name)
        paired = tps.parent / "B_сводка.png"
        paired.with_suffix(".tps").write_bytes(tps.read_bytes().replace(scan.name.encode(), paired.name.encode()))
        window._load_folder()
        self.assertEqual(set(window.images), {str(scan), str(paired)})

    def test_family_signals_refresh_dependent_views(self):
        window = self._window()
        self._open_sample(window)
        analysis = window.analysis_widget
        for signal, args in ((analysis.queen_number_changed, ("45",)),
                             (analysis.tergite_color_changed, ("тёмный",)),
                             (analysis.family_details_changed, ("Пасека", "Проба"))):
            with self.subTest(args=args), patch.object(window, "_update_batch_widget") as batch, \
                    patch.object(window, "_update_interpretation_widgets") as interpretation:
                signal.emit(*args)
                batch.assert_called_once()
                if len(args) == 2:
                    interpretation.assert_called_once()

    def test_manual_wing_on_mirrored_scan_and_invalid_bbox(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        with self.subTest(action="рамка"):
            window.view.bbox_changed.emit(len(image.wings), 10, 10, 100, 100)
            self.assertFalse(image.is_modified)
        image.is_mirrored = True
        window._set_edit_mode(EditMode.ADD)
        for x, y in coordinates(0):
            window.view.scene_clicked.emit(x, y)
        self.assertEqual(len(image.wings), 3)
        self.assertTrue(image.wings[-1].is_mirrored)

    def test_coordinates_only_stay_on_analysis_tab(self):
        window = self._window()
        self._open_sample(window)
        aek = self.home / "Координаты.aek"
        save_aek_from_image(window.current_image, aek)
        with patch.object(window, "_resolve_aek_image_path", return_value=None):
            self.assertTrue(window.import_aek_file(aek))
        self.assertEqual(window.current_image.path, aek)
        window.analysis_widget.goto_wing_signal.emit(0)
        self.assertIs(window.tab_widget.currentWidget(), window.analysis_widget)

    def test_save_tps_passes_expected_fingerprint_for_in_place_overwrite(self):
        from neurowings.core.project_io import tps_fingerprint
        from neurowings.ui import main_window as main_window_mod

        window = self._window()
        self._open_sample(window)
        image = window.current_image
        tps = image.path.with_suffix(".tps")
        image.is_external_tps = True
        image.is_modified = True
        expected_hash = tps_fingerprint(tps)
        orig_add = QMessageBox.addButton
        buttons = []

        def capture(msg_box, *args, **kwargs):
            btn = orig_add(msg_box, *args, **kwargs)
            buttons.append((msg_box, btn))
            return btn

        def pick_overwrite(msg_box):
            for box, btn in buttons:
                if box is msg_box and "Перезаписать" in btn.text():
                    msg_box.clickedButton = lambda b=btn: b
                    break
            return 0

        with patch.object(main_window_mod, "save_tps_from_image", wraps=main_window_mod.save_tps_from_image) as spy, \
                patch.object(QMessageBox, "addButton", capture), \
                patch.object(QMessageBox, "exec_", pick_overwrite):
            ok = window._save_tps(image)
        self.assertTrue(ok)
        spy.assert_called_once()
        self.assertEqual(spy.call_args.kwargs.get("expected_fingerprint"), expected_hash)
