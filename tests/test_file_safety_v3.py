"""Проверка сохранности рабочих копий в настоящем окне NeuroWings."""

import hashlib
import json
from unittest.mock import patch

from test_v300_ui_smoke import QFileDialog, QMessageBox, QTest, Qt, Image, UiSmokeCase

from neurowings.core.aek_io import parse_aek_file, save_aek_from_image
from neurowings.core.data_models import Wing
from neurowings.core.project_io import project_owns_tps, save_project


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


class FileSafetyTests(UiSmokeCase):
    def _edit_point(self, window):
        image = window.current_image
        point = image.wings[0].points[0]
        x = point.x + 42
        window.view.point_moved.emit(0, 0, x, point.y)
        self.assertTrue(image.is_modified)
        self.assertEqual(image.wings[0].points[0].x, x)
        return x

    def test_changed_scan_does_not_inherit_project_or_tps_after_restart(self):
        window = self._window()
        tps = self._open_sample(window)
        before = digest(tps)
        image = window.current_image
        scan = image.path
        image.queen_number = "Q-старый"
        image.scutum_width_mm = 4.1
        self.assertTrue(save_project(image, tps))
        project = tps.with_suffix(".nw.json")
        original = digest(project)
        self._close(window)
        reopened = self._window()
        self.assertEqual(reopened.current_folder, scan.parent)
        reopened._load_file_paths([scan])
        self.assertEqual(reopened.current_image.queen_number, "Q-старый")
        Image.new("RGB", (3000, 1800), "black").save(scan)
        reopened._load_file_paths([scan])
        changed = reopened.current_image
        self.assertFalse(changed.wings)
        self.assertFalse(changed.queen_number)
        self.assertIsNone(changed.scutum_width_mm)
        self.assertFalse(project_owns_tps(changed, tps))
        self.assertIn("измен", reopened.statusBar().currentMessage().lower())
        self.assertFalse(reopened._auto_save_tps(changed))
        reopened.analysis_widget.queen_number_changed.emit("Q-новый")
        self.assertEqual(digest(project), original)
        self.assertEqual(digest(tps), before)

    def test_legacy_project_matches_dimensions_before_loading_manual_points(self):
        window = self._window()
        tps = self._open_sample(window)
        image = window.current_image
        image.queen_number = "Q-старый"
        self.assertTrue(save_project(image, tps, external=True))
        project = tps.with_suffix(".nw.json")
        data = json.loads(project.read_text("utf-8"))
        data.pop("image_sha256", None)
        project.write_text(json.dumps(data), encoding="utf-8")
        window._load_file_paths([image.path])
        self.assertEqual(window.current_image.queen_number, "Q-старый")
        Image.new("RGB", (2900, 1680), "black").save(image.path)
        window._load_file_paths([image.path])
        self.assertFalse(window.current_image.wings)
        self.assertFalse(window.current_image.queen_number)

    def test_image_replaced_during_edit_cannot_claim_previous_data(self):
        window = self._window()
        tps = self._open_sample(window)
        image = window.current_image
        image.queen_number = "24"
        self.assertTrue(save_project(image, tps, external=True))
        project = tps.with_suffix(".nw.json")
        before = (digest(tps), digest(project))
        Image.new("RGB", (3000, 1800), "black").save(image.path)
        window.analysis_widget.queen_number_changed.emit("25")
        self.assertEqual((digest(tps), digest(project)), before)
        self.assertIn("измен", window.statusBar().currentMessage().lower())
        self.assertFalse(window._save_tps(image))
        self.assertEqual((digest(tps), digest(project)), before)

    def test_export_cancelled_if_another_program_changed_file_after_chooser(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        path = save_aek_from_image(image, self.home / "Семья.aek")
        with self.assertRaises(FileExistsError):
            save_aek_from_image(image, path)

        def changed(*args):
            path.write_bytes(b"new contents from another program")
            return QMessageBox.Yes

        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                patch.object(QMessageBox, "question", side_effect=changed), \
                patch.object(QMessageBox, "critical") as error:
            self._action(window, "Экспорт в .aek").trigger()
            error.assert_called_once()
        self.assertEqual(path.read_bytes(), b"new contents from another program")
        self.assertFalse(path.with_name(path.name + ".bak").exists())

    def test_export_checks_final_path_and_keeps_backup_in_both_modes(self):
        window = self._window()
        self._open_sample(window)
        image = window.current_image
        export = self._action(window, "Экспорт в .aek")
        for merged in (False, True):
            with self.subTest(merged=merged):
                window.single_wing_mode = merged
                image.wings[-1].is_enabled = True
                path = self.home / f"улей-{int(merged)}.aek"
                save_aek_from_image(image, path)
                before = digest(path)
                image.wings[-1].is_enabled = False
                backup = path.with_name(path.name + ".bak")
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path.with_suffix(".новый")), "")), \
                        patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask, \
                        patch.object(QMessageBox, "information") as success:
                    export.trigger()
                    self.assertEqual(digest(path), before)
                    self.assertFalse(backup.exists())
                    success.assert_not_called()
                    self.assertIn(path.name, ask.call_args.args[2])
                    ask.return_value = QMessageBox.Yes
                    export.trigger()
                    success.assert_called_once()
                    self.assertEqual(digest(backup), before)
                    self.assertEqual(len(parse_aek_file(path)["wings_raw"]), 1)

    def test_reimport_keeps_dirty_coordinates_unless_confirmed(self):
        window = self._window()
        tps = self._open_sample(window)
        before = digest(tps)
        image = window.current_image
        path = save_aek_from_image(image, self.home / "Разметка.aek")
        x = self._edit_point(window)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask, \
                patch.object(QMessageBox, "information") as success:
            action = self._action(window, "Импорт разметки .aek")
            action.trigger()
            self.assertTrue(image.is_modified)
            self.assertEqual(image.wings[0].points[0].x, x)
            success.assert_not_called()
            self.assertFalse(window.import_aek_file(path, interactive=False))
            ask.return_value = QMessageBox.Yes
            action.trigger()
            success.assert_called_once()
            self.assertFalse(image.is_modified)
            self.assertNotEqual(image.wings[0].points[0].x, x)
        self.assertEqual(digest(tps), before)

    def test_missing_models_and_empty_recognition_preserve_edits_and_undo(self):
        window = self._window()
        tps = self._open_sample(window)
        before = digest(tps)
        image = window.current_image
        x = self._edit_point(window)
        with patch.object(QMessageBox, "critical") as error:
            QTest.mouseClick(window.btn_reprocess_fresh, Qt.LeftButton)
            error.assert_called_once()
        self.assertTrue(image.is_modified)
        self.assertFalse(image.ignore_external_tps)
        self.assertEqual(image.wings[0].points[0].x, x)
        with patch.object(QMessageBox, "information"):
            window._on_finished({str(image.path): []})
        self.assertEqual(image.wings[0].points[0].x, x)
        window._undo_edit()
        self.assertNotEqual(image.wings[0].points[0].x, x)
        window._redo_edit()
        self.assertEqual(image.wings[0].points[0].x, x)
        self.assertEqual(digest(tps), before)

    def test_successful_recognition_and_reload_require_consent_for_edits(self):
        window = self._window()
        tps = self._open_sample(window)
        before = digest(tps)
        image = window.current_image
        classic = Wing(points=image.wings[1].points.copy())
        x = self._edit_point(window)
        with patch.object(window, "_process_images"), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
            QTest.mouseClick(window.btn_reprocess_fresh, Qt.LeftButton)
            window._on_finished({str(image.path): [classic]})
            self.assertEqual(image.wings[0].points[0].x, x)
            ask.return_value = QMessageBox.Yes
            QTest.mouseClick(window.btn_reprocess_fresh, Qt.LeftButton)
            window._on_finished({str(image.path): [classic]})
            self.assertEqual(len(image.wings), 1)
            self.assertTrue(image.ignore_external_tps)
            ask.return_value = QMessageBox.No
            QTest.mouseClick(window.btn_reload_tps, Qt.LeftButton)
            self.assertEqual(len(image.wings), 1)
            ask.return_value = QMessageBox.Yes
            QTest.mouseClick(window.btn_reload_tps, Qt.LeftButton)
            self.assertEqual(len(image.wings), 2)
            self.assertFalse(image.is_modified)
        self.assertEqual(digest(tps), before)
