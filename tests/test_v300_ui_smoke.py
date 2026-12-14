"""Проверки v3 через настоящее окно Qt и временные пользовательские файлы."""

import ast
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import traceback
import unittest
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from unittest.mock import patch


def _home_environment(folder):
    return {key: str(folder) for key in (
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
        "XDG_DATA_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "YOLO_CONFIG_DIR",
    )}


_IMPORT_HOME = tempfile.TemporaryDirectory(prefix="neurowings-v300-import-")
_OFFLINE = {
    "QT_QPA_PLATFORM": "offscreen", "NEUROWINGS_DISABLE_AUTO_AI": "1",
    "NEUROWINGS_OPEN_FOLDER": "", "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
}
with patch.object(Path, "home", return_value=Path(_IMPORT_HOME.name)), \
        patch.dict(os.environ, {**_home_environment(_IMPORT_HOME.name), **_OFFLINE}):
    import torch  # На Windows библиотеки PyTorch загружаются до Qt, как при запуске программы.
    from PIL import Image, PngImagePlugin
    from PyQt5 import sip
    from PyQt5.QtCore import QEvent, QPoint, QSettings, Qt
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QAction, QApplication, QFileDialog, QMessageBox, QScrollArea
    from neurowings.ui.main_window import MainWindow


ROOT = Path(__file__).resolve().parents[1]
UI_MODULES = ("main_window", "analysis_widget", "dialogs", "interpretation_widget", "scutum_dialog")
MANUAL_TPS = ROOT / "tests" / "fixtures" / "tpsdig2_manual_sample.tps"


class UiSmokeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = ExitStack()
        cls.addClassCleanup(context.close)
        context.enter_context(patch.object(Path, "home", return_value=Path(_IMPORT_HOME.name)))
        context.enter_context(patch.dict(os.environ, {**_home_environment(_IMPORT_HOME.name), **_OFFLINE}))
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        self.home = Path(context.enter_context(tempfile.TemporaryDirectory()))
        context.enter_context(patch.object(Path, "home", return_value=self.home))
        context.enter_context(patch.dict(os.environ, _home_environment(self.home)))
        context.enter_context(patch.object(MainWindow, "_load_models"))
        context.enter_context(patch.object(MainWindow, "_load_gpt_config"))
        for method in ("information", "warning", "critical", "question", "about", "aboutQt",
                       "show", "open", "exec", "exec_", "setVisible"):
            guard = context.enter_context(patch.object(QMessageBox, method, return_value=QMessageBox.Cancel))
            self.addCleanup(guard.assert_not_called)
        self.settings = QSettings(str(self.home / "scutum.ini"), QSettings.IniFormat)
        context.enter_context(patch("neurowings.ui.scutum_dialog.QSettings", return_value=self.settings))
        self.qt_errors = []
        context.enter_context(patch.object(sys, "excepthook", self._record_qt_error))
        self.addCleanup(self._check_qt_errors)

    def _record_qt_error(self, exc_type, value, tb):
        self.qt_errors.append("".join(traceback.format_exception(exc_type, value, tb)))

    def _check_qt_errors(self):
        self.app.processEvents()
        self.assertEqual(self.qt_errors, [])

    def _window(self):
        window = MainWindow()
        self.addCleanup(self._close, window)
        window.resize(1366, 768)
        window.show()
        self.app.processEvents()
        return window

    def _activate_lab(self, expires=None):
        from license_test_support import activate_test_lab

        activate_test_lab(self, self.home, expires=expires)

    def _close(self, widget):
        if not sip.isdeleted(widget):
            widget.close()
            sip.delete(widget)

    def _action(self, window, text):
        actions = [a for a in window.findChildren(QAction) if text.casefold() in a.text().casefold()]
        self.assertEqual(len(actions), 1, f"Команда {text!r}: {[a.text() for a in actions]}")
        return actions[0]

    def _open_sample(self, window, scan_count=1):
        folder = self.home / "Сканы пасеки"
        folder.mkdir()
        photo = folder / "sample_tpsdig2.jpg"
        Image.new("RGB", (3000, 1800), "white").save(photo)
        sidecar = photo.with_suffix(".tps")
        shutil.copyfile(MANUAL_TPS, sidecar)
        for index in range(1, scan_count):
            extra = folder / f"z_scan_{index}.jpg"
            shutil.copyfile(photo, extra)
            extra.with_suffix(".tps").write_bytes(sidecar.read_bytes().replace(
                b"IMAGE=sample_tpsdig2.jpg", f"IMAGE={extra.name}".encode("ascii")
            ))
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)) as chooser:
            self._action(window, "Открыть папку со сканами").trigger()
        chooser.assert_called_once()
        self.app.processEvents()
        self.assertEqual(window.current_image.path, photo)
        self.assertTrue(window.current_image.is_external_tps)
        self.assertEqual(len(window.current_image.wings), 2)
        return sidecar

    def _open_scan19(self, window, *, owned=True):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT
        from neurowings.core.project_io import save_project

        scan = self.home / "Проба.png"
        Image.new("RGB", (3000, 1800), "white").save(scan)
        tps = scan.with_suffix(".tps")
        points = [(900 + i * 27, 1050 + (i % 5) * 55) for i in range(19)]
        for index, row in zip(WINGSDIG8_IN_19PT, MANUAL_TPS.read_text().splitlines()[1:9]):
            points[index] = tuple(map(float, row.split()))
        if not owned:
            x, y = points[WINGSDIG8_IN_19PT[0]]
            points[WINGSDIG8_IN_19PT[0]] = (x + 0.25, y + 0.5)
        coordinates = "".join(f"{x:.17g} {y:.17g}\n" for x, y in points)
        tps.write_text(f"LM=19\n{coordinates}IMAGE=\nID=0\n", encoding="utf-8")
        original = hashlib.sha256(tps.read_bytes()).digest()
        window._load_file_paths([scan])
        self.assertTrue(window.current_image.is_external_tps)
        self.assertFalse(window._auto_save_tps())
        self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), original)
        if owned:
            self.assertTrue(save_project(window.current_image, tps))
            window._load_file_paths([scan])
            self.assertFalse(window.current_image.is_external_tps)
        return tps, points


class UiSmokeTests(UiSmokeCase):
    def _check_scan19_exported_dsa(self, window, original_points):
        from neurowings.core import landmarks19

        scan = window.current_image.path
        expected = landmarks19.calculate_19pt_indices(original_points)["DsA"]
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, expected, places=10)
        for suffix, reader in ((".csv", landmarks19.load_identifly_csv), (".dw", landmarks19.load_drawwing_dw),
                               (".tps", landmarks19.load_tps19)):
            with self.subTest(suffix=suffix):
                window.file_list.setCurrentRow(0)
                self.assertEqual(window.current_image.path, scan)
                target = self.home / ("export" + suffix)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
                    self._action(window, "Экспорт 19 точек").trigger()
                record, = reader(target)
                self.assertEqual(record["points_19"], original_points)
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(target), "")):
                    self._action(window, "Импорт 19 точек").trigger()
                self.assertEqual(window.current_image.path, target)
                self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, expected, places=10)

    def test_fractional_scan19_export_preserves_active_points(self):
        self._activate_lab()
        window = self._window()
        source, points = self._open_scan19(window, owned=False)
        original = source.read_bytes()
        self._check_scan19_exported_dsa(window, points)
        self.assertEqual(source.read_bytes(), original)

    def test_mirrored_scan19_export_keeps_positive_dsa(self):
        from neurowings.core.project_io import save_project

        self._activate_lab()
        window = self._window()
        source, points = self._open_scan19(window, owned=False)
        self.assertTrue(save_project(window.current_image, source))
        window._load_file_paths([source.with_suffix(".png")])
        self._action(window, "Отразить скан по горизонтали").trigger()
        self.assertTrue(window.current_image.is_mirrored)
        self._check_scan19_exported_dsa(window, points)

    def test_global_interpretation_uses_drone_verdict_for_unfit_sample(self):
        from neurowings.core.calculations import identify_breed
        from neurowings.core.data_models import ImageData, Wing, WingAnalysis

        self._activate_lab()
        window = self._window()
        image = ImageData(self.home / "Отцовская семья.aek", caste="drone")
        breeds, valid = identify_breed(1.50, -5, .8)
        image.wings = [Wing(analysis=WingAnalysis(CI=1.50, DsA=-5, HI=.8,
                            breeds=breeds, index_valid=valid, is_valid=True, is_identified=True))
                       for _ in range(24)]
        window.images[str(image.path)] = image
        window.tab_widget.setCurrentWidget(window.global_interpretation_widget)
        self.app.processEvents()
        text = window.global_interpretation_widget.text_edit.toPlainText()
        self.assertIn("по нормам рабочих пчёл", text)
        self.assertNotIn("Не пригодна для случного пункта", text)
        # Категорический вывод допустим только после явного выбора эталона.
        combo = window.interpretation_widget.breed_combo
        combo.setCurrentIndex(combo.findData("Mellifera"))
        self.app.processEvents()
        text = window.global_interpretation_widget.text_edit.toPlainText()
        self.assertIn("вручную", text)
        self.assertIn("Не пригодна для случного пункта", text)
        self.assertNotIn("Элита", text)
        self.assertNotIn("18/18", text)
        self.assertNotIn("18 из 18", text)

    def test_fresh_recognition_of_scan19_allows_classic_add_and_new_tps(self):
        from neurowings.core.data_models import ImageData, Wing
        from neurowings.core.tps_io import load_tps_into_image, save_tps_from_image

        window = self._window()
        source, _ = self._open_scan19(window, owned=False)
        original = hashlib.sha256(source.read_bytes()).digest()
        image = window.current_image
        self.assertEqual(image.tps_decimal_sep, ".")
        classic = Wing(points=image.wings[0].points.copy())
        with patch.object(window, "_process_images") as process:
            self._action(window, "Забыть .tps и распознать с нуля").trigger()
        process.assert_called_once_with([image.path], force=True)
        self.assertEqual((image.landmark_mode, image.tps_decimal_sep), (19, "."))
        self.assertTrue(image.tps19_format)
        self.assertEqual(len(image.wings[0].points_19), 19)
        window._on_finished({str(image.path): [classic]})
        self.assertEqual((image.landmark_mode, image.tps19_format, image.tps_decimal_sep), (8, None, ","))
        window.act_mode_add.trigger()
        for point in classic.points:
            window.view.scene_clicked.emit(point.x + 30, point.y)
        self.assertEqual(len(image.wings), 2)
        target = self.home / "Новые точки.tps"
        save_tps_from_image(image, target)
        reopened = ImageData(image.path)
        load_tps_into_image(reopened, target)
        self.assertEqual((reopened.landmark_mode, len(reopened.wings)), (8, 2))
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original)

    def test_finished_classic_recognition_clears_previous_19pt_format(self):
        from neurowings.core.data_models import Wing

        window = self._window()
        source, _ = self._open_scan19(window, owned=False)
        image = window.current_image
        # Автосохранение результата распознавания не должно затрагивать исходную разметку.
        original = source.read_bytes()
        window._on_finished({str(image.path): [Wing(points=image.wings[0].points.copy())]})
        self.assertEqual((image.landmark_mode, image.tps19_format), (8, None))
        self.assertEqual(source.read_bytes(), original)

    def test_split_scan_keeps_19_points_in_child_tps(self):
        from neurowings.core.image_split import SplitRegion, split_image_regions
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, load_tps19

        self._activate_lab()
        window = self._window()
        source, _ = self._open_scan19(window, owned=False)
        original = source.read_bytes()
        image = window.current_image
        region = SplitRegion(10, 10, image.width, image.height)
        created = split_image_regions(image.path, [region], wings=image.wings)
        expected = [(p.x - 10, p.y - 10) for p in image.wings[0].points_19]
        window._on_split_finished(created)
        child = window.current_image
        self.assertEqual(child.path, created[0][0])
        self.assertEqual(child.landmark_mode, 19)
        self.assertEqual(child.wings[0].get_active_points(), [expected[i] for i in WINGSDIG8_IN_19PT])
        saved, = load_tps19(child.path.with_suffix(".tps"), image_height=child.height)
        self.assertEqual(saved["points_19"], expected)
        self.assertEqual(source.read_bytes(), original)

    def test_local_refinement_for_next_run_only_and_restored_after_restart(self):
        from neurowings.workers.processing import ProcessingWorker

        window = self._window()
        sidecar = self._open_sample(window)
        before = hashlib.sha256(sidecar.read_bytes()).digest()
        original = [w.get_active_points() for w in window.current_image.wings]
        action = self._action(window, "Дополнительное уточнение точек")
        self.assertTrue(action.isChecked())
        menu = action.parent()
        menu.popup(window.mapToGlobal(QPoint(20, 20)))
        self.app.processEvents()
        QTest.mouseClick(menu, Qt.LeftButton, pos=menu.actionGeometry(action).center())
        self.app.processEvents()
        self.assertFalse(window.local_refinement)
        self.assertFalse(action.isChecked())
        self.assertEqual([w.get_active_points() for w in window.current_image.wings], original)
        self.assertFalse(window.current_image.is_modified)
        window.model_det = window.model_pose = object()
        with patch.object(ProcessingWorker, "start") as start:
            window._process_images([window.current_image.path], force=True)
            start.assert_called_once()
            self.assertFalse(window.worker.local_refinement)
            action.trigger()
            self.assertTrue(window.local_refinement)
            self.assertFalse(window.worker.local_refinement)
            action.trigger()
        self._close(window)
        reopened = self._window()
        self.assertEqual(reopened.current_folder, sidecar.parent)
        back = self._action(reopened, "Дополнительное уточнение точек")
        self.assertFalse(back.isChecked())
        back.trigger()
        self.assertTrue(reopened.local_refinement)
        self._close(reopened)
        self.assertTrue(self._action(self._window(), "Дополнительное уточнение точек").isChecked())
        self.assertEqual(hashlib.sha256(sidecar.read_bytes()).digest(), before)

    def test_modes_and_folder_survive_cold_window_restart(self):
        from neurowings.core.licensing import LicenseManager

        self._activate_lab()
        window = self._window()
        sidecar = self._open_sample(window)
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        combo = analysis.caste_combo
        self.assertEqual(combo.currentData(), "worker")
        self.assertEqual(combo.findData("drone"), combo.currentIndex() + 1)
        QTest.keyClick(combo, Qt.Key_Down)
        self.assertEqual(combo.currentData(), "drone")
        checkbox = analysis.science_mode_checkbox
        self.assertFalse(checkbox.isChecked())
        QTest.mouseClick(checkbox, Qt.LeftButton)
        self.assertTrue(checkbox.isChecked())
        self.assertTrue(analysis.v3_science_label.isVisible())
        for text in ("Трутни", "Наука / НИИ"):
            self.assertIn(text, analysis.v3_science_label.text())
        self._close(window)
        reopened = self._window()
        self.assertEqual(reopened.current_folder, sidecar.parent)
        self.assertEqual(reopened.analysis_widget.caste_combo.currentData(), "drone")
        self.assertTrue(reopened.analysis_widget.science_mode_checkbox.isChecked())
        self._close(reopened)
        LicenseManager().clear_key()
        free_window = self._window()
        self.assertEqual(free_window.caste, "worker")
        self.assertFalse(free_window.science_mode)
        self.assertEqual(free_window.analysis_widget.caste_combo.currentData(), "worker")
        self.assertFalse(free_window.analysis_widget.science_mode_checkbox.isChecked())

    def test_analysis_with_core_without_v3_arguments(self):
        from neurowings.core.colony_analysis import ColonyAnalysisService

        self._activate_lab()
        window = self._window()
        self._open_sample(window)
        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        analyze = ColonyAnalysisService.analyze_image

        def old_analyze(image, target_breed=None, reanalyze_wings=True, mating_mode="purebred",
                        breed_score_mode="excel_strict", comb_age=None, image_dpi=None):
            result = analyze(image, target_breed=target_breed, mating_mode=mating_mode,
                             breed_score_mode=breed_score_mode, comb_age=comb_age,
                             image_dpi=image_dpi, reanalyze_wings=reanalyze_wings)
            result.drone_result = None
            result.multivariate_result = None
            return result

        with patch.object(ColonyAnalysisService, "analyze_image", staticmethod(old_analyze)):
            QTest.keyClick(widget.caste_combo, Qt.Key_Down)
            QTest.mouseClick(widget.science_mode_checkbox, Qt.LeftButton)
        self.assertEqual(widget.last_result.drone_result.valid_count, 2)
        centroid = widget.last_result.multivariate_result.centroid_result
        self.assertTrue(centroid.second_breed)
        info = widget.v3_science_label.text()
        self.assertIn("< 1.40", info)
        self.assertIn(f"{centroid.posteriors_pct[centroid.best_breed]:.1f}%", info)
        self.assertIn(f"{centroid.distances[centroid.second_breed]:.2f}", info)
        QTest.keyClick(widget.caste_combo, Qt.Key_Up)
        QTest.mouseClick(widget.science_mode_checkbox, Qt.LeftButton)
        self.assertTrue(widget.v3_science_label.isHidden())

    def test_license_reset_all_scans_and_pro_book_excludes_lab_analysis(self):
        from neurowings.core import pdf_passport
        from neurowings.core.licensing import sign_license_key
        from neurowings.ui.dialogs import LicenseDialog

        self._activate_lab()
        window = self._window()
        self._open_sample(window, scan_count=2)
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
        QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
        QTest.keyClick(window.file_list, Qt.Key_Down)
        self.assertEqual(window.file_list.currentRow(), 1)
        scans = list(window.images.values())
        self.assertEqual([(img.caste, img.science_mode) for img in scans], [("drone", True)] * 2)

        self._action(window, "Тариф и лицензия").trigger()
        dialog = window.findChild(LicenseDialog)
        QTest.mouseClick(dialog.reset_button, Qt.LeftButton)
        with self.subTest(tier="free"):
            self.assertEqual([(img.caste, img.science_mode) for img in scans], [("worker", False)] * 2)
        key = sign_license_key({"v": 1, "tier": "pro", "owner": "Тест", "id": "NWK-pro",
                                "issued": "2020-01-01", "expires": None}, os.environ["NEUROWINGS_LICENSE_SECRET"])
        dialog.key_edit.setText(key)
        QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
        QTest.mouseClick(dialog.close_button, Qt.LeftButton)

        # Даже если в памяти остались прежние настройки Lab, экспорт должен проверить текущий тариф.
        for img in scans:
            img.caste = "drone"
            img.science_mode = True
        target = self.home / "Паспорта.pdf"
        window.tab_widget.setCurrentWidget(window.batch_widget)
        with patch("neurowings.ui.main_window.QMessageBox") as boxes, \
                patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")), \
                patch.object(pdf_passport, "analyze_colony", wraps=pdf_passport.analyze_colony) as analyze:
            book_button = object()
            boxes.return_value.addButton.side_effect = [book_button, object(), object()]
            boxes.return_value.clickedButton.return_value = book_button
            QTest.mouseClick(window.batch_widget.btn_export_pdf_book, Qt.LeftButton)
            boxes.critical.assert_not_called()
        self.assertTrue(target.read_bytes().startswith(b"%PDF-"))
        self.assertCountEqual([c.args[0].path for c in analyze.call_args_list], [img.path for img in scans])
        for call in analyze.call_args_list:
            self.assertEqual(call.kwargs["caste"], "drone")
            self.assertFalse(call.kwargs["science_mode"])

    def test_batch_pdf_rechecks_license_after_choosing_file_or_folder(self):
        from neurowings.core.licensing import LicenseManager, sign_license_key

        self._activate_lab()
        window = self._window()
        self._open_sample(window, scan_count=2)
        scans = list(window.images.values())
        for scan in scans:
            scan.science_mode = True
            scan.caste = "drone"
        window.tab_widget.setCurrentWidget(window.batch_widget)
        for is_book in (True, False):
            for tier in ("pro", "free"):
                with self.subTest(book=is_book, tier=tier), ExitStack() as context:
                    self._activate_lab()
                    manager = LicenseManager()
                    def choose(*args, **kwargs):
                        if tier == "free":
                            manager.clear_key()
                        else:
                            key = sign_license_key({
                                "v": 1, "tier": tier, "owner": "Тест", "id": "NWK-pro",
                                "issued": "2020-01-01", "expires": None,
                            }, manager.secret)
                            self.assertTrue(manager.activate_key(key)[0])
                        return (str(self.home / "Паспорта.pdf"), "") if is_book else str(self.home)

                    boxes = context.enter_context(patch("neurowings.ui.main_window.QMessageBox"))
                    book, folder = object(), object()
                    boxes.return_value.addButton.side_effect = [book, folder, object()]
                    boxes.return_value.clickedButton.return_value = book if is_book else folder
                    chooser = context.enter_context(patch.object(
                        QFileDialog, "getSaveFileName" if is_book else "getExistingDirectory", side_effect=choose,
                    ))
                    function = "generate_apiary_pdf_book" if is_book else "export_apiary_pdf_folder"
                    generate = context.enter_context(patch("neurowings.ui.main_window." + function))
                    QTest.mouseClick(window.batch_widget.btn_export_pdf_book, Qt.LeftButton)
                    chooser.assert_called_once()
                    boxes.critical.assert_not_called()
                    if tier == "free":
                        generate.assert_not_called()
                    else:
                        generate.assert_called_once()
                        copies = [entry["data"] for entry in generate.call_args.args[0]]
                        self.assertCountEqual([scan.path for scan in copies], [scan.path for scan in scans])
                        self.assertEqual([(scan.caste, scan.science_mode) for scan in copies], [("drone", False)] * 2)
                    self.assertTrue(all(scan.science_mode for scan in scans))

    def test_license_expiry_inside_file_chooser_stops_360_and_19pt_io(self):
        from neurowings.core import landmarks19

        with patch("neurowings.core.licensing._today", return_value=date(2030, 1, 1)) as today:
            self._activate_lab(expires="2030-01-01")
            window = self._window()
            self._open_scan19(window, owned=False)
            original = window.current_image
            page = window.apiary_db_widget
            cases = (
                ("passport", "getSaveFileName", "Паспорт.pdf",
                 lambda: page.export_passport_360_requested.emit(1)),
                ("import", "getOpenFileName", "Вход.csv",
                 lambda: self._action(window, "Импорт 19 точек").trigger()),
                ("export", "getSaveFileName", "Выход.csv",
                 lambda: self._action(window, "Экспорт 19 точек").trigger()),
            )
            for operation, dialog, filename, trigger in cases:
                with self.subTest(operation=operation):
                    today.return_value = date(2030, 1, 1)
                    target = self.home / filename

                    def choose(*args, **kwargs):
                        today.return_value = date(2030, 1, 2)
                        return str(target), ""

                    with patch.object(QFileDialog, dialog, side_effect=choose) as chooser, \
                            patch.object(landmarks19, "load_identifly_csv", return_value=[]) as read, \
                            patch.object(landmarks19, "save_identifly_csv") as write, \
                            patch("neurowings.ui.main_window.generate_breeding_passport_360_pdf") as generate:
                        trigger()
                    chooser.assert_called_once()
                    read.assert_not_called()
                    write.assert_not_called()
                    generate.assert_not_called()
                    self.assertIs(window.current_image, original)
                    self.assertFalse(target.exists())
                    self.assertIn("Нужен тариф", window.statusBar().currentMessage())

    def test_single_pdf_drops_expired_lab_results_in_both_tabs(self):
        with patch("neurowings.core.licensing._today", return_value=date(2030, 1, 1)) as today:
            self._activate_lab(expires="2030-01-01")
            window = self._window()
            self._open_sample(window)
            analysis = window.analysis_widget
            window.tab_widget.setCurrentWidget(analysis)
            QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
            QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
            for widget in (analysis, window.interpretation_widget):
                with self.subTest(tab=type(widget).__name__):
                    today.return_value = date(2030, 1, 1)
                    window.tab_widget.setCurrentWidget(widget)
                    cached = analysis.last_result if widget is analysis else widget._last_result
                    self.assertIsNotNone(cached.drone_result)
                    self.assertIsNotNone(cached.multivariate_result)

                    def choose(*args, **kwargs):
                        today.return_value = date(2030, 1, 2)
                        return str(self.home / "Паспорт.pdf"), ""

                    with patch.object(QFileDialog, "getSaveFileName", side_effect=choose), \
                            patch(type(widget).__module__ + ".generate_pdf_passport") as generate, \
                            patch.object(QMessageBox, "information"):
                        QTest.mouseClick(widget.btn_pdf, Qt.LeftButton)
                    generate.assert_called_once()
                    data = generate.call_args.args[0]
                    options = generate.call_args.kwargs
                    self.assertEqual((data.caste, data.science_mode), ("worker", False))
                    self.assertEqual(options["caste"], "worker")
                    self.assertNotIn("drone_summary", options)
                    self.assertNotIn("multivariate_summary", options)
                    result = options["analysis_result"]
                    self.assertIsNot(result, cached)
                    self.assertEqual((result.caste, result.science_mode), ("worker", False))
                    self.assertIsNone(result.drone_result)
                    self.assertIsNone(result.multivariate_result)
                    self.assertIsNot(data, window.current_image)
                    self.assertEqual((window.current_image.caste, window.current_image.science_mode), ("drone", True))

    def test_database_unavailable_and_license_menu_still_opens(self):
        from neurowings.ui.dialogs import LicenseDialog

        with patch("neurowings.ui.main_window.ApiaryDbWidget", side_effect=OSError("тест")), \
                self.assertLogs("neurowings.ui.main_window", level="WARNING"):
            window = self._window()
        self.assertIsNone(window.apiary_db_widget)
        self._action(window, "Тариф и лицензия").trigger()
        dialog = window.findChild(LicenseDialog)
        self.assertIsNotNone(dialog)
        self.assertTrue(dialog.isVisible())
        QTest.mouseClick(dialog.close_button, Qt.LeftButton)

    def test_open_manual_tps_and_visit_every_tab(self):
        window = self._window()
        expected = hashlib.sha256(MANUAL_TPS.read_bytes()).digest()
        sidecar = self._open_sample(window)
        self.assertEqual(hashlib.sha256(sidecar.read_bytes()).digest(), expected)
        tabs = window.tab_widget
        names = [tabs.tabText(index) for index in range(tabs.count())]
        self.assertIn("🏡 Пасека и БД", names)
        tabs.setCurrentIndex(0)
        for index in range(1, tabs.count()):
            with self.subTest(tab=names[index]):
                QTest.keyClick(tabs.tabBar(), Qt.Key_Right)
                self.app.processEvents()
                self.assertEqual(tabs.currentIndex(), index)
        self._close(window)
        self.assertEqual(hashlib.sha256(sidecar.read_bytes()).digest(), expected)

    def test_import_and_export_19_points_from_menu(self):
        from neurowings.core.landmarks19 import load_identifly_csv

        self._activate_lab()
        window = self._window()
        source = self.home / "Крыло.tps"
        coords = [(index * 3, (index % 4) * 5 + 2) for index in range(19)]
        text = "LM=19\n" + "".join(f"{x} {y}\n" for x, y in coords) + "ID=0\n"
        source.write_text(text, encoding="utf-8")
        before = source.read_bytes()
        target = self.home / "Результат.csv"
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertIsNotNone(window.current_image)
        wing, = window.current_image.wings
        self.assertEqual(len(wing.points_19), 19)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "IdentiFly CSV (*.csv)")):
            self._action(window, "Экспорт 19 точек").trigger()
        record, = load_identifly_csv(target)
        self.assertEqual(record["points_19"], coords)
        draw = self.home / "Координаты.txt"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(draw), "")) as chooser:
            self._action(window, "Экспорт 19 точек").trigger()
        self.assertIn("19-точечная разметка (*.tps *.csv *.txt *.dw)", chooser.call_args.args[3])
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(draw), "")) as chooser:
            self._action(window, "Импорт 19 точек").trigger()
        self.assertEqual(chooser.call_args.args[3], "19-точечная разметка (*.tps *.csv *.txt *.dw *.dw.png)")
        self.assertEqual(window.current_image.path, draw)
        self.assertEqual([(p.x, p.y) for p in window.current_image.wings[0].points_19], coords)
        self._close(window)
        self.assertEqual(source.read_bytes(), before)

    def test_standalone_tps19_reimport_restores_family_and_measurements(self):
        from neurowings.core.landmarks19 import save_tps19
        from neurowings.ui.scutum_dialog import ScutumCaliperDialog

        self._activate_lab()
        window = self._window()
        source = self.home / "Проба без скана.tps"
        points = [(10 + i * 3, 10 + (i % 5) * 7) for i in range(19)]
        save_tps19([points], source)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()

        def import_tps(target_window):
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
                self._action(target_window, "Импорт 19 точек").trigger()
            self.assertEqual(target_window.current_image.path, source)
            self.assertEqual(len(target_window.current_image.wings[0].points_19), 19)

        import_tps(window)
        analysis = window.analysis_widget
        analysis.family_details_changed.emit("Лесная пасека", "Контрольная проба")
        analysis.queen_number_changed.emit("17")
        analysis.tergite_color_changed.emit("тёмный")
        analysis.comb_age_changed.emit("fresh")
        QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
        analysis.hamuli_input.setText("20 22")
        QTest.keyClick(analysis.extra_venation_spin, Qt.Key_Up)

        photo = self.home / "Матка.png"
        Image.new("RGB", (320, 240), "white").save(photo)
        self._action(window, "Скутум-калибр матки").trigger()
        dialog = window.findChild(ScutumCaliperDialog)
        dialog.load_image(photo)
        dialog.radius_spin.stepUp()
        width = dialog.get_measurement().scutum_width_mm
        QTest.mouseClick(dialog.save_button, Qt.LeftButton)
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
        project = source.with_suffix(".nw.json")
        self.assertTrue(project.is_file())
        saved = json.loads(project.read_text("utf-8"))
        self.assertEqual((saved["tps_origin"], saved["tps_sha256"]), ("external", digest))

        self._close(window)
        reopened = self._window()
        import_tps(reopened)
        image = reopened.current_image
        self.assertEqual(image.external_tps_fingerprint, digest)
        self.assertAlmostEqual(image.scutum_width_mm, width)
        self.assertEqual(image.hamuli_counts, [20, 22])
        self.assertEqual(image.extra_venation_flags, [True, False])
        self.assertEqual((image.apiary, image.notes, image.queen_number, image.tergite_color, image.comb_age),
                         ("Лесная пасека", "Контрольная проба", "17", "тёмный", "fresh"))
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_menu_tps19_export_keeps_bottom_origin_with_scan_height(self):
        from neurowings.core.landmarks19 import load_tps19
        from neurowings.core.project_io import save_project

        self._activate_lab()
        window = self._window()
        source, original = self._open_scan19(window)
        image = window.current_image
        wing, = image.wings
        wing.y_origin = "bottom"
        for points in (wing.points_19, wing.points, wing.points_gt):
            for point in points:
                point.y = image.height - point.y
        self.assertTrue(save_project(image, source))
        window._load_file_paths([image.path])
        target = self.home / "Экспорт.tps"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "TPS19 (*.tps)")):
            self._action(window, "Экспорт 19 точек").trigger()
        self.assertEqual(load_tps19(target)[0]["points_19"], original)

    def test_import_drawwing_png_already_open_as_scan(self):
        from neurowings.core import landmarks19

        self._activate_lab()
        window = self._window()
        window.resize(1366, 768)
        folder = self.home / "DrawWing"
        folder.mkdir()
        path = folder / "Крыло.dw.png"
        coords = [(10 + i * 3, 12 + (i % 4) * 5) for i in range(19)]
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(v) for point in coords for v in point))
        Image.new("RGB", (240, 160), "white").save(path, pnginfo=metadata)
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
            self._action(window, "Открыть папку со сканами").trigger()
        self.assertEqual(window.current_image.path, path)
        self.assertEqual(window.current_image.landmark_mode, 8)

        original = window.current_image
        original.is_modified = True
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertIs(window.current_image, original)
        self.assertTrue(original.is_modified)
        self.assertEqual(original.landmark_mode, 8)
        self.assertIn("Сначала сохраните или отмените несохранённые правки", window.statusBar().currentMessage())

        original.is_modified = False
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")) as chooser, \
                patch.object(landmarks19, "load_drawwing_dw", wraps=landmarks19.load_drawwing_dw) as read:
            self._action(window, "Импорт 19 точек").trigger()
        self.assertIn("*.dw.png", chooser.call_args.args[3])
        read.assert_called_once_with(path)
        self.assertEqual(window.file_list.count(), 1)
        self.assertEqual(window.current_image.landmark_mode, 19)
        wing, = window.current_image.wings
        self.assertEqual([(p.x, p.y) for p in wing.points_19], coords)
        self.assertIn("Импортировано крыльев по 19 точкам: 1", window.statusBar().currentMessage())

    def test_reset_after_drawwing_png_import_restores_points_and_cv1(self):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT

        self._activate_lab()
        window = self._window()
        path = self.home / "Проба.dw.png"
        classic = [tuple(map(float, row.split())) for row in MANUAL_TPS.read_text().splitlines()[1:9]]
        extended = [(900 + i * 27, 1050 + (i % 5) * 55) for i in range(19)]
        for index, point in zip(WINGSDIG8_IN_19PT, classic):
            extended[index] = point
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(value) for point in extended for value in point))
        Image.new("RGB", (2000, 1600), "white").save(path, pnginfo=metadata)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, 0.728874, places=6)
        analysis = window.analysis_widget
        QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
        before = analysis.last_result.multivariate_result.cva_summary["CV1"]
        wing, = window.current_image.wings
        x, y = classic[4]
        window.view.point_moved.emit(0, 4, x + 80, y + 15)
        self.assertNotEqual(analysis.last_result.multivariate_result.cva_summary["CV1"], before)
        window.view.wing_reset_requested.emit(0)
        self.assertIn("возвращены к исходным", window.statusBar().currentMessage())
        self.assertEqual([(p.x, p.y) for p in wing.points], classic)
        self.assertEqual([(p.x, p.y) for p in wing.points_19], extended)
        self.assertEqual(analysis.last_result.multivariate_result.cva_summary["CV1"], before)

    def test_scan_tps19_autosave_and_rotation_keep_format_and_backup(self):
        from neurowings.core.landmarks19 import load_tps19
        from neurowings.core.project_io import save_project

        window = self._window()
        scan = self.home / "Проба.png"
        Image.new("RGB", (240, 160), "white").save(scan)
        tps = scan.with_suffix(".TPS")
        points = [(10.5 + i, 20.25 + i % 4) for i in range(19)]
        header = "LM=38\r\n"
        coordinates = "".join(f"{x} {y}\r\n".replace(".", ",") for x, y in points)
        footer = "IMAGE=Проба.png\r\nID=27\r\nSCALE=0,03\r\nCOMMENT=Пасека\r\n"
        original = (header + coordinates * 2 + footer).encode("cp1251")
        tps.write_bytes(original)
        window._load_file_paths([scan])
        self.assertFalse(window._auto_save_tps())
        self.assertEqual(tps.read_bytes(), original)
        self.assertFalse(tps.with_suffix(".TPS.bak").exists())

        # На Lab можно записать точки своего проекта в исходном формате.
        self._activate_lab()
        self.assertTrue(save_project(window.current_image, tps))
        window._load_file_paths([scan])
        self.assertFalse(window.current_image.is_external_tps)
        window.current_image.wings[0].points_19[12].x = 44.125
        self.assertTrue(window._auto_save_tps())
        saved = tps.read_bytes()
        self.assertIn(b"44,125", saved)
        self.assertTrue(saved.startswith(header.encode()))
        self.assertTrue(saved.endswith(footer.encode("cp1251")))
        before = load_tps19(tps, image_height=160)
        window._rotate_current_image_cw()
        rotated = load_tps19(tps, image_height=240)
        self.assertEqual([w["points_19"] for w in rotated],
                         [[(159 - y, x) for x, y in w["points_19"]] for w in before])
        self.assertTrue(tps.read_bytes().endswith(footer.encode("cp1251")))
        self.assertEqual(tps.with_suffix(".TPS.bak").read_bytes(), saved)
        window._load_file_paths([scan])
        self.assertEqual(window.current_image.landmark_mode, 19)
        self.assertEqual([(p.x, p.y) for p in window.current_image.wings[0].points_19],
                         rotated[0]["points_19"])

    def test_tps19_menu_and_scan_have_same_dsa(self):
        from neurowings.core.data_models import ImageData
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, save_tps19
        from neurowings.core.tps_io import load_tps_into_image

        self._activate_lab()
        photo = self.home / "scan.png"
        source = photo.with_suffix(".tps")
        Image.new("RGB", (3000, 1801)).save(photo)
        points = [(20 + i, 30 + i) for i in range(19)]
        for index, line in zip(WINGSDIG8_IN_19PT, MANUAL_TPS.read_text().splitlines()[1:9]):
            x, y = map(float, line.split())
            points[index] = (x + 0.25, y + 0.5)
        # У этого крыла округление до пикселей меняет знак угла возле нуля.
        points[WINGSDIG8_IN_19PT[7]] = (1407.5, 1503.5)
        save_tps19([points], source)
        sidecar = ImageData(path=photo)
        load_tps_into_image(sidecar, source)
        sidecar.analyze_all_wings()
        expected = sidecar.wings[0].analysis.DsA
        self.assertNotAlmostEqual(expected, 0)
        window = self._window()
        detached = self.home / "Без скана.tps"
        shutil.copyfile(source, detached)
        for path in (source, detached):
            with self.subTest(path=path.name), patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                self._action(window, "Импорт 19 точек").trigger()
                self.assertEqual(window.current_image.path, path)
                self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, expected)

    def test_move_classic_point_updates_19pt_science_result(self):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, save_tps19

        self._activate_lab()
        window = self._window()
        path = self.home / "Проба.tps"
        points = [(900 + i * 27, 1050 + (i % 5) * 55) for i in range(19)]
        for index, row in zip(WINGSDIG8_IN_19PT, MANUAL_TPS.read_text().splitlines()[1:9]):
            points[index] = tuple(map(float, row.split()))
        save_tps19([points], path)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self._action(window, "Импорт 19 точек").trigger()
        analysis = window.analysis_widget
        QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
        result = analysis.last_result.multivariate_result
        self.assertEqual(result.feature_mode, "19pt")
        before = result.centroid_result.distances.copy()
        wing, = window.current_image.wings
        index = 4
        extended = wing.points_19[WINGSDIG8_IN_19PT[index]]
        extended.is_manual = False
        x, y = wing.points[index].x + 80, wing.points[index].y + 15
        window.view.point_moved.emit(0, index, x, y)
        self.assertEqual((extended.x, extended.y, extended.is_manual), (x, y, True))
        after = analysis.last_result.multivariate_result
        self.assertEqual(after.feature_mode, "19pt")
        self.assertNotEqual(before, after.centroid_result.distances)

    def test_import_attached_aek_into_scan19_saves_eight_point_tps(self):
        from neurowings.core.aek_io import save_aek_from_image
        from neurowings.core.data_models import ImageData
        from neurowings.core.tps_io import load_tps_into_image

        window = self._window()
        tps, _ = self._open_scan19(window, owned=False)
        image = window.current_image
        self.assertEqual(image.landmark_mode, 19)
        self.assertEqual(image.tps_decimal_sep, ".")
        original = tps.read_bytes()
        aek = self.home / "Разметка.aek"
        save_aek_from_image(image, aek)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(aek), "")), \
                patch.object(QMessageBox, "information"):
            self._action(window, "Импорт разметки .aek").trigger()
        self.assertIs(window.current_image, image)
        self.assertEqual(image.source_format, "aek")
        self.assertEqual(tps.read_bytes(), original)
        self.assertEqual((image.landmark_mode, image.tps19_format, image.tps_decimal_sep), (8, None, ","))
        target = self.home / "Проба из AEK.tps"
        with patch("neurowings.ui.main_window.QMessageBox") as boxes, \
                patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
            self._select_protected_tps_copy(boxes)
            self._action(window, "Сохранить TPS").trigger()
            boxes.critical.assert_not_called()
        self.assertEqual(tps.read_bytes(), original)
        reopened = ImageData(image.path, width=image.width, height=image.height)
        load_tps_into_image(reopened, target)
        self.assertEqual(reopened.landmark_mode, 8)
        self.assertEqual(reopened.wings[0].get_active_points(), image.wings[0].get_active_points())

    @staticmethod
    def _select_protected_tps_copy(boxes):
        copy_button = object()
        boxes.return_value.addButton.side_effect = [copy_button, object(), object()]
        boxes.return_value.clickedButton.return_value = copy_button

    def test_save_copy_of_scan19_checks_license_before_and_after_file_chooser(self):
        from neurowings.core.licensing import LicenseManager
        from neurowings.core.landmarks19 import load_tps19

        window = self._window()
        source, points = self._open_scan19(window, owned=False)
        original = source.read_bytes()
        self.assertEqual(window.current_image.landmark_mode, 19)
        for tier in ("free", "expires", "lab"):
            with self.subTest(tier=tier):
                if tier != "free":
                    self._activate_lab()
                target = self.home / (tier + ".tps")

                def choose(*args, **kwargs):
                    if tier == "expires":
                        LicenseManager().clear_key()
                    return str(target), ""

                with patch("neurowings.ui.main_window.QMessageBox") as boxes, \
                        patch.object(QFileDialog, "getSaveFileName", side_effect=choose) as chooser, \
                        patch.object(window, "_check_feature", wraps=window._check_feature) as check:
                    self._select_protected_tps_copy(boxes)
                    self._action(window, "Сохранить TPS").trigger()
                    boxes.critical.assert_not_called()
                self.assertEqual([call.args for call in check.call_args_list],
                                 [("landmarks_19",)] * (1 if tier == "free" else 2))
                self.assertEqual(chooser.call_count, 0 if tier == "free" else 1)
                self.assertEqual(source.read_bytes(), original)
                if tier == "lab":
                    self.assertEqual(load_tps19(target)[0]["points_19"], points)
                else:
                    self.assertFalse(target.exists())

    def test_reset_restores_19_points_in_scan_tps_and_analysis(self):
        from neurowings.core.landmarks19 import load_tps19

        self._activate_lab()
        window = self._window()
        tps, original = self._open_scan19(window)
        analysis = window.analysis_widget
        QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
        before = analysis.last_result.multivariate_result
        self.assertEqual(before.feature_mode, "19pt")
        wing, = window.current_image.wings
        points = [(p.x, p.y, p.is_manual) for p in wing.points_19]
        point = wing.points[4]
        window.view.point_moved.emit(0, 4, point.x + 80, point.y + 15)
        self.assertNotEqual(load_tps19(tps)[0]["points_19"], original)
        self.assertNotEqual(analysis.last_result.multivariate_result.cva_summary["CV1"], before.cva_summary["CV1"])
        window.view.wing_reset_requested.emit(0)
        self.assertEqual([(p.x, p.y, p.is_manual) for p in wing.points_19], points)
        self.assertEqual(load_tps19(tps)[0]["points_19"], original)
        after = analysis.last_result.multivariate_result
        self.assertEqual(after.cva_summary, before.cva_summary)
        self.assertEqual(after.centroid_result.distances, before.centroid_result.distances)

    def test_19pt_scan_rejects_classic_add_and_bbox_and_keeps_rotation(self):
        from neurowings.core.landmarks19 import load_tps19

        window = self._window()
        tps, _ = self._open_scan19(window)
        before = tps.read_bytes()
        wing, = window.current_image.wings
        message = "В режиме 19 точек нельзя добавлять 8-точечные крылья."
        window.act_mode_add.trigger()
        for i in range(8):
            window.view.scene_clicked.emit(40 + i, 50 + i)
        self.assertEqual(window.statusBar().currentMessage(), message)
        self.assertEqual(window.adding_points, [])
        self.assertEqual(window.temp_add_items, [])
        window.act_mode_bbox.trigger()
        window.statusBar().clearMessage()
        window.view.bbox_created.emit(20, 20, 80, 80)
        self.assertEqual(window.statusBar().currentMessage(), message)
        self.assertEqual(window.current_image.wings, [wing])
        self.assertEqual(tps.read_bytes(), before)
        self._activate_lab()
        self.assertTrue(window._auto_save_tps())
        width, height = window.current_image.width, window.current_image.height
        expected = [(height - 1 - p.y, p.x) for p in wing.points_19]
        window._rotate_current_image_cw()
        self.assertEqual((window.current_image.width, window.current_image.height), (height, width))
        record, = load_tps19(tps, image_height=width)
        self.assertEqual(record["points_19"], expected)

    def test_hindwing_input_updates_drone_interpretation_and_pdf(self):
        self._activate_lab()
        window = self._window()
        self._open_sample(window)
        window.resize(1366, 768)
        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        QTest.keyClick(widget.caste_combo, Qt.Key_Down)
        QTest.mouseClick(widget.science_mode_checkbox, Qt.LeftButton)
        self.assertTrue(widget.hamuli_input.isVisible())
        QTest.keyClicks(widget.hamuli_input, "20 21 19 22")
        QTest.keyClick(widget.extra_venation_spin, Qt.Key_Up)
        hind = widget.last_result.drone_result.hindwing
        self.assertEqual(window.current_image.hamuli_counts, [20, 21, 19, 22])
        self.assertEqual(hind.mean_hamuli, 20.5)
        self.assertEqual(hind.extra_venation_pct, 25)
        scroll = widget.findChild(QScrollArea)
        viewport = scroll.viewport()
        for narrow in (False, True):
            if narrow:
                # Узкая панель и широкая подпись имитируют разницу метрик Qt.
                widget.science_mode_checkbox.setMinimumWidth(720)
                scroll.setMaximumWidth(720)
            self.app.processEvents()
            if narrow:
                self.assertGreater(scroll.widget().width(), viewport.width())
            scroll.horizontalScrollBar().setValue(0)
            self.assertLessEqual(window.width(), 1366)
            self.assertLessEqual(window.height(), 768)
            for control in (widget.hamuli_input, widget.extra_venation_spin):
                with self.subTest(narrow=narrow, control=type(control).__name__):
                    bounds = control.rect().translated(control.mapTo(viewport, QPoint(0, 0)))
                    self.assertTrue(viewport.rect().contains(bounds), f"{bounds} вне {viewport.rect()}")
                    self.assertTrue(window.rect().contains(control.mapTo(window, control.rect().bottomRight())))
                    hit = viewport.childAt(bounds.center())
                    self.assertTrue(hit is control or (hit is not None and control.isAncestorOf(hit)))
                    QTest.mouseClick(hit, Qt.LeftButton, pos=hit.mapFrom(viewport, bounds.center()))
                    self.assertTrue(control.hasFocus())
        cva = widget.last_result.multivariate_result.cva_summary
        for axis, share in zip(("CV1", "CV2"), cva["cva_explained_variance"]):
            self.assertIn(f"{axis} = {cva[axis]:.2f} ({share:.1%}", widget.v3_science_label.text())
        interpretation = window.interpretation_widget
        window.tab_widget.setCurrentWidget(interpretation)
        words = interpretation.text_edit.toPlainText()
        from neurowings.core.drone_analysis import DRONE_BREED_STANDARDS
        drone = widget.last_result.drone_result
        standard = DRONE_BREED_STANDARDS.get(drone.target_breed)
        if standard:
            self.assertIn(f"порог {standard['min_mean_ci']:.2f}", words)
        for value in ("Режим: Трутни (отцовская семья)", drone.reference_label, "< 1.40", "20.5", drone.verdict_title):
            self.assertIn(value, words)
        window.current_image.scutum_width_mm = 4.31
        for module, export in (("interpretation_widget", interpretation._export_pdf),
                               ("analysis_widget", window._export_pdf)):
            with self.subTest(module=module), patch(
                "neurowings.ui." + module + ".generate_pdf_passport"
            ) as generate, patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.home / "out.pdf"), "")), \
                    patch.object(QMessageBox, "information"):
                export()
                kwargs = generate.call_args.kwargs
                self.assertEqual(kwargs["caste"], "drone")
                self.assertEqual(kwargs["scutum_width_mm"], 4.31)
                self.assertEqual(kwargs["drone_summary"].hindwing.mean_hamuli, 20.5)
                self.assertIsNotNone(kwargs["multivariate_summary"])
        window.tab_widget.setCurrentWidget(widget)
        QTest.keyClick(widget.caste_combo, Qt.Key_Up)
        self.assertTrue(widget.hamuli_input.isHidden() or widget.hamuli_input.parentWidget().isHidden())
        self.assertFalse(widget.extra_venation_spin.isVisible())

    def test_editing_hamuli_updates_venation_percentage(self):
        self._activate_lab()
        window = self._window()
        self._open_sample(window)
        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        QTest.keyClick(widget.caste_combo, Qt.Key_Down)
        QTest.keyClicks(widget.hamuli_input, "20 21")
        QTest.keyClick(widget.extra_venation_spin, Qt.Key_Up)
        self.assertEqual(widget.last_result.drone_result.hindwing.extra_venation_pct, 50)
        QTest.keyClicks(widget.hamuli_input, " 19 22")
        QTest.keyClick(widget.hamuli_input, Qt.Key_Return)
        self.assertEqual(widget.last_result.drone_result.hindwing.extra_venation_pct, 25)
        self.assertEqual(window.current_image.extra_venation_flags, [True, False, False, False])

    def test_ai_requests_check_quota_for_both_views(self):
        from neurowings.ui.interpretation_widget import InterpretationRequest

        for kind in ("colony", "apiary"):
            calls = []
            def request(payload, *, enforce_quota=False, **kwargs):
                calls.append((kwargs["kind"], enforce_quota))
                return {"ok": False}
            with patch("neurowings.ui.interpretation_widget.request_ai_interpretation", request):
                InterpretationRequest({}, kind=kind).run()
            self.assertEqual(calls, [(kind, True)])

    def test_save_scan_scutum_and_passport_from_apiary_card(self):
        from neurowings.ui.scutum_dialog import ScutumCaliperDialog

        self._activate_lab()
        window = self._window()
        sidecar = self._open_sample(window)
        apiary = window.apiary_db_widget
        self.assertEqual(apiary.db.db_path.parent, self.home)
        window.tab_widget.setCurrentWidget(apiary)
        QTest.mouseClick(apiary.add_button, Qt.LeftButton)
        cid = apiary.current_colony_id
        self.assertIsNotNone(cid)
        apiary.tabs.setCurrentIndex(1)
        QTest.mouseClick(apiary.save_scan_button, Qt.LeftButton)
        records = apiary.db.list_morphometry_history(cid)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["sample_size"], 2)
        self.assertEqual(apiary.history_table.rowCount(), 1)

        photo = self.home / "Матка.png"
        Image.new("RGB", (320, 240), "white").save(photo)

        apiary.tabs.setCurrentIndex(0)
        QTest.mouseClick(apiary.scutum_button, Qt.LeftButton)
        dialog = window.findChild(ScutumCaliperDialog)
        self.assertIsNotNone(dialog)
        self.assertTrue(dialog.isVisible())
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(photo), "")):
            QTest.mouseClick(dialog.open_button, Qt.LeftButton)
        dialog.color_combo.setCurrentIndex(dialog.color_combo.findData("red"))
        self.assertFalse(dialog.run_auto_detect())
        self.assertFalse(dialog.btn_save.isEnabled())
        self.assertIsNone(dialog.get_measurement())
        self.assertIn("Нет валидного замера", dialog.width_label.text())
        accepted = []
        dialog.measurement_accepted.connect(accepted.append)
        dialog.accept()
        self.assertEqual(accepted, [])
        canvas = dialog.canvas
        start = canvas.image_to_widget(canvas.left_point).toPoint()
        end = start - QPoint(15, 0)
        QTest.mousePress(canvas, Qt.LeftButton, pos=start)
        QApplication.sendEvent(canvas, QMouseEvent(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=end)
        self.assertTrue(dialog.save_button.isEnabled())
        expected = dialog.get_measurement().scutum_width_mm
        window.current_image.scutum_width_mm = 3.75
        QTest.mouseClick(dialog.save_button, Qt.LeftButton)
        card = apiary.db.get_colony(cid)
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(card["scutum_width_mm"], expected)
        self.assertEqual(card["opalith_color"], "red")
        self.assertAlmostEqual(window.current_image.scutum_width_mm, 3.75)

        self._action(window, "Скутум-калибр матки").trigger()
        menu_dialog = next(d for d in window.findChildren(ScutumCaliperDialog) if d.isVisible())
        self.assertFalse(menu_dialog.btn_save.isEnabled())
        menu_dialog.load_image(photo)
        menu_dialog.radius_spin.stepUp()
        menu_width = menu_dialog.get_measurement().scutum_width_mm
        menu_dialog.load_image(photo)
        self.assertFalse(menu_dialog.btn_save.isEnabled())
        menu_dialog.radius_spin.stepUp()
        QTest.mouseClick(menu_dialog.btn_save, Qt.LeftButton)
        self.assertAlmostEqual(window.current_image.scutum_width_mm, menu_width)
        self.assertAlmostEqual(apiary.db.get_colony(cid)["scutum_width_mm"], expected)

        apiary.tabs.setCurrentIndex(3)
        target = self.home / "Паспорт семьи.pdf"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "PDF (*.pdf)")):
            QTest.mouseClick(apiary.export_button, Qt.LeftButton)
        self.assertTrue(target.read_bytes().startswith(b"%PDF-"))
        self.assertEqual(sidecar.read_bytes(), MANUAL_TPS.read_bytes())

    def test_scutum_save_rechecks_license_in_open_dialog(self):
        from neurowings.core.licensing import LicenseManager
        from neurowings.ui.scutum_dialog import ScutumCaliperDialog

        self._activate_lab()
        window = self._window()
        window.resize(1366, 768)
        self._open_sample(window)
        apiary = window.apiary_db_widget
        colony_id = apiary.db.upsert_colony("Семья с замером", scutum_width_mm=4.25)
        window.current_image.scutum_width_mm = 3.75
        photo = self.home / "Матка.png"
        Image.new("RGB", (320, 240), "white").save(photo)
        for target in (colony_id, None):
            with self.subTest(colony=target):
                self._activate_lab()
                window._open_scutum_caliper_dialog(target)
                dialog = next(d for d in window.findChildren(ScutumCaliperDialog) if d.isVisible())
                dialog.load_image(photo)
                dialog.radius_spin.stepUp()
                self.assertTrue(dialog.save_button.isEnabled())
                LicenseManager().clear_key()
                QTest.mouseClick(dialog.save_button, Qt.LeftButton)
                self.assertIn("Pro", window.statusBar().currentMessage())
                self.assertEqual(apiary.db.get_colony(colony_id)["scutum_width_mm"], 4.25)
                self.assertEqual(window.current_image.scutum_width_mm, 3.75)

    def test_merged_morphometry_uses_checked_scans(self):
        self._activate_lab()
        window = self._window()
        first = self._open_sample(window, scan_count=3).with_suffix(".jpg")
        for index in range(window.file_list.count()):
            window.file_list.item(index).setCheckState(Qt.Checked if index < 2 else Qt.Unchecked)
        window.chk_single_wing.click()
        apiary = window.apiary_db_widget
        window.tab_widget.setCurrentWidget(apiary)
        QTest.mouseClick(apiary.add_button, Qt.LeftButton)
        apiary.tabs.setCurrentIndex(1)
        QTest.mouseClick(apiary.save_scan_button, Qt.LeftButton)
        row, = apiary.db.list_morphometry_history(apiary.current_colony_id)
        expected = [str(first), str(first.parent / "z_scan_1.jpg")]
        self.assertEqual(row["sample_size"], 4)
        self.assertEqual(row["source_path"].splitlines(), expected)
        self.assertEqual(json.loads(row["payload_json"])["source_paths"], expected)

    def test_modes_and_apiary_fit_1366_by_768(self):
        window = self._window()
        window.resize(1366, 768)
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        self.app.processEvents()
        self.assertLessEqual(window.width(), 1366)
        self.assertLessEqual(window.height(), 768)
        for control in (analysis.caste_combo, analysis.science_mode_checkbox):
            self.assertTrue(control.isVisible())
            self.assertTrue(window.rect().contains(control.mapTo(window, QPoint(0, 0))))
            self.assertTrue(window.rect().contains(control.mapTo(window, control.rect().bottomRight())))
        apiary = window.apiary_db_widget
        window.tab_widget.setCurrentWidget(apiary)
        self.app.processEvents()
        self.assertTrue(apiary.add_button.isVisible())
        self.assertTrue(window.rect().contains(apiary.add_button.mapTo(window, apiary.add_button.rect().bottomRight())))

    def test_license_free_pro_free(self):
        from neurowings.core.licensing import LicenseManager, sign_license_key
        from neurowings.ui.dialogs import LicenseDialog

        secret = os.urandom(32)
        manager = LicenseManager(self.home / "license.json", self.home / "usage.json", secret)
        key = sign_license_key({
            "v": 1, "tier": "pro", "owner": "Тестовая пасека", "id": "NWK-smoke",
            "issued": "2020-01-01", "expires": None,
        }, secret)
        dialog = LicenseDialog(license_manager=manager)
        self.addCleanup(self._close, dialog)
        dialog.show()
        self.assertIn("Free", dialog.tier_label.text())
        self.assertIn("15", dialog.quota_label.text())
        dialog.key_edit.setText(key)
        QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
        self.assertEqual(manager.get_status()["tier"], "pro")
        self.assertIn("Pro", dialog.tier_label.text())
        self.assertIn("300", dialog.quota_label.text())
        QTest.mouseClick(dialog.reset_button, Qt.LeftButton)
        self.assertEqual(manager.get_status()["tier"], "free")
        self.assertIn("Free", dialog.tier_label.text())
        self.assertIn("15", dialog.quota_label.text())
        self.assertFalse(manager.license_path.exists())
        QTest.mouseClick(dialog.close_button, Qt.LeftButton)
        self.assertFalse(dialog.isVisible())

    def test_free_tier_reports_unavailable_features_without_modal_dialogs(self):
        window = self._window()
        self.assertFalse((self.home / ".neurowings_apiary.sqlite3").exists())
        window.resize(1366, 768)
        page = window.apiary_db_widget
        window.tab_widget.setCurrentWidget(page)
        self.assertIn("Pro", page.status_label.text())
        self.assertTrue(page.isEnabled())
        page.status_label.clear()
        window.statusBar().clearMessage()
        QTest.mouseClick(page.add_button, Qt.LeftButton)
        self.assertEqual(page.db.list_colonies(), [])
        self.assertIsNone(page.current_colony_id)
        self.assertIn("Pro", page.status_label.text())
        self.assertIn("Pro", window.statusBar().currentMessage())
        with patch.object(QFileDialog, "getOpenFileName") as chooser:
            self._action(window, "Импорт 19 точек").trigger()
        chooser.assert_not_called()
        self.assertIn("Lab", window.statusBar().currentMessage())
        self._action(window, "Скутум-калибр матки").trigger()
        self.assertIn("Pro", window.statusBar().currentMessage())

    def test_free_tier_cannot_append_scan_to_existing_colony(self):
        from neurowings.core.apiary_db import ApiaryDB

        with ApiaryDB() as existing:
            colony_id = existing.upsert_colony("Семья с прошлогодними замерами")
        window = self._window()
        window.resize(1366, 768)
        self._open_sample(window)
        page = window.apiary_db_widget
        page.refresh_colonies(colony_id)
        self.assertEqual(page.name_edit.text(), "Семья с прошлогодними замерами")
        self.assertTrue(page.name_edit.isReadOnly())
        with self.assertRaises(PermissionError):
            page.db.upsert_colony(colony_id=colony_id, name="Замена")
        window.tab_widget.setCurrentWidget(page)
        page.tabs.setCurrentIndex(1)
        QTest.mouseClick(page.save_scan_button, Qt.LeftButton)
        self.assertEqual(page.db.list_morphometry_history(colony_id), [])
        self.assertIn("Pro", page.status_label.text())

    def test_license_dialog_updates_modes_and_db_in_the_open_window(self):
        from neurowings.core.licensing import sign_license_key
        from neurowings.ui.dialogs import LicenseDialog

        secret = os.urandom(32).hex()
        self.enterContext(patch.dict(os.environ, {"NEUROWINGS_LICENSE_SECRET": secret}))
        window = self._window()
        self._open_sample(window)
        page = window.apiary_db_widget
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        for tier in ("pro", "lab"):
            self._action(window, "Тариф и лицензия").trigger()
            dialog = window.findChild(LicenseDialog)
            key = sign_license_key({"v": 1, "tier": tier, "owner": "Тест", "id": "NWK-live",
                                    "issued": "2020-01-01", "expires": None}, secret)
            dialog.key_edit.setText(key)
            QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
            self.assertFalse(page.db.read_only)
            self.assertFalse(page.name_edit.isReadOnly())
            QTest.mouseClick(dialog.close_button, Qt.LeftButton)
            self.app.sendPostedEvents(None, QEvent.DeferredDelete)
            QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
            QTest.mouseClick(analysis.science_mode_checkbox, Qt.LeftButton)
            self.assertEqual(window.caste, "drone")
            self.assertEqual(window.science_mode, tier == "lab")
            self._action(window, "Тариф и лицензия").trigger()
            dialog = window.findChild(LicenseDialog)
            QTest.mouseClick(dialog.reset_button, Qt.LeftButton)
            self.assertEqual(window.caste, "worker")
            self.assertFalse(window.science_mode)
            self.assertEqual(analysis.caste_combo.currentData(), "worker")
            self.assertFalse(analysis.science_mode_checkbox.isChecked())
            self.assertEqual(window.current_image.caste, "worker")
            self.assertFalse(window.current_image.science_mode)
            self.assertTrue(page.db.read_only)
            self.assertTrue(page.name_edit.isReadOnly())
            QTest.mouseClick(dialog.close_button, Qt.LeftButton)
            self.app.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_self_method_calls_resolve_in_ui_modules(self):
        missing = []
        for name in UI_MODULES:
            module = importlib.import_module("neurowings.ui." + name)
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
                runtime_class = getattr(module, cls.name)
                for node in ast.walk(cls):
                    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                        continue
                    receiver = node.func.value
                    if isinstance(receiver, ast.Name) and receiver.id == "self":
                        if not callable(getattr(runtime_class, node.func.attr, None)):
                            missing.append(f"{name}.py:{node.lineno} {cls.name}.{node.func.attr}")
        self.assertFalse(missing, "\n".join(missing))

    def test_hindwing_input_and_scutum_save_external_project(self):
        from neurowings.ui.scutum_dialog import ScutumCaliperDialog

        self._activate_lab()
        window = self._window()
        tps = self._open_sample(window)
        digest = hashlib.sha256(tps.read_bytes()).digest()
        project = tps.with_suffix(".nw.json")
        analysis = window.analysis_widget
        window.tab_widget.setCurrentWidget(analysis)
        QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
        analysis.hamuli_input.setText("20; 22")
        QTest.keyClick(analysis.extra_venation_spin, Qt.Key_Up)
        analysis.hamuli_input.selectAll()
        QTest.keyClicks(analysis.hamuli_input, "999")
        QTest.keyClick(analysis.hamuli_input, Qt.Key_Return)
        self.assertEqual(window.current_image.hamuli_counts, [20, 22])
        for value in ("-3 20.5 22", "abc", "0", "999"):
            with self.subTest(value=value):
                analysis.hamuli_input.setText(value)
                self.assertEqual(window.current_image.hamuli_counts, [20, 22])
                self.assertTrue(analysis.hamuli_input.toolTip())
                self.assertTrue(analysis.hamuli_input.styleSheet())
                self.assertIn("60", analysis.v3_science_label.text())
        analysis.hamuli_input.setText("1, 60")
        self.assertFalse(analysis.hamuli_input.styleSheet())
        saved = json.loads(project.read_text("utf-8"))
        self.assertEqual(saved["hamuli_counts"], [1, 60])
        self.assertEqual(saved["extra_venation_flags"], [True, False])

        self._action(window, "Скутум-калибр матки").trigger()
        dialog = window.findChild(ScutumCaliperDialog)
        dialog.load_image(window.current_image.path)
        dialog.radius_spin.stepUp()
        width = dialog.get_measurement().scutum_width_mm
        QTest.mouseClick(dialog.save_button, Qt.LeftButton)
        saved = json.loads(project.read_text("utf-8"))
        self.assertEqual(saved["scutum_width_mm"], width)
        self.assertEqual(saved["tps_origin"], "external")
        self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), digest)

    def test_imported_coordinate_samples_restore_measurements_by_source_hash(self):
        from neurowings.core.landmarks19 import save_drawwing_dw, save_identifly_csv

        self._activate_lab()
        source_dir = self.home / "Промеры"
        source_dir.mkdir()
        points = [(10 + i * 3, 10 + (i % 5) * 7) for i in range(19)]
        sources = [source_dir / ("family" + suffix) for suffix in (".csv", ".dw", ".txt", ".dw.png", ".aek")]
        save_identifly_csv([points], sources[0])
        for path in sources[1:3]:
            save_drawwing_dw([points], path)
        info = PngImagePlugin.PngInfo()
        info.add_text("landmarks", " ".join(str(v) for point in points for v in point))
        Image.new("RGB", (240, 160)).save(sources[3], pnginfo=info)
        sources[4].write_text("missing.jpg\n600\n1000\n1000\n8\n0\n0\n0\n"
                              + "".join(f"{x} {y}\n" for x, y in points[:8]))
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]

        def import_sample(window, path):
            if path.suffix == ".aek":
                self.assertTrue(window.import_aek_file(path, interactive=False))
            else:
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                    self._action(window, "Импорт 19 точек").trigger()
            self.assertEqual(window.current_image.path, path)
            return window.current_image

        window = self._window()
        for i, path in enumerate(sources):
            image = import_sample(window, path)
            image.scutum_width_mm = 4.0 + i / 10
            image.hamuli_counts = [20, 21 + i]
            image.extra_venation_flags = [True, False]
            window.analysis_widget.family_details_changed.emit("Пасека", path.name)
        self._close(window)
        reopened = self._window()
        for i, (path, digest) in enumerate(zip(sources, hashes)):
            with self.subTest(path=path.name):
                image = import_sample(reopened, path)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                sidecar = path.with_name(path.name + ".nw.json")
                saved = json.loads(sidecar.read_text(encoding="utf-8"))
                self.assertEqual(digest, saved["source_sha256"])
                self.assertEqual((image.apiary, image.notes), ("Пасека", path.name))
                self.assertEqual(image.hamuli_counts, [20, 21 + i])
                self.assertEqual(image.extra_venation_flags, [True, False])
                self.assertEqual(image.scutum_width_mm, 4.0 + i / 10)

        path = sources[0]
        sidecar = path.with_name(path.name + ".nw.json")
        previous = sidecar.read_bytes()
        save_identifly_csv([[(x + 1, y) for x, y in points]], path)
        reopened._save_family_project(reopened.images[str(path)])
        self.assertEqual(sidecar.read_bytes(), previous)
        self._close(reopened)
        fresh = import_sample(self._window(), path)
        self.assertEqual(fresh.notes, "")
        self.assertIsNone(fresh.scutum_width_mm)

    def test_manual_scutum_preserves_mark_color_and_saves_queen_number(self):
        from neurowings.ui.scutum_dialog import ScutumCaliperDialog

        self._activate_lab()
        window = self._window()
        tps = self._open_sample(window)
        page = window.apiary_db_widget
        cid = page.db.upsert_colony("Семья", opalith_color="red", queen_number="1")
        photo = self.home / "Матка.png"
        Image.new("RGB", (320, 240), "white").save(photo)

        for target, number in ((cid, "42"), (None, "18")):
            window._open_scutum_caliper_dialog(target)
            dialog = next(d for d in window.findChildren(ScutumCaliperDialog) if d.isVisible())
            dialog.load_image(photo)
            self.assertFalse(dialog.run_auto_detect())
            dialog.radius_spin.stepUp()
            dialog.queen_number_edit.setText(number)
            self.assertFalse(dialog.get_measurement().opalith_color)
            QTest.mouseClick(dialog.save_button, Qt.LeftButton)
        card = page.db.get_colony(cid)
        self.assertEqual((card["opalith_color"], card["queen_number"]), ("red", "42"))
        self.assertEqual(window.current_image.queen_number, "18")
        self.assertEqual(json.loads(tps.with_suffix(".nw.json").read_text())["queen_number"], "18")

    def test_same_stem_scans_reopen_with_their_own_measurements(self):
        folder = self.home / "Без TPS"
        folder.mkdir()
        sources = [folder / "sample.jpg", folder / "sample.png"]
        for path in sources:
            Image.new("RGB", (240, 160), "white").save(path)

        def open_folder(window):
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(folder)):
                self._action(window, "Открыть папку со сканами").trigger()

        window = self._window()
        open_folder(window)
        for row, path in enumerate(sources):
            window.file_list.setCurrentRow(row)
            self.assertEqual(window.current_image.path, path)
            window.current_image.scutum_width_mm = 4.1 + row
            window.analysis_widget.queen_number_changed.emit(str(row + 10))
        self._close(window)
        reopened = self._window()
        open_folder(reopened)
        for row, path in enumerate(sources):
            reopened.file_list.setCurrentRow(row)
            image = reopened.current_image
            self.assertEqual(image.path, path)
            self.assertEqual(image.scutum_width_mm, 4.1 + row)
            self.assertEqual(image.queen_number, str(row + 10))
        self.assertFalse(sources[0].with_suffix(".tps").exists())

    def test_ui_uses_short_hyphens(self):
        paths = [ROOT / "neurowings" / "ui" / (name + ".py") for name in UI_MODULES]
        for path in [*paths, Path(__file__)]:
            with self.subTest(path=path.name):
                self.assertNotRegex(path.read_text(encoding="utf-8"), "[\u2013\u2014]")

    def test_scan_export_and_import_keeps_positive_discoidal_shift(self):
        self._activate_lab()
        window = self._window()
        source, _ = self._open_scan19(window)
        digest = hashlib.sha256(source.read_bytes()).digest()
        for ext, label in ((".csv", "IdentiFly CSV (*.csv)"), (".dw", "DrawWing (*.dw *.txt)"),
                           (".txt", "DrawWing (*.dw *.txt)")):
            with self.subTest(ext=ext):
                window._load_file_paths([source.with_suffix(".png")])
                self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, 0.728874, places=6)
                target = self.home / ("export" + ext)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), label)):
                    self._action(window, "Экспорт 19 точек").trigger()
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(target), "")):
                    self._action(window, "Импорт 19 точек").trigger()
                self.assertEqual(window.current_image.path, target)
                self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, 0.728874, places=6)
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), digest)

    def test_science_label_counts_only_measured_19pt_wings(self):
        from neurowings.core.data_models import Wing

        self._activate_lab()
        window = self._window()
        self._open_scan19(window)
        image = window.current_image
        points = image.wings[0].points
        image.wings.extend(Wing(points=points.copy()) for _ in range(23))
        image.analyze_all_wings()
        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        QTest.mouseClick(widget.science_mode_checkbox, Qt.LeftButton)
        self.assertEqual(widget.last_result.valid_count, 24)
        self.assertEqual(widget.last_result.multivariate_result.valid_wing_count, 1)
        self.assertIn("учтено крыльев: 1 из 24", widget.v3_science_label.text().lower())

    def test_reducing_hamuli_limits_venation_to_measured_hindwings(self):
        self._activate_lab()
        window = self._window()
        self._open_sample(window)
        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        QTest.keyClick(widget.caste_combo, Qt.Key_Down)
        QTest.keyClicks(widget.hamuli_input, "20 21 19 22")
        QTest.keyClick(widget.hamuli_input, Qt.Key_Return)
        for _ in range(3):
            QTest.keyClick(widget.extra_venation_spin, Qt.Key_Up)
        widget.hamuli_input.selectAll()
        QTest.keyClicks(widget.hamuli_input, "20 21")
        QTest.keyClick(widget.hamuli_input, Qt.Key_Return)
        self.assertEqual(widget.extra_venation_spin.maximum(), 2)
        self.assertEqual(widget.extra_venation_spin.value(), 2)
        self.assertEqual(window.current_image.extra_venation_flags, [True, True])
        self.assertIn("2 из 2 крыльев (100.0%)", widget.v3_science_label.text())
        widget.hamuli_input.selectAll()
        QTest.keyClick(widget.hamuli_input, Qt.Key_Backspace)
        QTest.keyClick(widget.hamuli_input, Qt.Key_Return)
        self.assertGreater(widget.extra_venation_spin.value(), 0)
        self.assertEqual(window.current_image.extra_venation_flags, [])
        self.assertIsNone(widget.last_result.drone_result.hindwing.extra_venation_pct)
        self.assertIn("введите", widget.v3_science_label.text().lower())

    def test_sibling_tps_belongs_only_to_its_scan(self):
        from neurowings.core.tps_io import load_tps_into_image

        jpg = self.home / "sample.jpg"
        png = self.home / "sample.png"
        for scan in (jpg, png):
            Image.new("RGB", (3000, 1800), "white").save(scan)
        window = self._window()
        window._load_file_paths([jpg, png])
        window.analysis_widget.queen_number_changed.emit("17")
        window.file_list.setCurrentRow(1)
        window.analysis_widget.queen_number_changed.emit("42")
        window.file_list.setCurrentRow(0)
        load_tps_into_image(window.current_image, MANUAL_TPS)
        self.assertTrue(window._save_tps(window.current_image))
        tps = jpg.with_suffix(".tps")
        original = hashlib.sha256(tps.read_bytes()).digest()

        self._close(window)
        reopened = self._window()
        reopened._load_file_paths([jpg, png])
        self.assertEqual(reopened.current_image.queen_number, "17")
        self.assertTrue(reopened.current_image.wings)
        reopened.file_list.setCurrentRow(1)
        image = reopened.current_image
        self.assertEqual(image.queen_number, "42")
        self.assertFalse(image.wings)
        reopened.analysis_widget.queen_number_changed.emit("43")
        metadata = json.loads((self.home / "sample.png.nw.json").read_text("utf-8"))
        self.assertEqual(metadata["queen_number"], "43")
        self.assertIsNone(metadata["tps_sha256"])
        load_tps_into_image(image, MANUAL_TPS)
        self.assertFalse(reopened._auto_save_tps(image))
        self.assertFalse(reopened._save_tps(image))
        reopened._transform_current_image_orientation("fliph")
        self.assertIn("другого скана", reopened.statusBar().currentMessage())
        self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), original)

    def test_drawwing_table_change_invalidates_saved_measurements(self):
        from neurowings.core.landmarks19 import save_drawwing_dw

        self._activate_lab()
        window = self._window()
        png = self.home / "family.dw.png"
        table = self.home / "family.txt"
        sidecar = self.home / "family.dw.png.nw.json"
        Image.new("RGB", (240, 160), "white").save(png)
        png_bytes = png.read_bytes()
        points = [(10 + i * 3, 10 + (i % 5) * 7) for i in range(19)]
        save_drawwing_dw([points], table)

        def import_png():
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(png), "")):
                self._action(window, "Импорт 19 точек").trigger()
            self.assertEqual(window.current_image.path, png)
            return window.current_image

        image = import_png()
        image.scutum_width_mm = 4.2
        image.hamuli_counts = [20, 21]
        window.analysis_widget.queen_number_changed.emit("17")
        saved = sidecar.read_bytes()
        self._close(window)
        window = self._window()
        image = import_png()
        self.assertEqual((image.queen_number, image.scutum_width_mm, image.hamuli_counts),
                         ("17", 4.2, [20, 21]))

        changed = [(x + 2, y + 3) for x, y in points]
        save_drawwing_dw([changed], table)
        window.analysis_widget.queen_number_changed.emit("18")
        self.assertEqual(sidecar.read_bytes(), saved)
        image = import_png()
        self.assertEqual([(p.x, p.y) for p in image.wings[0].points_19], changed)
        self.assertEqual((image.queen_number, image.scutum_width_mm, image.hamuli_counts),
                         ("", None, []))
        self.assertEqual(png.read_bytes(), png_bytes)

    def test_sibling_project_reserves_tps_name_before_first_save(self):
        from neurowings.core.tps_io import load_tps_into_image

        png = self.home / "sample.png"
        jpg = self.home / "sample.jpg"
        for scan in (png, jpg):
            Image.new("RGB", (3000, 1800), "white").save(scan)
        window = self._window()
        window._load_file_paths([png, jpg])
        window.analysis_widget.queen_number_changed.emit("42")
        window.file_list.setCurrentRow(1)
        window.analysis_widget.queen_number_changed.emit("17")
        image = window.current_image
        self.assertEqual(image.path, jpg)
        load_tps_into_image(image, MANUAL_TPS)
        self.assertFalse(window._auto_save_tps(image))
        self.assertFalse(window._save_tps(image))
        self.assertFalse(png.with_suffix(".tps").exists())
        window._save_family_project(image)
        window._load_file_paths([png, jpg])
        self.assertEqual(window.images[str(jpg)].queen_number, "17")
        self.assertEqual(window.images[str(png)].queen_number, "42")
