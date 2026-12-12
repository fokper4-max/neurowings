"""Regression tests for the NeuroWings 2.7.5 desktop QA findings."""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from PyQt5.QtCore import QPoint, QTimer, Qt
from PyQt5.QtGui import QColor
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialogButtonBox,
    QFileDialog,
    QMessageBox,
    QPushButton,
)

from neurowings.core.breed_standards import (
    apply_breed_entries,
    get_all_breed_entries,
    get_default_breed_entries,
    load_custom_breed_standards,
)
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.constants import APP_GITHUB_RELEASES_HTML_URL
from neurowings.core.data_models import ImageData, Wing, WingAnalysis, WingPoint
from neurowings.core.pdf_passport import generate_pdf_passport
from neurowings.core.tps_io import load_tps_into_image, save_tps_from_image
from neurowings.core.update_manager import UpdateError, download_update
from neurowings.ui.analysis_widget import AnalysisWidget
from neurowings.ui.batch_widget import BatchResultsWidget
from neurowings.ui.breed_standards_dialog import BreedStandardsDialog
from neurowings.ui.dialogs import PointSettingsDialog
from neurowings.ui.graphs_widget import GraphsWidget, plt
from neurowings.ui.interpretation_widget import GlobalInterpretationWidget
from neurowings.ui.main_window import MainWindow


class TestCanvasQA275(unittest.TestCase):
    points = ((16, 48), (81, 42), (43, 41), (24, 42),
              (42, 29), (51, 24), (56, 25), (40, 11))

    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.sandbox = tempfile.TemporaryDirectory(dir=Path.home())
        self.addCleanup(self.sandbox.cleanup)
        self.folder = Path(self.sandbox.name)
        fake_home = patch('neurowings.ui.main_window.Path.home', return_value=self.folder)
        fake_home.start()
        self.addCleanup(fake_home.stop)
        models = patch.object(MainWindow, '_load_models')
        models.start()
        self.addCleanup(models.stop)
        self.window = self.new_window()

    def new_window(self):
        window = MainWindow()
        self.addCleanup(window.close)
        return window

    def sample(self, name='Скан с длинным именем для испытаний.jpg', sep='.', id_value=1, count=1):
        image = self.folder / name
        Image.new('RGB', (110, 65), 'white').save(image)
        tps = image.with_suffix('.tps')
        if count:
            coords = [f'{x:.5f} {65-y+offset:.5f}'.replace('.', sep)
                      for offset in range(count) for x, y in self.points]
            lines = [f'LM={8 * count}', *coords, f'IMAGE={name}', f'ID={id_value}',
                     'SCALE=0.01', 'COMMENT=Ручная разметка']
            tps.write_bytes(('\r\n'.join(lines) + '\r\n').encode('cp1251'))
        return image, tps

    def choose(self, fragment, action):
        def fake_exec(box):
            for button in box.buttons():
                if fragment in button.text():
                    button.click()
                    return box.result()
            box.reject()
            return box.result()
        with patch.object(QMessageBox, "exec_", fake_exec):
            return action()

    def test_c11_stale_project_and_c30_unmarked_comma_tps_remain_protected(self):
        for sep, stale in (('.', True), (',', False)):
            with self.subTest(separator=sep, stale=stale):
                image, tps = self.sample(sep + ' scan.jpg', sep=sep, id_value=0, count=2)
                if stale:
                    tps.with_suffix('.nw.json').write_text(json.dumps({
                        'schema': 1, 'image': image.name, 'tps_origin': 'neurowings',
                        'tps_sha256': '0' * 64,
                    }))
                before = hashlib.sha256(tps.read_bytes()).hexdigest()
                self.window._load_file_paths([image])
                self.assertTrue(self.window.current_image.is_external_tps)
                self.window.wings_table.item(0, 0).setCheckState(Qt.Unchecked)
                self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), before)
                self.window._load_file_paths([image])
                self.assertTrue(self.window.current_image.is_external_tps)
                self.assertFalse(self.window.current_image.wings[0].is_enabled)
                self.window._on_point_moved(1, 3, 30, 39)
                self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), before)
                self.assertFalse(tps.with_name(tps.name + '.bak').exists())
                self.assertFalse(self.choose('Отмена', lambda: self.window._save_tps(self.window.current_image)))

    def test_c11_cancel_protected_save_leaves_the_edited_window_open(self):
        image, tps = self.sample()
        source = tps.read_bytes()
        self.window._load_file_paths([image])
        self.window._on_point_moved(0, 3, 31, 41)
        self.window.show()
        self.app.setActiveWindow(self.window)
        self.app.processEvents()
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "test-visible"}):
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Save):
                self.assertFalse(self.choose("Отмена", self.window.close))
        self.assertEqual(tps.read_bytes(), source)
        self.assertTrue(self.window.isVisible())
        self.assertTrue(self.window.current_image.is_modified)

    def test_c24_rotated_copy_and_confirmed_overwrite_survive_reopen(self):
        for option in ('копию', 'обновить .tps'):
            with self.subTest(option=option):
                image, tps = self.sample(option + '.jpg')
                original = (image.read_bytes(), tps.read_bytes())
                self.window._load_file_paths([image])
                previous = self.window.current_image.wings[0].analysis
                self.choose(option, self.window._rotate_current_image_cw)
                path = self.window.current_image.path
                if option == 'копию':
                    self.assertNotEqual(path, image)
                    self.assertEqual((image.read_bytes(), tps.read_bytes()), original)
                else:
                    self.assertEqual(path, image)
                    self.assertEqual(image.with_name(image.name + '.bak').read_bytes(), original[0])
                    self.assertEqual(tps.with_name(tps.name + '.bak').read_bytes(), original[1])
                self.window._load_file_paths([path])
                wing = self.window.current_image.wings[0]
                self.assertEqual(wing.get_active_points(), [(64-y, x) for x, y in self.points])
                for attr in ('CI', 'DsA', 'HI'):
                    self.assertAlmostEqual(getattr(wing.analysis, attr), getattr(previous, attr), places=7)

    def test_c24_owned_rotation_and_flip_keep_original_backup(self):
        image, tps = self.sample(count=0)
        original = image.read_bytes()
        self.window._load_file_paths([image])
        from neurowings.core.data_models import Wing, WingPoint
        self.window.current_image.wings = [Wing(points=[WingPoint(x, y) for x, y in self.points])]
        self.assertTrue(self.window._auto_save_tps())
        self.window._rotate_current_image_cw()
        self.window._load_file_paths([image])
        rotated = self.window.current_image.wings[0].analysis
        self.window._transform_current_image_orientation('fliph')
        self.window._load_file_paths([image])
        flipped = self.window.current_image.wings[0].analysis
        self.assertAlmostEqual(rotated.DsA, flipped.DsA, places=7)
        self.assertEqual(image.with_name(image.name + '.bak').read_bytes(), original)

    def test_c24_interrupted_rotation_restores_jpeg_tps_and_project(self):
        from neurowings.core import image_orientation
        image, tps = self.sample()
        self.window._load_file_paths([image])
        self.window.wings_table.item(0, 0).setCheckState(Qt.Unchecked)
        project = tps.with_suffix(".nw.json")
        originals = {path: path.read_bytes() for path in (image, tps, project)}
        replace = image_orientation.os.replace

        def interrupt(staged, destination):
            if destination == tps:
                raise OSError("Ошибка записи в тесте")
            return replace(staged, destination)

        with patch.object(image_orientation.os, "replace", side_effect=interrupt):
            with patch.object(QMessageBox, "warning") as warning:
                self.choose("обновить .tps", self.window._rotate_current_image_cw)
                warning.assert_called_once()
        self.assertEqual({path: path.read_bytes() for path in originals}, originals)
        self.assertTrue(self.window.current_image.is_external_tps)

    def test_c24_fractional_landmarks_preserve_indices(self):
        from neurowings.core.data_models import Wing, WingPoint
        image, tps = self.sample(count=0)
        data = ImageData(image, wings=[Wing(points=[WingPoint(x + .5, y + .5) for x, y in self.points])],
                         width=110, height=65, tps_decimal_sep=".")
        save_tps_from_image(data, tps, integer_pixels=False)
        self.window._load_file_paths([image])
        old = self.window.current_image.wings[0].analysis
        self.choose("копию", self.window._rotate_current_image_ccw)
        self.window._load_file_paths([self.window.current_image.path])
        rotated = self.window.current_image.wings[0].analysis
        for attr in ("CI", "DsA", "HI"):
            self.assertAlmostEqual(getattr(rotated, attr), getattr(old, attr), places=9)

    def test_c32_save_retains_nonzero_id(self):
        image, tps = self.sample()
        source = tps.read_bytes()
        data = ImageData(image)
        load_tps_into_image(data, tps)
        self.window._load_file_paths([image])
        self.assertTrue(self.choose("Перезаписать", lambda: self.window._save_tps(self.window.current_image)))
        self.assertIn(b'ID=1\r\n', tps.read_bytes())
        self.assertEqual(tps.with_name(tps.name + '.bak').read_bytes(), source)

    def test_c05_c06_c07_bad_files_and_c36_replay(self):
        image, tps = self.sample()
        empty = self.folder / 'Пустой.jpg'
        corrupt = self.folder / 'Битый.jpg'
        empty.touch()
        corrupt.write_bytes(b'bad file')
        for path in (empty, corrupt):
            with self.subTest(path=path.name):
                self.window._load_file_paths([path])
                self.assertNotIn(str(path), self.window.images)
                self.assertIn(path.name, self.window.statusBar().currentMessage())
        tps.write_bytes(b'This is not TPS')
        self.window._load_file_paths([image])
        self.assertEqual(self.window.current_image.path, image)
        self.assertIn(tps.name, self.window.statusBar().currentMessage())
        self.window._on_p4_style_changed('vein_axes')
        self.window.tab_widget.setCurrentWidget(self.window.graphs_widget)
        self.app.processEvents()

    def test_c16_redo_shortcuts_and_new_edit_invalidates_redo(self):
        image, _ = self.sample()
        self.window._load_file_paths([image])
        self.window.show()
        self.app.setActiveWindow(self.window)
        self.app.processEvents()
        for key, mods in ((Qt.Key_Y, Qt.ControlModifier), (Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)):
            self.window._on_point_moved(0, 3, 31, 30)
            QTest.keyClick(self.window, Qt.Key_Z, Qt.ControlModifier)
            self.assertEqual(self.window.current_image.wings[0].get_active_points()[3], self.points[3])
            QTest.keyClick(self.window, key, mods)
            self.assertEqual(self.window.current_image.wings[0].get_active_points()[3], (31, 30))
            self.window._undo_edit()
        self.window._on_point_moved(0, 3, 33, 31)
        self.window._redo_edit()
        self.assertEqual(self.window.current_image.wings[0].get_active_points()[3], (33, 31))

    def test_c31_tooltip_and_c33_check_does_not_zoom(self):
        image, _ = self.sample()
        self.window._load_file_paths([image])
        self.window.show()
        self.app.processEvents()
        self.assertEqual(self.window.file_list.item(0).toolTip(), image.name)
        table = self.window.wings_table
        self.window.view.fit_in_view()
        before = self.window.view.transform().m11()
        cell = table.visualItemRect(table.item(0, 0))
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=QPoint(cell.left() + 9, cell.center().y()))
        self.assertFalse(self.window.current_image.wings[0].is_enabled)
        self.assertEqual(self.window.view.transform().m11(), before)
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(table.item(0, 2)).center())
        self.assertAlmostEqual(self.window.view.transform().m11(), 1.6)

    def test_c35_template_has_no_breed_until_all_landmarks_are_set(self):
        image, tps = self.sample(count=0)
        self.window._load_file_paths([image])
        self.window._on_bbox_created(10, 6, 97, 60)
        wing = self.window.current_image.wings[0]
        self.assertFalse(wing.analysis.is_valid)
        self.assertIn('Шаблон', wing.analysis.invalid_reason)
        self.assertFalse(tps.exists())
        for index, (x, y) in enumerate(self.points):
            self.window._on_point_moved(0, index, x, y)
        self.assertTrue(wing.analysis.is_valid)
        self.assertTrue(tps.exists())

    def test_p01_window_uses_requested_width(self):
        self.window.show()
        for width, height in ((1366, 768), (1600, 950)):
            self.window.resize(width, height)
            self.app.processEvents()
            self.assertLessEqual(self.window.width(), width)
            self.assertLessEqual(self.window.height(), height)

    def test_a19_p21_preferences_and_p35_aek_default_follow_last_folder(self):
        image, _ = self.sample()
        selected = self.folder / 'Другая пасека'
        selected.mkdir()
        self.window._load_file_paths([image])
        self.window._set_current_folder(selected)
        self.window.interpretation_widget.mating_combo.setCurrentIndex(1)
        with patch.object(QFileDialog, 'getSaveFileName', return_value=('', '')) as dialog:
            self.window._export_aek_action()
        self.assertEqual(Path(dialog.call_args.args[2]).parent, selected)
        self.window.close()
        restored = self.new_window()
        self.assertEqual(restored._get_start_folder(), selected)
        self.assertEqual(restored.interpretation_widget.get_mating_mode(), 'free_mated')
        self.assertEqual(restored.mating_mode, 'free_mated')


class AnalysisV275RegressionTests(unittest.TestCase):
    """Ошибки карточки семьи, расчёта и экспорта из аудита 2.7.4."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.home())
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def _widget(self, widget_type):
        widget = widget_type()
        self.addCleanup(widget.close)
        return widget

    def _window(self):
        home = self.tmp / "home"
        home.mkdir(exist_ok=True)
        if not getattr(self, "_patched_home", False):
            self.enterContext(patch("pathlib.Path.home", return_value=home))
            self._patched_home = True
        with patch.object(MainWindow, "_load_models"), patch.object(
            MainWindow, "_load_gpt_config"
        ), patch.object(MainWindow, "_check_for_updates"):
            return self._widget(MainWindow)

    @staticmethod
    def _sample(path, triples):
        points = [(116, 283), (181, 279), (143, 279), (124, 279),
                  (142, 266), (151, 262), (155, 262), (140, 249)]
        wings = []
        for ci, dsa, hi in triples:
            breeds, idx_valid = identify_breed(ci, dsa, hi)
            wings.append(Wing(
                points=[WingPoint(x, y) for x, y in points],
                analysis=WingAnalysis(
                    is_valid=True, CI=ci, DsA=dsa, HI=hi, breeds=breeds,
                    index_valid=idx_valid, is_identified=bool(breeds),
                ),
            ))
        return ImageData(path, wings=wings, width=320, height=320, is_processed=True)

    def test_a10_mating_mode_recalculates_all_four_tabs(self):
        path = self.tmp / "Проба Карпатки.jpg"
        sample = self._sample(path, [(2.22, 2.5, 0.90)] * 20)
        window = self._window()
        window.current_image = sample
        window.images[str(path)] = sample
        window.interpretation_widget.set_target_breed("Carpatica")
        window.target_breed = "Carpatica"
        with patch.object(sample, "analyze_all_wings"):
            window._update_analysis_widget()
            window.tab_widget.setCurrentWidget(window.interpretation_widget)
            window._update_interpretation_widgets()
            combo = window.interpretation_widget.mating_combo
            QTest.keyClick(combo, Qt.Key_End)
            window.tab_widget.setCurrentWidget(window.global_interpretation_widget)
        analysis_res = window.analysis_widget.last_result
        interpretation_res = window.interpretation_widget._last_result
        self.assertEqual(window.mating_mode, "free_mated")
        self.assertEqual(analysis_res.total_score, interpretation_res.total_score)
        row = window.batch_widget.batch_results[str(path)]
        self.assertEqual(row["score"], interpretation_res.total_score)
        global_text = window.global_interpretation_widget.text_edit.toPlainText()
        self.assertIn(f"{interpretation_res.total_score}/18", global_text)
        self.assertIn(interpretation_res.verdict_title, global_text)

    def test_b13_incomplete_and_hybrid_never_recommended(self):
        complete = self._sample(self.tmp / "Улей 31.jpg", [(3.48, 6.6, 1.25)] * 17)
        incomplete = self._sample(self.tmp / "Одиночное крыло.jpg", [(3.48, 6.6, 1.25)] * 16)
        for wing in incomplete.wings[1:]:
            wing.is_enabled = False
        hybrid = self._sample(self.tmp / "Помесная семья.jpg", [(1.46, 5.4, 1.29)] * 17)
        images = {str(sample.path): sample for sample in (complete, incomplete, hybrid)}
        global_view = self._widget(GlobalInterpretationWidget)
        batch = self._widget(BatchResultsWidget)
        with patch.object(ImageData, "analyze_all_wings"):
            global_view.update_global(images)
            batch.update_batch_results(images)

        global_text = global_view.text_edit.toPlainText()
        self.assertIn("Неполные пробы (мало крыльев)", global_text)
        self.assertIn("Мало крыльев для оценки семьи", global_text)
        best = global_text.split("Лучшие семьи для вывода маток", 1)[1]
        best = best.split("кандидат на замену матки", 1)[0]
        recommendation_lines = [line for line in best.splitlines() if "оценка:" in line]
        self.assertTrue(any(complete.path.name in line for line in recommendation_lines))
        self.assertFalse(any(
            incomplete.path.name in line or hybrid.path.name in line for line in recommendation_lines
        ))
        self.assertIn("Мало крыльев", batch.batch_results[str(incomplete.path)]["suitability"])
        payload = global_view._last_payload
        self.assertEqual([item["name"] for item in payload["top_best"]], [complete.path.name])
        self.assertEqual([item["name"] for item in payload["worst_colonies"]], [hybrid.path.name])

    def test_a23_detects_wide_gap_but_not_noise_or_lone_outlier(self):
        view = self._widget(GlobalInterpretationWidget)
        two_groups = [1.70 + i * 0.004 for i in range(12)] + [2.90 + i * 0.004 for i in range(12)]
        self.assertTrue(any("групп" in issue for issue in view._detect_shape(two_groups)))
        one_group = [1.70 + i * 0.006 for i in range(24)]
        small_uneven = [1.70] * 4 + [1.71] * 6 + [1.73] * 7 + [1.74] * 6 + [1.75]
        for values in (one_group, small_uneven, one_group + [2.90]):
            with self.subTest(values=values):
                issues = view._detect_shape(values)
                self.assertFalse(any("две групп" in issue or "2 породы" in issue for issue in issues))

    def test_a07_passport_fields_survive_opening_project(self):
        from neurowings.core.tps_io import save_tps_from_image

        path = self.tmp / "Проба.jpg"
        Image.new("RGB", (320, 320), "white").save(path)
        sample = self._sample(path, [(1.71, -3.0, 0.82)] * 3)
        tps = path.with_suffix(".tps")
        save_tps_from_image(sample, tps)
        original_hash = hashlib.sha256(tps.read_bytes()).digest()
        window = self._window()
        window._load_file_paths([path])
        window.tab_widget.setCurrentWidget(window.analysis_widget)
        window.show()
        self.app.processEvents()
        window.analysis_widget.apiary_edit.setText("Пасека у леса")
        window.analysis_widget.notes_edit.setText("Проверить весной")
        window.analysis_widget.notes_edit.setFocus()
        QTest.keyClick(window.analysis_widget.notes_edit, Qt.Key_Return)
        window.close()
        restored = self._window()
        restored._load_file_paths([path])
        self.assertEqual(restored.analysis_widget.apiary_edit.text(), "Пасека у леса")
        self.assertEqual(restored.analysis_widget.notes_edit.text(), "Проверить весной")
        self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), original_hash)

    def test_x03_excel_rows_and_statistics_are_numeric(self):
        from openpyxl import load_workbook

        widget = self._widget(AnalysisWidget)
        sample = self._sample(self.tmp / "Семья.jpg", [
            (1.60, -3.10, 0.80), (1.70, -3.00, 0.82), (1.65, -3.20, 0.84),
        ])
        with patch.object(sample, "analyze_all_wings"):
            widget.update_statistics(sample)
        target = self.tmp / "Анализ.xlsx"
        widget._do_export(target)
        book = load_workbook(target)
        self.addCleanup(book.close)
        wings = book["Крылья"]
        for cell in wings[2][:5]:
            self.assertEqual(cell.data_type, "n", cell.coordinate)
        self.assertIn("%", wings["C2"].number_format)
        analysis = book["Анализ"]
        self.assertEqual(analysis["C3"].value, 3)
        found_stat = []
        for row in analysis.iter_rows():
            if any(isinstance(cell.value, str) and "кубитальный индекс (CI)" in cell.value
                   for cell in row):
                found_stat.append([cell.value for cell in row if isinstance(cell.value, (int, float))])
        self.assertTrue(any(len(cells) >= 2 for cells in found_stat), found_stat)

    def test_x11_x17_pdf_embeds_cyrillic_and_explains_two_outlier_lists(self):
        sample = self._sample(self.tmp / "Проба.jpg", [
            (1.61, -3.8, 0.82), (1.65, -3.9, 0.81),
            (1.46, 5.4, 1.29), (3.48, 6.6, 1.25),
        ])
        result = analyze_colony(sample, target_breed="Mellifera", reanalyze_wings=False)
        self.assertEqual(result.not_identified, 1)
        self.assertEqual(result.wings_out_of_eval_breed, [3, 4])
        self.assertEqual(result.wings_out_of_all_breeds, [3])
        path = self.tmp / "Проба.pdf"
        from matplotlib.axes import Axes

        add_text = Axes.text
        with patch.object(Axes, "text", autospec=True, side_effect=add_text) as printed:
            generate_pdf_passport(
                sample, path, analysis_result=result, sample_name="Семья у леса",
                apiary="Лесная поляна", notes="Проверить весной",
            )
        page_text = " ".join(" ".join(str(call.args[3]).split()) for call in printed.call_args_list)
        self.assertIn("за рамками всех чистых пород: 1 крыло (№3)", page_text)
        self.assertIn("за рамками основной породы: №4", page_text)
        raw = path.read_bytes()
        self.assertIn(b"/ToUnicode", raw)
        self.assertNotIn(b"/Subtype /Type3", raw)
        try:
            import fitz
        except ImportError:
            return
        with fitz.open(path) as document:
            self.assertEqual(len(document), 2)
            pages = [" ".join(page.get_text().split()) for page in document]
        self.assertIn("Семья у леса", pages[0])
        self.assertIn("Лесная поляна", " ".join(pages))
        self.assertIn("Проверить весной", " ".join(pages))
        self.assertRegex(pages[1], r"за рамками всех чистых пород.{0,55}№\s*3")
        self.assertRegex(pages[1], r"за рамками основной породы.{0,55}№\s*4")

    def test_a22_analysis_can_wrap_long_rules_and_keeps_p4_readable(self):
        widget = self._widget(AnalysisWidget)
        widget.resize(900, 700)
        widget.show()
        sample = self._sample(self.tmp / "Улей.jpg", [(1.61, -3.8, 0.82)] * 20)
        with patch.object(sample, "analyze_all_wings"):
            widget.update_statistics(sample)
        self.app.processEvents()
        combo = widget.p4_style_combo
        QTest.keyClick(combo, Qt.Key_Down)
        self.assertEqual(combo.currentText(), "По осям жилок")
        self.assertTrue(combo.toolTip())
        table = widget.analysis_table
        self.assertGreater(table.columnWidth(1), table.columnWidth(2))
        self.assertGreater(table.columnWidth(4), table.columnWidth(2))
        self.assertTrue(table.wordWrap())

    def test_p35_analysis_export_starts_at_shared_current_folder(self):
        window = self._window()
        opened = self.tmp / "Сканы"
        latest = self.tmp / "Другая пасека"
        opened.mkdir()
        latest.mkdir()
        path = opened / "Улей.jpg"
        window.analysis_widget.current_data = self._sample(path, [(1.65, -3.90, 0.81)])
        window._set_current_folder(latest)
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            window.analysis_widget.btn_export.click()
        self.assertEqual(Path(dialog.call_args.args[2]).parent, latest)


    def test_a19_p21_mating_mode_survives_cold_window_restart(self):
        window = self._window()
        combo = window.interpretation_widget.mating_combo
        QTest.keyClick(combo, Qt.Key_End)
        self.assertEqual(window.mating_mode, "free_mated")
        window.close()
        restored = self._window()
        self.assertEqual(restored.interpretation_widget.mating_combo.currentData(), "free_mated")
        self.assertEqual(restored.analysis_widget.mating_mode, "free_mated")
        self.assertEqual(restored.batch_widget.mating_mode, "free_mated")
        self.assertEqual(restored.global_interpretation_widget.mating_mode, "free_mated")


class GraphsV275RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.old_breeds = get_all_breed_entries()
        self.addCleanup(apply_breed_entries, self.old_breeds, save=False)
        tmp = tempfile.TemporaryDirectory(dir=Path.home())
        self.addCleanup(tmp.cleanup)
        self.breed_path = Path(tmp.name) / "breeds.json"
        override = patch(
            "neurowings.core.breed_standards.get_breed_standards_path", return_value=self.breed_path
        )
        override.start()
        self.addCleanup(override.stop)
        apply_breed_entries(get_default_breed_entries(), save=False)

    def test_a15_graph_breed_combo_reflects_saved_changes(self):
        with patch('neurowings.ui.main_window.Path.home', return_value=self.breed_path.parent):
            with patch.object(MainWindow, "_load_models"), patch.object(MainWindow, "_auto_check_for_updates"):
                host = MainWindow()
        self.addCleanup(host.close)
        graph = host.graphs_widget
        first_key = get_default_breed_entries()[0]["key"]
        graph.set_target_breed(first_key)

        def change_standards(dialog):
            dialog.show()
            enabled = dialog.table.cellWidget(0, 0).findChild(QCheckBox)
            QTest.mouseClick(enabled, Qt.LeftButton)
            self.assertFalse(enabled.isChecked())
            QTest.mouseClick(dialog.btn_add, Qt.LeftButton)
            last_row = dialog.table.rowCount() - 1
            dialog.table.cellWidget(last_row, 1).setText("Опытная порода")
            QTest.mouseClick(dialog.btn_save, Qt.LeftButton)
            self.assertTrue(dialog.did_change)
            return dialog.result()

        with patch.object(BreedStandardsDialog, "exec_", change_standards):
            host._show_breed_standards()
        sizes = graph.combo_excel_breed.count()
        self.assertEqual(graph.combo_excel_breed.currentData(), "auto")
        self.assertEqual(graph.combo_excel_breed.findData(first_key), -1)
        self.assertGreaterEqual(graph.combo_excel_breed.findText("Опытная порода"), 0)
        self.assertEqual(sizes, len(get_default_breed_entries()) + 1)

    def test_a25_color_only_change_survives_reload(self):
        dialog = BreedStandardsDialog()
        self.addCleanup(dialog.close)
        dialog.show()
        button = dialog.table.cellWidget(0, 8).findChild(QPushButton)
        with patch("neurowings.ui.breed_standards_dialog.QColorDialog.getColor", return_value=QColor("#2255ff")):
            QTest.mouseClick(button, Qt.LeftButton)
        QTest.mouseClick(dialog.btn_save, Qt.LeftButton)
        self.assertTrue(dialog.did_change)
        self.assertTrue(self.breed_path.is_file())
        load_custom_breed_standards()
        reopened = BreedStandardsDialog()
        self.addCleanup(reopened.close)
        restored = reopened.table.cellWidget(0, 8).findChild(QPushButton)
        self.assertEqual(restored.property("breed_color"), "#2255ff")

    def test_a26_same_data_and_repeated_styles_reuse_rendered_graphs(self):
        widget = GraphsWidget()
        self.addCleanup(widget.close)
        widget.resize(1100, 700)
        widget.show()
        widget.combo_chart_style.setCurrentIndex(0)
        data = ([1.7, 1.9, 2.6], [-5.5, -2.0, 2.6], [.75, .82, .98], [1, 2, 3])
        with patch.object(widget, "_render_2d_map", wraps=widget._render_2d_map) as plot_map:
            with patch.object(widget, "_render_index_charts", wraps=widget._render_index_charts) as plot_charts:
                widget.schedule_update(*data)
                widget.schedule_update(*data)
                widget.combo_chart_style.setCurrentIndex(1)
                widget.combo_chart_style.setCurrentIndex(0)
                widget.flush_pending()
                self.app.processEvents()
                self.assertEqual(plot_map.call_count, 1)
                self.assertEqual(plot_charts.call_count, 2)
                self.assertIsNotNone(widget.graph_ci.pixmap())
                self.assertFalse(widget.graph_ci.pixmap().isNull())
                widget.schedule_update(*data[:3], [7, 8, 9])
                self.assertEqual(plot_map.call_count, 2)
                self.assertEqual(plot_charts.call_count, 3)

    def test_a27_dense_map_labels_are_separated_without_losing_points(self):
        widget = GraphsWidget()
        self.addCleanup(widget.close)
        widget.combo_chart_style.setCurrentIndex(0)
        data = ([1.70, 1.701, 1.702, 1.703], [-2.700, -2.701, -2.702, -2.703],
                [.801, .802, .803, .804], [11, 12, 13, 14])
        captured = []
        real_close = plt.close

        def defer_close(fig=None, *args, **kwargs):
            if fig is not None and hasattr(fig, "axes"):
                captured.append(fig)
                self.addCleanup(real_close, fig)
                return None
            return real_close(fig, *args, **kwargs)

        with patch.object(plt, "close", side_effect=defer_close):
            widget.update_graphs(*data)
        fig = next(f for f in captured if len(f.axes) == 2)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            numbers = [label for label in ax.texts if label.get_text().startswith("№") and label.get_visible()]
            self.assertEqual({label.get_text() for label in numbers}, {"№11", "№12", "№13", "№14"})
            boxes = [label.get_window_extent(renderer) for label in numbers]
            for i, first in enumerate(boxes):
                self.assertFalse(any(first.overlaps(other) for other in boxes[i + 1:]))
            self.assertTrue(ax.get_legend().get_texts())


class PlatformV275(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.previous_quit_on_close = self.app.quitOnLastWindowClosed()
        self.app.setQuitOnLastWindowClosed(False)
        self.addCleanup(self.app.setQuitOnLastWindowClosed, self.previous_quit_on_close)

    def make_update_window(self):
        from neurowings.ui.main_window import MainWindow

        with patch.object(MainWindow, "_load_models"):
            window = MainWindow()
        window._skip_unsaved_prompt = True
        self.addCleanup(window.close)
        return window

    def test_p08_does_not_claim_latest_before_server_response(self):
        window = self.make_update_window()
        self.assertIn("не проверялись", window.lbl_update_latest_ver.text().lower())
        self.assertFalse(window.btn_install_update.isEnabled())

    def test_p24_non_windows_update_opens_releases_instead_of_exe(self):
        with patch("neurowings.ui.main_window.sys.platform", "darwin"):
            window = self.make_update_window()
            window.show()
            window.tab_widget.setCurrentWidget(window.update_tab)
            self.assertTrue(window.btn_install_update.isHidden())
            self.assertIn("Windows", window.lbl_update_platform_hint.text())
            self.assertTrue(window.btn_open_github_releases.isVisible())
            with patch("neurowings.ui.main_window.QDesktopServices.openUrl") as open_url, \
                 patch.object(QMessageBox, "information"):
                window._start_update_download(
                    {"download_url": "https://github.com/example/releases/download/v1/App.exe"}
                )
                self.assertEqual(open_url.call_args.args[0].toString(), APP_GITHUB_RELEASES_HTML_URL)

    def test_p27_close_during_check_interrupts_worker_without_late_dialog(self):
        window = self.make_update_window()
        window.tab_widget.setCurrentWidget(window.update_tab)
        window.show()
        started = threading.Event()
        release = threading.Event()

        def delayed_check(*args, **kwargs):
            started.set()
            release.wait(3)
            raise OSError("Отложенная ошибка проверки")

        with patch("neurowings.workers.update.fetch_update_bundle", side_effect=delayed_check), \
             patch.object(QMessageBox, "warning") as warning:
            QTest.mouseClick(window.btn_check_update_tab, Qt.LeftButton)
            self.assertTrue(started.wait(1))
            worker = window._update_check_worker
            try:
                QTimer.singleShot(40, release.set)
                window.close()
                self.assertTrue(worker.isInterruptionRequested() or not worker.isRunning())
                self.assertTrue(window._closing)
                deadline = time.monotonic() + 2
                while (worker.isRunning() or window.isVisible()) and time.monotonic() < deadline:
                    QTest.qWait(10)
                self.app.processEvents()
                self.assertFalse(worker.isRunning())
                self.assertFalse(window.isVisible())
                warning.assert_not_called()
            finally:
                release.set()
                worker.wait(4000)

    def test_p27_close_during_download_ignores_queued_progress_and_error(self):
        window = self.make_update_window()
        window.show()
        started = threading.Event()
        release = threading.Event()

        def delayed_download(info, destination, progress_callback, is_cancelled, **kwargs):
            started.set()
            release.wait(3)
            if is_cancelled():
                raise OSError("Загрузка отменена")
            progress_callback(4, 8)
            raise OSError("Проверочная ошибка")

        release_info = {"version": "9.0.0", "download_url": "https://github.com/example/releases/App.exe"}
        with patch("neurowings.ui.main_window.sys.platform", "win32"), \
             patch.object(sys, "frozen", True, create=True), \
             patch("neurowings.workers.update.download_update", side_effect=delayed_download), \
             patch.object(QMessageBox, "warning") as warning:
            window._start_update_download(release_info)
            self.assertTrue(started.wait(1))
            worker = window._update_download_worker
            try:
                QTimer.singleShot(40, release.set)
                window.close()
                self.assertTrue(worker.isInterruptionRequested() or not worker.isRunning())
                deadline = time.monotonic() + 2
                while (worker.isRunning() or window.isVisible()) and time.monotonic() < deadline:
                    QTest.qWait(10)
                self.assertFalse(worker.isRunning())
                self.assertFalse(window.isVisible())
                self.assertIsNone(window._update_progress_dialog)
                warning.assert_not_called()
            finally:
                release.set()
                worker.wait(4000)

    def test_p28_interrupted_download_removes_partial_file(self):
        class BrokenDownload(io.BytesIO):
            headers = {"Content-Length": "8"}

            def read(self, size=-1):
                if self.tell():
                    raise ConnectionResetError("Проверочный обрыв")
                return super().read(4)

            read1 = read

        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "Новая версия.exe"
            dest.write_bytes(b"existing")
            info = {
                "download_url": "https://github.com/example/releases/download/v1/App.exe",
                "sha256": "a" * 64,
            }
            with patch("neurowings.core.update_manager.urlopen", return_value=BrokenDownload(b"12345678")):
                with self.assertRaises(ConnectionResetError):
                    download_update(info, dest)
            self.assertEqual(dest.read_bytes(), b"existing")
            self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_p28_short_read_and_cancel_leave_no_partial_file(self):
        info = {
            "download_url": "https://github.com/example/releases/App.exe",
            "sha256": hashlib.sha256(b"1234").hexdigest(),
        }

        for cancel in (False, True):
            with self.subTest(cancel=cancel), tempfile.TemporaryDirectory() as temp:
                dest = Path(temp) / "Новая версия.exe"
                response = io.BytesIO(b"1234")
                response.headers = {"Content-Length": "8"}
                progress = threading.Event()
                with patch("neurowings.core.update_manager.urlopen", return_value=response):
                    with self.assertRaises(UpdateError):
                        download_update(
                            info, dest, progress_callback=lambda *_: progress.set(),
                            is_cancelled=progress.is_set if cancel else None,
                        )
                self.assertEqual(list(dest.parent.iterdir()), [])

    def test_p39_c34_standard_buttons_are_russian_with_c_locale(self):
        window = self.make_update_window()
        dialog = PointSettingsDialog(6, QColor("red"), window)
        button_box = dialog.findChild(QDialogButtonBox)
        self.assertEqual(button_box.button(QDialogButtonBox.Ok).text(), "ОК")
        self.assertEqual(button_box.button(QDialogButtonBox.Cancel).text(), "Отмена")

        prompt = QMessageBox(QMessageBox.Question, "Удаление", "Удалить точку?",
                             QMessageBox.Yes | QMessageBox.No, window)
        self.addCleanup(prompt.close)
        self.assertEqual(prompt.button(QMessageBox.Yes).text(), "Да")
        self.assertEqual(prompt.button(QMessageBox.No).text(), "Нет")
        prompt.button(QMessageBox.No).click()
        self.assertEqual(prompt.result(), QMessageBox.No)


class CommandLineV275(unittest.TestCase):
    def test_l03_module_shows_help(self):
        completed = subprocess.run(
            [sys.executable, "-m", "neurowings.batch_cli", "--help"],
            check=True, capture_output=True, text=True, timeout=20,
        )
        self.assertIn("--recognize", completed.stdout)
        self.assertIn("--output", completed.stdout)

    def test_l06_cli_directory_recurses_and_keeps_outputs_separate(self):
        from PIL import Image
        import run
        from neurowings import batch_cli

        class FakeWorker:
            def __init__(self, paths, *args, **kwargs):
                self.paths = paths
                self.finished = SimpleNamespace(connect=self.connect)
                self.error = Mock()

            def connect(self, callback):
                self.emit = callback

            def run(self):
                self.emit({str(path): [] for path in self.paths})

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "Исходные сканы"
            nested = source / "Семья два"
            nested.mkdir(parents=True)
            photos = [source / "Проба.jpg", nested / "Проба.jpg"]
            for photo in photos:
                Image.new("RGB", (16, 12), "white").save(photo)
            initial = [photo.read_bytes() for photo in photos]
            (source / "Замеры.txt").write_text("Только снимки", encoding="utf-8")
            models = root / "Весы"
            models.mkdir()
            for name in ("yolo_detect_best.pt", "yolo_pose_best.pt"):
                (models / name).write_bytes(name.encode())
            manifest_path = Path(batch_cli.__file__).parent / "core/model_manifest.json"
            manifest = {sample.name: hashlib.sha256(sample.read_bytes()).hexdigest() for sample in models.iterdir()}
            original_read_text = Path.read_text

            def recognize_model_manifest(path, encoding=None, errors=None):
                if path == manifest_path:
                    content = json.loads(original_read_text(path, encoding or "cp1252", errors))
                    content.update(manifest)
                    return json.dumps(content)
                return original_read_text(path, encoding, errors)

            output = root / "Выходной каталог"
            args = ["run.py", "--recognize", str(source), "--output", str(output)]
            with patch.object(sys, "argv", args), \
                 patch.dict(os.environ, {"NEUROWINGS_MODELS_DIR": str(models)}), \
                 patch.object(Path, "read_text", new=recognize_model_manifest), \
                 patch("ultralytics.YOLO", return_value=object()), \
                 patch("neurowings.core.hardware_profiler.HardwareProfiler.apply_profile", return_value=SimpleNamespace(device="cpu")), \
                 patch("neurowings.workers.processing.ProcessingWorker", FakeWorker), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run.main(), 0)
            outputs = sorted(output.rglob("points.json"))
            self.assertEqual(len(outputs), 2)
            self.assertNotEqual(outputs[0].parent, outputs[1].parent)
            for points_json in outputs:
                self.assertEqual(json.loads(points_json.read_text()), [])
                self.assertTrue((points_json.parent / "Проба-normalized.tps").is_file())
            self.assertEqual([photo.read_bytes() for photo in photos], initial)
