"""Сводная таблица сохраняет различие между эталоном, долей и перекрытием."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from neurowings.core.breed_standards import (
    apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
)
from neurowings.core.data_models import ImageData, Wing, WingPoint
from neurowings.ui.batch_widget import BatchResultsWidget
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox


def wing(x6=300, x8=416):
    # По умолчанию подходит Mellifera. При (302, 410) подходит ещё и Caucasica.
    return Wing(points=[WingPoint(x, y) for x, y in (
        (100, 200), (700, 200), (400, 300), (300, 300),
        (250, 420), (x6, 420), (330, 420), (x8, 500),
    )])


class RangeBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(apply_breed_entries, get_all_breed_entries(), save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)
        self.batch = BatchResultsWidget()
        self.addCleanup(self.batch.close)
        self.batch.resize(1150, 560)
        self.batch.show()
        self.table = self.batch.batch_table

    def populate(self):
        disabled = wing(302, 410)
        disabled.is_enabled = False
        wings = [wing() for _ in range(19)] + [wing(302, 410) for _ in range(4)]
        images = {
            "=1+1.jpg": ImageData(Path("=1+1.jpg"), wings + [disabled, Wing()]),
            "Трутни.jpg": ImageData(Path("Трутни.jpg"), [wing()], caste="drone"),
        }
        merged = {"wings": wings, "target_breed": "Mellifera"}
        self.batch.update_batch_results(images, merged, target_breed="Caucasica", mating_mode="free_mated")
        self.app.processEvents()

    def test_click_row_sort_and_filter_never_reuse_a_different_sample(self):
        self.populate()
        self.assertIn("Перекрытие", self.table.horizontalHeaderItem(3).text())
        self.assertIn("Перекрытие", self.batch.apiary_metrics_label.text())
        self.assertEqual(self.table.item(1, 2).text(), "23")
        self.assertIn("23 из 23 (100.0%)", self.batch.sample_label.text())
        self.assertIn("Mellifera", self.batch.sample_label.text())
        for row, expected in ((1, "4 из 23 (17.4%)"), (2, ""), (1, "7.0-37.1%")):
            pos = self.table.visualItemRect(self.table.item(row, 3)).center()
            QTest.mouseClick(self.table.viewport(), Qt.LeftButton, pos=pos)
            self.app.processEvents()
            if expected:
                self.assertIn("Caucasica", self.batch.sample_label.text())
                self.assertIn(expected, self.batch.sample_label.text())
            else:
                self.assertNotIn("Уилсон", self.batch.sample_label.text())
        self.table.horizontalHeader().sectionClicked.emit(1)
        self.table.horizontalHeader().sectionClicked.emit(1)
        self.assertIn("4 из 23", self.batch.sample_label.text())
        self.batch.spin_min_score.setValue(18)
        self.assertIn("23 из 23", self.batch.sample_label.text())
        self.batch.update_batch_results({})
        self.assertFalse(self.batch.sample_label.text())

    def test_excel_preserves_two_sheets_and_adds_numeric_values_by_reference(self):
        import openpyxl
        self.populate()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Сводная.xlsx"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")), \
                    patch.object(QMessageBox, "information"), patch.object(QMessageBox, "critical") as error:
                QTest.mouseClick(self.batch.btn_export_all, Qt.LeftButton)
                error.assert_not_called()
            wb = openpyxl.load_workbook(path)
            try:
                main, details = wb.worksheets[:2]
                self.assertEqual((main.max_column, details.max_column), (13, 17))
                self.assertIn("Перекрытие", main["D1"].value)
                self.assertEqual(main["C3"].value, 23)
                samples = wb["Крылья в эталоне"]
                self.assertIn("Mellifera", samples["B2"].value)
                self.assertEqual(samples["C2"].value, 23)
                self.assertEqual(samples["A3"].data_type, "s")
                self.assertEqual(samples["A3"].value, "=1+1.jpg")
                self.assertIn("Caucasica", samples["B3"].value)
                self.assertEqual([round(c.value, 1) for c in samples[3][2:7]], [4, 23, 17.4, 7.0, 37.1])
                self.assertAlmostEqual(samples["H3"].value, main["D3"].value, places=2)
                self.assertTrue(all(c.value is None for c in samples[4][2:]))
            finally:
                wb.close()

    def test_merged_uses_same_image_coordinates_as_individual_scan(self):
        # Экранный Y направлен вниз. У отдельного скана и объединения знак DsA один.
        w = wing(300, 384)
        w.y_origin = "top"
        image = ImageData(Path("Скан.jpg"), [w], width=800, height=600)
        self.batch.update_batch_results({str(image.path): image}, {"wings": image.wings},
                                        target_breed="Mellifera")
        self.assertEqual(self.table.item(1, 6).text(), "-3.05")
        self.assertEqual(self.table.item(0, 6).text(), self.table.item(1, 6).text())
        self.assertIn("1 из 1 (100.0%)", self.batch.sample_label.text())

    def test_no_invented_match_for_legacy_summary_or_missing_auto_reference(self):
        import openpyxl
        name = "Проба.jpg"
        image = ImageData(Path(name), [wing(298, 370)])
        self.batch.update_batch_results({name: image}, target_breed="auto")
        self.assertEqual(self.table.item(0, 3).text(), "-")
        self.assertNotIn("Уилсон", self.batch.sample_label.text())
        self.assertNotIn("0.0%", self.batch.apiary_metrics_label.text())
        with tempfile.TemporaryDirectory() as folder:
            wb = openpyxl.load_workbook(self.batch.export_batch_to_excel(Path(folder) / "no-ref.xlsx"))
            try:
                # Совместимость со старыми книгами. Ноль без эталона показан пропуском.
                self.assertEqual(wb.active["D2"].value, 0)
                self.assertIn('"-"', wb.active["D2"].number_format)
                self.assertIsNone(wb.active["D3"].value)
            finally:
                wb.close()
        self.batch.update_batch_results({name: image}, target_breed="Caucasica")
        self.assertIn("0 из 1 (0.0%)", self.batch.sample_label.text())
        self.batch.update_batch_results({})
        self.batch.batch_results[name] = dict(filename=name, total=23, identified=23, breed_match_pct=92.2)
        with tempfile.TemporaryDirectory() as folder:
            wb = openpyxl.load_workbook(self.batch.export_batch_to_excel(Path(folder) / "old.xlsx"))
            try:
                self.assertEqual(wb.active["D2"].value, 92.2)
                if "Крылья в эталоне" in wb.sheetnames:
                    self.assertTrue(all(c.value is None for c in wb["Крылья в эталоне"][2][2:]))
            finally:
                wb.close()
