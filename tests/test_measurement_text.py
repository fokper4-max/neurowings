"""Расстояние по двум меткам и сведения, введённые пчеловодом."""
from types import SimpleNamespace
import unittest

from test_v300_ui_smoke import UiSmokeCase, Qt, QTest
from neurowings.core import ai_interpreter, pdf_passport
from neurowings.core.colony_analysis import _wing_size_warning
from neurowings.core.data_models import wing_span_to_mm
from neurowings.core.drone_analysis import check_drone_wing_size_mm


class MeasurementTests(unittest.TestCase):
    def test_distance_is_not_an_estimate_of_age_or_dimensions(self):
        value = wing_span_to_mm(3.35 * 4800 / 25.4, 4800)
        self.assertAlmostEqual(value, 3.35)
        self.assertIsNone(wing_span_to_mm(123, None))
        res = SimpleNamespace(wing_span_mm_mean=value, wing_size_warning=_wing_size_warning("", 6))
        for text in (ai_interpreter._sample_notes_html(res, ""), " ".join(pdf_passport._quality_notes(res))):
            with self.subTest(text=text):
                self.assertIn("1 и 2", text)
                self.assertIn("3,35 мм", text)
                self.assertNotIn("размер крыла", text.lower())
                self.assertNotIn("стар", text.lower())
                self.assertNotIn("клеща", text)
        self.assertIn("указан", _wing_size_warning("dark", None).lower())
        self.assertNotIn("ячее", check_drone_wing_size_mm([3.35])["note"])
        for kind in ("colony", "apiary"):
            text = ai_interpreter._build_user_prompt({"wing_span_mm_mean": value}, kind)
            self.assertIn("1 и 2", text)
            self.assertIn("возраст сота", text)

    def test_dpi_missing_omits_distance(self):
        res = SimpleNamespace(wing_span_mm_mean=None)
        self.assertNotIn("мм", ai_interpreter._sample_notes_html(res, ""))
        self.assertFalse(pdf_passport._quality_notes(res))


class MeasurementUI(UiSmokeCase):
    def test_change_comb_age_and_export(self):
        from openpyxl import load_workbook
        w = self._window()
        self._open_sample(w)
        a = w.analysis_widget
        bar = w.tab_widget.tabBar()
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(w.tab_widget.indexOf(a)).center())
        self.assertIs(w.tab_widget.currentWidget(), a)
        age = a.comb_age_combo
        QTest.keyClick(age, Qt.Key_End)
        self.app.processEvents()
        self.assertEqual(age.currentData(), "dark")
        self.assertIn("указан", a.lbl_quality_alerts.text().lower())
        QTest.keyClick(age, Qt.Key_Home)
        self.app.processEvents()
        self.assertEqual(age.currentData(), "")
        self.assertNotIn("тёмн", a.lbl_quality_alerts.text().lower())
        a.last_result.wing_span_mm_mean = 3.35
        a._update_quality_alerts(a.last_result)
        self.assertIn("1 и 2", a.lbl_quality_alerts.text())
        self.assertIn("3,35 мм", a.lbl_quality_alerts.text())
        dest = self.home / "Промеры.xlsx"
        a._do_export(dest)
        book = load_workbook(dest)
        self.addCleanup(book.close)
        cells = list(book["Анализ"].values)
        self.assertTrue(any("1 и 2" in str(row[0]) and row[1] == 3.35 for row in cells))
