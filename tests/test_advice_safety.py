"""Малые пробы и ошибки разметки не должны становиться племенным заключением."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_TEMP_HOME = tempfile.TemporaryDirectory(prefix="nw-advice-")
_ENV = {key: _TEMP_HOME.name for key in (
    "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
    "XDG_DATA_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "YOLO_CONFIG_DIR",
)}
_ENV.update(QT_QPA_PLATFORM="offscreen", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
            NEUROWINGS_DISABLE_AUTO_AI="1")
with patch.dict(os.environ, _ENV):
    import torch  # На Windows библиотеки PyTorch загружаются раньше Qt.
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

    from neurowings.core.ai_interpreter import (
        _compact_payload_for_prompt, build_apiary_ai_payload, build_offline_human_explanation,
    )
    from neurowings.core.colony_analysis import analyze_colony
    from neurowings.core.data_models import ImageData, Wing, WingPoint
    from neurowings.core.passport_verify import build_passport_payload
    from neurowings.core.pdf_passport import _category, _passport_extension_lines
    from neurowings.ui.analysis_widget import AnalysisWidget
    from neurowings.ui.batch_widget import BatchResultsWidget
    from neurowings.ui.interpretation_widget import InterpretationWidget

GOOD = [(10, 400), (700, 400), (280, 370), (100, 370),
        (200, 250), (340, 250), (383, 275), (295, 180)]
BAD = [(5, 5)] * 8
OUTLIER = GOOD[:6] + [(350, 250), (265, 180)]


def wing(points=GOOD, origin="bottom"):
    w = Wing(points=[WingPoint(x, y) for x, y in points], y_origin=origin)
    w.analyze(image_height=900, image_width=900)
    return w


class AdviceSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, _ENV))
        cls.app = QApplication.instance() or QApplication([])

    def test_measurements_cannot_collapse_after_rounding(self):
        points = GOOD[:5] + [(300.51, 250), (301.1, 250), GOOD[7]]
        w = wing(points, "top")
        self.assertFalse(w.analysis.is_valid)
        self.assertIn("точк", w.analysis.invalid_reason.lower())
        self.assertEqual(analyze_colony([w], science_mode=True).valid_count, 0)
        w.analyze(image_height=900, image_width=900, round_coords=False)
        self.assertTrue(w.analysis.is_valid)

    def test_invalid_measurements_neither_penalize_nor_inflate_sample(self):
        good = wing()
        baseline = analyze_colony([good])
        image = ImageData(Path("Семья.jpg"), [good] + [wing(BAD) for _ in range(23)], 900, 900)
        mixed = analyze_colony(image)
        self.assertEqual((mixed.total, mixed.valid_count), (24, 1))
        self.assertEqual(mixed.total_score, baseline.total_score)
        self.assertEqual(mixed.not_identified, 0)
        self.assertEqual(mixed.wings_out_of_all_breeds, [])
        self.assertEqual(mixed.wings_out_of_eval_breed, [])
        self.assertEqual(_category(mixed), "Мало крыльев")
        self.assertEqual(build_passport_payload(mixed, "Семья")["n"], 1)
        batch = BatchResultsWidget()
        self.addCleanup(batch.close)
        batch.update_batch_results({str(image.path): image})
        row = batch.batch_results[str(image.path)]
        self.assertEqual((row["total"], row["suitability"]), (1, "Мало крыльев"))
        good.is_enabled = False
        empty = analyze_colony(image)
        self.assertEqual(empty.total_score, 0)
        self.assertIn("Нет", empty.verdict_title)
        self.assertEqual(empty.verdict_level, "neutral")
        self.assertIsNone(empty.closest_breed)

    def test_incomplete_index_triple_does_not_qualify_for_advice(self):
        wings = [wing() for _ in range(24)]
        wings[-1].analysis.DsA = float("nan")
        res = analyze_colony(wings)
        self.assertEqual(res.verdict_level, "neutral")
        self.assertEqual(res.identified, 23)
        self.assertEqual([len(s.values) for s in (res.ci, res.dsa, res.hi)], [23] * 3)

    def test_keep_raw_scores_distinct_from_advice_at_boundaries(self):
        for count in (1, 14, 15, 23, 24, 30):
            with self.subTest(count=count):
                wings = [wing() for _ in range(count)]
                res = analyze_colony(wings)
                self.assertEqual(res.total_score, 18)
                if count >= 24:
                    self.assertEqual(res.verdict_level, "elite")
                    continue
                self.assertEqual(res.verdict_level, "neutral")
                self.assertIn("Мало крыльев" if count < 15 else "Предварительно", res.verdict_title)
                self.assertNotIn("Элита", build_offline_human_explanation(res, wings))
                drone = analyze_colony(wings, target_breed="Carnica", caste="drone").drone_result
                self.assertNotIn("Годна", drone.verdict_title)
                self.assertNotIn("Не пригодна", drone.verdict_title)

    def test_science_outlier_never_shows_posterior_as_breed_confidence(self):
        w = wing(OUTLIER)
        result = analyze_colony([w], science_mode=True)
        self.assertTrue(result.multivariate_result.centroid_result.is_outlier)
        text = " ".join(_passport_extension_lines(None, result.multivariate_result))
        self.assertNotIn("100.0%", text)
        self.assertIn("эталон", text)
        widget = AnalysisWidget()
        self.addCleanup(widget.close)
        widget.set_science_mode(True)
        widget.update_statistics([w])
        self.assertNotIn("100.0%", widget.v3_science_label.text())

    def test_preliminary_ranking_is_not_breeding_advice(self):
        raw = [{"name": str(n), "wings": n, "score": 18} for n in (14, 15, 23, 24)]
        payload = build_apiary_ai_payload(raw)
        self.assertEqual({r["wings"] for r in payload["top_best"]}, {15, 23, 24})
        sent = _compact_payload_for_prompt(payload, "apiary")
        self.assertEqual([r["wings"] for r in sent["top_best"]], [24])

    def test_batch_drone_cannot_be_recommended_by_worker_score(self):
        image = ImageData(Path("Трутни.jpg"), [wing() for _ in range(24)], 900, 900, caste="drone")
        batch = BatchResultsWidget()
        self.addCleanup(batch.close)
        batch.update_batch_results({str(image.path): image}, target_breed="Carnica")
        row = batch.batch_results[str(image.path)]
        self.assertEqual(row["verdict"], analyze_colony(image, target_breed="Carnica").drone_result.verdict_title)
        self.assertNotIn("Элита", row["suitability"])
        self.assertEqual(batch.batch_table.item(0, 9).text(), "-")

    def test_drone_qr_uses_every_measured_ci_even_when_dsa_is_missing(self):
        first, second = wing(), wing()
        first.analysis.CI = 2.0
        second.analysis.CI = 3.0
        second.analysis.DsA = float("nan")
        result = analyze_colony([first, second], target_breed="Carnica", caste="drone")
        payload = build_passport_payload(result, "Трутни")
        self.assertEqual((result.ci.mean, result.drone_result.ci.mean), (2.0, 2.5))
        self.assertEqual((payload["n"], payload["ci"][0]), (2, 2.5))

    def test_drone_auto_reference_is_not_a_breed_or_breeding_decision(self):
        import fitz
        from neurowings.core.pdf_passport import generate_pdf_passport

        image = ImageData(Path("Трутни.jpg"), [wing() for _ in range(30)], 900, 900, caste="drone")
        analysis, notes = AnalysisWidget(), InterpretationWidget()
        self.addCleanup(analysis.close)
        self.addCleanup(notes.close)
        analysis.set_caste("drone")
        analysis.update_statistics(image, target_breed="auto")
        notes.update_interpretation(image, target_breed="auto")
        result = analysis.last_result
        self.assertEqual(_category(result), "Предварительно")
        self.assertIn("по нормам рабочих пчёл", analysis.v3_science_label.text())
        self.assertIn("по нормам рабочих пчёл", notes.text_edit.toPlainText())
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "auto.pdf"
            generate_pdf_passport(image, pdf, analysis_result=result)
            with fitz.open(pdf) as doc:
                for page in doc:
                    text = " ".join(page.get_text().split())
                    self.assertIn("Ориентир", text)
                    self.assertIn("по нормам рабочих пчёл", text)
                    self.assertNotIn("Порода:", text)
                    self.assertNotIn("годна", text.lower())

        notes.update_interpretation(image, target_breed="Caucasica")
        self.assertIn("порог 1.65", notes.text_edit.toPlainText())
        # Тот же эталон по явному выбору сохраняет исходные пороги и заключение.
        analysis.update_statistics(image, target_breed=result.eval_breed)
        manual = analysis.last_result.drone_result
        self.assertIn("вручную", analysis.v3_science_label.text())
        self.assertEqual(manual.breed_fit_pct, result.drone_result.breed_fit_pct)
        self.assertEqual(manual.verdict_status, result.drone_result.verdict_status)
        self.assertNotEqual(manual.verdict_title, result.drone_result.verdict_title)

    def test_drone_export_buttons_do_not_apply_worker_classification(self):
        import fitz
        from openpyxl import load_workbook
        from license_test_support import activate_test_lab

        activate_test_lab(self, Path(self.enterContext(tempfile.TemporaryDirectory())))
        widget = AnalysisWidget()
        self.addCleanup(widget.close)
        widget.resize(1366, 768)
        widget.show()
        widget.set_caste("drone")
        image = ImageData(Path("Трутни.jpg"), [wing() for _ in range(24)], 900, 900, caste="drone")
        widget.update_statistics(image, target_breed="Carnica")
        self.app.processEvents()
        drone = widget.last_result.drone_result
        with tempfile.TemporaryDirectory() as tmp:
            excel, pdf = (Path(tmp) / ("Трутни." + suffix) for suffix in ("xlsx", "pdf"))
            with patch.object(QFileDialog, "getSaveFileName", side_effect=[(str(excel), ""), (str(pdf), "")]), \
                    patch.object(QMessageBox, "information"), patch.object(QMessageBox, "critical") as error:
                QTest.mouseClick(widget.btn_export, Qt.LeftButton)
                QTest.mouseClick(widget.btn_pdf, Qt.LeftButton)
                self.app.processEvents()
                error.assert_not_called()
            wb = load_workbook(excel)
            try:
                rows = list(wb["Анализ"].values)
                text = str(rows)
                self.assertIn(drone.verdict_title, text)
                self.assertNotIn("ИТОГО БАЛЛОВ", text)
                self.assertIn(round(drone.ci.mean, 3), [row[2] for row in rows])
            finally:
                wb.close()
            with fitz.open(pdf) as doc:
                text = " ".join(" ".join(page.get_text().split()) for page in doc)
                self.assertIn(drone.verdict_title, text)
                self.assertIn(f"{drone.ci.mean:.3f}", text)
                self.assertNotIn("В стандартах пород", text)
                self.assertNotIn("из 18", text)

    def test_click_interpretation_pdf_for_small_sample(self):
        import fitz

        widget = InterpretationWidget()
        self.addCleanup(widget.close)
        widget.resize(1366, 768)
        widget.show()
        image = ImageData(Path("Семья.jpg"), [wing() for _ in range(15)], 900, 900)
        widget.update_data(image)
        self.app.processEvents()
        self.assertIn("Предварительно", widget.text_edit.toPlainText())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Паспорт.pdf"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "pdf")), \
                    patch.object(QMessageBox, "information"), patch.object(QMessageBox, "critical") as error:
                QTest.mouseClick(widget.btn_pdf, Qt.LeftButton)
                self.app.processEvents()
                error.assert_not_called()
            with fitz.open(path) as doc:
                for page in doc:
                    self.assertIn("Предварительно", page.get_text())
                    self.assertNotIn("смело берите", page.get_text())

    def test_click_pdf_for_one_usable_and_for_zero(self):
        import fitz

        widget = AnalysisWidget()
        self.addCleanup(widget.close)
        widget.resize(1366, 768)
        widget.show()
        image = ImageData(Path("Семья.jpg"), [wing()] + [wing(BAD) for _ in range(14)], 900, 900)
        widget.update_statistics(image)
        self.app.processEvents()
        self.assertIn("Мало крыльев", widget.lbl_verdict_title.text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Паспорт.pdf"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "pdf")), \
                    patch.object(QMessageBox, "information"), patch.object(QMessageBox, "critical") as error:
                QTest.mouseClick(widget.btn_pdf, Qt.LeftButton)
                self.app.processEvents()
                error.assert_not_called()
            with fitz.open(path) as doc:
                self.assertEqual(len(doc), 2)
                text = " ".join(" ".join(page.get_text().split()) for page in doc)
                self.assertIn("Мало крыльев", text)
                self.assertNotIn("замену матки", text)
                self.assertNotIn("Элита", text)
                self.assertNotIn("смело берите", text)
            image.wings[0].is_enabled = False
            widget.update_statistics(image)
            with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog, \
                    patch.object(QMessageBox, "warning") as warning:
                QTest.mouseClick(widget.btn_pdf, Qt.LeftButton)
                self.app.processEvents()
                dialog.assert_not_called()
                warning.assert_called_once()
