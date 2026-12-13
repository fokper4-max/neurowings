"""Экспорт промеров трутней обычной командой и повторное чтение результата."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from openpyxl import load_workbook
from PIL import Image

from neurowings import batch_cli
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.data_models import ImageData, Wing, WingAnalysis, WingPoint
from neurowings.core.tps_io import load_tps_into_image
from neurowings.workers.scan_recovery import scan_with_retries


def _wing():
    breeds, valid = identify_breed(1.5, -5.0, .8)
    return Wing(analysis=WingAnalysis(is_valid=True, CI=1.5, DsA=-5.0, HI=.8,
                                      breeds=breeds, index_valid=valid, is_identified=True))


class DroneExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = ImageData(self.root / "Трутни.jpg", [_wing() for _ in range(24)], caste="drone")
        self.opts = SimpleNamespace(p4_style="balanced", mating_mode="purebred", score_mode="excel_strict",
                                    caste="drone", science_cva=False, pdf=False, xlsx=True)

    def _export(self):
        result = analyze_colony(self.image, target_breed="Mellifera", reanalyze_wings=False)
        path = self.root / "analysis.xlsx"
        batch_cli._write_analysis_excel(path, "Проверка", self.image, result, self.opts)
        wb = load_workbook(path, read_only=True)
        try:
            rows = {row[0]: row[1:] for row in wb["Анализ"].values}
            wings = list(wb["Крылья"].values)[1:]
        finally:
            wb.close()
        return result, rows, wings

    def test_unfit_drones_cannot_appear_elite_in_summary_or_excel(self):
        result, rows, wings = self._export()
        self.assertEqual(result.total_score, 18)  # Классический расчёт остаётся доступным.
        self.assertEqual(result.drone_result.verdict_status, "unfit")
        self.assertEqual(len(wings), 24)
        self.assertEqual(rows["Заключение"][0], result.drone_result.verdict_title)
        self.assertNotIn("Элита", str(rows))
        summary = json.loads(json.dumps(result.to_summary_dict(), allow_nan=False))
        self.assertEqual(summary["verdict_title"], summary["drone_verdict"])
        self.assertNotIn("Элита", str(summary))
        self.assertEqual(summary["verdict_recommendation"], " ".join(result.drone_result.recommendations))
        self.assertEqual((int(summary["score"]), float(summary["breed_match_pct"])), (0, 0.0))
        self.assertEqual(self.image.analysis_results, summary)
        worker = analyze_colony(self.image, target_breed="Mellifera", caste="worker", reanalyze_wings=False)
        self.assertEqual(worker.to_summary_dict()["score"], 18)
        self.assertNotIn("drone_verdict", self.image.analysis_results)

    def test_partial_drone_measurements_keep_original_numbers_and_empty_cells(self):
        wings = self.image.wings
        wings[0].analysis.CI = 2.7
        wings[0].analysis.HI = float("nan")
        wings[1].analysis.DsA = None
        wings[2].is_enabled = False
        wings[3].analysis.is_valid = False
        wings[4].analysis.CI = float("inf")
        wings[5].template_points_pending = [3]
        result, rows, measured = self._export()
        self.assertEqual(rows["Измерено крыльев"][0], 20)
        self.assertEqual([row[0] for row in measured], [1, 2, *range(7, 25)])
        self.assertEqual(measured[:2], [(1, 2.7, -5, None), (2, 1.5, None, .8)])
        self.assertAlmostEqual(rows["Кубитальный индекс"][0], 1.56)
        self.assertAlmostEqual(result.to_summary_dict()["mean_ci"], 1.56)
        self.assertIn("Предварительно", rows["Заключение"][0])

    def test_mirrored_retry_survives_cli_tps_roundtrip(self):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        frame[15:40, 10:35] = 255
        photo = self.image.path
        Image.fromarray(frame).save(photo)
        points = [(20, 10), (120, 25), (77, 27), (45, 17), (88, 34), (97, 43), (110, 49), (65, 58)]
        wing = Wing(points=[WingPoint(*p) for p in points])
        found = scan_with_retries(frame, lambda candidate: [] if candidate is frame else [wing])
        self.assertTrue(found[0].is_mirrored)
        angle = found[0].analysis.DsA
        report, entry = batch_cli._write_recognition_result(photo, self.root / "out", found, self.opts)
        self.assertEqual(report["recovery_method"], "mirror")
        self.assertTrue(report["review_recommended"])
        restored = ImageData(entry["data"].path)
        load_tps_into_image(restored, restored.path.with_suffix(".tps"))
        restored.analyze_all_wings()
        self.assertTrue(restored.is_mirrored)
        self.assertTrue(restored.wings[0].is_mirrored)
        self.assertAlmostEqual(restored.wings[0].analysis.DsA, angle)
