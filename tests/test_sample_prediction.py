"""Испытания изолированного инструмента сравнения проб."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import evaluate_sample_prediction as study


class TestSamplePrediction(unittest.TestCase):
    def test_repeated_group_never_leaks_between_parts(self):
        for first, second in study.splits(30, 24, 7):
            self.assertEqual((len(first), len(second)), (24, 6))
            self.assertEqual(len(set(first) | set(second)), 30)

    def test_sample_b_changes_only_target(self):
        a = np.tile([1.55, -5.0, 0.78], (30, 1))
        b = a.copy()
        _, second = next(study.splits(30, 24, 7))
        b[second] = [3, 6, 1.1]
        first_run = next(study.evaluate({7: a}))
        second_run = next(study.evaluate({7: b}))
        self.assertEqual(first_run[4], "Mellifera")
        self.assertEqual(first_run[5:], (1., 1., 1., 1., 1.))
        self.assertEqual(second_run[4:], ("Mellifera", 0., 1., 1., 1., 1.))

    def test_correlation_changes_estimate(self):
        # Два промера одновременно пересекают верхнюю границу Mellifera.
        a = np.tile([[2.00, -6., .88], [2.32, -6., .966]], (12, 1))
        draws = np.random.default_rng(17).normal(size=(32000, 3))
        breed, _, _, independent, joint = study.estimate(a, draws)
        self.assertEqual(breed, "Mellifera")
        self.assertAlmostEqual(independent, .25, places=5)
        self.assertAlmostEqual(joint, .50, delta=.015)

    def test_duplicate_wing_rejected_even_across_scans(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text("Группа;Крыло;CI;DsA;HI\n1;5;1;-1;0,7\n2;5;1;-1;0,7\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Повтор"):
                study.load_groups(path)
