"""Проверки анализа трутней по промерам передних и задних крыльев."""

import json
from pathlib import Path
import unittest

from neurowings.core import drone_analysis as drone
from neurowings.core.calculations import KARTASHOV_CI_BOUNDS
from neurowings.core.constants import BREEDS
from neurowings.core.data_models import ImageData, Wing, WingAnalysis


def colony(values, breed="Mellifera"):
    return drone.analyze_drone_colony([{"CI": ci} for ci in values], breed)


class DroneModeTests(unittest.TestCase):
    def test_caste(self):
        for name in ("drone", " Drones ", "Трутень", "трутни", "♂♂"):
            self.assertEqual(drone.normalize_caste(name), "drone")
        for name in (None, "", "worker", "матка", "другое"):
            self.assertEqual(drone.normalize_caste(name), "worker")

    def test_scale(self):
        bounds = drone.DRONE_RUTTNER_CI_BOUNDS
        self.assertEqual(bounds[:5], (0.71, 0.76, 0.82, 0.88, 0.94))
        self.assertEqual(bounds[5:], KARTASHOV_CI_BOUNDS[5:])
        self.assertEqual(bounds[5], 1.0)
        self.assertEqual(bounds[10], 1.4)
        for value, expected in [(0.705, 0), (0.71, 1), (0.999, 5), (1, 6),
                                (1.399, 10), (1.4, 11), (1.86, 15), (1.999, 15),
                                (2, 16), (2.159, 16), (2.16, 17), (11, 31)]:
            with self.subTest(value=value):
                self.assertEqual(drone.classify_drone_ruttner_class(value), expected)
        hist = drone.build_drone_ci_histogram([0.5, 2, 2.1, float("nan"), -1])
        self.assertEqual(hist["counts"][0], 1)
        self.assertEqual(hist["counts"][16], 2)
        self.assertEqual(hist["total"], sum(hist["counts"]))
        self.assertEqual(hist["total"], 3)

    def test_mellifera_fit(self):
        result = colony([1.80, 1.95, 2.05])
        self.assertEqual(result.verdict_status, "fit")
        self.assertEqual(result.breed_fit_pct, 100)
        self.assertFalse(result.mean_ci_below_170)

    def test_mellifera_low_mean(self):
        result = colony([1.50, 1.70])
        self.assertEqual(result.verdict_status, "unfit")
        self.assertTrue(result.mean_ci_below_170)
        self.assertIn("1.70", " ".join(result.recommendations))
        self.assertEqual(colony([1.70] * 10).verdict_status, "conditional")

    def test_one_low_drone_rejects_family(self):
        result = colony([1.39] + [1.9] * 99)
        self.assertEqual(result.verdict_status, "unfit")
        self.assertEqual(result.below_class_11_count, 1)
        self.assertEqual(result.below_class_11_pct, 1)
        self.assertIn("1.40", " ".join(result.recommendations))
        self.assertEqual(colony([1.40] + [1.9] * 99).verdict_status, "fit")
        self.assertEqual(colony([0.98, 1, 2]).sub_unit_count, 1)

    def test_other_breeds(self):
        for breed, standard in drone.DRONE_BREED_STANDARDS.items():
            self.assertEqual(standard["DsA"], BREEDS[breed]["DsA"])
            self.assertEqual(standard["HI"], BREEDS[breed]["HI"])
            self.assertEqual(colony([standard["target"][0]], breed).verdict_status, "fit")
        self.assertEqual(colony([1.80] + [2.60] * 9, "Carnica").verdict_status, "conditional")
        self.assertEqual(colony([1.80] + [2.60] * 8, "Carnica").verdict_status, "unfit")
        self.assertEqual(colony([2.19], "Carnica").verdict_status, "unfit")

    def test_image_measurements_and_filters(self):
        first = WingAnalysis(is_valid=True, CI=1.8, DsA=-2, HI=0.8, wing_span_px=200)
        second = WingAnalysis(is_valid=True, CI=2, DsA=0, HI=1, wing_span_mm=4.8)
        image = ImageData(Path("скан.jpg"), dpi=1270, wings=[
            Wing(analysis=first), Wing(analysis=second),
            Wing(is_enabled=False, analysis=WingAnalysis(is_valid=True, CI=0.8)),
            Wing(analysis=WingAnalysis(is_valid=False, CI=0.4)), Wing(),
        ])
        result = drone.analyze_drone_colony(image, "Mellifera", [20], [True])
        self.assertEqual(result.valid_count, 2)
        self.assertAlmostEqual(result.ci.mean, 1.9)
        self.assertAlmostEqual(result.ci.std, 0.02 ** 0.5)
        self.assertAlmostEqual(result.ci.cv, result.ci.std / 1.9 * 100)
        self.assertEqual(result.dsa.min_val, -2)
        self.assertEqual(result.dsa.max_val, 0)
        self.assertAlmostEqual(result.hi.mean, 0.9)
        self.assertAlmostEqual(result.size_check["mean_mm"], 4.4)
        summary = json.loads(json.dumps(result.to_summary_dict(), allow_nan=False))
        self.assertEqual(summary["hindwing"]["extra_venation_count"], 1)
        self.assertEqual(drone.analyze_drone_colony(image.wings, "Mellifera").valid_count, 2)
        self.assertEqual(drone.analyze_drone_colony([first, second]).valid_count, 2)

    def test_missing_data(self):
        self.assertEqual(colony([]).verdict_status, "no_data")
        self.assertEqual(colony([float("nan"), 0, None]).verdict_status, "no_data")
        self.assertIsNone(colony([1.9], None).breed_fit_pct)

    def test_hamuli_ranges(self):
        for caste, lo, hi in [("worker", 14, 28), ("queen", 13, 23), ("drone", 13, 29)]:
            result = drone.analyze_hindwing_traits([lo - 1, lo, hi, hi + 1], caste=caste,
                                                   target_breed="Carpatica")
            self.assertEqual(result.hamuli_range, (lo, hi))
            self.assertEqual(result.out_of_norm_indices, [0, 3])
            self.assertEqual(result.mean_hamuli, (lo + hi) / 2)
            self.assertEqual(result.breed_mean_hamuli, 21.6)
            self.assertEqual(len(result.warnings), 2)

    def test_extra_venation(self):
        result = drone.analyze_hindwing_traits(extra_venation_flags=[True, 0, 1, None, 0])
        self.assertEqual(result.extra_venation_count, 2)
        self.assertEqual(result.extra_venation_pct, 50)
        self.assertIn("матки", result.lineage_marker_note)
        empty = drone.analyze_hindwing_traits()
        self.assertIsNone(empty.mean_hamuli)
        self.assertIsNone(empty.extra_venation_pct)
        self.assertEqual(empty.out_of_norm_indices, [])
        self.assertEqual(empty.warnings, [])

    def test_size(self):
        self.assertEqual(drone.check_drone_wing_size_mm([])["status"], "no_dpi")
        self.assertEqual(drone.check_drone_wing_size_mm([3.6, 4.5])["status"], "normal")
        small = drone.check_drone_wing_size_mm([3.59, 4.4])
        self.assertEqual(small["status"], "suspect")
        self.assertEqual(small["small_pct"], 50)

    def test_short_hyphens(self):
        for path in (Path(__file__), Path(drone.__file__)):
            source = path.read_text(encoding="utf-8")
            for forbidden in (0x2013, 0x2014):
                self.assertNotIn(chr(forbidden), source)
