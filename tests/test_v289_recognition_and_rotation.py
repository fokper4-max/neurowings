"""Регрессии при уточнении точек и нумерации крыльев на скане."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

from neurowings.core.constants import YOLO_TO_WINGSDIG
from neurowings.core.data_models import BBox, Wing, WingPoint
from neurowings.workers import landmark_refiner as lm
from neurowings.workers.processing import ProcessingWorker as Worker


POINTS = np.array([(55, 116), (692, 148), (322, 160), (145, 164),
                   (306, 278), (393, 316), (450, 308), (290, 448)], float)


class RecognitionTests(TestCase):
    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_p1_must_fit_the_seven_points_that_will_actually_remain(self):
        from neurowings.workers import first_point, local_refiner

        shape = local_refiner._arrays("shape.npz")
        current = POINTS + (0, 48)
        mixed = current.copy()
        mixed[0] = POINTS[0]
        scores = local_refiner._shape_distances(np.array([current, POINTS, mixed]), shape)
        self.assertLess(max(scores[:2]), shape["cutoffs"][0])
        self.assertGreater(scores[2], shape["cutoffs"][1])
        with patch.object(first_point, "_load", return_value=True):
            self.assertIs(first_point.prefer_direct(current, POINTS, (800, 550), shape), current)
            bad_direct = POINTS.copy()
            bad_direct[3] += (45, 30)
            good = POINTS + 1
            self.assertIs(first_point.prefer_direct(good, bad_direct, (800, 550), shape), good)

    def test_calibration_commutes_with_reflection(self):
        calibrate = Worker._apply_kartashov_vein_axis_calibration
        reference = np.array(calibrate(POINTS))
        for sign in ((-1, 1), (1, -1)):
            offset = np.where(np.array(sign) < 0, 800., 0.)
            points = POINTS * sign + offset
            result = np.array(calibrate(points))
            np.testing.assert_allclose(result, reference * sign + offset)
            # P5 смещается от P8 поперёк оси, P7 - к P8, независимо от знака экранной Y.
            dx, dy = points[1] - points[0]
            normal = np.array([-dy, dx])
            side = (points[7] - points[0]) @ normal
            self.assertLess((result[4] - points[4]) @ normal * side, 0)
            self.assertGreater((result[6] - points[6]) @ normal * side, 0)

    def test_patch_keeps_requested_pixel_at_center_on_all_edges(self):
        image = np.arange(1, 1 + 7 * 9 * 3, dtype=np.uint8).reshape(7, 9, 3)
        for x, y in [(1, 2), (0, 5), (8, 0), (8, 6), (4, 3)]:
            for side in (6, 7):
                with self.subTest(center=(x, y), side=side):
                    chip, center = Worker._extract_zero_padded_patch_exact(image, x, y, side)
                    self.assertEqual(center, (x, y))
                    r = side // 2
                    padded = np.pad(image, ((r, r), (r, r), (0, 0)))
                    np.testing.assert_array_equal(chip, padded[y:y + side, x:x + side])

    def _frame(self, base, last_shift):
        worker = Worker([], True, True, None, "cpu", compute_profile=SimpleNamespace())
        frame = np.zeros((750, 1050, 3), np.uint8)
        box = (100, 120, 900, 620)

        def pose(margin, shift):
            if shift is None:
                return []
            points = POINTS[YOLO_TO_WINGSDIG] + margin + (shift, 0)
            keypoints = SimpleNamespace(xy=lm.torch.tensor(points[None]), conf=None)
            return [SimpleNamespace(keypoints=keypoints)]

        batches = [pose(20, base), pose(18, 0), pose(22, last_shift)]
        with patch.object(worker, "_detect_wings_boxes", return_value=[box]), \
                patch.object(worker, "_run_pose_batch", side_effect=[batches[:2], batches[2:]]):
            return worker._recognize_frame(frame, Path("scan.jpg"), 2, (1., .92, 1.08),
                                           False, .22, 1280, 768)

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_agreeing_margins_recover_one_wing_in_scan_coordinates(self):
        wings = self._frame(None, 2)
        self.assertEqual(len(wings), 1)
        self.assertEqual(wings[0].bbox, BBox(100, 120, 900, 620))
        expected = Worker._apply_kartashov_vein_axis_calibration(POINTS + (101, 120))
        np.testing.assert_array_equal(wings[0].get_active_points(), np.rint(expected))

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_margins_do_not_duplicate_a_wing_or_recover_conflicting_guesses(self):
        self.assertEqual(len(self._frame(0, 2)), 1)
        self.assertEqual(self._frame(None, 35), [])
        self.assertEqual(self._frame(None, None), [])

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_empty_keypoints_do_not_require_confidence(self):
        empty = SimpleNamespace(xy=lm.torch.empty((0, 8, 2)))
        result = Worker._extract_FirstValidPose([SimpleNamespace(keypoints=empty)], 800, 550)
        self.assertIsNone(result)


class RotationTests(TestCase):
    def test_horizontal_and_reflected_horizontal_keep_original_pixels(self):
        image = np.zeros((550, 800, 3), np.uint8)
        for points in (POINTS, POINTS * (-1, 1) + (799, 0)):
            with patch.object(lm, "predict", return_value=points) as predict:
                result = lm.refine_crop(image, points, (0, 0), "cpu", local_refinement=False)
            self.assertIs(predict.call_args.args[0], image)
            np.testing.assert_array_equal(result, points)

    def test_tilted_pixels_and_points_are_aligned_and_mapped_back(self):
        origin = (1703, 805)
        for angle in (-30, -20, 20, 30):
            with self.subTest(angle=angle):
                matrix = cv2.getRotationMatrix2D((400, 280), angle, 1.)
                points = POINTS @ matrix[:, :2].T + matrix[:, 2] + (80, 160)
                image = np.full((900, 960, 3), 17, np.uint8)
                for i, p in enumerate(points):
                    cv2.circle(image, tuple(np.rint(p).astype(int)), 5, (40 + 25 * i, 120, 180), -1)
                seen = []

                def predict(crop, device):
                    # Имитируем сеть, которая видит все восемь меток на горизонтальном крыле.
                    marks = np.array([
                        np.argwhere((crop[:, :, 0] == 40 + 25 * i)
                                    & (crop[:, :, 2] == 180)).mean(0)[::-1]
                        for i in range(8)
                    ])
                    seen.append((marks, crop.min()))
                    return marks

                previous = points + origin
                previous[2] += (5, -3)
                with patch.object(lm, "predict", side_effect=predict):
                    result = lm.refine_crop(image, previous, origin, "cpu", local_refinement=False)
                marks, minimum = seen[0]
                self.assertLess(abs(marks[1, 1] - marks[0, 1]), 1.5)
                self.assertGreater(minimum, 0)
                np.testing.assert_allclose(result, points + origin, atol=1.)

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_local_models_see_aligned_points_and_cannot_jump_to_another_wing(self):
        from neurowings.workers import local_refiner

        image = np.full((750, 850, 3), 80, np.uint8)
        points = POINTS.copy()
        points[1, 1] += 300
        origin = (900, 100)
        previous = points + origin
        with patch.object(lm, "predict", return_value=POINTS) as predict, \
                patch.object(local_refiner, "refine", side_effect=lambda c, p, *args: p + 100) as refine:
            result = lm.refine_crop(image, previous, origin, "cpu")
        aligned, local = refine.call_args.args[:2]
        self.assertIs(aligned, predict.call_args.args[0])
        self.assertAlmostEqual(local[0, 1], local[1, 1])
        np.testing.assert_array_equal(result, previous)


class RowOrderTests(TestCase):
    def test_two_sloping_rows_on_scan_27_at_different_resolutions(self):
        from neurowings.core.wing_order import sort_wings_by_rows

        # Центры 23 групп TPS в экранных координатах, порядок групп в исходном файле.
        centers = [(3432, 342), (5432, 379), (7512, 495), (25934, 527), (11505, 662),
                   (13616, 662), (15651, 720), (19923, 677), (22019, 710), (23970, 749),
                   (27778, 872), (3232, 1364), (13299, 1394), (5275, 1481), (9352, 1563),
                   (11297, 1734), (15270, 1609), (17665, 1522), (19690, 1529), (21689, 1728),
                   (23617, 1575), (25626, 1649), (27472, 1599)]
        expected = [1, 2, 3, 5, 6, 7, 8, 9, 10, 4, 11, 12, 14, 15, 16, 13, 17, 18, 19, 20, 21, 22, 23]
        for scale in (.25, 1., 4.):
            wings = [Wing(points=[WingPoint(*p) for p in
                          (POINTS - POINTS.mean(0) + center) * scale + (0, 137)])
                     for center in centers]
            ordered = sort_wings_by_rows(wings[::-1])
            self.assertEqual(ordered, [wings[i - 1] for i in expected])

    def test_overlapping_row_heights_and_in_place_order(self):
        from neurowings.core.wing_order import sort_wings_by_rows

        # Правый край первого ряда ниже левого края второго.
        expected = [Wing(bbox=BBox(x, y + .1 * x, x + 800, y + .1 * x + 400))
                    for y in (0, 700) for x in range(0, 10_000, 1000)]
        wings = expected[::-1]
        sort_wings_by_rows(wings)
        self.assertEqual(wings, expected)

    def test_empty_and_single(self):
        from neurowings.core.wing_order import sort_wings_by_rows

        self.assertEqual(sort_wings_by_rows([]), [])
        wing = Wing(bbox=BBox(1, 1, 800, 330))
        self.assertEqual(sort_wings_by_rows([wing]), [wing])

    def test_steep_rows_vertical_column_and_nan_bbox(self):
        from neurowings.core.wing_order import sort_wings_by_rows
        import math

        # Два ряда с наклоном ~25 градусов (tan(25°) ≈ 0.466 > 1/3).
        slope = math.tan(math.radians(25.0))
        steep = [Wing(bbox=BBox(x, y + slope * x, x + 650, y + slope * x + 330))
                 for y in (0, 900) for x in range(0, 6000, 1200)]
        self.assertEqual(sort_wings_by_rows(steep[::-1]), steep)

        # Вертикальный столбец с небольшим дрейфом по X.
        col = [Wing(bbox=BBox(100 + (i % 2) * 50, i * 300, 750 + (i % 2) * 50, i * 300 + 332))
               for i in range(6)]
        self.assertEqual(sort_wings_by_rows(col[::-1]), col)

        # Крыло с NaN в точках и bbox не ломает порядок остальных крыльев.
        valid = [Wing(bbox=BBox(x, y, x + 650, y + 330))
                 for y in (100, 900) for x in (100, 1100, 2100)]
        broken = Wing(points=[WingPoint(math.nan, math.nan) for _ in range(8)],
                      bbox=BBox(math.nan, math.nan, math.nan, math.nan))
        ordered = sort_wings_by_rows([valid[3], broken, valid[0], valid[5], valid[1], valid[4], valid[2]])
        self.assertEqual(ordered[:6], valid)
        self.assertIs(ordered[6], broken)
