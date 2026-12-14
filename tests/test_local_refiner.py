"""Проверка двух локальных сетей и независимого от них способа версии 2.8.5."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from neurowings.workers import landmark_refiner as lm

if lm.TORCH_AVAILABLE:
    from neurowings.workers import local_refiner as local


@skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
class LocalRefinerTests(TestCase):
    def setUp(self):
        self.points = np.array([(80, 90), (720, 90), (330, 125), (170, 130),
                                (315, 250), (460, 310), (515, 300), (340, 410)], float)
        self.crop = np.random.default_rng(42).integers(0, 256, (501, 812, 3), dtype=np.uint8)
        self.crop.setflags(write=False)
        self.points.setflags(write=False)

    def test_bad_whole_wing_cannot_override_valid_points_or_block_two_local_votes(self):
        # У архивных крыльев две разные точки сливались на общем изображении.
        bad = self.points.copy()
        bad[7] = bad[5]
        offset = np.full((8, 2), 1.)
        with patch.object(local, "_choose_shape", side_effect=AssertionError), \
                patch.object(local, "_offsets", return_value=(offset, offset)):
            result = local.refine(self.crop, self.points, self.points, bad)
        np.testing.assert_array_equal(result[0], self.points[0])
        np.testing.assert_array_equal(result[1:], self.points[1:] + .75)

    def test_joint_vote_has_strict_agreement_limit_and_keeps_first_point(self):
        first = np.ones_like(self.points)
        second = first.copy()
        second[2] += (3, 0)
        first[3] = second[3] = (5, 1)
        first[4] = second[4] = (5, 0)
        second[5, 0] = np.nan
        result = local._combine(self.points, 640, first, second)
        expected = self.points.copy()
        expected[[1, 6, 7]] += .75
        expected[4, 0] += 3.75
        np.testing.assert_array_equal(result, expected)

    def test_old_mode_and_failed_network_keep_full_285_result_with_offset(self):
        origin = (1024, 4097)
        prev = (self.points + origin).tolist()
        proposal = self.points + [1., 2.]
        expected = lm.choose(self.points, proposal, (812, 501)) + origin
        with patch.object(lm, "predict", return_value=proposal), \
                patch.object(local, "refine", side_effect=RuntimeError) as refine:
            before = lm.refine_crop(self.crop, prev, origin, "cpu", local_refinement=False)
            refine.assert_not_called()
            with self.assertLogs("NeuroWings", "WARNING"):
                after = lm.refine_crop(self.crop, prev, origin, "cpu")
            refine.assert_called_once()
        np.testing.assert_array_equal(before, expected)
        np.testing.assert_array_equal(after, expected)
        np.testing.assert_array_equal(prev, self.points + origin)

    def test_validated_weights_execute_on_cpu_and_corruption_falls_back(self):
        local._load.cache_clear()
        self.addCleanup(local._load.cache_clear)
        shape, micro, scale = local._load()
        self.assertEqual(shape["means"].shape, (2, 16))
        with lm.torch.inference_mode():
            offsets = local._offsets(self.crop, self.points, 640, micro, scale)
        for array in offsets:
            self.assertEqual(array.shape, (8, 2))
            self.assertTrue(np.isfinite(array).all())
            self.assertGreater(float(np.ptp(array)), 0.)
        local._load.cache_clear()
        with patch.dict(local.DIGESTS, {"shape.npz": "0" * 64}), \
                patch.object(np, "load") as load, self.assertLogs("NeuroWings", "WARNING"):
            self.assertIsNone(local._load())
            load.assert_not_called()

    def test_shape_requires_strong_evidence_and_nearby_anchors(self):
        direct = self.points.copy()
        direct[4] += (20, 0)
        model = {"cutoffs": (12., 24.)}
        with patch.object(local, "_shape_distances", return_value=(30., 10.)):
            self.assertIs(local._choose_shape(self.points, direct, model), direct)
            self.assertIs(local._choose_shape(self.points, direct + 200, model), self.points)
        with patch.object(local, "_shape_distances", return_value=(30., 13.)):
            self.assertIs(local._choose_shape(self.points, direct, model), self.points)

    def test_scale_limits_rounding_and_out_of_bounds(self):
        for span in (399., 400., 990., 991.):
            points = self.points.copy()
            points[0] = (0, 90)
            points[1] = (span, 90)
            crop = np.zeros((500, 1010, 3), dtype=np.uint8)
            offset = np.ones_like(points)
            with self.subTest(span=span), patch.object(local, "_offsets", return_value=(offset, offset)) as predict:
                result = local.refine(crop, points, points, points)
                self.assertEqual(predict.called, 400 <= span <= 990)
                self.assertEqual(result[3, 0] > points[3, 0], predict.called)
        points = self.points.copy()
        points[4] = (811, 301)
        with patch.object(local, "_offsets", return_value=(offset, offset)):
            self.assertIs(local.refine(self.crop, points, points, points), points)
