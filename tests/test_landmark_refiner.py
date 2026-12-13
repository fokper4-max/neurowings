"""Проверки встроенной сети, переноса координат и возврата к прежним точкам."""
import hashlib
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from neurowings.workers import landmark_refiner as lm
from neurowings.workers.processing import ProcessingWorker


class TestLandmarkRefiner(TestCase):
    def setUp(self):
        self.points = np.array([(80, 100), (720, 120), (380, 140), (170, 130),
                                (320, 250), (480, 310), (515, 300), (340, 410)], float)
        self.size = (800, 500)

    def test_invalid_maps_do_not_become_points_on_padding(self):
        scores = np.zeros((8, 144, 192), dtype=np.float32)
        args = (np.array([.5, .5]), np.array([20, 30]), (688, 456))
        self.assertIsNone(lm._decode(scores, *args))
        scores[:, 0, 0] = 1000
        self.assertIsNone(lm._decode(scores, *args))
        scores[:, 40, 60] = 80
        # Центр ячейки (60, 40) после вычитания полей и деления на масштаб.
        result = lm._decode(scores, *args)
        np.testing.assert_allclose(result, [[201.5, 101.5]] * 8)
        scores[4, 23, 78] = np.nan
        self.assertIsNone(lm._decode(scores, *args))

    def test_guard_for_both_resolutions_and_neighbouring_wing(self):
        for scale in (.5, 1., 2.):
            old = self.points * scale
            size = np.multiply(self.size, scale)
            proposed = old + scale
            proposed[1] = old[1] + (34 * scale, 0)
            proposed[2] = old[2] + (16 * scale, 0)
            selected = lm.choose(old, proposed, size)
            np.testing.assert_equal(selected[1], old[1])
            np.testing.assert_equal(selected[2], proposed[2])
            proposed[3:5] += (0, 50 * scale)
            np.testing.assert_equal(lm.choose(old, proposed, size), old)

    def test_cubital_index_uses_both_estimates_before_rounding(self):
        old = self.points + .4
        new = self.points + [1.4, 2.4]
        new[4] += [20, 0]
        selected = lm.choose(old, new, self.size)
        np.testing.assert_allclose(selected[4], old[4])
        np.testing.assert_allclose(selected[5:7], old[5:7] + [.5, 1.])
        np.testing.assert_allclose(selected[7], new[7])

    def test_missing_outside_duplicate_and_rounded_collisions_are_rejected(self):
        old = self.points
        self.assertIs(lm.choose(old, None, self.size), old)
        for invalid in [(0, -1), (np.nan, 120), (800, 20), old[3] + 1]:
            candidate = old + 1
            candidate[0] = invalid
            self.assertIs(lm.choose(old, candidate, self.size), old)
        nearby = old.copy()
        nearby[1] = (798, 120)
        candidate = nearby.copy()
        candidate[1] = (799.99, 120)
        self.assertIs(lm.choose(nearby, candidate, self.size), nearby)
        collision = old.copy()
        collision[6] = [481, 311]
        new = collision.copy()
        new[5:7] = [[481, 311], [480, 310]]
        self.assertIs(lm.choose(collision, new, self.size), collision)

    def test_assembly_preserves_origin_wingsdig_order_and_original_stage1(self):
        offset = np.array([1700, 3400])
        old = self.points + offset
        raw = old[[0, 1, 3, 2, 4, 5, 6, 7]].tolist()
        img = np.zeros((500, 800, 3), dtype=np.uint8)
        cached = (raw, raw, raw, raw, 1., img)
        with patch.object(ProcessingWorker, "_refine_wing_scale_normalized_models", return_value=cached),              patch("neurowings.workers.processing.refine_points", return_value=old.tolist()),              patch.object(lm, "predict", return_value=self.points + [1, 2]) as predict:
            result, stage1 = ProcessingWorker._assemble_var_d_ray_p4_points(
                img, (np.array(raw) - offset).tolist(), *offset, True, True, True)
        predict.assert_called_once_with(img, "cpu")
        expected = old + [1, 2]
        expected[4:7] = old[4:7] + [.5, 1.]
        np.testing.assert_equal(np.asarray(result), expected)
        np.testing.assert_equal(np.asarray(stage1), old)

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_bundled_weights_and_network_on_odd_dimensions(self):
        self.assertEqual(hashlib.sha256(lm.WEIGHTS.read_bytes()).hexdigest(), lm.SHA256)
        image = np.random.default_rng(423).integers(0, 256, (501, 849, 3), dtype=np.uint8)
        prediction = lm.predict(image)
        self.assertEqual(prediction.shape, (8, 2))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(((prediction >= 0) & (prediction < (849, 501))).all())
        self.assertIsNone(lm.predict(image[:20]))

    @skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
    def test_invalid_weights_or_runtime_error_leave_points_untouched(self):
        lm._load.cache_clear()
        self.addCleanup(lm._load.cache_clear)
        img = np.zeros((500, 800, 3), dtype=np.uint8)
        with patch.object(lm, "SHA256", "0" * 64), patch.object(np, "load") as load,              self.assertLogs("NeuroWings", "WARNING"):
            self.assertIs(lm.refine_crop(img, self.points, (0, 0), "cpu"), self.points)
            load.assert_not_called()
        with patch.object(lm, "predict", side_effect=RuntimeError("test")),              self.assertLogs("NeuroWings", "WARNING"):
            self.assertIs(lm.refine_crop(img, self.points, (0, 0), "cpu"), self.points)
