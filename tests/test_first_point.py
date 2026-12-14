"""Проверки автоматического уточнения P1, включая возврат к прежней разметке."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from neurowings.workers import landmark_refiner as lm
from neurowings.core.data_models import Wing, WingPoint

if lm.TORCH_AVAILABLE:
    from neurowings.workers import local_refiner as local


@skipUnless(lm.TORCH_AVAILABLE, "Требуется PyTorch")
class FirstPointTests(TestCase):
    def setUp(self):
        self.p = np.array([(80, 90), (720, 90), (330, 125), (170, 130),
                           (315, 250), (460, 310), (515, 300), (340, 410)], float)
        self.p.setflags(write=False)
        self.img = np.zeros((501, 812, 3), dtype=np.uint8)
        self.img.setflags(write=False)

    def test_outlying_first_point_uses_plausible_direct_fit_and_keeps_seven(self):
        # Прежний общий порог в 16 пикселей мог отбросить только P1.
        old = self.p.copy()
        old[0, 0] += 25
        origin = (1701, 900)
        votes = np.zeros_like(self.p)
        with patch.object(lm, "predict", return_value=self.p) as net, \
                patch.object(local, "_shape_distances", return_value=(1., 1.)), \
                patch.object(local, "_offsets", return_value=(votes, votes)):
            before = lm.refine_crop(self.img, old + origin, origin, "cpu", local_refinement=False)
            after = lm.refine_crop(self.img, old + origin, origin, "cpu")
        self.assertEqual(net.call_count, 2)
        np.testing.assert_array_equal(before, old + origin)
        np.testing.assert_array_equal(after, self.p + origin)

    def test_small_wings_need_repeatable_agreement_and_never_change_other_points(self):
        from neurowings.workers import first_point as fp
        p = self.p * .65
        p = np.rint(p)
        points = np.repeat(p[None], 7, axis=0)
        points[4, 3] = p[0] + (6, 0)
        points[5, 1, 0] = p[0, 0] + 500
        points[6, 1, 0] = p[0, 0] + 299
        votes = np.broadcast_to([7., 0.], (7, 2, 5, 2)).copy()
        votes[1, 0] += [4., 0.]
        votes[2, 0, 0] += [3., 0.]
        votes[3, 0] = np.nan
        prior = points[:, 0].copy()
        prior[1] += (1, 0)
        result = fp._small_positions(points, fp._axes(points), votes, prior, (812, 501))
        self.assertEqual(tuple(result[0]), tuple(p[0] + (6, 0)))
        np.testing.assert_array_equal(result[1:], prior[1:])
        np.testing.assert_array_equal(points[0], p)

    def test_small_specialists_are_used_only_on_small_automatic_wings(self):
        from neurowings.workers import first_point as fp
        small = self._wing()
        for mark in small.points + small.points_stage2:
            mark.x, mark.y = round(mark.x * .65), round(mark.y * .65)
        before = np.array(small.get_active_points())
        self.assertIsNotNone(fp._load(small=True))
        self.assertIsNot(fp._load(), fp._load(small=True))
        large = self._wing()
        with patch.object(fp, "_predict", side_effect=[
                np.zeros((2, 2, 5, 2)), np.broadcast_to([-7., 0.], (1, 2, 5, 2))]) as predict:
            result = fp.refine_scan(self.img, [large, small])
        self.assertIs(result[0], large)
        np.testing.assert_array_equal(result[1].get_active_points()[1:], before[1:])
        np.testing.assert_array_equal(result[1].get_active_points()[0], before[0] - (6, 0))
        self.assertEqual(len(predict.call_args.args[0]), 1)
        self.assertIs(predict.call_args.args[2], fp._load(small=True))
        np.testing.assert_array_equal(small.get_active_points(), before)

    def test_scan_specialists_require_consistent_transverse_shift(self):
        from neurowings.workers import first_point as fp
        p = np.repeat(self.p[None], 15, axis=0)
        prior = p[:, 0].copy()
        axes = fp._axes(p)
        votes = np.broadcast_to([0., -5.], (15, 2, 5, 2)).copy()
        votes[0, 0, 0] += [4., 0.]
        result = fp._scan_positions(p, axes, votes, prior, (812, 501))
        np.testing.assert_array_equal(result[0], prior[0])
        np.testing.assert_array_equal(result[1:], np.rint(prior[1:] - (0, 4.5)))
        for bad in (votes + [2., 0.], votes * .1):
            np.testing.assert_array_equal(fp._scan_positions(p, axes, bad, prior, (812, 501)), prior)
        votes[:5, :, :, 1] = 4.
        np.testing.assert_array_equal(fp._scan_positions(p, axes, votes, prior, (812, 501)), prior)
        self.assertIsNotNone(fp._load(scan=True))

    def test_bad_shape_inconsistent_anchors_and_collisions_are_ignored(self):
        from neurowings.workers import first_point as fp
        original = self.p.copy()
        original[0, 0] += 25
        shape = {"cutoffs": [12., 24.]}
        for score in [12., np.inf, np.nan]:
            with patch.object(local, "_shape_distances", return_value=(score, score)):
                self.assertIs(fp.prefer_direct(original, self.p, (812, 501), shape), original)
        with patch.object(local, "_shape_distances", return_value=(1., 1.)):
            proposal = self.p.copy()
            proposal[3:6] += [60, 0]
            self.assertIs(fp.prefer_direct(original, proposal, (812, 501), shape), original)
            proposal = self.p.copy()
            proposal[0] = original[2]
            proposal[2] += [1, 0]
            self.assertIs(fp.prefer_direct(original, proposal, (812, 501), shape), original)

    def test_vote_requires_two_stable_networks_and_safe_position(self):
        from neurowings.workers import first_point as fp
        points = np.repeat(self.p[None], 5, axis=0)
        points[3, 3] = (83, 90)
        points[4, 1, 0] = 479
        votes = np.broadcast_to([4., 0.], (5, 2, 5, 2)).copy()
        votes[1, 0] += [0., 2.]
        votes[2, 1, 0] += [0., 1.6]
        end = fp._resolve(points, fp._axes(points), np.full((5, 2), np.nan), votes, (812, 501))
        self.assertEqual(tuple(end[0]), (83, 90))
        np.testing.assert_array_equal(end[1:], points[1:, 0])
        points[0, 0] = (1, 90)
        votes[0] = [-4., 0.]
        end = fp._resolve(points, fp._axes(points), np.full((5, 2), np.nan), votes, (812, 501))
        np.testing.assert_array_equal(end, points[:, 0])

    def test_contour_needs_many_wings_of_same_scan_and_follows_mirror(self):
        from neurowings.workers import first_point as fp
        points = np.repeat(self.p[None], 10, axis=0)
        points[1, :, 1] = 500 - points[1, :, 1]
        offsets = np.broadcast_to([0., -8.], (10, 2)).copy()
        votes = np.broadcast_to([4., 0.], (10, 2, 5, 2)).copy()
        end = fp._resolve(points, fp._axes(points), offsets, votes, (812, 501))
        np.testing.assert_array_equal(end[:2], [(80, 84), (80, 416)])
        offsets[0] = np.nan
        end = fp._resolve(points, fp._axes(points), offsets, votes, (812, 501))
        np.testing.assert_array_equal(end, points[:, 0])
        offsets[:] = np.nan
        # Согласованного сдвига обоих сетей на всём листе недостаточно без контура.
        end = fp._resolve(points, fp._axes(points), offsets, votes, (812, 501))
        np.testing.assert_array_equal(end, points[:, 0])

    def _wing(self, source="stage2"):
        def points():
            return [WingPoint(x, y) for x, y in self.p]
        wing = Wing(points=points(), points_stage2=points(), points_yolo=points(),
                    points_stage1=points(), point_sources=[source] * 8)
        wing.analyze(image_height=501, image_width=812)
        return wing

    def test_manual_and_saved_wings_are_neither_changed_nor_used_as_votes(self):
        from neurowings.workers import first_point as fp
        auto, bbox = self._wing(), self._wing("bbox")
        untouched = [self._wing(source) for source in ("manual", "gt", "yolo", "stage1")]
        manual = self._wing()
        manual.points[6].is_manual = True
        tps = self._wing()
        tps.external_tps_row = 0
        untouched.extend((manual, tps))
        votes = np.broadcast_to([0., 4.], (2, 2, 5, 2))
        with patch.object(fp, "_predict", return_value=votes) as predict:
            result = fp.refine_scan(self.img, [auto, bbox, *untouched])
        self.assertEqual(len(predict.call_args.args[0]), 2)
        for previous, wing in zip((auto, bbox), result):
            self.assertEqual(wing.point_sources, previous.point_sources)
            self.assertEqual(wing.get_active_points()[0], (80, 93))
            self.assertEqual(wing.points[0], wing.points_stage2[0])
            self.assertEqual(wing.points_yolo, previous.points_yolo)
            self.assertEqual(wing.points_stage1, previous.points_stage1)
            np.testing.assert_array_equal(wing.get_active_points()[1:], self.p[1:])
            np.testing.assert_array_equal(previous.get_active_points(), self.p)
            self.assertNotEqual(wing.analysis.DsA, previous.analysis.DsA)
        for before, after in zip(untouched, result[2:]):
            self.assertIs(before, after)
            np.testing.assert_array_equal(after.get_active_points(), self.p)

    def test_real_weights_and_missing_or_broken_model(self):
        from neurowings.workers import first_point as fp, processing
        fp._load.cache_clear()
        self.addCleanup(fp._load.cache_clear)
        data = np.random.default_rng(12).integers(0, 256, (1, 96, 96), dtype=np.uint8)
        votes = fp._predict(data, fp._axes(self.p[None]), fp._load())
        self.assertEqual(votes.shape, (1, 2, 5, 2))
        self.assertTrue(np.isfinite(votes).all())
        self.assertGreater(np.ptp(votes), 0.)
        source = [self._wing()]
        with patch.object(fp, "_predict", side_effect=RuntimeError), self.assertLogs("NeuroWings", "WARNING"):
            self.assertIs(processing._refine_first_points(self.img, source), source)
        fp._load.cache_clear()
        with patch.dict(local.DIGESTS, {"p1_aligned.npz": "0" * 64}), \
                patch.object(np, "load") as load, self.assertLogs("NeuroWings", "WARNING"):
            self.assertIsNone(fp._load())
            load.assert_not_called()
            self.assertIs(fp.refine_scan(self.img, source), source)

    def test_bbox_and_worker_respect_same_switch_and_do_not_mix_files(self):
        from types import SimpleNamespace
        from neurowings.core.data_models import BBox
        from neurowings.workers import first_point as fp, processing
        worker_cls = processing.ProcessingWorker
        pose = (self.p, np.ones(8))
        assembled = (self.p.tolist(), self.p.tolist())
        votes = np.broadcast_to([4., 0.], (1, 2, 5, 2))
        for enabled in (False, True):
            with patch.object(worker_cls, "_run_pose_batch", return_value=[True]), \
                    patch.object(worker_cls, "_extract_FirstValidPose", return_value=pose), \
                    patch.object(worker_cls, "_assemble_var_d_ray_p4_points", return_value=assembled), \
                    patch.object(fp, "_predict", return_value=votes) as predict:
                wing = worker_cls.recognize_wing_in_bbox(
                    self.img, BBox(0, 0, 812, 501), True, "cpu", True, True, True,
                    local_refinement=enabled)
                self.assertIsNotNone(wing)
                self.assertEqual(wing.get_active_points()[0], (83 if enabled else 80, 90))
                self.assertEqual(predict.call_count, int(enabled))
            result, errors = {}, []
            worker = worker_cls(["a.jpg", "b.jpg"], True, True, True, "cpu", True, True,
                                compute_profile=SimpleNamespace(), local_refinement=enabled)
            worker.finished.connect(result.update)
            worker.error.connect(errors.append)
            with patch.object(processing, "read_rgb", return_value=self.img), \
                    patch.object(processing, "scan_with_retries", side_effect=[[self._wing()], [self._wing()]]), \
                    patch.object(fp, "_predict", return_value=votes) as predict:
                worker.run()
            self.assertEqual(errors, [])
            self.assertEqual(len(result), 2)
            self.assertEqual(predict.call_count, 2 * int(enabled))
            for wings in result.values():
                self.assertEqual(wings[0].get_active_points()[0], (83 if enabled else 80, 90))
