"""После нарезки DrawWing точки и угол сохраняются при обоих способах открытия."""

from unittest.mock import patch

from test_v300_ui_smoke import Image, MANUAL_TPS, PngImagePlugin, QFileDialog, UiSmokeCase


class DrawWingSplitTests(UiSmokeCase):
    def test_scissors_preserve_dsa_and_all_landmarks(self):
        self._check_split(("none", "ccw90", "cw90", "rot180"), at_edge=False)

    def test_full_frame_preserves_fractional_edge_and_dsa(self):
        self._check_split(("none",), at_edge=True)

    def test_rotated_crop_edges_survive_tps_round_trip(self):
        from neurowings.core.data_models import BBox, ImageData, Wing, WingPoint
        from neurowings.core.image_split import SplitRegion, split_image_regions
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, load_tps19
        from neurowings.core.tps_io import load_tps_into_image, save_tps_from_image

        self._activate_lab()
        scan = self.home / "scan.png"
        Image.new("RGB", (140, 140)).save(scan)
        region = SplitRegion(20, 20, 120, 120)
        # Первая точка на левой границе рамки, вторая на верхней.
        points = [(20, 50), (90, 20), (65, 45), (50, 60),
                  (60, 75), (70, 85), (80, 80), (55, 95)]
        cases = (
            (8, "ccw90", (30.0, 99.0), (0.0, 30.0)),
            (8, "cw90", (70.0, 0.0), (99.0, 70.0)),
            (8, "rot180", (99.0, 70.0), (30.0, 99.0)),
            (19, "ccw90", (30.0, 99.9999), (0.0, 30.0)),
        )
        for mode, rotation, left, top in cases:
            with self.subTest(mode=mode, rotation=rotation):
                wing = Wing(points=[WingPoint(x, y) for x, y in points],
                            bbox=BBox(20, 20, 120, 120))
                if mode == 19:
                    wing.points_19 = [WingPoint(40 + i, 50 + i) for i in range(19)]
                    for index, point in zip(WINGSDIG8_IN_19PT, wing.points):
                        wing.points_19[index] = point

                (child, wings), = split_image_regions(scan, [region], rotation, wings=[wing])
                with Image.open(child) as fragment:
                    self.assertEqual(fragment.size, (100, 100))
                    width, height = fragment.size
                tps = child.with_suffix(".tps")
                save_tps_from_image(ImageData(child, wings, width, height, landmark_mode=mode), tps)
                reopened = ImageData(child)
                load_tps_into_image(reopened, tps)
                reopened.analyze_all_wings()

                self.assertEqual(reopened.landmark_mode, mode)
                loaded, = reopened.wings
                self.assertTrue(loaded.analysis.is_valid, loaded.analysis.invalid_reason)
                self.assertEqual(loaded.get_active_points()[:2], [left, top])
                limit = 99.0 if mode == 8 else 99.9999
                self.assertEqual(wings[0].bbox, BBox(0, 0, limit, limit))
                if mode == 19:
                    record, = load_tps19(tps)
                    _, y = record["points_19"][WINGSDIG8_IN_19PT[0]]
                    self.assertAlmostEqual(y, 0.0001, places=12)

    def _check_split(self, rotations, *, at_edge):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT

        self._activate_lab()
        window = self._window()
        width, height = 2000, 1600
        points = [(900.25 + i * 27, 1050.5 + (i % 5) * 55) for i in range(19)]
        manual = [tuple(map(float, row.split())) for row in MANUAL_TPS.read_text().splitlines()[1:9]]
        # Сдвиг всех восьми точек сохраняет форму крыла. Нижняя точка в TPS получает Y=0.25.
        dy = .25 - min(y for _, y in manual) if at_edge else .5
        for index, (x, y) in zip(WINGSDIG8_IN_19PT, manual):
            points[index] = (x + .25, y + dy)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(v) for point in points for v in point))

        for mirrored in (False, True):
            for rotation in rotations:
                with self.subTest(mirrored=mirrored, rotation=rotation):
                    source = self.home / f"scan-{mirrored}-{rotation}.dw.png"
                    Image.new("RGB", (width, height)).save(source, pnginfo=metadata)
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
                        self._action(window, "Импорт 19 точек").trigger()
                    before = window.current_image.wings[0].analysis.DsA
                    self.assertAlmostEqual(before, .728874236276, places=12)
                    if mirrored:
                        self._action(window, "Отразить скан по горизонтали").trigger()
                    self.assertEqual(window.current_image.is_mirrored, mirrored)
                    self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, before, places=11)

                    # При повороте рамка покрывает только верхнюю часть скана.
                    # Она включает крыло в экранных координатах, но исключает его исходные Y.
                    box = (0, 0, width, height) if rotation == "none" else (75, 20, 1930, 620)
                    x1, y1, x2, y2 = box
                    window.act_mode_split.trigger()
                    window.chk_split_auto_process.setChecked(False)
                    window.combo_split_rotation.setCurrentIndex(window.combo_split_rotation.findData(rotation))
                    window.view.split_region_created.emit(*box)
                    window.btn_split_apply.click()
                    worker = window.split_worker
                    self.assertIsNotNone(worker)
                    self.assertTrue(worker.wait(10000))
                    self.app.processEvents()
                    child = window.current_image.path
                    self.assertNotEqual(child, source)

                    expected = []
                    for x, y in points:
                        u = (width - 1 - x if mirrored else x) - x1
                        v = height - y - y1
                        expected.append({
                            "none": (u, v), "ccw90": (v, x2 - x1 - u),
                            "cw90": (y2 - y1 - v, u), "rot180": (x2 - x1 - u, y2 - y1 - v),
                        }[rotation])
                    project = child.with_suffix(".nw.json")
                    tps = child.with_suffix(".tps")
                    self.assertTrue(project.is_file())
                    self.assertTrue(tps.is_file())
                    for use_project in (True, False):
                        with self.subTest(project=use_project):
                            if not use_project:
                                project.unlink()
                            window._load_file_paths([child])
                            reopened = window.current_image
                            wing, = reopened.wings
                            self.assertEqual(reopened.is_mirrored, mirrored)
                            if at_edge:
                                self.assertEqual(wing.points_19[WINGSDIG8_IN_19PT[0]].y, 1599.75)
                            self.assertAlmostEqual(wing.analysis.DsA, before, places=12)
                            self.assertEqual([(p.x, p.y) for p in wing.points_19], expected)
                            self.assertEqual(wing.get_active_points(), [expected[i] for i in WINGSDIG8_IN_19PT])
