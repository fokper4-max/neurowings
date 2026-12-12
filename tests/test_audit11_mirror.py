"""После нарезки отражённого скана знак угла сохраняется с проектом и без него."""

import json
from unittest.mock import patch

from test_v300_ui_smoke import Image, MANUAL_TPS, QFileDialog, UiSmokeCase


class MirroredSplitTests(UiSmokeCase):
    def test_child_keeps_orientation_in_project_and_tps(self):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, save_tps19
        from neurowings.core.project_io import save_project

        self._activate_lab()
        window = self._window()
        coordinates = MANUAL_TPS.read_text().splitlines()[1:9]
        for mode in (8, 19):
            with self.subTest(points=mode):
                scan = self.home / f"scan{mode}.png"
                Image.new("RGB", (2000, 1700), "white").save(scan)
                source_tps = scan.with_suffix(".tps")
                if mode == 8:
                    source_tps.write_text("\n".join(["LM=8", *coordinates, f"IMAGE={scan.name}"]))
                else:
                    points = [(900 + i * 27, 1050 + (i % 5) * 55) for i in range(19)]
                    for index, row in zip(WINGSDIG8_IN_19PT, coordinates):
                        points[index] = tuple(map(float, row.split()))
                    save_tps19([points], source_tps, image_name=scan.name)
                window._load_file_paths([scan])
                self.assertTrue(save_project(window.current_image, source_tps))
                window._load_file_paths([scan])
                self._action(window, "Отразить скан по горизонтали").trigger()
                source = window.current_image
                self.assertTrue(source.is_mirrored)
                angle = source.wings[0].analysis.DsA
                self.assertAlmostEqual(angle, 0.728874, places=6)
                original = source_tps.read_bytes()

                window.act_mode_split.trigger()
                window.chk_split_auto_process.setChecked(False)
                window.combo_split_rotation.setCurrentIndex(window.combo_split_rotation.findData("none"))
                window.view.split_region_created.emit(0, 0, source.width, source.height)
                window.view.split_region_created.emit(0, 0, 128, 128)
                window.btn_split_apply.click()
                worker = window.split_worker
                self.assertIsNotNone(worker)
                self.assertTrue(worker.wait(10000))
                self.app.processEvents()
                child = window.current_image
                self.assertNotEqual(child.path, source.path)
                self.assertEqual(source_tps.read_bytes(), original)
                self.assertAlmostEqual(child.wings[0].analysis.DsA, angle)
                empty, = [image for image in window.images.values()
                          if image.path not in (source.path, child.path)]
                self.assertEqual(empty.wings, [])
                self.assertFalse(empty.path.with_suffix(".tps").exists())
                self.assertTrue(empty.is_mirrored)
                project = child.path.with_suffix(".nw.json")
                self.assertIs(json.loads(project.read_bytes())["is_mirrored"], True)
                tps = child.path.with_suffix(".tps")
                saved = tps.read_bytes()
                for use_project in (True, False):
                    if not use_project:
                        project.unlink()
                    window._load_file_paths([child.path])
                    reopened = window.current_image
                    self.assertTrue(reopened.is_mirrored)
                    self.assertTrue(reopened.wings[0].is_mirrored)
                    self.assertAlmostEqual(reopened.wings[0].analysis.DsA, angle)
                    self.assertEqual(tps.read_bytes(), saved)
                if mode == 19:
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(tps), "")):
                        self._action(window, "Импорт 19 точек").trigger()
                    self.assertEqual(window.current_image.path, tps)
                    self.assertTrue(window.current_image.is_mirrored)
                    self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, angle)

                # Второе отражение возвращает исходную ориентацию, включая запись в TPS.
                window._load_file_paths([child.path])
                self.assertTrue(save_project(window.current_image, tps))
                window._load_file_paths([child.path])
                self._action(window, "Отразить скан по горизонтали").trigger()
                project.unlink()
                window._load_file_paths([child.path])
                self.assertFalse(window.current_image.is_mirrored)
                self.assertAlmostEqual(window.current_image.wings[0].analysis.DsA, angle)
