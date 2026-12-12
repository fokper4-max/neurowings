"""Контроль дробного угла DsA после экспорта DrawWing в TPS19."""

from unittest.mock import patch

from test_v300_ui_smoke import Image, MANUAL_TPS, PngImagePlugin, QFileDialog, UiSmokeCase


class Tps19PrecisionTests(UiSmokeCase):
    def test_tps19_scan_bounds_match_menu_import(self):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, save_tps19

        self._activate_lab()
        window = self._window()
        photo = self.home / "Граница.png"
        height = 1800
        Image.new("RGB", (3000, height)).save(photo)
        tps = photo.with_suffix(".tps")
        points = [(900 + i * 27, 1050 + (i % 5) * 55) for i in range(19)]
        for index, row in zip(WINGSDIG8_IN_19PT, MANUAL_TPS.read_text().splitlines()[1:9]):
            points[index] = tuple(map(float, row.split()))
        # При Y=height точка на верхнем ряду, при Y=0 она уже за нижней границей.
        index = WINGSDIG8_IN_19PT[7]
        points[index] = (points[index][0], height)
        outside = points.copy()
        outside[index] = (points[index][0], 0)
        save_tps19([points, outside], tps, image_name=photo.name)
        window._load_file_paths([photo])
        self.assertEqual([w.analysis.is_valid for w in window.current_image.wings], [True, False])
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(tps), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertEqual(window.current_image.path, tps)
        self.assertEqual([w.analysis.is_valid for w in window.current_image.wings], [True, False])

    def test_fractional_drawwing_tps19_roundtrip(self):
        from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT, load_tps19

        self._activate_lab()
        window = self._window()
        path = self.home / "Проба.dw.png"
        points = [(900.125 + i * 27, 1050.375 + (i % 5) * 55) for i in range(19)]
        points[10] = (1.123456789012345, 0.123456789012345)
        for index, row in zip(WINGSDIG8_IN_19PT, MANUAL_TPS.read_text().splitlines()[1:9]):
            x, y = map(float, row.split())
            points[index] = (x + .25, y + .5)
        points[WINGSDIG8_IN_19PT[7]] = (1407.5, 1503.5)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(value) for pair in points for value in pair))
        Image.new("RGB", (2000, 1600)).save(path, pnginfo=metadata)

        def open_points(source):
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
                self._action(window, "Импорт 19 точек").trigger()
            self.assertEqual(window.current_image.path, source)
            return window.current_image.wings[0]

        def export_points(target):
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")):
                self._action(window, "Экспорт 19 точек").trigger()
            self.assertEqual(load_tps19(target)[0]["points_19"], points)

        source = open_points(path)
        self.assertAlmostEqual(source.analysis.DsA, 0.151903753957, places=10)
        tps = self.home / "Экспорт.tps"
        export_points(tps)
        imported = open_points(tps)
        self.assertAlmostEqual(imported.analysis.DsA, source.analysis.DsA, places=10)
        export_points(self.home / "Повторный экспорт.tps")

        # Пользователь сдвигает одну точку на исходной картинке при увеличении.
        open_points(path)
        index = WINGSDIG8_IN_19PT[4]
        x, y = points[index]
        points[index] = (x + .125, y + .25)
        window.view.point_moved.emit(0, 4, *points[index])
        export_points(self.home / "После правки.tps")
