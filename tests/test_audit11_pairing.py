"""Подбор парного TPS по имени скана внутри разметки."""

import json
from unittest.mock import patch

from test_v300_ui_smoke import Image, MANUAL_TPS, QFileDialog, UiSmokeCase


class TpsPairingTests(UiSmokeCase):
    def test_folder_pairs_tps_only_with_image_named_in_header(self):
        scans = [self.home / "Проба.png", self.home / "Проба.jpg"]
        png, jpg = scans
        for scan in scans:
            Image.new("RGB", (3000, 1800)).save(scan)
        tps = jpg.with_suffix(".TPS")
        original = MANUAL_TPS.read_text().replace(
            "IMAGE=sample_tpsdig2.jpg", r"IMAGE=C:\Сканы\Проба.JPG"
        ).encode("cp1251")
        tps.write_bytes(original)
        window = self._window()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.home)):
            self._action(window, "Открыть папку со сканами").trigger()
        self.assertEqual(len(window.images[str(jpg)].wings), 2)
        self.assertFalse(window.images[str(png)].wings)
        self.assertFalse(list(self.home.glob("*.nw.json")))

        # Сохранение заметки у PNG не должно занять общее имя проекта JPG.
        window.file_list.setCurrentRow(1)
        self.assertEqual(window.current_image.path, png)
        self.assertFalse(window._save_tps(window.current_image))
        self.assertEqual(tps.read_bytes(), original)
        window.analysis_widget.queen_number_changed.emit("42")
        sidecar = self.home / (png.name + ".nw.json")
        self.assertIsNone(json.loads(sidecar.read_text("utf-8"))["tps_sha256"])
        self._close(window)
        reopened = self._window()
        reopened._load_file_paths(scans)
        self.assertEqual(reopened.images[str(png)].queen_number, "42")
        self.assertFalse(reopened.images[str(png)].wings)
        self.assertEqual(len(reopened.images[str(jpg)].wings), 2)
        self.assertEqual(tps.read_bytes(), original)

    def test_legacy_tps_without_extension_or_image_finds_unique_scan(self):
        scan = self.home / "sample.png"
        Image.new("RGB", (100, 100)).save(scan)
        tps = scan.with_suffix(".tps")
        window = self._window()
        for header in ("IMAGE=sample", "IMAGE=", ""):
            with self.subTest(header=header):
                tps.write_text("LM=0\n" + header, encoding="utf-8")
                self.assertEqual(window._find_tps_for_image(scan), tps)
        tps.write_text("LM=0\nIMAGE=other.png", encoding="utf-8")
        self.assertIsNone(window._find_tps_for_image(scan))

    def test_import_of_tps19_uses_declared_scan_dimensions(self):
        from neurowings.core.landmarks19 import save_tps19

        self._activate_lab()
        jpg = self.home / "sample.jpg"
        png = self.home / "sample.png"
        Image.new("RGB", (95, 70)).save(jpg)
        Image.new("RGB", (220, 180)).save(png)
        tps = png.with_suffix(".tps")
        save_tps19([[(20 + i, 50 + i % 3) for i in range(19)]], tps, image_name=png.name)
        window = self._window()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(tps), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertEqual(window.current_image.path, tps)
        self.assertEqual((window.current_image.width, window.current_image.height), (220, 180))
