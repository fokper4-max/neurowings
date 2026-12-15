"""Регрессии расчётов и сохранения разметки. Все записи идут во временную папку."""

import hashlib
import json
import math
import os
import sqlite3
import stat
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from neurowings.core.calculations import (
    P4_STYLE_BALANCED, P4_STYLE_KARTASHOV, apply_p4_style_to_points,
    calculate_breed_probability_parts, check_wing_orientation,
)
from neurowings.core.colony_analysis import calculate_breed_match_score
from neurowings.core.correction_store import save_corrections
from neurowings.core.data_models import ImageData, Wing, WingPoint
from neurowings.core.project_io import load_project, remember_scan_version, save_project
from neurowings.core.tps_io import save_tps_from_image


POINTS = [(100, 200), (740, 200), (420, 230), (260, 235),
          (425, 340), (510, 380), (565, 375), (410, 500)]


def make_wing(source="stage2"):
    def points(dx=0):
        result = [WingPoint(x, y) for x, y in POINTS]
        result[3].x += dx
        return result

    return Wing(points=points(), points_yolo=points(-7), points_stage1=points(5),
                points_stage2=points(), point_sources=[source] * 8)


class CalculationTests(unittest.TestCase):
    def test_nonfinite_p1_to_p5_leave_p4_and_stage2_untouched(self):
        for index in range(5):
            for bad in (math.nan, math.inf, -math.inf):
                with self.subTest(index=index, bad=bad):
                    wing = make_wing()
                    wing.points_stage2[index].y = bad
                    active = wing.get_active_points()
                    result = apply_p4_style_to_points(active, P4_STYLE_KARTASHOV)
                    self.assertEqual(result[3], active[3])
                    self.assertFalse(wing.apply_p4_style(P4_STYLE_KARTASHOV))
                    self.assertEqual(wing.get_points_tuple(), POINTS)
                    self.assertEqual(wing.get_active_points(), active)
                    self.assertIsNone(wing.p4_balanced_anchor)
                    self.assertEqual(wing.p4_style_applied, P4_STYLE_BALANCED)

    def test_invalid_raw_p4_or_anchor_cannot_replace_valid_working_point(self):
        for source in ("yolo", "stage1", "stage2"):
            with self.subTest(source=source):
                wing = make_wing(source)
                wing.apply_p4_style(P4_STYLE_KARTASHOV)
                if source == "stage2":
                    wing.p4_balanced_anchor = (math.inf, 1)
                else:
                    getattr(wing, "points_" + source)[3].x = math.nan
                before = wing.get_active_points()
                self.assertFalse(wing.apply_p4_style(P4_STYLE_BALANCED))
                self.assertEqual(wing.get_active_points(), before)
                self.assertEqual(wing.p4_style_applied, P4_STYLE_KARTASHOV)

    def test_identical_wings_on_reference_boundary_get_full_score(self):
        for ci, dsa, hi in ((1.73, 0, 0.9), (1.73, -2.88, 0.704), (2.75, 2.88, 1.027)):
            with self.subTest(ci=ci, dsa=dsa, hi=hi):
                parts = calculate_breed_probability_parts([ci]*24, [dsa]*24, [hi]*24, "Caucasica")
                self.assertEqual(parts["total"], 1.0)
                self.assertEqual(calculate_breed_match_score(100 * parts["total"]), 5)
        outside = calculate_breed_probability_parts([1.73 - 1e-8]*24, [0]*24, [0.9]*24, "Caucasica")
        self.assertEqual(outside["ci"], 0.0)

    def test_orientation_warns_about_swapped_neighbors_of_p6(self):
        for points in (POINTS, [(y, -x) for x, y in POINTS]):
            self.assertTrue(check_wing_orientation(points)["is_standard"])
            for i, j in ((4, 5), (5, 6), (4, 6)):
                with self.subTest(pair=(i, j)):
                    swapped = points.copy()
                    swapped[i], swapped[j] = swapped[j], swapped[i]
                    result = check_wing_orientation(swapped)
                    self.assertFalse(result["is_standard"])
                    self.assertTrue(result["is_inverted_cubital"])
                    self.assertIn("6", result["warning"])


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = ImageData(self.root / "проба.jpg", [make_wing()], width=800, height=600)
        self.tps = self.image.path.with_suffix(".tps")
        self.project = self.tps.with_suffix(".nw.json")

    def reopen(self):
        image = ImageData(self.image.path)
        self.assertTrue(load_project(image, self.tps))
        return image

    def test_legacy_working_p4_survives_open_and_resave(self):
        for source in ("yolo", "stage1"):
            for style in (P4_STYLE_BALANCED, P4_STYLE_KARTASHOV):
                with self.subTest(source=source, style=style):
                    wing = make_wing(source)
                    wing.p4_style_applied = style
                    wing.points[3].x = 249
                    data = dict(schema=1, image=self.image.path.name, tps_sha256=None,
                                width=800, height=600, wings=[asdict(wing)])
                    data["wings"][0].pop("p4_raw_sources", None)
                    self.project.write_text(json.dumps(data), encoding="utf-8")
                    before = self.project.read_bytes()
                    image = self.reopen()
                    self.assertEqual(self.project.read_bytes(), before)
                    self.assertEqual(image.wings[0].get_active_points()[3], (249, 235))
                    self.assertTrue(save_project(image, self.tps))
                    self.assertEqual(self.reopen().wings[0].get_active_points()[3], (249, 235))

    def test_new_project_restores_raw_p4_after_style_switch(self):
        for source in ("yolo", "stage1", "stage2"):
            with self.subTest(source=source):
                wing = make_wing(source)
                self.image.wings = [wing]
                base = wing.get_active_points()
                self.assertTrue(wing.apply_p4_style(P4_STYLE_KARTASHOV))
                self.assertTrue(save_project(self.image, self.tps))
                self.assertIs(json.loads(self.project.read_text("utf-8")).get("p4_raw_sources"), True)
                loaded = self.reopen().wings[0]
                self.assertEqual(loaded.get_active_points(), wing.get_active_points())
                self.assertTrue(loaded.apply_p4_style(P4_STYLE_BALANCED))
                self.assertEqual(loaded.get_active_points(), base)

    def test_deleted_points_round_trip_after_tps_save(self):
        disabled = make_wing()
        disabled.is_enabled = False
        disabled.points_gt = [WingPoint(x, y) for x, y in POINTS]
        disabled.points_19 = [WingPoint(i, i) for i in range(19)]
        fields = ("points", "points_yolo", "points_stage1", "points_stage2", "points_gt", "points_19")
        for name in fields:
            points = getattr(disabled, name)
            points[0] = WingPoint(math.nan, math.inf, is_manual=True)
            points[1].y = -math.inf
        self.image.wings.append(disabled)
        self.image.analyze_all_wings()
        save_tps_from_image(self.image, self.tps)
        self.assertEqual(self.tps.read_bytes().splitlines()[0], b"LM=8")
        self.assertTrue(save_project(self.image, self.tps))
        data = json.loads(self.project.read_text("utf-8"), parse_constant=self.fail)
        loaded = self.reopen().wings[1]
        self.assertFalse(loaded.is_enabled)
        for name in fields:
            row = data["wings"][1][name]
            self.assertEqual(row[0], dict(x=None, y=None, is_manual=True))
            self.assertIsNone(row[1]["y"])
            points = getattr(loaded, name)
            self.assertTrue(points[0].is_manual)
            self.assertTrue(all(map(math.isnan, (points[0].x, points[0].y, points[1].y))))
            self.assertEqual(points[1].x, getattr(disabled, name)[1].x)

    def test_replace_failure_keeps_original_and_removes_temporary_file(self):
        original = b"LM=0\r\nCOMMENT=original\r\n"
        self.tps.write_bytes(original)

        def fail_replace(temp, target):
            self.assertEqual(Path(target), self.tps)
            self.assertEqual(Path(temp).parent, self.tps.parent)
            self.assertTrue(Path(temp).read_bytes().startswith(b"LM=8"))
            self.assertEqual(self.tps.read_bytes(), original)
            raise PermissionError("занят")

        with patch("neurowings.core.tps_io.os.replace", side_effect=fail_replace):
            with self.assertRaisesRegex(PermissionError, "занят"):
                save_tps_from_image(self.image, self.tps)
        self.assertEqual(self.tps.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.tps])

    def test_atomic_replacement_preserves_mode_format_and_first_backup(self):
        original = "LM=0\r\nID=1\r\nCOMMENT=проверено\r\n".encode("cp1251")
        self.tps.write_bytes(original)
        self.tps.chmod(0o640)
        initial = self.tps.stat()
        save_tps_from_image(self.image, self.tps, create_backup=True)
        self.assertFalse(os.path.samestat(initial, self.tps.stat()))
        self.assertEqual(stat.S_IMODE(self.tps.stat().st_mode), stat.S_IMODE(initial.st_mode))
        self.assertIn(original.split(b"\r\n", 1)[1], self.tps.read_bytes())
        save_tps_from_image(self.image, self.tps, create_backup=True)
        self.assertEqual(self.tps.with_suffix(".tps.bak").read_bytes(), original)

    def test_utf8_tps_keeps_its_encoding_with_and_without_bom(self):
        for encoding in ("utf-8", "utf-8-sig"):
            with self.subTest(encoding=encoding):
                original = "LM=0\r\nCOMMENT=проверено\r\n".encode(encoding)
                self.tps.write_bytes(original)
                save_tps_from_image(self.image, self.tps,
                                    expected_fingerprint=hashlib.sha256(original).hexdigest())
                saved = self.tps.read_bytes()
                self.assertTrue(saved.startswith("LM=8".encode(encoding)))
                self.assertIn("COMMENT=проверено", saved.decode(encoding))

    def test_windows_closes_both_files_before_replace(self):
        self.tps.write_bytes(b"LM=0\r\n")
        opened = []
        open_fd, replace = os.open, os.replace

        def remember_fd(*args, **kwargs):
            fd = open_fd(*args, **kwargs)
            opened.append(fd)
            return fd

        def checked_replace(source, target):
            self.assertGreaterEqual(len(opened), 2)
            for fd in opened:
                with self.assertRaises(OSError):
                    os.fstat(fd)
            replace(source, target)

        with (patch("neurowings.core.tps_io.sys.platform", "win32"),
              patch("neurowings.core.tps_io.os.open", side_effect=remember_fd),
              patch("neurowings.core.tps_io.os.replace", side_effect=checked_replace) as publish):
            save_tps_from_image(self.image, self.tps)
        publish.assert_called_once()
        self.assertTrue(self.tps.read_bytes().startswith(b"LM=8"))

    def test_changed_or_missing_tps_rejected_before_backup(self):
        expected = hashlib.sha256(b"LM=0\n").hexdigest()
        for content in (None, b"LM=0\nID=1\n"):
            if content is not None:
                self.tps.write_bytes(content)
            with self.assertRaises(OSError):
                save_tps_from_image(self.image, self.tps, create_backup=True, expected_fingerprint=expected)
            self.assertFalse(self.tps.with_suffix(".tps.bak").exists())
            self.assertEqual(self.tps.read_bytes() if self.tps.exists() else None, content)

    def test_exif_zero_saves_as_upright_without_changing_scan(self):
        exif = Image.Exif()
        exif[274] = 0
        path = self.image.path
        Image.new("RGB", (800, 600)).save(path, exif=exif)
        remember_scan_version(self.image)
        original = path.read_bytes()
        result = save_corrections({path: self.image}, [path], group="A", caste="worker", root=self.root)
        self.assertEqual(result.added, 1)
        self.assertEqual(path.read_bytes(), original)
        with closing(sqlite3.connect(result.path)) as db:
            row = db.execute("SELECT exif_orientation, width, height FROM scans").fetchone()
            self.assertEqual(row, (1, 800, 600))

    def test_deleted_p4_recovers_when_switching_back_to_model_in_non_balanced_style(self):
        wing = self.image.wings[0]
        wing.apply_p4_style(P4_STYLE_KARTASHOV)
        wing.points[3].x = math.nan
        wing.points[3].y = math.nan
        wing.points[3].is_manual = True
        wing.point_sources[3] = "manual"
        for model, raw_list in (("yolo", wing.points_yolo), ("stage1", wing.points_stage1)):
            with self.subTest(model=model):
                wing.points[3].x = math.nan
                wing.points[3].y = math.nan
                wing.points[3].is_manual = False
                wing.point_sources[3] = model
                self.assertTrue(wing.apply_p4_style(P4_STYLE_KARTASHOV))
                active = wing.get_active_points()
                self.assertTrue(all(map(math.isfinite, active[3])))
                self.assertNotEqual(active[3], (raw_list[3].x, raw_list[3].y))

    def test_correction_store_skips_nonfinite_p4_anchor(self):
        path = self.image.path
        Image.new("RGB", (800, 600)).save(path)
        remember_scan_version(self.image)
        self.image.wings[0].p4_balanced_anchor = (math.nan, 235.0)
        result = save_corrections({path: self.image}, [path],
                                  group="A", caste="worker", root=self.root)
        self.assertEqual(result.added, 1)
