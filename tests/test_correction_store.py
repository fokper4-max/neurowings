"""Локальная база проверенных точек, без обращений к профилю владельца."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from neurowings.core.constants import APP_VERSION
from neurowings.core.correction_store import save_corrections
from neurowings.core.data_models import ImageData, Wing, WingPoint
from neurowings.core.project_io import remember_scan_version


def wing_at(dx=0):
    coords = [(12, 8), (110, 10), (41, 12), (23, 13),
              (40, 24), (57, 30), (66, 27), (38, 54)]
    def points():
        return [WingPoint(x + dx, y) for x, y in coords]
    return Wing(points=points(), points_stage2=points(), points_yolo=points())


class CorrectionStoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.root = self.home / "база % № #"
        self.db = self.root / "corrections.sqlite3"
        self.scan = self.home / "скан.jpg"
        self.image = self.make_image(self.scan)
        self.data = {str(self.scan): self.image}

    def make_image(self, path, color="red"):
        # После EXIF-поворота получается скан 260 x 80.
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 260), color).save(path, exif=exif)
        image = ImageData(path, [wing_at(), wing_at(120)], width=260, height=80)
        remember_scan_version(image)
        return image

    def save(self, *, group="A-01", caste="drone"):
        return save_corrections(self.data, list(self.data), group=group, caste=caste, root=self.root)

    def rows(self, sql):
        with closing(sqlite3.connect(self.db)) as db:
            db.row_factory = sqlite3.Row
            return db.execute(sql).fetchall()

    def test_bytes_and_active_sources_p4_anchor_and_duplicate_after_restart(self):
        payload = self.scan.read_bytes()
        wing = self.image.wings[0]
        wing.p4_balanced_anchor = (23.25, 12.75)
        wing.points_stage2[3].x = 25
        wing.points[4] = WingPoint(39.75, 24, is_manual=True)
        wing.point_sources[4] = "manual"
        first = self.save()
        self.assertEqual((first.added, first.duplicates, first.skipped, first.path), (2, 0, 0, self.db))
        self.assertEqual(self.scan.read_bytes(), payload)
        scan, = self.rows("SELECT * FROM scans")
        self.assertEqual((scan["group_code"], scan["caste"]), ("A-01", "drone"))
        self.assertEqual(scan["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(scan["original"], payload)
        self.assertEqual((scan["exif_orientation"], scan["width"], scan["height"]), (6, 260, 80))
        row, = self.rows("SELECT * FROM corrections WHERE wing_number=1")
        self.assertEqual(row["app_version"], APP_VERSION)
        self.assertEqual(row["auto_source"], "stage2")
        self.assertEqual(json.loads(row["automatic_points"])[3], [23.25, 12.75])
        self.assertEqual(json.loads(row["active_points"])[3:5], [[25, 13], [39.75, 24]])
        self.assertEqual(json.loads(row["manual_mask"]), [False]*4 + [True] + [False]*3)
        self.assertEqual(row["confirmed"], 1)
        self.assertEqual(wing.points_stage2[3].x, 25)
        self.assertIsNone(wing.analysis)
        self.image.wings.reverse()
        second = self.save()
        self.assertEqual((second.added, second.duplicates), (0, 2))
        wing.points[4].x += 1
        self.assertEqual(self.save().added, 1)
        self.assertEqual(len(self.rows("SELECT * FROM scans")), 1)
        self.assertEqual(len(self.rows("SELECT * FROM corrections")), 3)

    def test_manual_import_and_yolo_fallback(self):
        one, two = self.image.wings
        one.points_stage2 = []
        one.point_sources = ["yolo"] * 8
        two.points_gt, two.points_stage2, two.points_yolo = two.points, [], []
        two.point_sources = ["gt"] * 8
        self.assertEqual(self.save().added, 2)
        auto, manual = self.rows("SELECT * FROM corrections ORDER BY wing_number")
        self.assertEqual(auto["auto_source"], "yolo")
        self.assertEqual(auto["active_points"], auto["automatic_points"])
        self.assertIsNone(manual["automatic_points"])
        self.assertIsNone(manual["auto_source"])
        self.assertEqual(json.loads(manual["point_sources"]), ["gt"] * 8)
        self.assertFalse(any(json.loads(manual["manual_mask"])))

    def test_skips_invalid_unsupported_and_unbound_without_creating_database(self):
        invalid = [wing_at() for _ in range(8)]
        invalid[0].points_stage2[2].x = float("nan")
        invalid[1].points_stage2[0].x = -1
        invalid[2].points_stage2[3] = invalid[2].points_stage2[2]
        invalid[3].points_19 = [WingPoint(1, 2)] * 19
        invalid[4].points.pop()
        invalid[5].template_points_pending = [4]
        invalid[6].is_enabled = False
        invalid[7].points_stage2[7].x = 259.95
        self.image.wings = invalid
        self.assertEqual(self.save().skipped, len(invalid))
        self.image.wings = [wing_at()]
        self.image._opened_scan = None
        self.assertEqual(self.save().skipped, 1)
        self.assertFalse(self.db.exists())

    def test_changed_scan_aborts_and_rolls_back_entire_batch(self):
        self.save()
        later = self.home / "второй.jpg"
        self.data[str(later)] = self.make_image(later, "blue")
        self.image.wings[0].points_stage2[1].x = 108
        Image.new("RGB", (80, 260), "green").save(later)
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(len(self.rows("SELECT * FROM corrections")), 2)
        self.assertEqual(len(self.rows("SELECT * FROM scans")), 1)

    def test_same_bytes_do_not_cross_groups_or_castes(self):
        self.save()
        copy = self.home / "дубль.jpg"
        copy.write_bytes(self.scan.read_bytes())
        image = ImageData(copy, [wing_at()], width=260, height=80)
        remember_scan_version(image)
        self.data = {str(copy): image}
        self.assertEqual(self.save().duplicates, 1)
        for kw in ({"group": "B"}, {"caste": "worker"}):
            with self.assertRaises(ValueError):
                self.save(**kw)
        self.assertEqual(len(self.rows("SELECT * FROM scans")), 1)

    def test_never_adopt_foreign_or_empty_files_or_modified_schema(self):
        self.root.mkdir()
        self.db.touch()
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(self.db.read_bytes(), b"")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE other (id INTEGER)")
        original = self.db.read_bytes()
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(self.db.read_bytes(), original)
        self.db.unlink()
        self.save()
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TRIGGER foreign_action AFTER INSERT ON corrections BEGIN SELECT 1; END")
        original = self.db.read_bytes()
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(self.db.read_bytes(), original)

    def test_cancel_after_last_scan_rolls_back_creation(self):
        def stop_after_first(completed):
            if completed:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            save_corrections(self.data, list(self.data), group="A1", caste="drone",
                             root=self.root, progress=stop_after_first)
        self.assertFalse(self.db.exists())

    def test_default_local_directory_and_bad_group(self):
        for kw in ({"group": " "}, {"group": "a\nb"}, {"group": "a"*81}, {"caste": "?"}):
            with self.assertRaises(ValueError):
                self.save(**kw)
        with patch.object(Path, "home", return_value=self.home):
            result = save_corrections(self.data, list(self.data), group="А1", caste="worker")
        self.assertEqual(result.path, self.home / ".neurowings" / "corrections.sqlite3")


if __name__ == "__main__":
    unittest.main()
