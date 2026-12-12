"""Сценарии пользователя для исправлений core и CLI после аудита v3.0."""

import hashlib
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

from license_test_support import activate_test_lab
from neurowings import batch_cli
from neurowings.core.apiary_db import ApiaryDB
from neurowings.core.breeding_passport import generate_breeding_passport_360_pdf
from neurowings.core.calculations import measure_kausche_angle
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.data_models import ImageData, Wing, WingPoint
from neurowings.core.drone_analysis import analyze_hindwing_traits
from neurowings.core.image_orientation import stage_orientation
from neurowings.core.landmarks19 import (
    WINGSDIG8_IN_19PT, calculate_19pt_indices, extract_8pt_from_19pt, load_drawwing_dw,
    load_identifly_csv, load_tps19, save_tps19,
)
from neurowings.core.licensing import LicenseManager
from neurowings.core.multivariate import classify_colony_mahalanobis
from neurowings.core.pdf_passport import generate_apiary_pdf_book, generate_pdf_passport
from neurowings.core.project_io import load_project, save_project
from neurowings.core.tps_io import load_tps_into_image, save_tps_from_image

try:
    import fitz
except ImportError:
    fitz = None

ROOT = Path(__file__).resolve().parent.parent
CLASSIC = [(0, 0), (10, 0), (6, 1), (3, 1), (5, 4), (7, 5), (8, 5), (6.3, 7)]


def shape19():
    points = [(float(i), 1 + (i % 5) / 4) for i in range(19)]
    for index, point in zip(WINGSDIG8_IN_19PT, CLASSIC):
        points[index] = point
    return [(20 + x * 20, 20 + y * 20) for x, y in points]


class CoreAuditFixesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_drawwing_png_with_scan_height_keeps_positive_dsa(self):
        path = self.root / "sample.dw.png"
        fixture = ROOT / "tests/fixtures/tpsdig2_manual_sample.tps"
        points = shape19()
        for index, row in zip(WINGSDIG8_IN_19PT, fixture.read_text().splitlines()[1:9]):
            points[index] = tuple(map(float, row.split()))
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(v) for pair in points for v in pair))
        Image.new("RGB", (2000, 1600)).save(path, pnginfo=metadata)
        record, = load_drawwing_dw(path)
        wing = Wing(points=[WingPoint(x, y) for x, y in record["points_8"]], y_origin="bottom")
        with Image.open(path) as scan:
            image = ImageData(path, width=scan.width, height=scan.height, wings=[wing])
        image.analyze_all_wings()
        self.assertAlmostEqual(wing.analysis.DsA, 0.728874, places=6)

    def test_mirrored_coordinates_without_scan_width_allow_signed_x(self):
        points = shape19()
        expected = calculate_19pt_indices(points)["DsA"]
        reflected = [WingPoint(-x, y) for x, y in points]
        wing = Wing(points=[reflected[i] for i in WINGSDIG8_IN_19PT],
                    points_19=reflected, y_origin="bottom")
        wing.analyze()
        self.assertTrue(wing.analysis.is_valid)
        self.assertAlmostEqual(wing.analysis.DsA, -expected)

    def test_crop_moves_both_landmark_sets_by_same_offset(self):
        from neurowings.core.image_split import SplitRegion, split_image_regions

        image, _ = self._open_scan19()
        wing, = image.wings
        region = SplitRegion(10, 10, image.width, image.height)
        (_, (cropped,)), = split_image_regions(image.path, [region], wings=image.wings)
        for field in ("points", "points_19"):
            expected = [(p.x - 10, p.y - 10) for p in getattr(wing, field)]
            self.assertEqual([(p.x, p.y) for p in getattr(cropped, field)], expected)
        self.assertEqual(cropped.y_origin, "top")

    def test_tps19_save_screen_without_height_restores_positive_y(self):
        activate_test_lab(self, self.root)
        source = self.root / "source.tps"
        points = [(1556 + i, 1372 + i) for i in range(19)]
        save_tps19([points], source)
        records = load_tps19(source, image_height=None, invert_y_to_screen=True)
        self.assertEqual(records[0]["points_19"][0], (1556, -1372))
        target = self.root / "copy.tps"
        save_tps19(records, target, image_height=None)
        self.assertEqual(load_tps19(target)[0]["points_19"], points)
        for origin in ("bottom", "top", None):
            with self.subTest(origin=origin):
                record = {"points_19": points, "y_origin": origin}
                save_tps19([record], target, image_height=500)
                expected = points if origin == "bottom" else [(x, 500 - y) for x, y in points]
                self.assertEqual(load_tps19(target)[0]["points_19"], expected)

    def test_grouped_152_nearly_straight_kausche_angle(self):
        extended = shape19()
        for index, point in zip(WINGSDIG8_IN_19PT[4:7], [(100, 100), (150, 100), (200, 100.8)]):
            extended[index] = point
        classic = extract_8pt_from_19pt(extended)
        self.assertTrue(178.5 < measure_kausche_angle(classic) < 179.6)
        for points, footer in ((extended, ""), (extended, "LM=0\nID=empty\n"), (classic, "")):
            count = len(points)
            with self.subTest(points_per_wing=count, empty_block=bool(footer)):
                rows = [(x + 450 * wing, y) for wing in range(152 // count) for x, y in points]
                path = self.root / f"group-{count}.tps"
                path.write_text("LM=152\n" + "".join(f"{x} {y}\n" for x, y in rows) + footer)
                original = hashlib.sha256(path.read_bytes()).digest()
                image = ImageData(self.root / "scan.png", width=9000, height=500)
                load_tps_into_image(image, path)
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), original)
                self.assertEqual((image.landmark_mode, len(image.wings)), (count, 152 // count))

    def _open_scan19(self):
        photo = self.root / "scan.png"
        Image.new("RGB", (480, 320), "white").save(photo)
        tps = photo.with_suffix(".tps")
        tps.write_text("LM=19\n" + "".join(f"{x} {y}\n" for x, y in shape19()))
        image = ImageData(photo)
        load_tps_into_image(image, tps)
        return image, tps

    def test_rotate_scan_transforms_all_19_landmarks(self):
        image, _ = self._open_scan19()
        wing, = image.wings
        expected = [(image.height - 1 - pt.y, pt.x) for pt in wing.points_19]
        stage_orientation(image, image.path, self.root / "rotated.png", "cw90")
        self.assertEqual((image.width, image.height), (320, 480))
        self.assertEqual([(pt.x, pt.y) for pt in wing.points_19], expected)
        self.assertEqual([(pt.x, pt.y) for pt in wing.points],
                         [expected[index] for index in WINGSDIG8_IN_19PT])

    def test_project_restores_all_19_landmarks_and_mode(self):
        image, tps = self._open_scan19()
        image.wings[0].points_19[9].is_manual = True
        self.assertTrue(save_project(image, tps))
        reopened = ImageData(image.path)
        self.assertTrue(load_project(reopened, tps))
        self.assertEqual(reopened.landmark_mode, 19)
        self.assertEqual(reopened.wings[0].points_19, image.wings[0].points_19)

    def test_project_round_trip_keeps_cv1_for_scan_and_wing_list(self):
        activate_test_lab(self, self.root)
        image, source = self._open_scan19()
        target = self.root / "project.tps"
        save_tps_from_image(image, target)
        self.assertTrue(save_project(image, target))
        expected = classify_colony_mahalanobis(load_tps19(source), mode="19pt").cva_summary["CV1"]
        project = target.with_suffix(".nw.json")
        payload = json.loads(project.read_text("utf-8"))
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    payload["wings"][0].pop("y_origin", None)
                    project.write_text(json.dumps(payload), encoding="utf-8")
                reloaded = ImageData(image.path)
                load_tps_into_image(reloaded, target)
                self.assertTrue(load_project(reloaded, target))
                wing_result = analyze_colony(reloaded.wings, science_mode=True).multivariate_result
                scan_result = analyze_colony(reloaded, science_mode=True).multivariate_result
                self.assertEqual(wing_result.feature_mode, "19pt")
                self.assertAlmostEqual(wing_result.cva_summary["CV1"], scan_result.cva_summary["CV1"], delta=1e-6)
                self.assertAlmostEqual(wing_result.cva_summary["CV1"], expected, delta=1e-6)

    def test_project_reload_excludes_out_of_bounds_wing_from_cv1(self):
        activate_test_lab(self, self.root)
        image = ImageData(self.root / "scan.png", width=480, height=320)
        Image.new("RGB", (image.width, image.height)).save(image.path)
        source = image.path.with_suffix(".tps")
        points = shape19()
        outside = points.copy()
        index = WINGSDIG8_IN_19PT[1]
        outside[index] = (image.width + 1, points[index][1])
        source.write_text("".join(
            "LM=19\n" + "".join(f"{x} {y}\n" for x, y in wing)
            for wing in (points, outside)
        ))
        load_tps_into_image(image, source)
        target = self.root / "project.tps"
        save_tps_from_image(image, target)
        self.assertTrue(save_project(image, target))

        original = hashlib.sha256(target.read_bytes()).digest()
        reloaded = ImageData(image.path)
        load_tps_into_image(reloaded, target)
        self.assertTrue(load_project(reloaded, target))
        self.assertEqual([w.analysis.is_valid for w in reloaded.wings], [True, False])
        wing_result = analyze_colony(reloaded.wings, science_mode=True).multivariate_result
        scan_result = analyze_colony(reloaded, science_mode=True).multivariate_result
        self.assertEqual(wing_result.cva_summary["CV1"], scan_result.cva_summary["CV1"])
        self.assertEqual(hashlib.sha256(target.read_bytes()).digest(), original)

    def test_project_keeps_explicit_bottom_origin_even_with_scan_height(self):
        image, tps = self._open_scan19()
        wing, = image.wings
        for point in wing.points_19:
            point.y = image.height - point.y
        wing.y_origin = "bottom"
        self.assertTrue(save_project(image, tps))
        reopened = ImageData(image.path)
        self.assertTrue(load_project(reopened, tps))
        self.assertEqual(reopened.wings[0].y_origin, "bottom")

    def test_wing_without_y_origin_uses_scan_orientation(self):
        image, source = self._open_scan19()
        image.wings[0].y_origin = None
        expected = classify_colony_mahalanobis(load_tps19(source), mode="19pt")
        actual = analyze_colony(image, science_mode=True).multivariate_result
        self.assertAlmostEqual(actual.cva_summary["CV1"], expected.cva_summary["CV1"], delta=1e-6)

    def test_tps19_export_respects_each_wings_y_origin(self):
        activate_test_lab(self, self.root)
        image = ImageData(self.root / "scan.png", height=500, landmark_mode=19)
        points = shape19()
        for origin in ("bottom", "top"):
            image.wings.append(Wing(points_19=[WingPoint(x, y) for x, y in points], y_origin=origin))

        target = self.root / "export.tps"
        save_tps_from_image(image, target)
        bottom, top = load_tps19(target)
        self.assertEqual(bottom["points_19"], points)
        self.assertEqual(top["points_19"], [(x, image.height - y) for x, y in points])

    def test_tps19_validates_only_wings_selected_for_export(self):
        activate_test_lab(self, self.root)
        image, source = self._open_scan19()
        target = self.root / "export.tps"
        classic = Wing(points=image.wings[0].points.copy(), is_enabled=False)
        image.wings.append(classic)
        for enabled, pending in ((False, []), (True, [0])):
            with self.subTest(enabled=enabled, pending=pending):
                classic.is_enabled, classic.template_points_pending = enabled, pending
                save_tps_from_image(image, target)
                self.assertEqual([w["points_19"] for w in load_tps19(target)],
                                 [w["points_19"] for w in load_tps19(source)])
        classic.template_points_pending = []
        before = target.read_bytes()
        with self.assertRaisesRegex(ValueError, "Для записи в TPS нужны все 19 точек каждого крыла"):
            save_tps_from_image(image, target)
        self.assertEqual(target.read_bytes(), before)

    def test_grouped_tps_layout_and_dsa_match_both_imports(self):
        for count in (19, 8):
            with self.subTest(count=count):
                points = shape19() if count == 19 else [(20 + x * 20, 20 + y * 20) for x, y in CLASSIC]
                path = self.root / "group.tps"
                rows = [(x + 400 * i, y) for i in range(152 // count) for x, y in points]
                path.write_text("LM=152\n" + "".join(f"{x} {y}\n" for x, y in rows))
                before = hashlib.sha256(path.read_bytes()).digest()
                data = ImageData(self.root / "scan.png", width=8000, height=500)
                load_tps_into_image(data, path)
                self.assertEqual((data.landmark_mode, len(data.wings)), (count, 152 // count))
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)
                if count == 8:
                    continue
                raw = load_tps19(path)[0]
                screen = load_tps19(path, image_height=data.height)[0]
                relative_screen = load_tps19(path, invert_y_to_screen=True)[0]
                self.assertEqual((raw["y_origin"], screen["y_origin"]), ("bottom", "top"))
                self.assertEqual(relative_screen["y_origin"], "top")
                self.assertEqual(relative_screen["points_19"], [(x, -y) for x, y in points])
                expected = calculate_19pt_indices(raw["points_19"])
                self.assertNotEqual(expected["DsA"], 0)
                data.wings[0].analyze(image_height=data.height, round_coords=False)
                for name in ("CI", "DsA", "HI"):
                    self.assertAlmostEqual(getattr(data.wings[0].analysis, name), expected[name])
                    self.assertAlmostEqual(
                        calculate_19pt_indices(screen["points_19"], invert_y_if_needed=True)[name],
                        expected[name],
                    )
                scan_science = analyze_colony(data, science_mode=True)
                coordinate_science = classify_colony_mahalanobis(load_tps19(path), mode="19pt")
                self.assertAlmostEqual(scan_science.multivariate_result.cva_summary["CV1"],
                                       coordinate_science.cva_summary["CV1"])

    def test_drawwing_and_identifly_tables(self):
        points = shape19()
        coords = [str(value) for pair in points for value in pair]
        path = self.root / "scan.txt"
        for reader in (load_drawwing_dw, load_identifly_csv):
            for delimiter in (" ", "\t", ";", ","):
                for start in (None, 0, 1):
                    with self.subTest(reader=reader.__name__, delimiter=delimiter, start=start):
                        data = delimiter.join(["wing.png", *coords]) + "\n"
                        if start is not None:
                            names = [f"{axis}{i}" for i in range(start, start + 19) for axis in "xy"]
                            data = delimiter.join(["name", *names]) + "\n" + data
                        path.write_text(data)
                        record, = reader(path)
                        self.assertEqual(record["points_19"], points)
                        self.assertEqual(record["image"], "wing.png")

    def test_drawwing_png_text_sidecar_and_missing_coordinates(self):
        path = self.root / "wing.dw.png"
        image = Image.new("RGB", (400, 500), "white")
        image.save(path)
        with self.assertRaisesRegex(ValueError, r"\.dw\.png является изображением"):
            load_drawwing_dw(path)
        points = shape19()
        coords = " ".join(str(value) for pair in points for value in pair)
        sidecar = self.root / "wing.txt"
        sidecar.write_text("wing.dw.png " + coords)
        self.assertEqual(load_drawwing_dw(path)[0]["points_19"], points)
        sidecar.unlink()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", coords)
        image.save(path, pnginfo=metadata)
        self.assertEqual(load_drawwing_dw(path)[0]["points_19"], points)

    def test_science_uses_five_features_and_projects_both_modes(self):
        from neurowings.core.multivariate import build_default_19pt_references, classify_mahalanobis

        points = shape19()
        indices = calculate_19pt_indices(points)
        refs = build_default_19pt_references()
        features = [indices[key] for key in ("CI", "DsA", "HI", "precubital_index", "radial_index")]
        expected = classify_mahalanobis(features, refs)
        result = classify_colony_mahalanobis([points], mode="19pt")
        self.assertEqual(result.feature_mode, "19pt")
        self.assertEqual(result.centroid_result.distances, expected.distances)
        changed = points.copy()
        changed[7] = (points[7][0] + 100, points[7][1])
        variant = classify_colony_mahalanobis([changed], mode="19pt")
        self.assertNotEqual(result.centroid_result.distances, variant.centroid_result.distances)
        self.assertEqual(result.procrustes_consensus.shape, (19, 2))
        colony = classify_colony_mahalanobis([points, changed], mode="19pt")
        consensus_indices = calculate_19pt_indices(colony.procrustes_consensus)
        self.assertEqual(
            colony.centroid_result.distances,
            classify_mahalanobis([consensus_indices[key] for key in
                                  ("CI", "DsA", "HI", "precubital_index", "radial_index")], refs).distances,
        )
        for item in (result, classify_colony_mahalanobis([indices], mode="8pt")):
            self.assertIsInstance(item.cva_summary["CV1"], float)
            self.assertIsInstance(item.cva_summary["CV2"], float)
            self.assertIn(item.cva_summary["cva_breed"], item.mean_posteriors_pct)

    @unittest.skipIf(fitz is None, "Для чтения текста PDF нужен PyMuPDF")
    def test_drone_passports_render_both_pages_and_inherit_analysis(self):
        image = ImageData(self.root / "manual.png", width=5000, height=5000)
        load_tps_into_image(image, ROOT / "tests/fixtures/tpsdig2_manual_sample.tps")
        result = analyze_colony(image, caste="drone", science_mode=True, hamuli_counts=[22, 24])
        summary = result.to_summary_dict()
        self.assertTrue(summary["science_cva"])
        self.assertIn("mahalanobis_breed", summary)
        self.assertIn("cva_cv1", summary)
        self.assertIn("cva_cv2", summary)
        for use_result in (False, True):
            options = (
                {"analysis_result": result} if use_result else
                {"caste": "drone", "drone_summary": result.drone_result,
                 "multivariate_summary": result.multivariate_result}
            )
            target = self.root / f"drone-{use_result}.pdf"
            generate_pdf_passport(image, target, scutum_width_mm=4.65, include_qr=False, **options)
            with fitz.open(target) as doc:
                self.assertEqual(len(doc), 2)
                for page in doc:
                    content = page.get_text()
                    for label in ("Каста: Трутни", "Скутум матки: 4.65 мм",
                                  "Вердикт по трутням", "Зацепки: 23.00",
                                  "Многомерная оценка", "CV1", "CV2"):
                        self.assertIn(label, content)
        book = self.root / "book.pdf"
        generate_apiary_pdf_book([{"data": image, "result": result, "scutum_width_mm": 4.65}], book)
        with fitz.open(book) as doc:
            self.assertIn("Каста: Трутни", doc[1].get_text())
            self.assertIn("CV1", doc[2].get_text())

    @unittest.skipIf(fitz is None, "Для чтения текста PDF нужен PyMuPDF")
    def test_drone_analysis_is_created_when_no_result_is_passed(self):
        image = ImageData(self.root / "manual.png", width=5000, height=5000)
        load_tps_into_image(image, ROOT / "tests/fixtures/tpsdig2_manual_sample.tps")
        target = self.root / "calculated-drone.pdf"
        generate_pdf_passport(image, target, caste="drone", include_qr=False)
        with fitz.open(target) as doc:
            for page in doc:
                self.assertIn("Вердикт по трутням", page.get_text())

    def test_selection_growth_morphometry_or_honey_prevents_plateau(self):
        with ApiaryDB(self.root / "apiary.sqlite") as db:
            for add, attribute in ((db.add_morphometry_record, "total_score"),
                                   (db.add_bonitation_record, "honey_kg")):
                colony = db.upsert_colony(attribute, generation_num=5)
                for year, value in enumerate((7, 10, 16), 2023):
                    add(colony, year, **{attribute: value})
                result = db.assess_selection_plateau(colony)
                self.assertIn(result["status"], ("active", "monitoring"))
                self.assertIn("7 -> 16", result["advice_ru"])
                add(colony, 2026, **{attribute: 15})
                self.assertEqual(db.assess_selection_plateau(colony)["status"], "plateau")

    def test_shared_ancestor_counted_once_without_its_parents(self):
        with ApiaryDB(self.root / "apiary.sqlite") as db:
            older = db.upsert_colony("Предок")
            common = db.upsert_colony("Общий", mother_colony_id=older)
            colony = db.upsert_colony("Семья", mother_colony_id=common, father_line=f"id:{common}")
            result = db.assess_inbreeding(colony)
            self.assertEqual(result["F_est"], 12.5)
            self.assertEqual(result["repeated_ancestors"], [common])

    @unittest.skipIf(fitz is None, "Для подсчёта страниц PDF нужен PyMuPDF")
    def test_breeding_passport_with_null_numbers(self):
        with ApiaryDB(self.root / "apiary.sqlite") as db:
            colony = db.upsert_colony("Семья")
            db.add_morphometry_record(colony, 2025, ci_mean=None, dsa_mean=None, hi_mean=None)
            target = generate_breeding_passport_360_pdf(db, colony, self.root / "360.pdf")
        with fitz.open(target) as doc:
            self.assertEqual(len(doc), 2)
            self.assertEqual(doc[1].get_images(), [])
            self.assertIn("Для QR заполните баллы и промеры крыльев.", doc[1].get_text())

    def test_run_license_status_is_json(self):
        launcher = ROOT / "run.py"
        manager = LicenseManager(
            license_path=self.root / "license.json", usage_path=self.root / "usage.json",
        )
        with (
            patch.object(sys, "argv", [str(launcher), "--license-status"]),
            patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}),
            patch("neurowings.core.licensing.LicenseManager", return_value=manager),
            redirect_stdout(StringIO()) as output,
            self.assertRaises(SystemExit) as result,
        ):
            runpy.run_path(str(launcher), run_name="__main__")
        self.assertEqual(result.exception.code, 0)
        self.assertIn("ai_remaining", json.loads(output.getvalue()))

    def test_batch_scutum_width_reaches_passport_and_book_entry(self):
        photo = self.root / "scan.png"
        Image.new("RGB", (3000, 1600), "white").save(photo)
        scan = ImageData(photo)
        load_tps_into_image(scan, ROOT / "tests/fixtures/tpsdig2_manual_sample.tps")
        opts = SimpleNamespace(
            pdf=True, xlsx=False, caste="worker", science_cva=False, p4_style="balanced",
            score_mode="excel_strict", mating_mode="purebred", scutum_width_mm=4.65,
        )
        with patch("neurowings.core.pdf_passport.generate_pdf_passport",
                   wraps=generate_pdf_passport) as passport:
            report, entry = batch_cli._write_recognition_result(photo, self.root / "out", scan.wings, opts)
        passport.assert_called_once()
        self.assertEqual(passport.call_args.kwargs["scutum_width_mm"], 4.65)
        self.assertEqual(entry["scutum_width_mm"], 4.65)
        self.assertEqual(entry["data"].scutum_width_mm, 4.65)
        if fitz is not None:
            with fitz.open(report["pdf"]) as document:
                self.assertIn("Скутум матки: 4.65 мм", "".join(page.get_text() for page in document))

    def test_free_batch_pdf_book_requires_pro_before_processing(self):
        manager = LicenseManager(self.root / "license.json", self.root / "usage.json")
        scans = self.root / "scans"
        scans.mkdir()
        for name in ("первая.png", "вторая.png"):
            Image.new("RGB", (10, 10)).save(scans / name)
        output = self.root / "out"
        with patch("neurowings.core.licensing.LicenseManager", return_value=manager), \
                patch("neurowings.core.hardware_profiler.HardwareProfiler.apply_profile",
                      side_effect=AssertionError("Запущена обработка на Free")), \
                redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit) as result:
            batch_cli.main(["--recognize", str(scans), "--output", str(output), "--pdf"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn(manager.check_feature("batch_pdf_book")[1], errors.getvalue())
        self.assertFalse(output.exists())

    def test_batch_rejects_invalid_scutum_width(self):
        for value in ("-1", "nan", "25"):
            with self.subTest(value=value), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit) as result:
                    batch_cli.main(["--recognize", "scan.png", "--output", "out", "--scutum-width-mm", value])
                self.assertEqual(result.exception.code, 2)
                self.assertIn("Параметр --scutum-width-mm должен быть числом от 0.01 до 20 мм.", errors.getvalue())

    def test_project_load_keeps_only_valid_hamuli_counts(self):
        image, tps = self._open_scan19()
        self.assertTrue(save_project(image, tps))
        project = tps.with_suffix(".nw.json")
        payload = json.loads(project.read_text("utf-8"))
        for counts, expected in (
            ([-3, 999, 22], [22]),
            ([True, 1, 0, "20", 22.0, 60, 61], [1, 60]),
        ):
            with self.subTest(counts=counts):
                payload["hamuli_counts"] = counts
                project.write_text(json.dumps(payload), encoding="utf-8")
                reopened = ImageData(image.path)
                self.assertTrue(load_project(reopened, tps))
                self.assertEqual(reopened.hamuli_counts, expected)

    def test_hamuli_reject_numpy_bool_and_exact_decimal_fraction(self):
        result = analyze_hindwing_traits([22, np.bool_(True), "60.000000000000001"])
        self.assertEqual(result.mean_hamuli, 22.0)
        self.assertEqual(result.out_of_norm_indices, [])
        self.assertEqual(len(result.warnings), 2)

    def test_invalid_hamuli_warn_without_affecting_mean(self):
        result = analyze_hindwing_traits([-3, 999, 22])
        self.assertEqual(result.mean_hamuli, 22.0)
        self.assertEqual(result.out_of_norm_indices, [])
        self.assertEqual(len(result.warnings), 2)
        for wing, warning in enumerate(result.warnings, start=1):
            self.assertIn(f"Крыло {wing}:", warning)

        boundaries = analyze_hindwing_traits([0, 1, 60, 61])
        self.assertEqual(boundaries.mean_hamuli, 30.5)
        self.assertEqual(boundaries.out_of_norm_indices, [1, 2])

    def test_external_tps_preserves_existing_scan_project_and_changed_tps(self):
        scan, tps = self._open_scan19()
        self.assertTrue(save_project(scan, tps))
        sidecar = tps.with_suffix(".nw.json")
        original_sidecar = sidecar.read_bytes()
        sample = ImageData(tps, external_tps_fingerprint=hashlib.sha256(tps.read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            save_project(sample, tps, external=True)
        self.assertEqual(sidecar.read_bytes(), original_sidecar)

        updated_tps = tps.read_bytes() + b"\nCOMMENT=edited\n"
        tps.write_bytes(updated_tps)
        self.assertFalse(save_project(sample, tps, external=True))
        self.assertEqual(sidecar.read_bytes(), original_sidecar)
        self.assertEqual(tps.read_bytes(), updated_tps)

    def test_same_stem_scans_without_tps_keep_separate_measurements(self):
        jpg = ImageData(self.root / "sample.jpg", queen_number="17", scutum_width_mm=4.2)
        png = ImageData(self.root / "sample.png", queen_number="42", hamuli_counts=[19, 20])
        tps = jpg.path.with_suffix(".tps")
        for image in (jpg, png):
            Image.new("RGB", (40, 30)).save(image.path)
        self.assertTrue(save_project(jpg, tps))
        first = tps.with_suffix(".nw.json").read_bytes()
        self.assertTrue(save_project(png, tps))
        self.assertEqual(tps.with_suffix(".nw.json").read_bytes(), first)
        specific = self.root / "sample.png.nw.json"
        self.assertTrue(specific.exists())
        for image in (jpg, png):
            reopened = ImageData(image.path)
            self.assertTrue(load_project(reopened, tps))
            self.assertEqual(reopened.queen_number, image.queen_number)
            self.assertEqual(reopened.scutum_width_mm, image.scutum_width_mm)
            self.assertEqual(reopened.hamuli_counts, image.hamuli_counts)
        self.assertFalse(tps.exists())

    def test_scutum_and_hindwing_project_round_trip(self):
        manual = ROOT / "tests/fixtures/tpsdig2_manual_sample.tps"
        for external in (True, False):
            with self.subTest(external=external):
                scan = ImageData(self.root / f"scan-{external}.png", width=3000, height=1800)
                tps = scan.path.with_suffix(".tps")
                load_tps_into_image(scan, manual)
                if external:
                    tps.write_bytes(manual.read_bytes().replace(
                        b"IMAGE=sample_tpsdig2.jpg", f"IMAGE={scan.path.name}".encode("ascii")
                    ))
                    scan.external_tps_fingerprint = hashlib.sha256(tps.read_bytes()).hexdigest()
                else:
                    save_tps_from_image(scan, tps)
                digest = hashlib.sha256(tps.read_bytes()).digest()
                scan.scutum_width_mm = 4.65
                scan.hamuli_counts = [20, 22]
                scan.extra_venation_flags = [False, True]
                self.assertTrue(save_project(scan, tps, external=external))
                reopened = ImageData(scan.path, width=3000, height=1800)
                load_tps_into_image(reopened, tps)
                self.assertEqual(load_project(reopened, tps), not external)
                self.assertEqual(reopened.scutum_width_mm, 4.65)
                self.assertEqual(reopened.hamuli_counts, [20, 22])
                self.assertEqual(reopened.extra_venation_flags, [False, True])
                self.assertEqual(hashlib.sha256(tps.read_bytes()).digest(), digest)

                project = tps.with_suffix(".nw.json")
                payload = json.loads(project.read_text("utf-8"))
                payload.update(scutum_width_mm=-1, hamuli_counts="1 2", extra_venation_flags=[1, 0])
                project.write_text(json.dumps(payload), encoding="utf-8")
                load_project(reopened, tps)
                self.assertIsNone(reopened.scutum_width_mm)
                self.assertEqual(reopened.hamuli_counts, [])
                self.assertEqual(reopened.extra_venation_flags, [])
                scan.scutum_width_mm = float("nan")
                self.assertTrue(save_project(scan, tps, external=external))
                self.assertIsNone(json.loads(project.read_text("utf-8"))["scutum_width_mm"])


class CoordinateTableExportTests(unittest.TestCase):
    def test_all_y_origins_round_trip_positive_dsa_without_mutating_points(self):
        from neurowings.core.landmarks19 import save_drawwing_dw, save_identifly_csv

        raw = shape19()
        fixture = ROOT / "tests/fixtures/tpsdig2_manual_sample.tps"
        for index, row in zip(WINGSDIG8_IN_19PT, fixture.read_text().splitlines()[1:9]):
            raw[index] = tuple(map(float, row.split()))
        with tempfile.TemporaryDirectory() as folder:
            for writer, reader, ext in ((save_identifly_csv, load_identifly_csv, ".csv"),
                                        (save_drawwing_dw, load_drawwing_dw, ".dw")):
                path = Path(folder) / ("sample" + ext)
                for origin, height in (("top", 1800), ("top", None), ("bottom", 1800),
                                       (None, 1800), (None, None)):
                    with self.subTest(ext=ext, origin=origin, height=height):
                        invert = origin == "top" or (origin is None and height is not None)
                        points = np.array([(x, (height or 0) - y if invert else y) for x, y in raw])
                        before = points.copy()
                        writer([{"points_19": points, "y_origin": origin}], path, image_height=height)
                        record, = reader(path)
                        self.assertEqual(record["points_19"], raw)
                        self.assertAlmostEqual(calculate_19pt_indices(record["points_19"])["DsA"],
                                               0.728874, places=6)
                        np.testing.assert_array_equal(points, before)
