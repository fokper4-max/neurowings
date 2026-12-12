import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from neurowings import batch_cli
from neurowings.core import ai_interpreter, colony_analysis, tps_io
from neurowings.core.colony_analysis import ColonyAnalysisService, analyze_colony
from neurowings.core.data_models import ImageData, WingPoint
from neurowings.core.landmarks19 import WINGSDIG8_IN_19PT
from neurowings.core.licensing import LicenseManager


ROOT = Path(__file__).resolve().parents[1]
TPSDIG2_FIXTURE = ROOT / "tests/fixtures/tpsdig2_manual_sample.tps"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_classic_sample():
    image = ImageData(Path("sample_tpsdig2.jpg"), width=4000, height=4000)
    tps_io.load_tps_into_image(image, TPSDIG2_FIXTURE)
    image.analyze_all_wings()
    return image


def points_19_from_wing(wing):
    points = [WingPoint(1300 + i * 15, 2400 + i % 5 * 50) for i in range(19)]
    for index, (x, y) in zip(WINGSDIG8_IN_19PT, wing.get_active_points()):
        points[index] = WingPoint(x, y)
    return points


def tps_block(count):
    return f"LM={count}\n" + "".join(f"{i}.25 {i + 1}.5\n" for i in range(count))


class TpsIntegrationTests(unittest.TestCase):
    def test_load_19_points_without_changing_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.tps"
            path.write_text(tps_block(19) + "IMAGE=scan.png\nID=0\nSCALE=0.02\n", encoding="utf-8")
            before = sha256(path)
            image = ImageData(Path("scan.png"), width=100, height=80)
            tps_io.load_tps_into_image(image, path)
            wing, = image.wings
            self.assertEqual(image.landmark_mode, 19)
            self.assertEqual(wing.points_19, [WingPoint(i + .25, 78.5 - i) for i in range(19)])
            expected = [wing.points_19[i] for i in (6, 18, 2, 5, 3, 1, 0, 4)]
            self.assertEqual(wing.points, expected)
            self.assertEqual(wing.points_gt, expected)
            self.assertIsNot(wing.points[0], wing.points_gt[0])
            self.assertIsNot(wing.points[0], expected[0])
            self.assertEqual(wing.point_sources, ["gt"] * 8)
            self.assertEqual(wing.external_tps_row, 0)
            self.assertEqual(image.tps_id_line, "ID=0")
            self.assertEqual(image.tps_extra_footer, ["SCALE=0.02"])
            self.assertEqual(sha256(path), before)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_load_tpsdig2_original_unchanged(self):
        before = sha256(TPSDIG2_FIXTURE)
        image = load_classic_sample()
        self.assertEqual(image.landmark_mode, 8)
        self.assertEqual(len(image.wings), 2)
        self.assertEqual(image.wings[0].get_active_points()[0], (1161.0, 2838.0))
        self.assertTrue(all(len(wing.points) == 8 and not wing.points_19 for wing in image.wings))
        self.assertEqual(image.tps_decimal_sep, ".")
        self.assertIn("SCALE=0.00529", image.tps_extra_footer)
        self.assertEqual(sha256(TPSDIG2_FIXTURE), before)

    def test_grouped_and_ambiguous_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "groups.tps"
            image = ImageData(Path("scan.png"), width=180, height=180)
            for blocks, mode, wings in [
                ([38], 19, 2), ([152], 8, 19), ([152, 19], 19, 9), ([19, 19], 19, 2),
            ]:
                with self.subTest(blocks=blocks):
                    path.write_text("".join(map(tps_block, blocks)), encoding="utf-8")
                    tps_io.load_tps_into_image(image, path)
                    self.assertEqual((image.landmark_mode, len(image.wings)), (mode, wings))
                    self.assertEqual([wing.external_tps_row for wing in image.wings], list(range(wings)))
            path.write_text(tps_block(17), encoding="utf-8")
            with self.assertRaises(ValueError):
                tps_io.load_tps_into_image(image, path)
            self.assertEqual((image.landmark_mode, len(image.wings)), (19, 2))


class ColonyIntegrationTests(unittest.TestCase):
    def test_drone_and_science_leave_all_base_fields_unchanged(self):
        wings = load_classic_sample().wings
        classic = analyze_colony(wings, target_breed="Carnica")
        result = analyze_colony(wings, target_breed="Carnica", caste="Трутни", science_mode=True)
        self.assertEqual((classic.caste, classic.science_mode), ("worker", False))
        self.assertIsNone(classic.drone_result)
        self.assertIsNone(classic.multivariate_result)
        self.assertEqual(classic.max_possible_score, 18)
        self.assertEqual(result.caste, "drone")
        self.assertEqual(result.drone_result.target_breed, "Carnica")
        self.assertEqual(result.drone_result.valid_count, 2)
        self.assertEqual(result.multivariate_result.mode, "8pt")
        self.assertEqual(result.multivariate_result.valid_wing_count, 2)
        summary = result.to_summary_dict()
        self.assertTrue(summary["science_mode"])
        self.assertEqual(summary["drone_verdict"], result.drone_result.verdict_title)
        self.assertEqual(summary["mahalanobis_breed"], result.multivariate_result.centroid_result.best_breed)
        added_fields = {"caste", "science_mode", "drone_result", "multivariate_result"}
        for item in fields(classic):
            if item.name not in added_fields:
                self.assertEqual(getattr(result, item.name), getattr(classic, item.name), item.name)

    def test_image_defaults_explicit_override_and_science_mode_selection(self):
        image = load_classic_sample()
        image.caste = "drone"
        image.hamuli_counts = [22, 24]
        image.extra_venation_flags = [True, False]
        wing = image.wings[0]
        points = points_19_from_wing(wing)
        image.wings.append(replace(wing, is_enabled=False, points_19=points))
        image.wings.append(replace(wing, analysis=replace(wing.analysis, is_valid=False), points_19=points))
        image.wings.append(replace(wing, template_points_pending=[0], points_19=points))
        result = analyze_colony(image, reanalyze_wings=False, science_mode=True)
        self.assertEqual(result.multivariate_result.mode, "8pt")
        self.assertEqual(result.drone_result.valid_count, 2)
        self.assertEqual(result.drone_result.hindwing.mean_hamuli, 23)
        self.assertEqual(result.drone_result.hindwing.extra_venation_count, 1)

        wing.points_19 = points
        result = ColonyAnalysisService.analyze_image(
            image, reanalyze_wings=False, science_mode=True, hamuli_counts=[], extra_venation_flags=[False]
        )
        self.assertEqual(result.multivariate_result.mode, "19pt")
        self.assertEqual(result.multivariate_result.valid_wing_count, 1)
        self.assertIsNone(result.drone_result.hindwing.mean_hamuli)
        self.assertEqual(result.drone_result.hindwing.extra_venation_count, 0)
        self.assertEqual(image.analysis_results["caste"], "drone")

        result = analyze_colony(image, reanalyze_wings=False, caste="worker")
        self.assertEqual(result.caste, "worker")
        self.assertIsNone(result.drone_result)
        self.assertNotIn("drone_verdict", image.analysis_results)
        self.assertNotIn("mahalanobis_breed", image.analysis_results)

    def test_science_failure_preserves_base_analysis(self):
        wings = load_classic_sample().wings
        with patch.object(colony_analysis, "classify_colony_mahalanobis", side_effect=RuntimeError("test")):
            with self.assertLogs(colony_analysis.__name__, "WARNING"):
                result = analyze_colony(wings, science_mode=True)
        self.assertEqual(result.total_score, analyze_colony(wings).total_score)
        self.assertIsNone(result.multivariate_result)


class AiQuotaIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.license = LicenseManager(tmp / "license.json", tmp / "usage.json")
        self.factory = self.enterContext(patch.object(ai_interpreter, "LicenseManager", return_value=self.license))
        self.network = self.enterContext(patch.object(ai_interpreter, "has_internet_connection", return_value=True))
        self.http = self.enterContext(patch.object(
            ai_interpreter, "_http_chat_completion", return_value=("Ответ модели", "primary", "test")
        ))
        self.enterContext(patch.object(ai_interpreter, "_cache_put"))

    def request(self, **options):
        return ai_interpreter.request_ai_interpretation(
            {}, api_key="test-key", force_refresh=True, primary_model="primary", fallback_model="fallback", **options
        )

    def test_success_charges_one_and_exhaustion_blocks_network_only_when_enabled(self):
        self.assertTrue(self.request(enforce_quota=True)["ok"])
        status = self.license.get_status()
        self.assertEqual(status["ai_used_month"], 1)
        self.assertTrue(self.license.consume_ai_quota(status["ai_remaining"])[0])
        self.network.reset_mock()
        self.http.reset_mock()
        rejected = self.request(enforce_quota=True)
        self.assertFalse(rejected["ok"])
        self.assertIn("исчерпан", rejected["error_ru"])
        self.network.assert_not_called()
        self.http.assert_not_called()
        self.factory.reset_mock()
        self.assertTrue(self.request(enforce_quota=False)["ok"])
        self.factory.assert_not_called()

    def test_failure_costs_no_quota_and_fallback_costs_one(self):
        self.http.side_effect = OSError("test")
        self.assertFalse(self.request(enforce_quota=True)["ok"])
        self.assertEqual(self.license.get_status()["ai_used_month"], 0)
        self.http.side_effect = [OSError("test"), ("Ответ модели", "fallback", "test")]
        self.assertTrue(self.request(enforce_quota=True)["used_fallback"])
        self.assertEqual(self.license.get_status()["ai_used_month"], 1)

    def test_custom_client_success_charges_quota(self):
        client = Mock(spec=["chat"])
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Ответ модели"))])
        client.chat.completions.create.return_value = response
        result = ai_interpreter.request_ai_interpretation({}, custom_client=client, enforce_quota=True)
        self.assertTrue(result["ok"])
        self.assertEqual(self.license.get_status()["ai_used_month"], 1)
        self.http.assert_not_called()


class BatchIntegrationTests(unittest.TestCase):
    def test_help_does_not_import_core_or_torch(self):
        script = textwrap.dedent("""\
            import runpy
            import sys

            sys.argv = ["neurowings.batch_cli", "--help"]
            try:
                runpy.run_module("neurowings.batch_cli", run_name="__main__")
            except SystemExit as exc:
                assert exc.code == 0, exc.code
            else:
                raise AssertionError("argparse did not exit")
            loaded = {"neurowings.core", "torch"}.intersection(sys.modules)
            assert not loaded, loaded
        """)
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", script], cwd=ROOT,
                                capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--recognize", result.stdout)

    def test_free_license_rejects_paid_recognition_options(self):
        cases = (
            (["--caste", "drone"], "drone_mode"),
            (["--science-cva"], "mahalanobis_cva"),
            (["--scutum-width-mm", "4.65"], "scutum_caliper"),
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)):
            for options, feature in cases:
                with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()) as stream:
                    allowed, message = LicenseManager().check_feature(feature)
                    self.assertFalse(allowed)
                    with self.assertRaises(SystemExit) as exc:
                        batch_cli.main(["--recognize", str(Path(tmp) / "scan.png"),
                                        "--output", str(Path(tmp) / "out"), *options])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn(message, stream.getvalue())

    def test_license_status_without_recognition_parameters(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stream:
            manager = LicenseManager(Path(tmp) / "license.json", Path(tmp) / "usage.json")
            with patch("neurowings.core.licensing.LicenseManager", return_value=manager):
                self.assertEqual(batch_cli.main(["--license-status"]), 0)
            self.assertEqual(json.loads(stream.getvalue()), manager.get_status())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_recognition_requires_input_and_output(self):
        for args, missing in [([], "--recognize, --output"), (["--recognize", "scan.jpg"], "--output"),
                              (["--output", "out"], "--recognize")]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as stream:
                with self.assertRaises(SystemExit) as exc:
                    batch_cli.main(args)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(f"Укажите обязательные параметры: {missing}", stream.getvalue())

    def test_recognition_reports_use_the_same_extended_summary(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "scan.jpg"
            Image.new("RGB", (64, 64), "white").save(photo)
            output = root / "reports"
            wings = load_classic_sample().wings
            for wing in wings:
                for point in wing.points_gt:
                    point.x /= 50
                    point.y /= 50
            opts = SimpleNamespace(
                p4_style="balanced", score_mode="excel_strict", mating_mode="free_mated",
                pdf=True, xlsx=True, caste="drone", science_cva=True,
            )
            report, entry = batch_cli._write_recognition_result(photo, output, wings, opts)
            summary = json.loads(json.dumps(report["summary"], ensure_ascii=False))
            self.assertEqual(summary, entry["result"].to_summary_dict())
            self.assertEqual(summary["caste"], "drone")
            self.assertTrue(summary["science_mode"])
            self.assertIn("drone_verdict", summary)
            self.assertIn("mahalanobis_breed", summary)
            self.assertTrue(Path(report["pdf"]).read_bytes().startswith(b"%PDF-"))
            self.assertTrue(Path(report["xlsx"]).is_file())
            self.assertEqual((report["wings"], report["points"]), (2, 16))

    def test_no_long_or_medium_dashes_in_changed_files(self):
        targets = (
            "neurowings/core/data_models.py",
            "neurowings/core/tps_io.py",
            "neurowings/core/colony_analysis.py",
            "neurowings/core/ai_interpreter.py",
            "neurowings/batch_cli.py",
            "tests/test_v300_core_integration.py",
        )
        for name in targets:
            with self.subTest(file=name):
                source = (ROOT / name).read_text(encoding="utf-8")
                for codepoint in (0x2014, 0x2013):
                    self.assertNotIn(chr(codepoint), source)
