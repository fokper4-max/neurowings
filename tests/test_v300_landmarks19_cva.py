"""Проверки обмена разметками и многомерного анализа крыльев."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from license_test_support import activate_test_lab
from neurowings.core.calculations import calculate_indices
from neurowings.core.landmarks19 import (
    LANDMARK_19_COUNT,
    LANDMARK_19_NAMES_RU,
    WINGSDIG8_IN_19PT,
    calculate_19pt_indices,
    centroid_size,
    extract_8pt_from_19pt,
    inspect_tps_landmarks,
    load_drawwing_dw,
    load_identifly_csv,
    load_tps19,
    procrustes_align_pair,
    procrustes_superimpose,
    save_drawwing_dw,
    save_identifly_csv,
    save_tps19,
)
from neurowings.core.multivariate import (
    build_default_8pt_references,
    classify_colony_mahalanobis,
    classify_mahalanobis,
    fit_breed_references_from_samples,
    fit_cva,
    predict_cva,
    project_cva,
)


ROOT = Path(__file__).resolve().parents[1]
CLASSIC = [(0, 0), (10, 0), (6, 1), (3, 1), (5, 4), (7, 5), (8, 5), (6.3, 7)]


def example_wing():
    points = [(float(i), 1 + (i % 5) / 4) for i in range(19)]
    for index, point in zip(WINGSDIG8_IN_19PT, CLASSIC):
        points[index] = point
    return points


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LandmarkGeometryTests(unittest.TestCase):
    def test_landmark_layout_and_classic_indices(self):
        self.assertEqual(LANDMARK_19_COUNT, 19)
        self.assertEqual(len(set(LANDMARK_19_NAMES_RU)), 19)
        numbered_points = [(i, i + 100) for i in range(1, 20)]
        wingsdig_order = (7, 19, 3, 6, 4, 2, 1, 5)
        self.assertEqual(
            extract_8pt_from_19pt(numbered_points),
            [(float(i), float(i + 100)) for i in wingsdig_order],
        )
        self.assertEqual(extract_8pt_from_19pt(example_wing()), CLASSIC)
        indices = calculate_19pt_indices(example_wing())
        classic = calculate_indices(CLASSIC)
        self.assertEqual({name: indices[name] for name in classic}, classic)
        reflected = calculate_19pt_indices(example_wing(), invert_y_if_needed=True)
        self.assertEqual(reflected["DsA"], -classic["DsA"])
        self.assertGreater(indices["precubital_index"], 0)
        self.assertGreater(indices["radial_index"], 0)
        self.assertAlmostEqual(indices["aspect_ratio"], indices["wing_length_px"] / indices["wing_width_px"])
        with self.assertRaises(ValueError):
            extract_8pt_from_19pt(numbered_points[:18])
        for invalid in (float("nan"), float("inf")):
            points = numbered_points.copy()
            points[-2] = (invalid, 0)
            with self.assertRaises(ValueError):
                extract_8pt_from_19pt(points)

    def test_degenerate_measurements_are_nan_and_excluded_from_science(self):
        valid = example_wing()
        for target, replacement, name in (
            (10, valid[5], "precubital_index"), (19, valid[6], "radial_index"),
            (17, valid[18], "wing_length_px"), (3, (10, 2), "radial_index"),
            (3, (0, 2), "radial_index"), (1, valid[1], "CI"), (6, valid[2], "HI"),
        ):
            with self.subTest(target=target, name=name):
                damaged = valid.copy()
                damaged[target - 1] = replacement
                indices = calculate_19pt_indices(damaged)
                self.assertTrue(np.isnan(indices[name]))
                self.assertFalse(indices["is_valid"])
                result = classify_colony_mahalanobis([damaged, valid], mode="19pt")
                self.assertEqual((result.valid_wing_count, result.skipped_wing_count), (1, 1))
                self.assertEqual(result.cva_summary, classify_colony_mahalanobis([valid], "19pt").cva_summary)

    def test_procrustes_scale_translation_rotation_and_reflection(self):
        shape = np.array(example_wing())
        rotation = np.array([[0, -1], [1, 0]])
        moved = 3 * (shape @ rotation) + [70, 20]
        result = procrustes_superimpose([shape, moved])
        aligned = result["aligned_shapes"]
        np.testing.assert_allclose(aligned[0], aligned[1], atol=1e-12)
        np.testing.assert_allclose(aligned.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(result["procrustes_distances"], 0, atol=1e-12)
        self.assertEqual(result["tangent_coords"].shape, (2, 38))
        np.testing.assert_allclose(result["centroid_sizes"], [centroid_size(shape), 3 * centroid_size(shape)])
        self.assertAlmostEqual(centroid_size(result["consensus_shape"]), 1.0)
        np.testing.assert_allclose(procrustes_align_pair(moved, shape), aligned[0], atol=1e-12)
        mirror = shape * [-1, 1]
        self.assertGreater(np.linalg.norm(procrustes_align_pair(mirror, shape) - aligned[0]), .1)
        with self.assertRaises(ValueError):
            procrustes_superimpose([np.zeros((19, 2))])


class LandmarkFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        self.points = example_wing()
        self.record = {"image": "крыло №1.png", "id": "0", "points_19": self.points}

    def test_tps_round_trip_utf8_bom_height_decimal_comma_and_metadata(self):
        activate_test_lab(self, self.base)
        path = self.base / "wing.tps"
        self.assertEqual(save_tps19([self.record], path, image_height=20, decimal_sep=","), path)
        path.write_bytes(("\ufeff" + path.read_text() + "SCALE=0,01\nCOMMENT=Ручная разметка\n").encode("utf-8"))
        before = sha256(path)
        info = inspect_tps_landmarks(path)
        self.assertEqual(info, {
            "landmark_count": 19, "blocks": 1, "decimal_sep": ",", "has_id": True,
            "extra_footer": ["SCALE=0,01", "COMMENT=Ручная разметка"],
        })
        result, = load_tps19(path, image_height=20)
        self.assertEqual(result["image"], self.record["image"])
        self.assertEqual(result["id"], "0")
        np.testing.assert_allclose(result["points_19"], self.points)
        np.testing.assert_allclose(result["points_8"], CLASSIC)
        self.assertEqual(sha256(path), before)

    def test_tps_reads_cp1251_group_blocks_and_rejects_non_multiple(self):
        path = self.base / "group.tps"
        coords = "".join(f"{x} {y}\n" for x, y in self.points)
        path.write_bytes(f"LM=38\n{coords * 2}IMAGE=Семья.jpg\nID=1\nLM=19\n{coords}ID=2\n".encode("cp1251"))
        records = load_tps19(path)
        self.assertEqual([record["id"] for record in records], ["1", "1", "2"])
        self.assertEqual(records[1]["image"], "Семья.jpg")
        self.assertEqual(inspect_tps_landmarks(path)["blocks"], 2)
        original = ROOT / "tests/fixtures/tpsdig2_manual_sample.tps"
        before = sha256(original)
        self.assertEqual(inspect_tps_landmarks(original)["landmark_count"], 16)
        with self.assertRaisesRegex(ValueError, "19"):
            load_tps19(original)
        self.assertEqual(sha256(original), before)

    def test_identifly_round_trip_auto_delimiter_and_alternate_columns(self):
        for delimiter in (";", ",", "\t"):
            with self.subTest(delimiter=delimiter):
                path = self.base / "wing.csv"
                record = dict(self.record, image="wing;1, test.png")
                self.assertEqual(save_identifly_csv([record], path, delimiter), path)
                header, rows = path.read_text().split("\n", 1)
                names = delimiter.join(
                    name[0] + "_" + name[1:] if name[:1] in ("x", "y") else name.upper()
                    for name in header.split(delimiter)
                )
                path.write_text(names + "\n" + rows)
                before = sha256(path)
                wing, = load_identifly_csv(path)
                self.assertEqual(wing, dict(record, points_8=CLASSIC))
                self.assertEqual(sha256(path), before)

    def test_real_identifly_csv_row_without_id(self):
        # Первое крыло из приложения к doi:10.2478/jas-2024-0013.
        header = ",".join(f"{axis}{i}" for i in range(1, 20) for axis in "xy")
        path = self.base / "real.csv"
        path.write_text(
            f"file,{header}\n"
            "IN-0001-000243-L.dw.png,195,169,213,166,268,246,261,192,267,108,337,250,"
            "386,282,369,258,406,224,382,204,422,171,427,131,438,99,451,270,479,235,"
            "559,194,593,191,601,161,82,244\n",
        )
        wing, = load_identifly_csv(path)
        self.assertIsNone(wing["id"])
        self.assertEqual(wing["points_8"], [
            (386, 282), (82, 244), (268, 246), (337, 250),
            (261, 192), (213, 166), (195, 169), (267, 108),
        ])
        indices = calculate_19pt_indices(wing["points_19"])
        self.assertAlmostEqual(indices["CI"], (2980 / 333) ** .5)
        self.assertAlmostEqual(indices["HI"], (4885 / 4777) ** .5)

    def test_drawwing_round_trip_and_pair_rows(self):
        for ext in (".dw", ".txt"):
            with self.subTest(ext=ext):
                path = self.base / ("wing" + ext)
                self.assertEqual(save_drawwing_dw([self.record], path), path)
                before = sha256(path)
                wing, = load_drawwing_dw(path)
                self.assertEqual(wing["points_19"], self.points)
                self.assertEqual(wing["image"], self.record["image"])
                self.assertEqual(sha256(path), before)
        path.write_text('"имя крыла" ' + " ".join(f"{x},{y}" for x, y in self.points))
        self.assertEqual(load_drawwing_dw(path)[0]["points_19"], self.points)
        path.write_text("имя крыла\t" + "\t".join(f"{x} {y}" for x, y in self.points))
        self.assertEqual(load_drawwing_dw(path)[0]["points_19"], self.points)

    def test_atomic_save_preserves_first_backup_and_original_on_failure(self):
        activate_test_lab(self, self.base)
        for extension, save in (("tps", save_tps19), ("csv", save_identifly_csv), ("dw", save_drawwing_dw)):
            with self.subTest(extension=extension):
                path = self.base / ("wing." + extension)
                backup = path.with_name(path.name + ".bak")
                path.write_bytes(b"original")
                with patch("neurowings.core.landmarks19.os.replace", side_effect=OSError("test")):
                    with self.assertRaises(OSError):
                        save([self.record], path, create_backup=True)
                self.assertEqual(path.read_bytes(), b"original")
                self.assertEqual(backup.read_bytes(), b"original")
                self.assertEqual(set(self.base.glob(path.name + "*")), {path, backup})
                save([self.record], path, create_backup=True)
                save([dict(self.record, image="другое.png")], path, create_backup=True)
                self.assertEqual(backup.read_bytes(), b"original")
                self.assertNotEqual(path.read_bytes(), b"original")


class MahalanobisTests(unittest.TestCase):
    def test_default_references_distinguish_breeds_and_flag_outlier(self):
        refs = build_default_8pt_references()
        self.assertEqual(len(refs), 6)
        for breed in ("Carnica", "Mellifera", "Ligustica"):
            with self.subTest(breed=breed):
                result = classify_mahalanobis(refs[breed].mean)
                self.assertEqual(result.best_breed, breed)
                self.assertEqual(result.distances[breed], 0)
                self.assertFalse(result.is_outlier)
                self.assertEqual(sum(result.posteriors_pct.values()), 100.0)
        result = classify_mahalanobis([1e200, -1e200, 1e200])
        self.assertTrue(result.is_outlier)
        self.assertLess(result.chi2_tail_prob, .01)
        self.assertEqual(sum(result.posteriors_pct.values()), 100.0)

    def test_small_sample_regularization_with_constant_features(self):
        references = fit_breed_references_from_samples(
            {"A": [[0, 0, 0, 0], [1, 1, 0, 0]], "B": [[8, 9, 10, 0]]},
            ("a", "b", "c", "d"), shrinkage=0,
        )
        for ref in references.values():
            self.assertTrue(np.all(np.linalg.eigvalsh(ref.cov) > 0))
            np.testing.assert_allclose(ref.cov @ ref.inv_cov, np.eye(4), atol=1e-12)
        self.assertEqual(classify_mahalanobis([8, 9, 10, 0], references).best_breed, "B")
        self.assertEqual(references["B"].sample_count, 1)

    def test_colony_8pt_and_19pt_default_and_extended_indices(self):
        classic = calculate_indices(CLASSIC)
        colony8 = classify_colony_mahalanobis([CLASSIC, classic, dict(classic, is_enabled=False)])
        colony19 = classify_colony_mahalanobis([{"points_19": example_wing()}], mode="19pt")
        self.assertEqual(colony8.valid_wing_count, 2)
        self.assertEqual(colony8.skipped_wing_count, 1)
        self.assertEqual(colony8.centroid_result.best_breed, colony19.centroid_result.best_breed)
        self.assertEqual(colony19.procrustes_consensus.shape, (19, 2))
        names = ("CI", "DsA", "HI", "precubital_index", "radial_index")
        extended = calculate_19pt_indices(example_wing())
        vector = np.array([extended[name] for name in names])
        refs = fit_breed_references_from_samples({"A": [vector], "B": [vector + 1]}, names)
        result = classify_colony_mahalanobis([example_wing(), None], mode="19pt", references=refs)
        self.assertEqual(result.centroid_result.best_breed, "A")
        self.assertEqual(result.skipped_wing_count, 1)
        self.assertEqual(sum(result.mean_posteriors_pct.values()), 100)
        custom = classify_colony_mahalanobis([vector], references=refs, feature_extractor=lambda wing: wing)
        self.assertEqual(custom.centroid_result.best_breed, "A")

    def test_colony_19pt_tangent_uses_training_consensus_for_a_single_wing(self):
        shape = np.array(example_wing())
        other = shape.copy()
        other[4] += [4, 5]
        training = procrustes_superimpose([shape, other])
        tangent = training["tangent_coords"]
        references = fit_breed_references_from_samples(
            {"A": [tangent[0]], "B": [tangent[1]]},
            tuple(f"t{i}" for i in range(38)),
        )
        for wing, breed in ((shape, "A"), (other, "B")):
            result = classify_colony_mahalanobis(
                [wing], "19pt", references, procrustes_reference=training["consensus_shape"],
            )
            self.assertEqual(result.centroid_result.best_breed, breed)
            self.assertEqual(result.procrustes_consensus.shape, (19, 2))


class CVATests(unittest.TestCase):
    def test_cva_two_axes_separate_three_breeds(self):
        rng = np.random.default_rng(734)
        centers = np.array([[-4, -3, 0], [5, -3, 0], [-1, 6, 0]])
        breeds = ("A", "B", "C")
        X = np.vstack([center + rng.normal(0, .3, size=(25, 3)) for center in centers])
        labels = np.repeat(breeds, 25)
        model = fit_cva(X, labels)
        self.assertEqual(project_cva(model, X).shape, (75, 2))
        self.assertEqual(model.centroids_cv.shape, (3, 2))
        self.assertGreater(model.train_accuracy, .95)
        self.assertAlmostEqual(model.explained_variance_ratio.sum(), 1.0)
        self.assertGreater(model.explained_variance_ratio[1], 0)
        self.assertGreaterEqual(model.explained_variance_ratio[0], model.explained_variance_ratio[1])
        predictions = predict_cva(model, centers)
        self.assertEqual([row["best_breed"] for row in predictions], list(breeds))
        self.assertTrue(all(sum(row["posteriors_pct"].values()) == 100 for row in predictions))
        reduced = fit_cva(X, labels, n_components=1)
        self.assertEqual(project_cva(reduced, X).shape, (75, 1))
        self.assertAlmostEqual(reduced.explained_variance_ratio[0], model.explained_variance_ratio[0])

    def test_cva_high_dimension_and_zero_within_group_variation(self):
        X = np.zeros((3, 38))
        X[0, 2] = X[1, 4] = X[2, 9] = 1
        model = fit_cva(X, ["A", "B", "C"], reg=0)
        self.assertTrue(np.isfinite(model.scalings).all())
        self.assertEqual(model.train_accuracy, 1)


class SourceTextTests(unittest.TestCase):
    def test_new_files_have_no_long_or_medium_dash(self):
        for path in (
            ROOT / "neurowings/core/landmarks19.py",
            ROOT / "neurowings/core/multivariate.py",
            Path(__file__),
        ):
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(chr(0x2014), content, path.name)
            self.assertNotIn(chr(0x2013), content, path.name)
