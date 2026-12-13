"""Проверка результата в готовом паспорте, включая ручной выбор эталона."""
import tempfile
import unittest
from pathlib import Path

from neurowings.core.breed_standards import (
    apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
)
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.data_models import Wing, WingAnalysis
from neurowings.core.pdf_passport import generate_pdf_passport


def wing(ci=1.6, dsa=-3.0, hi=0.80):
    breeds, valid = identify_breed(ci, dsa, hi)
    return Wing(analysis=WingAnalysis(
        CI=ci, DsA=dsa, HI=hi, breeds=breeds, index_valid=valid,
        is_valid=True, is_identified=bool(breeds),
    ))


class RangePassportTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(apply_breed_entries, get_all_breed_entries(), save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)

    def passport(self, wings, **options):
        import fitz

        result = analyze_colony(wings, **options)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Паспорт.pdf"
            generate_pdf_passport(wings, path, analysis_result=result, include_qr=False)
            with fitz.open(path) as document:
                self.assertEqual(len(document), 2)
                first, second = (" ".join(page.get_text().split()) for page in document)
        return result, first, second

    def test_manual_reference_uses_full_triples_not_any_identification(self):
        # В Mellifera подходят все 23 крыла, в выбранный эталон только четыре.
        wings = [wing() for _ in range(19)] + [wing(1.84, -2) for _ in range(4)]
        disabled, partial, pending = wing(), wing(), wing()
        disabled.is_enabled = False
        partial.analysis.DsA = float("nan")
        pending.template_points_pending = True
        result, first, second = self.passport(
            wings + [disabled, partial, pending], target_breed="Caucasica",
        )
        self.assertEqual(result.identified, 23)
        self.assertEqual(result.breed_counts["Caucasica"], 4)
        self.assertIn("4 из 23 (17.4%)", first)
        self.assertIn("Интервал Уилсона 95%: 7.0-37.1%", first)
        self.assertIn(f"Перекрытие: {result.breed_match_pct:.1f}%", first)
        self.assertNotIn("Совпадение 95%", first)
        self.assertIn("интервал Уилсона", second)
        self.assertIn("А. Б. Карташёва", second)
        self.assertIn("разных рабочих пчёл", second)
        self.assertIn("случайно и независимо", second)

    def test_all_matches_do_not_guarantee_purity(self):
        _, first, second = self.passport([wing() for _ in range(30)], target_breed="Mellifera")
        self.assertIn("30 из 30 (100.0%)", first)
        self.assertIn("Интервал Уилсона 95%: 88.6-100.0%", first)
        self.assertIn("не доказывают чистопородность", second)
        self.assertNotIn("без заметных следов чужой крови", second)

    def test_mating_tolerance_is_separate_from_strict_interval(self):
        wings = [wing() for _ in range(29)] + [wing(2.25)]
        result, first, second = self.passport(wings, target_breed="Mellifera", mating_mode="free_mated")
        self.assertEqual(len(result.wings_in_eval_breed), 30)
        self.assertIn("29 из 30 (96.7%)", first)
        self.assertIn("Интервал Уилсона 95%: 83.3-99.4%", first)
        self.assertIn("С учётом допуска режима подходят 30 из 30", second)

    def test_without_reference_or_for_drones_no_worker_interval(self):
        for options in ({"target_breed": "auto"}, {"target_breed": "Mellifera", "caste": "drone"}):
            with self.subTest(options=options):
                _, first, second = self.passport([wing(1.5, 5.0, 1.3) for _ in range(5)], **options)
                self.assertNotIn("Уилсон", first + second)
                self.assertNotIn("Перекрытие:", first)


if __name__ == "__main__":
    unittest.main()
