"""Фактическая доля, её интервал и перекрытие в пояснениях NeuroWings."""

import re
import unittest

from neurowings.core import ai_interpreter as ai
from neurowings.core.colony_analysis import ColonyAnalysisResult
from neurowings.core.drone_analysis import analyze_drone_colony


class SampleExplanationTests(unittest.TestCase):
    def setUp(self):
        # Включены 25 крыльев, полных троек 24. Оценка за перекрытие выше доли.
        self.result = ColonyAnalysisResult(
            total=25, valid_count=25, wing_numbers_valid=list(range(1, 25)),
            eval_breed="Carnica", eval_breed_ru="Карника",
            breed_counts={"Carnica": 21}, breed_probabilities={"Carnica": .952},
            breed_match_pct=95.2, breed_score=4, total_score=17,
        )

    def text(self):
        return re.sub(r"<[^>]*>", "", ai.build_offline_human_explanation(self.result))

    def test_merged_payload_uses_complete_triples_and_preserves_scoring(self):
        payload = ai.build_colony_ai_payload(
            self.result, aggregate_meta={"source_files": ["a", "b"]}, mating_mode="free_mated",
        )
        self.assertTrue(payload["is_merged"])
        self.assertEqual(payload["merged_files_count"], 2)
        self.assertEqual(payload["breed_match_pct"], 95.2)
        self.assertTrue(payload["note_90_rule"])
        sent = ai._compact_payload_for_prompt(payload, "colony")
        self.assertEqual(sent["sample_match"], {
            "matched": 21, "n": 24, "observed_pct": 87.5,
            "wilson95_low_pct": 69.0, "wilson95_high_pct": 95.7, "overlap_pct": 95.2,
        })
        self.assertIn("sample_match", ai.SYSTEM_PROMPT_COLONY)
        self.assertIn("перекрыти", ai.SYSTEM_PROMPT_APIARY.lower())

    def test_offline_explains_both_scales_without_claiming_ancestry(self):
        for mode, points in (("excel_strict", 4), ("threshold_90", 5)):
            with self.subTest(mode=mode):
                self.result.breed_score_mode, self.result.breed_score = mode, points
                text = self.text().lower()
                self.assertIn("21 из 24 (87.5%)", text)
                self.assertRegex(text, r"уилсона.{0,10}69\.0-95\.7%")
                self.assertRegex(text, r"перекрытие.{0,30}95\.2%")
                self.assertIn(f"{points} из 5 б.", text)
                self.assertNotIn("вероятность соответствия породе", text)
                self.assertNotIn("чистопородная семья", text)
                self.assertNotIn("без следов чужой крови", text)

    def test_other_standards_do_not_imply_matches_with_selected_standard(self):
        self.result.identified = 24
        self.result.breed_counts.update(Carnica=4, Mellifera=24)
        self.result.total_score = 2
        text = self.text()
        self.assertIn("Вне всех учитываемых эталонов 0 из 24", text)
        self.assertIn("выбранного эталона «Карника»", text)
        self.assertIn("4 из 24 (16.7%)", text)
        self.assertNotIn("уложились в породные рамки", text)
        self.result.identified, self.result.not_identified = 21, 3
        self.result.not_id_pct, self.result.penalty_not_id = 12.5, -3
        self.result.breed_counts["Mellifera"] = 21
        text = self.text()
        self.assertIn("Вне всех учитываемых эталонов 3 из 24 (12.5%)", text)
        self.assertIn("-3 б.", text)

    def test_zero_matches_survive_prompt_compaction(self):
        self.result.breed_counts["Carnica"] = 0
        payload = ai.build_colony_ai_payload(self.result)
        self.assertEqual(ai._compact_payload_for_prompt(payload, "colony")["sample_match"]["matched"], 0)
        self.assertIn("0 из 24 (0.0%)", self.text())

    def test_skip_estimate_for_drone_or_legacy_summary(self):
        self.result.caste = "drone"
        payload = ai.build_colony_ai_payload(self.result)
        self.assertNotIn("sample_match", payload)
        self.assertEqual(payload.get("caste"), "drone")
        self.assertNotIn("Уилсона", self.text())
        self.assertNotIn("Элита", self.text())
        self.assertNotIn("Перекрытие", self.text())
        self.result.caste = "worker"
        self.result.wing_numbers_valid.clear()
        self.assertNotIn("sample_match", ai.build_colony_ai_payload(self.result))
        self.assertNotIn("Уилсона", self.text())

    def test_drone_result_uses_its_own_indices_and_verdict(self):
        result = analyze_drone_colony([{"CI": 2.3}, {"CI": 2.7}], target_breed="Carnica")
        self.result.drone_result = result
        payload = ai.build_colony_ai_payload(self.result)
        self.assertEqual(payload["drone_result"]["valid_count"], 2)
        self.assertNotIn("sample_match", payload)
        self.assertNotIn("breed_match_pct", payload)
        self.assertIn(result.verdict_title, self.text())
