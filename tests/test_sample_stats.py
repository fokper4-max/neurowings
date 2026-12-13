"""Проверка отбора крыльев и независимых эталонов для одной пробы."""
import unittest
from neurowings.core.calculations import identify_breed
from neurowings.core.colony_analysis import ColonyAnalysisService
from neurowings.core.data_models import Wing, WingAnalysis
from neurowings.core.breed_standards import (
    apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
)


def measured(ci=1.6, dsa=-3, hi=.80):
    breeds, valid = identify_breed(ci, dsa, hi)
    return Wing(analysis=WingAnalysis(
        is_valid=True, CI=ci, DsA=dsa, HI=hi, breeds=breeds, index_valid=valid,
        is_identified=bool(breeds)))


class SampleStatsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(apply_breed_entries, get_all_breed_entries(), save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)

    def test_verdict_does_not_certify_purity(self):
        res = ColonyAnalysisService.analyze_wings([measured() for _ in range(30)])
        self.assertNotIn("чистопородная семья", res.verdict_recommendation.lower())

    def test_deviation_is_not_a_genetic_diagnosis(self):
        from neurowings.core.ai_interpreter import build_offline_human_explanation
        wings = [measured() for _ in range(29)] + [measured(4.4)]
        res = ColonyAnalysisService.analyze_wings(wings, target_breed="Mellifera")
        self.assertEqual(res.ci_hyb_score, 0)
        self.assertNotIn("ГИБРИД", res.ci_hybrid)
        text = build_offline_human_explanation(res, wings, tergite_color="O")
        self.assertNotIn("подтверждает отсутствие", text)
        self.assertNotIn("все трутни облёта", text)

    def test_wilson(self):
        from neurowings.core.sample_stats import wilson95
        for hits, n, low, high in [(0, 10, 0, 27.7533), (16, 16, 80.6392, 100),
                                   (23, 23, 85.6883, 100), (29, 30, 83.3296, 99.4091),
                                   (30, 30, 88.6487, 100), (27, 30, 74.3789, 96.54)]:
            a, b = wilson95(hits, n)
            self.assertAlmostEqual(a, low, places=3)
            self.assertAlmostEqual(b, high, places=3)
        for hits, n in [(0, 0), (10, 9), (-1, 10), (2.1, 6)]:
            with self.assertRaises(ValueError):
                wilson95(hits, n)

    def test_reference_denominator_and_overlap(self):
        from neurowings.core.sample_stats import sample_match
        off, draft, missing = measured(), measured(), measured()
        off.is_enabled = False
        draft.template_points_pending = True
        missing.analysis.HI = float('nan')
        wings = [measured() for _ in range(19)] + [measured(1.84, -2) for _ in range(4)]
        res = ColonyAnalysisService.analyze_wings(wings + [off, draft, missing], target_breed='Caucasica')
        m = sample_match(res)
        self.assertEqual((m.matched, m.n), (4, 23))
        self.assertAlmostEqual(m.pct, 400 / 23)
        self.assertAlmostEqual(m.overlap, res.breed_match_pct)
        self.assertEqual(sample_match(res, 'Mellifera').matched, 23)
        self.assertEqual(sample_match(res, 'Carnica').matched, 0)
        self.assertIsNone(sample_match(res, 'unknown'))
        self.assertIsNone(sample_match(ColonyAnalysisService.analyze_wings([])))
        res.caste = 'drone'
        self.assertIsNone(sample_match(res))

    def test_relaxed_mode_not_counted_in_strict_matches(self):
        from neurowings.core.sample_stats import sample_match
        wings = [measured() for _ in range(29)] + [measured(2.25)]
        res = ColonyAnalysisService.analyze_wings(wings, target_breed="Mellifera", mating_mode='free_mated')
        self.assertEqual(len(res.wings_in_eval_breed), 30)
        self.assertEqual(sample_match(res).matched, 29)
