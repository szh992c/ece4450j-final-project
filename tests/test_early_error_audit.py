"""Independent formulas for the round-nine artifact auditor."""

import unittest

import numpy as np

from scripts.audit_early_error_round9 import (
    explicit_risk90, independent_budget, independent_calibration, independent_gate,
    independent_policy_candidate, independent_ranking, independent_reject_cutoff,
    interval_with_count, paired_bootstrap,
)


class IndependentEarlyErrorAuditTests(unittest.TestCase):
    def test_rank_sum_auc_and_threshold_ap_respect_ties(self):
        auc, ap = independent_ranking([0, 1, 0, 1], [.1, .5, .5, .9])
        self.assertAlmostEqual(auc, .875)
        self.assertAlmostEqual(ap, 5 / 6)
        self.assertEqual(independent_ranking([0, 1], [.5, .5]), (.5, .5))

    def test_single_class_ranking_is_explicitly_undefined(self):
        self.assertEqual(independent_ranking([0, 0], [.1, .2]), (None, None))
        self.assertEqual(independent_ranking([1, 1], [.1, .2]), (None, None))

    def test_weighted_ranking_matches_explicit_original_copies(self):
        y, p, counts = np.array([0, 1, 0, 1]), np.array([.2, .2, .7, .9]), [2, 3, 0, 1]
        rows = np.repeat(np.arange(4), counts)
        np.testing.assert_allclose(independent_ranking(y, p, counts), independent_ranking(y[rows], p[rows]))

    def test_calibration_is_error_positive_and_includes_probability_one(self):
        result = independent_calibration([0, 1, 0], [.1, .9, 1.])
        self.assertAlmostEqual(result['brier'], 1.02 / 3)
        self.assertAlmostEqual(result['ece15'], .4)
        self.assertEqual(sum(result['bin_counts']), 3)

    def test_early_reject_cannot_be_restored_to_reach_budget(self):
        result = independent_budget([0] * 10, [True] * 2 + [False] * 8, np.arange(10))
        self.assertIsNone(result['risk_at_90'])
        self.assertEqual(result['maximum_coverage'], .8)
        self.assertEqual(result['unreachable_reason'], 'Survivors fewer than ceil(0.9*N).')

    def test_weighted_protected_reject_budget_matches_explicit_copies(self):
        errors = [1, 0, 1, 0, 0]
        rejected = [True, False, False, False, False]
        scores, ids, counts = [.0, .2, .2, .4, .8], [99, 20, 10, 40, 50], [0, 3, 2, 4, 1]
        weighted = independent_budget(errors, rejected, scores, ids, counts)
        explicit = explicit_risk90(errors, rejected, scores, ids, counts)
        self.assertEqual(weighted['risk_at_90'], explicit)
        self.assertEqual(weighted['accepted_count'], 9)
        self.assertEqual(weighted['accepted_errors'], 2)

    def test_offline_tie_break_uses_original_id(self):
        errors = [0] * 9 + [1]
        ids = list(range(9)) + [-1]
        result = independent_budget(errors, [False] * 10, [.5] * 10, ids)
        self.assertEqual(result['accepted_errors'], 1)
        self.assertEqual(result['selected_counts'][8], 0)

    def test_missing_final_scores_are_allowed_only_for_early_rejects(self):
        result = independent_budget([0] * 10, [True] + [False] * 9, [np.nan] + [.1] * 9)
        self.assertEqual(result['risk_at_90'], 0)
        with self.assertRaises(ValueError):
            independent_budget([0] * 10, [False] * 10, [np.nan] + [.1] * 9)

    def test_unreachable_bootstrap_draws_prevent_support(self):
        errors = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        record = {'ids': np.arange(10), 'targets': np.zeros(10, int),
                  'y_error': errors, 'early_rejected': np.zeros(10, bool), 'final_error_score': np.arange(10.)}
        candidate = {**record, 'early_rejected': errors.astype(bool)}
        summary, draws = paired_bootstrap([candidate, candidate], [record, record], draws=50, seed=3)
        self.assertGreater(summary['unreachable_draws'], 0)
        self.assertFalse(summary['supports_quality_improvement'])
        self.assertEqual(draws.shape, (50, 3))

    def test_null_interval_reports_all_undefined_draws(self):
        self.assertEqual(interval_with_count([np.nan, np.nan]),
                         {'ci95': None, 'valid_draws': 0, 'undefined_draws': 2})

    def test_gate_requires_both_average_gain_and_four_improved_folds(self):
        def folds(risks):
            return [{view: {'risk_at_90': risk} for view in ('clean', 'augmented')} for risk in risks]
        reference = folds([.1] * 5)
        concentrated = independent_gate(folds([.08, .1, .1, .1, .1]), reference)
        distributed = independent_gate(folds([.0975] * 4 + [.1]), reference)
        self.assertFalse(concentrated['passed'])
        self.assertTrue(distributed['passed'])
        self.assertEqual(distributed['folds_improved'], 4)

    def test_weighted_ece_and_brier_match_explicit_copies(self):
        errors, probability, counts = np.array([0, 1, 1]), np.array([0., 2/15, 1.]), [3, 2, 1]
        rows = np.repeat(np.arange(3), counts)
        weighted = independent_calibration(errors, probability, counts)
        explicit = independent_calibration(errors[rows], probability[rows])
        self.assertEqual(weighted, explicit)

    def test_random_weighted_reject_budgets_match_explicit_sorting(self):
        rng = np.random.default_rng(91)
        for _ in range(100):
            errors = rng.integers(0, 2, 17)
            rejected = rng.random(17) < .1
            scores = rng.integers(0, 5, 17) / 5
            ids = rng.permutation(17)
            counts = rng.multinomial(17, np.full(17, 1 / 17))
            weighted = independent_budget(errors, rejected, scores, ids, counts)
            self.assertEqual(weighted['risk_at_90'], explicit_risk90(errors, rejected, scores, ids, counts))
            if weighted['risk_at_90'] is not None:
                self.assertFalse(np.any(weighted['selected_counts'][rejected]))
                self.assertEqual(weighted['selected_counts'].sum(), 16)

    def test_equal_integer_error_totals_are_not_an_improved_fold(self):
        def pair(clean, augmented):
            return {view: {'risk_at_90': errors / 540, 'accepted90_errors': errors, 'accepted90_count': 540}
                    for view, errors in [('clean', clean), ('augmented', augmented)]}
        candidate = [pair(14, 58)] * 5
        reference = [pair(8, 64)] * 5
        result = independent_gate(candidate, reference)
        self.assertEqual(result['folds_improved'], 0)
        self.assertEqual(result['mean_M_gain'], 0)

    def test_policy_quota_keeps_entire_boundary_tie(self):
        scores = [.9, .9, .8, .8, .8, .2, .1, .1, .1, .1]
        cutoff = independent_reject_cutoff(scores, .3)
        self.assertGreater(cutoff, .8)
        self.assertEqual(sum(value >= cutoff for value in scores), 2)
        self.assertIsNone(independent_reject_cutoff(scores, 0))

    def test_policy_shared_early_cutoff_and_rho_zero_baseline(self):
        ids = np.arange(100)
        early = np.stack([np.linspace(0, .5, 100), np.linspace(0, 1, 100)])
        final = np.stack([np.linspace(0, 1, 100)] * 2)
        y = np.stack([ids > 80] * 2)
        result, records = independent_policy_candidate(ids, y, early, final, .08)
        self.assertEqual(result['clean']['early_count'], 0)
        self.assertEqual(result['augmented']['early_count'], 8)
        baseline, base_records = independent_policy_candidate(ids, y, early, final, 0)
        self.assertEqual(baseline['clean']['fixed']['accepted'], 90)
        self.assertTrue(all(not record['early_rejected'].any() for record in base_records))


if __name__ == '__main__':
    unittest.main()
