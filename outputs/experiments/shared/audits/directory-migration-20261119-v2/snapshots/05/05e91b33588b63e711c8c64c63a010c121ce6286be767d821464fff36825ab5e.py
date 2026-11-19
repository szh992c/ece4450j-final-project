import unittest

import numpy as np

from scripts.confirm_early_exit_metrics import acceptance_metrics, calibration, quality_metrics, reachable_curve, ranking_metrics
from scripts.audit_early_exit_metrics import independent_ranking, interval_with_count, paired_bootstrap, verify_record


class MetricConfirmationTests(unittest.TestCase):
    def test_rejection_positive_means_error_detected(self):
        result = acceptance_metrics([True, True, False, False], [False, True, False, True])
        self.assertEqual(result['accepted_errors'], 1)
        self.assertEqual(result['rejected_correct'], 1)
        self.assertEqual(result['error_detection_precision'], .5)
        self.assertEqual(result['error_detection_recall'], .5)
        self.assertEqual(result['error_detection_f1'], .5)
        self.assertEqual(result['risk'], .5)
        self.assertEqual(result['leaked_errors_per_1000'], 250)

    def test_no_reject_precision_is_undefined(self):
        result = acceptance_metrics([True, False], [True, True])
        self.assertIsNone(result['error_detection_precision'])
        self.assertEqual(result['error_detection_recall'], 0)
        self.assertEqual(result['error_detection_f1'], 0)

    def test_no_accept_risk_is_undefined(self):
        result = acceptance_metrics([True, False], [False, False])
        self.assertIsNone(result['risk'])
        self.assertEqual(result['correct_rejection_rate'], 1)

    def test_early_errors_cannot_be_unaccepted_by_ranking(self):
        record = {'ids': np.array([10, 20, 30, 40]), 'targets': np.zeros(4, int),
                  'prediction': np.array([1, 0, 1, 0]), 'early': np.array([True, False, False, True]),
                  'final_score': np.array([np.nan, .1, .8, np.nan])}
        coverage, risk = reachable_curve(record)
        np.testing.assert_allclose(coverage, [.5, .75, 1])
        np.testing.assert_allclose(risk, [.5, 1/3, .5])
        metric = ranking_metrics(record)
        self.assertEqual(metric['scope'], 'survivors_only')
        self.assertEqual(metric['samples'], 2)
        self.assertEqual(metric['error_auroc'], 1)

    def test_risk_curve_uses_expected_order_inside_score_ties(self):
        record = {'ids': np.array([20, 10]), 'targets': np.zeros(2, int),
                  'prediction': np.array([1, 0]), 'early': np.zeros(2, bool),
                  'final_score': np.array([.5, .5])}
        _, risk = reachable_curve(record)
        np.testing.assert_allclose(risk, [.5, .5])
        self.assertEqual(ranking_metrics(record)['error_auroc'], .5)
        self.assertEqual(risk.mean(), .5)

    def test_calibration_uses_correctness_and_includes_probability_one(self):
        result = calibration(np.array([.1, .9, 1.]), np.array([0, 1, 0]))
        self.assertAlmostEqual(result['binary_brier'], 1.02/3)
        self.assertAlmostEqual(result['ece_15_equal_width'], .4)
        self.assertEqual(sum(result['bucket_counts']), 3)

    def test_independent_ranking_respects_ties(self):
        auc, ap = independent_ranking(np.array([False, True]), np.array([.5, .5]))
        self.assertEqual(auc, .5)
        self.assertEqual(ap, .5)

    def test_undefined_bootstrap_intervals_report_counts(self):
        self.assertEqual(interval_with_count([np.nan, np.nan]),
                         {'ci95': None, 'valid_draws': 0, 'undefined_draws': 2})
        result = interval_with_count([np.nan, 1., 1.])
        self.assertEqual(result['ci95'], [1., 1.])
        self.assertEqual(result['undefined_draws'], 1)

    def test_bootstrap_all_early_and_no_errors_keeps_null_metrics(self):
        record = {'ids': np.arange(4), 'targets': np.zeros(4, int), 'prediction': np.zeros(4, int),
                  'early': np.ones(4, bool), 'accepted': np.ones(4, bool), 'final_score': np.full(4, np.nan)}
        records = {name: [record, record] for name in ('F-A', 'RM-Clean', 'E-A-seed42')}
        summary, _ = paired_bootstrap(records, draws=3)
        self.assertIsNone(summary['risk90']['E-A-seed42-minus-F-A']['M'])
        self.assertIsNone(summary['fixed_threshold_ci95']['E-A-seed42']['clean']['precision'])
        self.assertEqual(summary['validity']['risk90']['E-A-seed42-minus-F-A']['M']['undefined_draws'], 3)

    def test_audit_respects_strict_90_budget_for_small_samples(self):
        record = {'ids': np.arange(4), 'targets': np.zeros(4, int), 'prediction': np.zeros(4, int),
                  'logits': np.zeros((4, 10)), 'early': np.ones(4, bool),
                  'accepted': np.ones(4, bool), 'final_score': np.full(4, np.nan)}
        metrics, _ = quality_metrics(record, common_lower=1.)
        self.assertIsNone(metrics['at_90'])
        verify_record(record, metrics, common_lower=1.)


if __name__ == '__main__':
    unittest.main()
