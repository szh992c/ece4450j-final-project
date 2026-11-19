import unittest

import numpy as np

from src.baselines import baseline_error_scores, risk_coverage_curve, score_metrics


class BaselineScoreTests(unittest.TestCase):
    def test_known_probabilities_and_logit_shift(self):
        logits = np.log([[0.8, 0.2], [0.5, 0.5]])
        expected = {
            'MSP': [0.2, 0.5],
            'Margin': [-1.3862943611198906, 0.0],
            'DOCTOR': [8 / 17, 1.0],
            'Entropy': [0.5004024235381879, 0.6931471805599453],
        }
        for actual in (baseline_error_scores(logits), baseline_error_scores(logits + 1000)):
            self.assertEqual(set(actual), set(expected))
            for name, values in expected.items():
                np.testing.assert_allclose(actual[name], values, atol=1e-12)


class RiskCoverageTests(unittest.TestCase):
    def test_ties_average_possible_orders_without_using_labels_to_break_ties(self):
        scores = np.array([0.0, 0.5, 0.5, 1.0])
        coverage, risk = risk_coverage_curve([1, 0, 1, 0], scores)
        np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(risk, [0.0, 0.25, 1 / 3, 0.5])
        _, permuted_risk = risk_coverage_curve([1, 1, 0, 0], scores)
        np.testing.assert_array_equal(risk, permuted_risk)
        _, constant_risk = risk_coverage_curve([1, 0, 1, 0], [0.5] * 4)
        np.testing.assert_allclose(constant_risk, [0.5] * 4)

    def test_auroc_direction_discrete_aurc_and_undefined_auroc(self):
        tied = score_metrics([1, 0, 1, 0], [0, 0.5, 0.5, 1])
        self.assertAlmostEqual(tied['error_auroc'], 0.875)
        self.assertAlmostEqual(tied['aurc'], 13 / 48)
        self.assertEqual(tied['tied_samples'], 2)
        perfect = score_metrics([1, 1, 0, 0], [0, 1, 2, 3])
        self.assertEqual(perfect['error_auroc'], 1.0)
        self.assertAlmostEqual(perfect['aurc'], 5 / 24)
        reversed_scores = score_metrics([1, 1, 0, 0], [3, 2, 1, 0])
        self.assertEqual(reversed_scores['error_auroc'], 0.0)
        no_errors = score_metrics([1, 1], [0, 1])
        self.assertIsNone(no_errors['error_auroc'])
        self.assertTrue(no_errors['auroc_undefined_reason'])
        self.assertEqual(no_errors['aurc'], 0.0)


if __name__ == '__main__':
    unittest.main()
