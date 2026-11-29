import unittest

import numpy as np

from src.b3_metrics import b3_answer_metrics
from scripts.report_b3_metrics import aggregate_rows, audit_b3_metrics, metric_rows


class B3MetricsTests(unittest.TestCase):
    def test_calibration_uses_class_confidence_and_high_threshold_is_inclusive(self):
        confidence = np.array([.99, 1., .6, .6])
        probability = np.zeros((4, 10))
        probability[:, 0] = confidence
        probability[:, 1] = 1. - confidence
        targets = np.array([1, 0, 1, 0])
        scores = np.array([1., 0., 1., 0.])
        metrics, arrays = b3_answer_metrics(np.arange(4), targets,
                                           np.stack((probability, probability)), np.stack((scores, scores)))
        row = metrics['clean']
        self.assertEqual(row['accuracy'], .5)
        self.assertEqual(row['error_auroc'], 1.)
        self.assertAlmostEqual(row['ece_15_bins'], .2975)
        self.assertEqual(row['high_confidence']['predictions'], 2)
        self.assertEqual(row['high_confidence']['errors'], 1)
        np.testing.assert_array_equal(arrays['risk_curves'][0], [0., 0., 1. / 3., .5])

    def test_changed_final_answers_update_errors_and_undefined_auroc(self):
        ids = np.arange(20)
        labels = ids % 10
        probability = np.stack((np.eye(10)[labels], np.eye(10)[(labels + 1) % 10]))
        metrics, arrays = b3_answer_metrics(ids, labels, probability, np.zeros((2, 20)))
        self.assertEqual(metrics['clean']['accuracy'], 1.)
        self.assertEqual(metrics['augmented']['accuracy'], 0.)
        self.assertIsNone(metrics['clean']['error_auroc'])
        self.assertIsNone(metrics['augmented']['error_auroc'])
        self.assertEqual(metrics['clean']['ece_15_bins'], 0.)
        self.assertEqual(metrics['augmented']['ece_15_bins'], 1.)
        self.assertEqual(metrics['augmented']['high_confidence']['errors'], 20)
        np.testing.assert_array_equal(arrays['errors'], np.stack((np.zeros(20, bool), np.ones(20, bool))))

    def test_tied_detection_scores_and_probability_bins(self):
        probability = np.zeros((6, 10))
        probability[:, 0] = [1. / 15., 2. / 15., .99, 1., .5, .5]
        probability[:, 1:] = (1. - probability[:, :1]) / 9.
        labels = np.array([0, 0, 1, 0, 1, 0])
        metrics, _ = b3_answer_metrics(np.arange(6), labels,
                                      np.stack((probability, probability)), np.ones((2, 6)))
        self.assertEqual(metrics['clean']['error_auroc'], .5)
        expected = (abs(0. - (14. / 15. / 9.)) + abs(1. - 2. / 15.)
                    + 2. * abs(.5 - .995)) / 6.
        self.assertAlmostEqual(metrics['clean']['ece_15_bins'], expected)

    def test_report_audit_and_integer_seed_event_aggregation(self):
        ids = np.arange(20)
        labels = ids % 10
        probability = np.full((2, 20, 10), .001)
        probability[:, np.arange(20), labels] = .991
        probability[:, 3, labels[3]] = .001
        probability[:, 3, (labels[3] + 1) % 10] = .991
        scores = 1. - probability.max(-1)
        original, saved = b3_answer_metrics(ids, labels, probability, scores)
        audited, _ = audit_b3_metrics(ids, labels, probability, scores, saved, original)
        rows = metric_rows('round17', 'validation', 142, 'sure', audited)
        rows.extend(metric_rows('round17', 'validation', 242, 'sure', audited))
        means = aggregate_rows(rows)
        self.assertEqual(len(means), 2)
        self.assertEqual(means[0]['prediction_events'], 40)
        self.assertEqual(means[0]['high_confidence_errors'], 2)
        self.assertIsInstance(means[0]['high_confidence_errors'], int)
        self.assertEqual(means[0]['high_confidence_predictions'], 40)
        altered = {**saved, 'errors': np.zeros_like(saved['errors'])}
        with self.assertRaises(AssertionError):
            audit_b3_metrics(ids, labels, probability, scores, altered, original)


if __name__ == '__main__':
    unittest.main()
