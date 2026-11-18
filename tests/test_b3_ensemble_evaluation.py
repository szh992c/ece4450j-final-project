import unittest

import numpy as np

from scripts.evaluate_b3_ensemble import METHODS, assemble, evaluate_probabilities, independent_label_bootstrap


class EnsembleEvaluationTests(unittest.TestCase):
    def test_metrics_use_ensemble_prediction_instead_of_teacher_error(self):
        targets = np.array([1, 0, 1, 0])
        teacher = np.array([[10., 0.], [10., 0.], [10., 0.], [10., 0.]])
        newer = np.array([[0., 2.], [0., 2.], [0., 2.], [0., 2.]])
        old = {'logits': teacher, 'targets': targets, 'original_image_id': np.arange(4),
               'score_names': np.array(METHODS[:-1]), 'error_scores': np.tile(np.arange(4)[:, None]/10, (1, 4))}
        records, metrics = assemble(old, [newer, newer], {m: .5 for m in METHODS})
        np.testing.assert_array_equal(records['correct_by_method'][:, 0], [0, 1, 0, 1])
        np.testing.assert_array_equal(records['correct_by_method'][:, -1], [1, 0, 1, 0])
        self.assertEqual(metrics['MSP']['accuracy'], .5)
        self.assertEqual(metrics['Ensemble-MSP']['accuracy'], .5)

    def test_bootstrap_keeps_pairing_but_resamples_method_specific_labels(self):
        target = np.array([0, 0, 1, 1])
        correctness = np.array([[0, 0, 0, 0, 1], [1, 1, 1, 1, 0],
                                [0, 0, 0, 0, 1], [1, 1, 1, 1, 0]], dtype=np.uint8)
        item = {'original_image_id': np.arange(4), 'targets': target,
                'correct_by_method': correctness, 'error_scores': np.tile(np.arange(4)[:, None]/4, (1, 5))}
        # Exact bootstrap may contain one correctness class for very small data.
        # A balanced pair plus constant labels below tests the rejection boundary.
        bad = {**item, 'correct_by_method': np.ones((4, 5), dtype=np.uint8)}
        with self.assertRaises(ValueError):
            independent_label_bootstrap({'one': bad}, repeats=3)
        repeated = {k: np.tile(v, (20, 1)) if v.ndim == 2 else np.tile(v, 20) for k, v in item.items()}
        repeated['original_image_id'] = np.arange(80)
        draws, accuracy = independent_label_bootstrap({'one': repeated, 'two': repeated}, repeats=10)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        np.testing.assert_allclose(accuracy[:, :, 0] + accuracy[:, :, -1], 1)
        self.assertTrue(np.any(draws[:, :, 0] != draws[:, :, -1]))

    def test_frozen_threshold_keeps_actual_coverage_distinct_from_rc_point(self):
        probabilities = np.array([[.8, .2], [.6, .4], [.4, .6], [.9, .1]])
        score = 1-probabilities.max(1)
        values, _, _ = evaluate_probabilities(probabilities, np.array([0, 1, 1, 0]), score, .25, probabilities.max(1))
        self.assertEqual(values['frozen_accepted'], 2)
        self.assertEqual(values['frozen_coverage'], .5)
        self.assertEqual(values['frozen_risk'], 0)


if __name__ == '__main__':
    unittest.main()
