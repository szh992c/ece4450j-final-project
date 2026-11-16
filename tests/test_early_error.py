import unittest
import pickle
import warnings
from unittest.mock import patch

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

from src import early_error


class EarlyErrorTests(unittest.TestCase):
    def test_layer3_features_have_independent_summary_values_and_no_final_inputs(self):
        logits = np.array([[0., 0.], [np.log(3), 0.]])
        summary = early_error.summary_features(logits)
        np.testing.assert_allclose(summary, [[.5, np.log(2), 0.],
            [.75, -.75 * np.log(.75) - .25 * np.log(.25), np.log(3)]])
        pooled = np.arange(512, dtype=np.float32).reshape(2, 256)
        combined = early_error.early_features(pooled, logits)
        self.assertEqual(combined.shape, (2, 259))
        self.assertEqual(combined.dtype, np.float64)
        np.testing.assert_array_equal(combined[:, :256], pooled)
        np.testing.assert_array_equal(combined[:, 256:], summary)
        self.assertEqual(early_error.summary_features(np.empty((0, 10))).shape, (0, 3))
        self.assertEqual(early_error.early_features(np.empty((0, 256)), np.empty((0, 10))).shape, (0, 259))
        with self.assertRaises(ValueError):
            early_error.early_features(np.zeros((2, 512)), logits)

    def test_weighted_fit_is_train_only_serializable_and_returns_error_probability(self):
        x = np.array([[-3., 2., 1.], [-2., 2., 1.], [2., 2., 1.], [3., 2., 1.]])
        y = np.array([0, 0, 1, 1])
        weights = np.array([3., 1., 1., 1.])
        bundle = early_error.fit_detector(x, y, weights)
        self.assertEqual(bundle['target'], 'final_error')
        np.testing.assert_allclose(bundle['scaler'].mean_, [-1., 2., 1.])
        score = early_error.predict_error(bundle, x)
        self.assertLess(score[0], .5)
        self.assertGreater(score[-1], .5)
        replicated = early_error.fit_detector(np.repeat(x, weights.astype(int), axis=0),
            np.repeat(y, weights.astype(int)), np.ones(6))
        np.testing.assert_allclose(score, early_error.predict_error(replicated, x), atol=1e-10)
        restored = pickle.loads(pickle.dumps(bundle))
        np.testing.assert_array_equal(score, early_error.predict_error(restored, x))
        self.assertEqual(early_error.predict_error(bundle, np.empty((0, 3))).shape, (0,))
        early_error.predict_error(bundle, np.full((2, 3), 10000.))
        np.testing.assert_allclose(bundle['scaler'].mean_, [-1., 2., 1.])
        with self.assertRaises(ValueError):
            early_error.fit_detector(x, np.zeros(4), weights)
        with self.assertRaises(ValueError):
            early_error.fit_detector(x, [0, 0, 1, 2], weights)

    def test_shared_inclusive_rejection_cutoff_preserves_whole_ties_and_budget(self):
        clean = np.array([.9, .8, .8, .2, .1])
        perturbed = np.array([1., .95, .3, .2, .1])
        cutoff = early_error.reject_cutoff(clean, .4)
        self.assertEqual(int((clean >= cutoff).sum()), 1)
        self.assertGreater(cutoff, .8)
        shared = early_error.shared_reject_cutoff(clean, perturbed, .4)
        self.assertEqual(shared, .95)
        self.assertLessEqual(int((clean >= shared).sum()), 2)
        self.assertLessEqual(int((perturbed >= shared).sum()), 2)
        self.assertIsNone(early_error.shared_reject_cutoff(clean, perturbed, 0))
        self.assertGreater(early_error.reject_cutoff(np.ones(5), .4), 1.)
        with self.assertRaises(ValueError):
            early_error.reject_cutoff([], .1)

    def test_offline_budget_keeps_early_rejections_and_uses_id_order_for_ties_and_copies(self):
        ids = np.array([30, 10, 20, 40, 50])
        scores = np.array([.2, .2, .1, .9, np.nan])
        rejected = np.array([False, False, False, False, True])
        y_error = np.array([True, False, False, True, True])
        mask = early_error.budget_acceptance(ids, scores, rejected, coverage=.6)
        np.testing.assert_array_equal(mask, [True, True, True, False, False])
        self.assertAlmostEqual(early_error.risk90(ids, scores, y_error, rejected, coverage=.6), 1/3)
        copies = np.array([2, 3, 1, 0, 1])
        selected = early_error.budget_acceptance(ids, scores, rejected, counts=copies, coverage=.6)
        np.testing.assert_array_equal(selected, [1, 3, 1, 0, 0])
        self.assertAlmostEqual(early_error.risk90(ids, scores, y_error, rejected,
                                                counts=copies, coverage=.6), .2)
        self.assertIsNone(early_error.budget_acceptance(ids, scores, rejected))
        self.assertIsNone(early_error.risk90(ids, scores, y_error, rejected))
        self.assertIsNone(early_error.budget_acceptance(np.arange(4), np.arange(4),
                                                       [True, False, False, False]))
        with self.assertRaises(ValueError):
            early_error.budget_acceptance(ids, [np.nan] * 5, rejected)
        with self.assertRaises(ValueError):
            early_error.budget_acceptance(ids, scores, rejected, counts=[1.5] * 5)

    def test_metrics_use_final_error_as_positive_class_and_report_undefined_values(self):
        ranking = early_error.error_metrics([0, 1, 0], [.1, .9, 1.])
        self.assertEqual(ranking['error_average_precision'], .5)
        self.assertEqual(ranking['error_auroc'], .5)
        self.assertAlmostEqual(ranking['binary_brier'], 1.02/3)
        self.assertAlmostEqual(ranking['ece_15_equal_width'], .4)
        self.assertEqual(sum(ranking['bucket_counts']), 3)
        constant = early_error.error_metrics([0, 1, 0], [.25] * 3)
        self.assertAlmostEqual(constant['error_average_precision'], 1/3)
        single_class = early_error.error_metrics([0, 0], [.1, .2])
        self.assertIsNone(single_class['error_average_precision'])
        self.assertIsNone(single_class['error_auroc'])
        self.assertEqual(single_class['undefined_reason'], 'single_class')
        self.assertIsNone(early_error.error_metrics([], [])['binary_brier'])
        acceptance = early_error.acceptance_metrics([1, 1, 0, 0], [0, 1, 0, 1])
        self.assertEqual(acceptance['accepted_errors'], 1)
        self.assertEqual(acceptance['rejected_correct'], 1)
        self.assertEqual(acceptance['error_detection_precision'], .5)
        self.assertEqual(acceptance['error_detection_recall'], .5)
        self.assertEqual(acceptance['error_detection_f1'], .5)
        self.assertEqual(acceptance['risk'], .5)
        self.assertEqual(acceptance['leaked_errors_per_1000'], 250.)
        self.assertIsNone(early_error.acceptance_metrics([0, 1], [1, 1])['error_detection_precision'])

    def test_mlp_training_is_reproducible_isolates_rng_and_exposes_each_epoch(self):
        x = np.zeros((8, 259))
        x[:4, 0], x[4:, 0] = -2., 2.
        y = np.array([0] * 4 + [1] * 4)
        torch.manual_seed(123)
        original_state = torch.random.get_rng_state().clone()
        callbacks = []
        bundle = early_error.fit_detector(x, y, np.full(8, .5), family='D3', epochs=2,
            epoch_callback=lambda epoch, current: callbacks.append((epoch,
                early_error.predict_error(current, x).copy())))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), original_state))
        self.assertEqual([item[0] for item in callbacks], [1, 2])
        again = early_error.fit_detector(x, y, np.full(8, .5), family='D3', epochs=2)
        np.testing.assert_array_equal(early_error.predict_error(bundle, x),
                                      early_error.predict_error(again, x))
        np.testing.assert_array_equal(callbacks[-1][1], early_error.predict_error(bundle, x))
        restored = pickle.loads(pickle.dumps(bundle))
        np.testing.assert_array_equal(early_error.predict_error(bundle, x),
                                      early_error.predict_error(restored, x))
        self.assertEqual(bundle['epochs'], 2)
        with self.assertRaises(ValueError):
            early_error.fit_detector(x, y, np.ones(8), family='D3', epochs=101)

    def test_mlp_curve_uses_only_inner_validation_for_epoch_selection(self):
        x = np.zeros((8, 259))
        x[:4, 0], x[4:, 0] = -2., 2.
        y = np.array([0] * 4 + [1] * 4)
        validation_x = np.stack((x, x))
        validation_y = np.stack((y, y))
        baseline = np.stack((y.astype(float), y.astype(float)))
        curve = early_error.train_mlp_curve(x, y, np.full(8, .5), validation_x,
            validation_y, np.arange(8), baseline, max_epochs=2)
        self.assertEqual(len(curve['curve']), 2)
        self.assertEqual(curve['curve'][0]['epoch'], 1)
        self.assertEqual(len(curve['curve'][1]['validation']), 2)
        expected = early_error.fit_detector(x, y, np.full(8, .5), family='D3', epochs=2)
        np.testing.assert_array_equal(early_error.predict_error(curve['final_bundle'], x),
                                      early_error.predict_error(expected, x))
        if curve['selected_epoch'] is not None:
            self.assertEqual(curve['selected_bundle']['epochs'], curve['selected_epoch'])
            self.assertLessEqual(curve['selected_clean_delta'], .001)

    def test_nonconverged_lr_is_a_failed_fit(self):
        x = np.array([[-1., 0., 1.], [1., 0., 1.]])

        def nonconverged(*args, **kwargs):
            warnings.warn('Iteration budget reached.', ConvergenceWarning)

        with patch('sklearn.linear_model.LogisticRegression.fit', side_effect=nonconverged):
            with self.assertRaisesRegex(RuntimeError, 'did not converge'):
                early_error.fit_detector(x, [0, 1], [.5, .5])

    def test_bootstrap_budget_matches_explicit_copy_selection(self):
        rng = np.random.default_rng(71)
        for size in range(1, 9):
            ids = rng.permutation(np.arange(size)) + 100
            for _ in range(5):
                scores = rng.integers(0, 4, size=size) / 4
                rejected = rng.integers(0, 2, size=size).astype(bool)
                counts = rng.integers(0, 4, size=size)
                errors = rng.integers(0, 2, size=size)
                total = int(counts.sum())
                required = int(np.ceil(.9 * total))
                survivors = sorted((float(scores[row]), int(ids[row]), row)
                    for row in range(size) if not rejected[row] for _ in range(counts[row]))
                actual = early_error.budget_acceptance(ids, scores, rejected, counts=counts)
                if not total or len(survivors) < required:
                    self.assertIsNone(actual)
                    self.assertIsNone(early_error.risk90(ids, scores, errors, rejected, counts=counts))
                else:
                    expected = np.zeros(size, dtype=int)
                    for _, _, row in survivors[:required]:
                        expected[row] += 1
                    np.testing.assert_array_equal(actual, expected)
                    risk = sum(int(errors[row]) for _, _, row in survivors[:required]) / required
                    self.assertEqual(early_error.risk90(ids, scores, errors, rejected, counts=counts), risk)


if __name__ == '__main__':
    unittest.main()
