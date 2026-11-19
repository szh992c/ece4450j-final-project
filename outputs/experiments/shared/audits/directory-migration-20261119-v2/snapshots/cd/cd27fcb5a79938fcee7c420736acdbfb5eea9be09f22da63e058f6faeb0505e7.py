import json
import unittest

import numpy as np

from src.rm_evaluation import calibration_ece, feature_diagnostics, paired_bootstrap, weighted_metrics


class EvaluationTests(unittest.TestCase):
    def test_diagnostics_represent_constant_and_redundant_features_without_nan(self):
        x = np.column_stack([np.full(6, 0.5), np.full(6, 0.69), np.zeros(6), np.arange(1., 7.)])
        z = x - x.mean(axis=0)
        z[:, :3] = 0
        result = feature_diagnostics(x, z, ['a', 'b', 'c', 'd'])
        self.assertEqual(result['constant_features'], ['a', 'b', 'c'])
        self.assertEqual(result['standardized_rank'], 1)
        self.assertIsNone(result['standardized_condition_number'])
        self.assertIsNone(result['spearman_correlation'][0][0])
        self.assertAlmostEqual(result['spearman_correlation'][3][3], 1)
        json.dumps(result, allow_nan=False)
        redundant = np.tile(np.arange(6.)[:, None], (1, 4))
        result = feature_diagnostics(redundant, redundant - redundant.mean(axis=0), ['a', 'b', 'c', 'd'])
        self.assertEqual(result['constant_features'], [])
        self.assertEqual(result['standardized_rank'], 1)
        self.assertIsNone(result['standardized_condition_number'])
        json.dumps(result, allow_nan=False)

    def test_ece_includes_zero_one_and_uses_fixed_bins(self):
        self.assertAlmostEqual(calibration_ece([0, 1, 1, 1], [0, 0.5, 1, 1], bins=2), 0.125)
        self.assertAlmostEqual(calibration_ece([0, 1], [0.2, 0.8], bins=2), 0.2)
        with self.assertRaises(ValueError):
            calibration_ece([0, 1], [0.2, 1.1])

    def test_weighted_metrics_handle_mixed_label_ties_and_repeat_samples(self):
        result = weighted_metrics([1, 0, 1, 0], [0, 0.5, 0.5, 1], [[1, 1, 1, 1], [0, 2, 1, 1]])
        np.testing.assert_allclose(result[0], [0.875, 13 / 48, 0.5])
        np.testing.assert_allclose(result[1], [2 / 3, 11 / 16, 0.75])

    def test_bootstrap_is_paired_and_reproducible(self):
        scores = {'a': np.array([0, 0.5, 0.5, 1]), 'b': np.array([0, 0.5, 0.5, 1])}
        args = ([1, 1, 0, 0], scores, [0, 0, 1, 1])
        first, details = paired_bootstrap(*args, repeats=20, seed=7)
        second, _ = paired_bootstrap(*args, repeats=20, seed=7)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:, 0], first[:, 1])
        self.assertEqual(details['valid_replicates'], 20)


if __name__ == '__main__':
    unittest.main()
