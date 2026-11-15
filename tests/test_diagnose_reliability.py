import json
import unittest
import warnings

import numpy as np

from scripts.diagnose_reliability import aligned_views, slice_rows, stratified_subset, transition_counts
from src.augmented_model import fit_augmented_models
from src.experiment_utils import freeze_thresholds, score_records
from src.reliability_features import make_reliability_features
from src.reliability_model import fit_clean_models


class DiagnosticTests(unittest.TestCase):
    def test_subsamples_preserve_original_pairs_and_class_balance(self):
        labels = np.tile(np.arange(10), 12)
        first = stratified_subset(labels, 40, 7)
        np.testing.assert_array_equal(first, stratified_subset(labels, 40, 7))
        self.assertEqual(len(np.unique(first)), 40)
        self.assertTrue(set(first).issubset(stratified_subset(labels, 80, 7)))
        np.testing.assert_array_equal(np.bincount(labels[first]), np.full(10, 4))
        with self.assertRaises(ValueError):
            stratified_subset(labels, 41, 7)

    def test_different_order_or_labels_cannot_be_treated_as_paired_views(self):
        clean = {'original_image_id': np.arange(4), 'targets': np.array([0, 1, 0, 1])}
        aligned_views(clean, clean)
        for key in clean:
            changed = dict(clean, **{key: clean[key][::-1]})
            with self.assertRaises(ValueError):
                aligned_views(clean, changed)

    def test_error_transitions_count_new_errors_and_recoveries_separately(self):
        result = transition_counts(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        self.assertEqual(result, {'both_correct': 1, 'new_errors': 1,
                                  'recovered_errors': 1, 'both_wrong': 1})

    def test_constant_valid_features_are_reported_as_undefined_without_crashing(self):
        logits = np.tile(np.arange(10, dtype=np.float32), (4, 1))
        pooled = np.ones((4, 512), dtype=np.float32)
        y = np.array([1, 0, 1, 0], dtype=np.uint8)
        records = {'original_image_id': np.arange(4), 'targets': np.array([9, 0, 9, 0]),
                   'logits': logits, 'pooled_features': pooled, 'correct': y,
                   'features': make_reliability_features(logits, pooled)}
        bundle = fit_augmented_models(fit_clean_models(records['features'], y), records, records)
        scores, _, _ = score_records(bundle, records)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            summary, _, _, _ = slice_rows('constant', records, records, np.ones(4, dtype=bool),
                                          bundle, freeze_thresholds(scores, y))
        self.assertIsNone(summary['msp_entropy_spearman'])
        self.assertEqual(summary['undefined_correlations']['msp_entropy_spearman'], 'Constant input.')
        json.dumps(summary, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
