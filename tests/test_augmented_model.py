import unittest

import numpy as np

from src.augmented_model import fit_augmented_models
from src.reliability_model import fit_clean_models, predict_reliability


class AugmentedModelTests(unittest.TestCase):
    def test_duplicate_clean_data_with_half_weights_preserves_objective_and_scaler(self):
        x = np.column_stack([np.linspace(.2, .9, 8), np.linspace(1.2, .1, 8), np.arange(8.), np.arange(8.) + 3])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        logits = np.column_stack([y, 1 - y]).astype(float)
        data = {'original_image_id': np.arange(8), 'targets': np.zeros(8, dtype=int),
                'correct': y, 'logits': logits, 'features': x}
        clean = fit_clean_models(x, y)
        augmented = fit_augmented_models(clean, data, data)
        self.assertEqual(augmented['augmented_training']['weight_sum'], 8)
        self.assertEqual(augmented['augmented_training']['per_record_weight'], .5)
        self.assertEqual(augmented['scaler'].n_samples_seen_, 8)
        np.testing.assert_array_equal(clean['scaler'].mean_, augmented['scaler'].mean_)
        before, after = predict_reliability(clean, x), predict_reliability(augmented, x)
        np.testing.assert_array_equal(before['RM-Clean'], after['RM-Clean'])
        np.testing.assert_allclose(before['RM-Clean'], after['RM-Augmented'], atol=1e-7)
        self.assertNotIn('RM-Augmented', clean['models'])

    def test_augmented_correctness_must_be_recomputed(self):
        x = np.column_stack([np.linspace(.2, .9, 8), np.linspace(1.2, .1, 8), np.arange(8.), np.arange(8.) + 3])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        data = {'original_image_id': np.arange(8), 'targets': np.zeros(8, dtype=int),
                'correct': y, 'logits': np.column_stack([y, 1 - y]).astype(float), 'features': x}
        altered = dict(data, logits=data['logits'][:, ::-1].copy())
        with self.assertRaisesRegex(ValueError, 'correctness'):
            fit_augmented_models(fit_clean_models(x, y), data, altered)


if __name__ == '__main__':
    unittest.main()
