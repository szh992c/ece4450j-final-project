import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from src.reliability_model import fit_clean_models, predict_reliability


class ReliabilityModelTests(unittest.TestCase):
    def test_scaler_uses_training_only_and_ablation_ignores_norm(self):
        x = np.column_stack([np.full(6, 0.5), np.full(6, 0.69), np.zeros(6), np.arange(1., 7.)])
        y = np.array([0, 0, 0, 1, 1, 1])
        bundle = fit_clean_models(x, y)
        np.testing.assert_allclose(bundle['scaler'].mean_, [0.5, 0.69, 0, 3.5])
        self.assertEqual(bundle['scaler'].n_samples_seen_, 6)
        before = bundle['scaler'].mean_.copy()
        result = predict_reliability(bundle, x)
        self.assertLess(result['RM-Clean'][0], 0.5)
        self.assertGreater(result['RM-Clean'][-1], 0.5)
        np.testing.assert_allclose(result['RM-NoNorm'], 0.5)
        changed = x.copy()
        changed[:, 3] += 1000
        np.testing.assert_array_equal(predict_reliability(bundle, changed)['RM-NoNorm'], result['RM-NoNorm'])
        np.testing.assert_array_equal(bundle['scaler'].mean_, before)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'models.joblib'
            joblib.dump(bundle, path)
            restored = predict_reliability(joblib.load(path), x)
            for name in result:
                np.testing.assert_array_equal(restored[name], result[name])

    def test_single_class_and_nonfinite_training_data_are_rejected(self):
        with self.assertRaises(ValueError):
            fit_clean_models(np.ones((6, 4)), np.ones(6))
        with self.assertRaises(ValueError):
            fit_clean_models(np.full((6, 4), np.nan), np.array([0, 0, 0, 1, 1, 1]))


if __name__ == '__main__':
    unittest.main()
