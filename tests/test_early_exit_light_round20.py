import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax

from src.early_exit_light import (ExitHead, audit_predictions, evaluate_condition, fit_gates,
                                  gate_inputs, gate_probabilities, paired_intervals, select_early)


class DeterministicExit:
    def __init__(self, logits):
        self.logits = np.asarray(logits)

    def __call__(self, features):
        if self.logits.ndim == 2:
            return torch.from_numpy(self.logits)
        return torch.from_numpy(np.tile(self.logits, (len(features), 1)))


class EarlyExitLightTests(unittest.TestCase):
    def test_exit_head_has_2570_parameters(self):
        self.assertEqual(sum(value.numel() for value in ExitHead().parameters()), 2570)

    def test_select_early_breaks_exact_ties_by_id_hash(self):
        scores = np.array([.8, .8, .9, .1, .8])
        ids = np.array([40, 10, 0, 20, 30])
        early, threshold = select_early(scores, ids, 3)
        self.assertTrue(early[2])
        self.assertEqual(int(early.sum()), 3)
        self.assertEqual(threshold, .8)
        tied = np.flatnonzero(early & (scores == .8))
        self.assertEqual(len(tied), 2)
        keys = np.array([hashlib_key(int(value)) for value in ids[tied]])
        self.assertEqual(list(ids[tied][np.argsort(keys)]), sorted(ids[tied], key=lambda value: hashlib_key(int(value))))

    def test_gate_features_and_probability(self):
        logits = np.array([[2., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                           [0., 1., 2., 0., 0., 0., 0., 0., 0., 0.]])
        features = gate_inputs(logits)
        self.assertEqual(features.shape, (2, 13))
        self.assertAlmostEqual(features[0, 0], softmax(logits, axis=1)[0].max())
        probabilities = softmax(logits, axis=1)[1]
        self.assertAlmostEqual(features[1, 1], probabilities[2] - probabilities[1])
        labels = np.array([True, False])
        x = gate_inputs(logits)
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=1, solver='lbfgs').fit(scaler.transform(x), labels)
        parameters = {'D_mean': scaler.mean_, 'D_scale': scaler.scale_, 'D_coef': model.coef_[0],
                      'D_intercept': model.intercept_[0]}
        probability = gate_probabilities(parameters, logits, 'D')
        from scipy.special import expit
        z = ((x - scaler.mean_) / scaler.scale_ @ model.coef_[0] + model.intercept_[0])
        np.testing.assert_allclose(probability, expit(z), atol=1e-14)

    def test_evaluate_audit_and_bootstrap_share_routes(self):
        count = 20
        targets = np.tile(np.arange(10), 2)
        features = np.zeros((count, 256), dtype=np.float32)
        predictions_b = targets.copy()
        predictions_b[:6] = (targets[:6] + 1) % 10
        predictions_c = targets.copy()
        predictions_c[8:12] = (targets[8:12] + 2) % 10
        final = targets.copy()
        final[12:16] = (targets[12:16] + 3) % 10

        def one_hot(predictions):
            values = np.zeros((count, 10), dtype=np.float64)
            values[np.arange(count), predictions] = 4.
            return values

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'condition-cache.npz'
            np.savez(cache, ids=np.arange(count), targets=targets, exit_features=features,
                     final_logits=one_hot(final))
            output = root / 'condition-predictions.npz'
            def fake_load(path):
                return DeterministicExit(one_hot(predictions_b) if Path(path).name == 'exit-B.pt'
                                         else one_hot(predictions_c))
            with patch('src.early_exit_light.load_exit', fake_load):
                gates, gate_details = fit_gates(cache, (root / 'exit-B.pt', root / 'exit-C.pt'),
                                                root / 'gates.npz')
                self.assertTrue(gate_details['D']['fitted'])
                result = evaluate_condition(cache, (root / 'exit-B.pt', root / 'exit-C.pt'),
                                            gates, {}, output)
            audit_predictions(output, result)
            with np.load(output, allow_pickle=False) as saved:
                self.assertEqual(saved['routes'].shape, (5, count))
                np.testing.assert_array_equal(saved['routes'][0], np.zeros(count, bool))
                self.assertTrue(saved['routes'][1:4].any())
                record = {'targets': saved['targets'], 'errors': saved['errors'], 'scores': 1 - saved['probabilities']}
            intervals = paired_intervals([record, record], draws=20)
            self.assertIn('E-B', intervals)
            self.assertTrue(np.isfinite(intervals['E-B']['risk90']['difference']))


def hashlib_key(value):
    from src.cross_layer_reliability import tie_keys
    return tie_keys(np.array([value]))[0]


if __name__ == '__main__':
    unittest.main()
