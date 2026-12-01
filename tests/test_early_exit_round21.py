import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.early_exit_round21 import (METHODS, audit_quality, evaluate_cache,
                                    exit_answers, route_mask, select_threshold)


class DeterministicExit:
    def __call__(self, features):
        count = len(features)
        logits = np.tile(np.array([4., 3., 0., 0., 0., 0., 0., 0., 0., 0.]), (count, 1))
        logits[:2, 0] = 1.
        logits[:2, 1] = 4.
        return torch.from_numpy(logits)


class EarlyExitRound21Tests(unittest.TestCase):
    def test_exit_scores_use_float64(self):
        values = exit_answers(np.array([[80., 0., 0., 0., 0., 0., 0., 0., 0., 0.]], dtype=np.float32))
        self.assertEqual(values.dtype, np.float64)

    def test_threshold_selects_top_rate_and_boundary(self):
        scores = np.array([.9, .8, .8, .7, .6])
        ids = np.array([10, 20, 30, 40, 50])
        values = select_threshold(scores, ids, .4)
        self.assertEqual(values['target_count'], 2)
        self.assertEqual(values['threshold'], .8)
        self.assertEqual(values['fit_early'], 2)

    def test_route_masks_preserve_answer_and_tie_rule(self):
        msp = np.array([.9, .8, .8, .7])
        ids = np.array([10, 20, 30, 40])
        thresholds = {'C30': {'threshold': .85}, 'C40': {'threshold': .6, 'boundary_key': None}}
        self.assertEqual(route_mask(msp, ids, 'A', thresholds).tolist(), [False] * 4)
        self.assertEqual(route_mask(msp, ids, 'C30', thresholds).tolist(), [True, False, False, False])
        self.assertEqual(route_mask(msp, ids, 'C40', thresholds).tolist(), [True] * 4)

    def test_evaluate_and_audit_three_methods(self):
        targets = np.arange(10)
        features = np.zeros((10, 256), dtype=np.float32)
        final_logits = np.eye(10) * 5.
        thresholds = {'C30': {'threshold': .85}, 'C40': {'threshold': .6, 'boundary_key': None}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'cache.npz'
            np.savez(cache, ids=np.arange(10), targets=targets, exit_features=features,
                     final_logits=final_logits)
            output = root / 'predictions.npz'
            with patch('src.early_exit_round21.load_exit', return_value=DeterministicExit()):
                result = evaluate_cache(cache, root / 'unused.pt', thresholds, output)
                result['thresholds'] = thresholds
                audit_quality(output, result)
            self.assertEqual(result['routes']['C40']['early'], 10)
            self.assertEqual(result['routes']['C30']['early'], 0)
            self.assertEqual(METHODS, ('A', 'C30', 'C40'))


if __name__ == '__main__':
    unittest.main()
