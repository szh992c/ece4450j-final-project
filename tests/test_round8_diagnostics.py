from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.diagnose_early_exit_round8 import condition
from scripts.run_early_exit_round8 import read_json


class Round8DiagnosticsTests(unittest.TestCase):
    def fixture(self, unreachable):
        logits = np.tile(np.array([10., 0., 0., 0., 0., 0., 0., 0., 0., 0.], np.float32), (10, 1))
        base = {'prediction': np.zeros(10, dtype=int), 'logits': logits, 'early': np.zeros(10, bool),
                'accepted': np.ones(10, bool), 'exit': np.full(10, 'final'),
                'gate_probability': np.full(10, .999), 'final_score': np.arange(10, dtype=float)}
        early = {k: v.copy() for k, v in base.items()}
        if unreachable:
            early['early'][:] = True
            early['final_score'][:] = np.nan
        pairs = {'F-A': [base, base], 'F-MSP': [base, base], 'F-Margin': [base, base]}
        for seed in (42, 20261122, 20261123):
            for name in ('E-A', 'E-Margin'):
                pairs[f'{name}-seed{seed}'] = [early, early]
        return pairs

    def test_unreachable_points_preserved_without_interrupting_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = condition(Path(directory), 'used', np.arange(10), np.zeros(10, dtype=int), self.fixture(True))
            self.assertIsNone(summary['metrics']['E-A-seed42']['M'])
            self.assertFalse(summary['comparisons']['E-A-seed42']['point_pass'])

    def test_matching_historical_results_do_not_claim_independent_noninferiority(self):
        with tempfile.TemporaryDirectory() as directory:
            condition(Path(directory), 'used', np.arange(10), np.zeros(10, dtype=int), self.fixture(False))
            report = read_json(Path(directory)/'quality'/'used'/'comparisons.json')
            self.assertTrue(report['E-A-seed42']['numerical_interval_screen_pass'])
            self.assertFalse(report['E-A-seed42']['supports_independent_noninferiority'])


if __name__ == '__main__':
    unittest.main()
