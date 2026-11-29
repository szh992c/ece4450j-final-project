import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.cross_layer_reliability import tie_keys
from src.round17_statistics import analyze, fixed_seed_group_bootstrap
from src.sure_extensions import VARIANTS


class Round17StatisticsTests(unittest.TestCase):
    def test_group_bootstrap_matches_literal_resampled_copies_and_budget(self):
        ids = np.arange(23, dtype=np.int64)
        targets = np.array([0] * 10 + [1] * 13)
        groups = np.array([0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 17])
        rng = np.random.default_rng(142)
        scores = rng.integers(0, 4, size=(2, 3, 2, len(ids))).astype(np.float64)
        errors = rng.integers(0, 2, size=scores.shape)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            risk, accuracy = fixed_seed_group_bootstrap(ids, targets, groups, scores, errors, output, draws=40)
            counts = np.load(output / 'group-counts.npy')
            with np.load(output / 'draws.npz') as saved:
                inverse = saved['group_inverse']
                for draw in range(40):
                    sample_counts = counts[draw, inverse]
                    total = int(sample_counts.sum())
                    keep = math.ceil(.9 * total)
                    self.assertEqual(int(saved['accepted_budgets'][draw]), keep)
                    keys = tie_keys(ids)
                    for method in range(3):
                        for view in range(2):
                            literal_risks, literal_accuracies = [], []
                            for seed in range(2):
                                order = np.lexsort((keys, scores[seed, method, view]))
                                copies = np.repeat(order, sample_counts[order])
                                literal_risks.append(errors[seed, method, view, copies[:keep]].mean())
                                literal_accuracies.append(1. - errors[seed, method, view, copies].mean())
                            self.assertAlmostEqual(risk[draw, method, view], np.mean(literal_risks), places=15)
                            self.assertAlmostEqual(accuracy[draw, method, view], np.mean(literal_accuracies), places=15)
            np.testing.assert_array_equal(risk[:, :, 2], risk[:, :, :2].mean(2))

    def test_single_view_counts_once_and_rejects_cross_class_groups(self):
        ids = np.arange(10)
        targets = np.zeros(10, dtype=int)
        scores = np.zeros((2, 1, 1, 10))
        errors = np.zeros_like(scores, dtype=int)
        errors[:, :, :, :2] = 1
        with tempfile.TemporaryDirectory() as temporary:
            risk, _ = fixed_seed_group_bootstrap(ids, targets, ids, scores, errors, Path(temporary), draws=10, single_view=True)
            self.assertEqual(risk.shape, (10, 1, 1))
            targets[-1] = 1
            with self.assertRaises(ValueError):
                fixed_seed_group_bootstrap(ids, targets, np.zeros(10), scores, errors, Path(temporary), draws=10, single_view=True)

    def test_pilot_reports_each_controlled_module_increment(self):
        ids = np.arange(20)
        variants = list(VARIANTS)
        arrays = {'ids': ids, 'targets': np.repeat([0, 1], 10), 'groups': ids,
                  'scores': np.broadcast_to(ids / 20., (2, 20)),
                  'errors': np.broadcast_to(ids % 3 == 0, (2, 20))}

        def receipt(directory):
            variant = directory.parent.name
            value = .1 + .001 * variants.index(variant)
            view = {metric: value for metric in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'aurc', 'excess_aurc')}
            view['high_confidence'] = {'predictions': 0, 'errors': 0}
            return {'seed': int(directory.name.removeprefix('seed-')), 'domain': 'validation',
                    'metrics': {'M': value, 'clean': view, 'augmented': view}}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'statistics'
            output.mkdir()
            with patch('src.round17_statistics.ROOT', root), \
                    patch('src.round17_statistics.bounded', side_effect=Path), \
                    patch('src.round17_statistics.bindings', return_value={}), \
                    patch('src.round17_statistics.digest', return_value='toy-summary'), \
                    patch('src.round17_statistics.completed', side_effect=receipt), \
                    patch('src.round17_statistics.load_npz', return_value=(arrays, {})), \
                    patch('src.round17_statistics.start'), \
                    patch('src.round17_statistics.complete', side_effect=lambda directory, summary, trajectory: summary), \
                    patch('src.round17_statistics.fixed_seed_group_bootstrap',
                          side_effect=lambda *args, **kwargs: fixed_seed_group_bootstrap(
                              *args, draws=20, single_view=kwargs['single_view'])):
                result = analyze(root / 'evaluation', output, 'pilot')
            self.assertEqual(len(result['comparisons']), 13)
            for candidate, reference in (('ce', 'sure'), ('pair', 'sure'), ('jsd', 'ce'),
                                          ('fixed', 'ce'), ('cross', 'ce'), ('combined', 'ce')):
                difference = result['comparisons'][candidate + ' minus ' + reference]
                expected = .001 * (variants.index(candidate) - variants.index(reference))
                self.assertAlmostEqual(difference['M']['mean'], expected, places=15)
                self.assertAlmostEqual(difference['clean_accuracy']['mean'], expected, places=15)


if __name__ == '__main__':
    unittest.main()
