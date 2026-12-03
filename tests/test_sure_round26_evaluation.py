import unittest

import numpy as np

from src.sure_round26_evaluation import (DEV, METHODS, ROUTES, SEEDS,
                                         bootstrap_group, intervals_from_bootstraps,
                                         make_weights)


class Round26EvaluationTests(unittest.TestCase):
    def test_bootstrap_respects_original_and_extension_groups(self):
        n = 20
        ids = np.arange(n)
        targets = np.arange(n) % 10
        groups = targets.copy()
        scores = np.linspace(0, 1, n)
        errors = np.arange(n) % 5 == 0
        arrays = {'ids': ids, 'targets': targets, 'groups': groups, 'scores': scores,
                  'errors': errors, 'accepted': np.zeros(n, bool), 'curve': np.zeros(n)}
        records = {}
        for seed in SEEDS:
            for group, conditions in (('original', DEV), ('extension', ('new-1', 'new-3'))):
                for condition in conditions:
                    for method in METHODS:
                        records[seed, group, condition, method] = ({}, arrays)
        weights, unique, labels, inverse = make_weights(ids, targets, groups)
        original, original_macro = bootstrap_group(records, DEV, weights, inverse, unique, labels)
        extension, extension_macro = bootstrap_group(
            records, ('new-1', 'new-3'), weights, inverse, unique, labels, group='extension')
        self.assertEqual(original.shape, (len(DEV), len(METHODS), len(SEEDS), len(weights)))
        self.assertEqual(extension.shape, (2, len(METHODS), len(SEEDS), len(weights)))
        np.testing.assert_allclose(original_macro, original.mean(axis=(0, 2)))
        np.testing.assert_allclose(extension_macro, extension.mean(axis=(0, 2)))

    def test_route_intervals_use_same_bootstrap_draws(self):
        draws = 11
        dev = np.zeros((1, len(METHODS), len(SEEDS), draws))
        historical = np.zeros((2, len(METHODS), len(SEEDS), draws))
        bootstraps = {
            'development': (dev, None, DEV, None, None, None),
            'original': (historical, None, ('a-1', 'a-3'), None, None, None),
            'extension': (historical, None, ('b-1', 'b-3'), None, None, None),
        }
        intervals = intervals_from_bootstraps(bootstraps)
        for candidate, reference in ROUTES.items():
            self.assertIn(f'{candidate} minus {reference}', intervals)
            self.assertIn(f'{candidate} minus {reference}/original', intervals)


if __name__ == '__main__':
    unittest.main()
