import numpy as np
import unittest

from src.round24_cost import selected_rows, timing_intervals


class Round24CostTests(unittest.TestCase):
    def test_selected_rows_is_class_balanced_and_deterministic(self):
        ids = np.arange(2000)
        targets = np.repeat(np.arange(10), 200)
        first = selected_rows(ids, targets)
        second = selected_rows(ids.copy(), targets.copy())
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(first), 200)
        self.assertEqual(np.bincount(targets[first], minlength=10).tolist(), [20] * 10)

    def test_timing_intervals_pairs_requests_and_resamples_originals(self):
        targets = np.array([0, 1])
        rows = []
        for seed in (142, 242):
            for repeat in range(2):
                for label in range(2):
                    for original in range(2):
                        for view in range(13):
                            begin = original * 13 + view
                            for method, seconds in (
                                    ('sure', 1.0 + original * .2),
                                    ('ce', 1.8 + original * .3),
                                    ('pair', 1.7 + original * .1)):
                                rows.append({'seed': seed, 'method': method, 'repeat': repeat,
                                             'batch_size': 1, 'begin': begin, 'end': begin + 1,
                                             'rows': 1, 'forward_calls': 1 if method == 'sure' else 2,
                                             'seconds': seconds + seed / 100000})
        result = timing_intervals(rows, targets)
        ce = result['ce minus sure']
        pair = result['pair minus sure']
        self.assertGreater(ce['mean_difference_ms'], pair['mean_difference_ms'])
        self.assertGreater(ce['mean_ratio'], 1.5)
        self.assertGreater(pair['ratio_interval95'][0], 1.0)
        self.assertEqual(len(result), 2)
