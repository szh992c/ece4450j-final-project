import unittest

import numpy as np

from scripts.download_cifar10c import selected_slices
from src.sure_round23 import CONDITIONS, KINDS, METHODS, paired_timing_interval


class Round23ContractTests(unittest.TestCase):
    def test_extension_conditions_are_explicit_and_complete(self):
        expected = ('clean', *(f'{kind}-{severity}' for kind in KINDS for severity in (1, 3, 5)))
        self.assertEqual(CONDITIONS, expected)
        self.assertEqual(METHODS, ('sure', 'ce', 'pair', 'pair_asymmetric'))

    def test_range_downloader_adds_labels_to_selected_corruptions(self):
        import inspect
        source = inspect.getsource(selected_slices)
        self.assertIn("corruptions = (*corruptions, 'labels')", source)

    def test_timing_interval_groups_by_original_not_request_block(self):
        reference = []
        candidate = []
        for repeat in range(5):
            for original in range(3):
                for view in range(13):
                    begin = original * 13 + view
                    row = {'batch_size': 1, 'repeat': repeat, 'begin': begin,
                           'end': begin + 1, 'rows': 1, 'seconds': .003}
                    reference.append(row)
                    candidate.append({**row, 'seconds': row['seconds'] + (.003 if original == 1 else 0.)})
        intervals = paired_timing_interval(reference, candidate, 3, 5)
        self.assertAlmostEqual(intervals['mean_difference_ms'], 1.0, places=12)
        low, high = intervals['interval95_ms']
        self.assertLess(low, 1.0)
        self.assertLess(1.0, high)


if __name__ == '__main__':
    unittest.main()
