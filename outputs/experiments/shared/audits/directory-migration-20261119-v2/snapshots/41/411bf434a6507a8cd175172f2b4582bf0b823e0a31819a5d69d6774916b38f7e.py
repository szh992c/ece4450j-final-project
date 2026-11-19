import unittest

import numpy as np

from src.early_exit_timing import timing_intervals, weighted_quantile


class EarlyExitTimingTests(unittest.TestCase):
    def test_weighted_tail_matches_explicit_bootstrap_copies(self):
        rng = np.random.default_rng(38)
        for _ in range(30):
            values = np.sort(rng.uniform(1, 10, 40))
            counts = rng.multinomial(40, np.full(40, 1/40))
            repeated = np.repeat(values, counts)
            for q in (.5, .95):
                self.assertAlmostEqual(weighted_quantile(values, counts, q), np.quantile(repeated, q), places=12)

    def test_paired_resampling_preserves_identical_speed_ratio(self):
        base = np.random.default_rng(19).uniform(1, 2, (3, 2, 12))
        values = np.stack([base, base*.8])
        means, tails = timing_intervals(values, np.repeat([0, 1, 2], 4), draws=50)
        np.testing.assert_allclose(means[:, 1]/means[:, 0], .8, rtol=0, atol=1e-14)
        np.testing.assert_allclose(tails[:, 1]/tails[:, 0], .8, rtol=0, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
