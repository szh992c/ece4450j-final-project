"""Regressions for large retained cost means outside the formal source freeze."""

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.audit_pipeline_cost_round14 import bootstrap_cost
from scripts.audit_round14_cost_precision import check_mean_roundoff, verify_seed_roundoff


class CostPrecisionTests(unittest.TestCase):
    def test_large_request_roundoff_is_compensated_and_tampering_is_rejected(self):
        rng = np.random.default_rng(1171)
        values = rng.uniform(2., 8., (10, 10, 2, 1024))
        values[6, 3, 0, 879] = 22303538.4772
        targets = np.arange(1024) % 10
        draws = 64
        independent, _ = bootstrap_cost(values, targets, draws=draws)
        weights_rng = np.random.default_rng(20261173)
        strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
        saved = np.empty_like(independent)
        flat = values.reshape(10, -1)
        with threadpool_limits(limits=4):
            for draw in range(draws):
                block_counts = weights_rng.multinomial(10, np.ones(10) / 10)
                originals = np.zeros(1024, np.int64)
                for rows in strata:
                    originals[rows] = weights_rng.multinomial(len(rows), np.ones(len(rows)) / len(rows))
                weights = np.broadcast_to(block_counts[:, None, None] * originals[None, None, :],
                                          (10, 2, 1024)).reshape(-1)
                saved[draw] = flat @ weights / weights.sum()
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(independent, saved, rtol=0, atol=2e-12)
        evidence = verify_seed_roundoff(values, targets, independent, saved)
        self.assertGreater(evidence['compensated_fields_checked'], 0)
        self.assertEqual(evidence['affected_fields_above_original_tolerance'],
                         evidence['compensated_fields_checked'])
        changed = saved.copy()
        changed[0, 6] += 1e-7
        with self.assertRaises(AssertionError):
            verify_seed_roundoff(values, targets, independent, changed)

    def test_normal_means_keep_the_original_absolute_limit(self):
        actual = np.array([[3., 4., 5.]])
        check_mean_roundoff(actual, actual + 1e-12)
        with self.assertRaises(AssertionError):
            check_mean_roundoff(actual, actual + 1e-9)


if __name__ == '__main__':
    unittest.main()
