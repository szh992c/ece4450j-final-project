import unittest
import torch

from src.sure_round22 import asymmetric_pair_loss
from src.sure_extensions import pair_context, pair_loss


class AsymmetricPairLossTests(unittest.TestCase):
    def test_gradients_flow_only_to_wrong_endpoint_in_both_directions(self):
        weak = torch.tensor([[2., 0.], [2., 0.]], requires_grad=True)
        augmented = torch.tensor([[2., 0.], [2., 0.]], requires_grad=True)
        loss = asymmetric_pair_loss(weak, augmented, {'direction': torch.tensor([1., -1.])})
        loss.backward()
        self.assertEqual(weak.grad[0].abs().sum().item(), 0.)
        self.assertGreater(weak.grad[1].abs().sum().item(), 0.)
        self.assertGreater(augmented.grad[0].abs().sum().item(), 0.)
        self.assertEqual(augmented.grad[1].abs().sum().item(), 0.)
        self.assertGreater(augmented.grad[0, 0].item(), 0.)
        self.assertGreater(weak.grad[1, 0].item(), 0.)

    def test_no_valid_pair_is_differentiable_zero(self):
        weak = torch.randn(3, 10, requires_grad=True)
        augmented = torch.randn(3, 10, requires_grad=True)
        loss = asymmetric_pair_loss(weak, augmented, {'direction': torch.zeros(3)})
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(weak.grad.abs().sum().item(), 0.)
        self.assertEqual(augmented.grad.abs().sum().item(), 0.)

    def test_identity_is_frozen_when_second_step_predictions_flip(self):
        weak = torch.tensor([[0., 3.]], requires_grad=True)
        augmented = torch.tensor([[3., 0.]], requires_grad=True)
        loss = asymmetric_pair_loss(weak, augmented, {'direction': torch.tensor([1.])})
        loss.backward()
        self.assertEqual(weak.grad.abs().sum().item(), 0.)
        self.assertGreater(augmented.grad.abs().sum().item(), 0.)

    def test_integrated_pair_context_and_value_match_symmetric_loss(self):
        weak = torch.tensor([[2., 0.], [0., 2.]], requires_grad=True)
        augmented = torch.tensor([[0., 2.], [2., 0.]], requires_grad=True)
        context = pair_context(weak, augmented, torch.tensor([0, 0]), 0, 'asymmetric')
        expected = pair_loss(weak, augmented, context, 'paired', .05)
        actual = pair_loss(weak, augmented, context, 'asymmetric', .05)
        torch.testing.assert_close(actual, expected)

    def test_round17_default_matrix_unchanged(self):
        from src.sure_extensions import VARIANTS, ROUND22_VARIANTS
        self.assertEqual(len(VARIANTS), 8)
        self.assertNotIn('pair_asymmetric', VARIANTS)
        self.assertIn('pair_asymmetric', ROUND22_VARIANTS)

    def test_bootstrap_preserves_shared_draws_across_identical_models(self):
        import numpy as np
        from scripts.evaluate_sure_round22 import bootstrap, METHODS, SEEDS
        n = 30
        labels = np.arange(n) % 10
        item = {'ids': np.arange(n), 'targets': labels, 'groups': np.arange(n),
                'scores': np.linspace(0, 1, n), 'errors': np.arange(n) % 4 == 0}
        records = {(seed, condition, method): ({}, item)
                   for seed in SEEDS for condition in ('a', 'b') for method in METHODS}
        draws, weights, group_ids, group_labels = bootstrap(records, ['a', 'b'])
        self.assertEqual(draws.shape, (2000, 2, 2, 3))
        np.testing.assert_array_equal(draws[:, 0, 0, 0], draws[:, 1, 1, 2])
        self.assertEqual(weights.shape, (2000, 30))
        np.testing.assert_array_equal(group_ids, np.arange(30))
        np.testing.assert_array_equal(group_labels, labels)
        from src.cross_layer_reliability import tie_keys
        order = np.lexsort((tie_keys(item['ids']), item['scores']))
        for repeat in range(5):
            expanded = np.repeat(order, weights[repeat, order])
            keep = int(np.ceil(.9 * len(expanded)))
            self.assertAlmostEqual(draws[repeat, 0, 0, 0], item['errors'][expanded[:keep]].mean())

    def test_cost_interval_normalizes_repeated_batch1_requests(self):
        import numpy as np
        from scripts.measure_sure_round22_cost import paired_timing_intervals
        reference = [{'batch_size': 1, 'repeat': repeat, 'begin': original * 13 + view,
                      'end': original * 13 + view + 1, 'rows': 1, 'seconds': .003}
                     for repeat in range(5) for original in range(200) for view in range(13)]
        candidate = [dict(row, seconds=row['seconds'] + (.001 if row['begin'] // 13 < 100 else 0.))
                     for row in reference]
        intervals = paired_timing_intervals(reference, candidate, np.arange(200) % 10)
        self.assertAlmostEqual(intervals['mean_difference_seconds'], .0005, places=12)
        low, high = intervals['percentile95_seconds']
        self.assertLess(low, .0005)
        self.assertLess(.0005, high)
