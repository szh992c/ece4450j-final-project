import unittest

import numpy as np
import torch

from src.loop_cnn_round25 import (architecture_audit, build_model, forward_macs,
                                  group_resample_weights, macro_accuracy_draws,
                                  model_shape, parameter_count, VARIANTS)


class LoopCNNRound25Tests(unittest.TestCase):
    def test_declared_architecture_identities(self):
        audit = architecture_audit(142)
        self.assertEqual(audit['parameter_counts']['A'], audit['parameter_counts']['B'])
        self.assertEqual(audit['macs']['B'], audit['macs']['C'])
        self.assertTrue(audit['shared_module_state']['repeats_same_object'])
        self.assertTrue(audit['independent_second_module'])
        for variant in VARIANTS:
            expected_calls = {'A': 1, 'B': 2, 'C': 2}[variant]
            self.assertEqual(model_shape(variant)['forward_calls'], expected_calls)

    def test_same_seed_common_initialization(self):
        for seed in (142, 242):
            models = {variant: build_model(variant, seed) for variant in VARIANTS}
            states = {variant: model.state_dict() for variant, model in models.items()}
            for name in ('stem.0.weight', 'transitions.0.0.weight', 'head.weight'):
                np.testing.assert_array_equal(states['A'][name].numpy(), states['B'][name].numpy())
                np.testing.assert_array_equal(states['A'][name].numpy(), states['C'][name].numpy())
            for stage in range(3):
                np.testing.assert_array_equal(states['A'][f'modules_list.{stage}.0.weight'].numpy(),
                                              states['B'][f'modules_list.{stage}.0.weight'].numpy())
                np.testing.assert_array_equal(states['A'][f'modules_list.{stage}.0.weight'].numpy(),
                                              states['C'][f'modules_list.{stage * 2}.0.weight'].numpy())
            for stage in range(3):
                self.assertFalse(np.array_equal(
                    states['B'][f'modules_list.{stage}.0.weight'].numpy(),
                    states['C'][f'modules_list.{stage * 2 + 1}.0.weight'].numpy()))

    def test_forward_shape_and_shared_gradient(self):
        model = build_model('B', 242)
        logits = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(logits.shape, (4, 10))
        logits.sum().backward()
        self.assertIsNotNone(model.modules_list[0][0].weight.grad)
        self.assertEqual(sum(p.numel() for p in model.parameters()), parameter_count(model))

    def test_repeated_modules_change_forward_output(self):
        torch.manual_seed(7)
        x = torch.randn(4, 3, 32, 32)
        outputs = {variant: build_model(variant, 142).eval()(x).detach() for variant in VARIANTS}
        self.assertFalse(torch.equal(outputs['A'], outputs['B']))
        self.assertFalse(torch.equal(outputs['A'], outputs['C']))
        self.assertFalse(torch.equal(outputs['B'], outputs['C']))

    def test_paired_group_bootstrap_observed_and_shared_draws(self):
        groups = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        weights, unique, inverse = group_resample_weights(groups, labels)
        self.assertEqual(weights.shape, (2001, 5))
        rows = {
            'A': [np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], bool)],
            'B': [np.array([1, 1, 0, 1, 0, 1, 0, 1, 0, 1], bool)],
        }
        draws = {name: macro_accuracy_draws(rows[name], weights, inverse) for name in rows}
        np.testing.assert_allclose(draws['A'][0], .5)
        np.testing.assert_allclose(draws['B'][0], .4)
        self.assertLess(draws['B'][0] - draws['A'][0], 0)


if __name__ == '__main__':
    unittest.main()
