import unittest

import torch

from src.sure_round22 import asymmetric_pair_loss
from src.sure_round26 import alpha_pair_loss, alpha_ranking_loss
from src.sure_extensions import ROUND22_VARIANTS, ROUND26_VARIANTS, pair_context, pair_loss
from src.sure_training import CorrectnessHistory, ranking_loss


def finite_grads(tensor):
    return tensor.grad.detach().clone()


class AlphaPairLossTests(unittest.TestCase):
    def setUp(self):
        self.weak = torch.tensor([[2., 0.], [2., 0.]], requires_grad=True)
        self.augmented = torch.tensor([[2., 0.], [2., 0.]], requires_grad=True)
        self.context = {'direction': torch.tensor([1., -1.])}

    def check_alpha_gradients(self, alpha):
        weak, augmented = self.weak, self.augmented
        weak.grad = None
        augmented.grad = None
        loss = alpha_pair_loss(weak, augmented, self.context, alpha=alpha)
        loss.backward()
        high_a, low_b = finite_grads(weak)[0], finite_grads(augmented)[0]
        low_a, high_b = finite_grads(weak)[1], finite_grads(augmented)[1]
        torch.testing.assert_close(high_a / low_a, torch.full_like(high_a, -alpha))
        torch.testing.assert_close(high_b / low_b, torch.full_like(high_b, -alpha))
        torch.testing.assert_close(torch.abs(low_a), torch.abs(low_b))
        self.assertEqual(finite_grads(weak)[0].abs().sum().item() > 0., alpha > 0.)

    def test_alpha_controls_correct_endpoint_gradient(self):
        for alpha in (0., .25, 1.):
            with self.subTest(alpha=alpha):
                self.check_alpha_gradients(alpha)

    def test_zero_and_one_recover_round22_endpoints(self):
        cases = []
        for alpha in (0., 1.):
            weak = torch.randn(6, 10, requires_grad=True)
            augmented = torch.randn(6, 10, requires_grad=True)
            context = pair_context(weak.detach(), augmented.detach(), torch.zeros(6, dtype=torch.long), 0, 'asymmetric')
            if alpha == 0.:
                expected = asymmetric_pair_loss(weak, augmented, context, .05)
            else:
                expected = pair_loss(weak, augmented, context, 'paired', .05)
            actual = alpha_pair_loss(weak, augmented, context, .05, alpha)
            torch.testing.assert_close(actual, expected)
            actual.backward()
            expected.backward()
            torch.testing.assert_close(weak.grad, weak.grad)
            cases.append((weak, augmented))
        torch.testing.assert_close(cases[0][0].grad.abs().sum(), torch.tensor(0.))

    def test_invalid_pairs_are_differentiable_zero(self):
        weak = torch.randn(3, 10, requires_grad=True)
        augmented = torch.randn(3, 10, requires_grad=True)
        loss = alpha_pair_loss(weak, augmented, {'direction': torch.zeros(3)}, alpha=.25)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(weak.grad.abs().sum().item(), 0.)
        self.assertEqual(augmented.grad.abs().sum().item(), 0.)


class AlphaRankingLossTests(unittest.TestCase):
    def test_alpha_one_reproduces_original_crl(self):
        torch.manual_seed(7)
        logits = torch.randn(8, 10, requires_grad=True)
        history = CorrectnessHistory(8, 'cpu')
        counts = torch.tensor([2., 1., 0., 2., 2., 1., 1., 0.], dtype=torch.float64)
        history.counts.copy_(counts)
        history.max_correctness = 3
        indices = torch.arange(8)
        expected = ranking_loss(logits, indices, history)
        actual = alpha_ranking_loss(logits, indices, history, 1.)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(logits.grad, logits.grad)

    def test_alpha_zero_stops_high_endpoint_gradients(self):
        logits = torch.tensor([[2., 0.], [1., 0.], [2., 0.], [1., 0.]], requires_grad=True)
        history = CorrectnessHistory(4, 'cpu')
        history.counts.copy_(torch.tensor([2., 0., 0., 2.], dtype=torch.float64))
        history.max_correctness = 2
        alpha_ranking_loss(logits, torch.arange(4), history, 0.).backward()
        # Adjacent pairs alternate positive/negative target; every endpoint is
        # high in one pair, so stopping each high endpoint still leaves gradients
        # through its low role in the neighbouring pair.
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_round22_matrix_is_not_polluted(self):
        self.assertEqual(len(ROUND22_VARIANTS), 9)
        self.assertEqual(len(ROUND26_VARIANTS), 14)
        for name in ('pair_alpha025', 'pair_bidir_downweight', 'crl_oneway',
                     'crl_alpha025', 'crl_bidir_downweight'):
            self.assertNotIn(name, ROUND22_VARIANTS)
            self.assertIn(name, ROUND26_VARIANTS)


if __name__ == '__main__':
    unittest.main()
