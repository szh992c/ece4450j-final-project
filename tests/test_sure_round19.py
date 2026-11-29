import unittest

import numpy as np
import torch

from src.sure_round19 import coverage_pairs, coverage_rank_loss, selection_loss, soft_aurc_weights


class SureRound19LossTests(unittest.TestCase):
    def test_coverage_rank_penalizes_accepted_wrong_over_rejected_correct(self):
        confidence = torch.linspace(.98, .65, 10, requires_grad=True)
        errors = torch.zeros(10, dtype=torch.bool)
        errors[0] = True
        ends = coverage_pairs(confidence, errors)
        loss = coverage_rank_loss(confidence, ends)
        self.assertAlmostEqual(loss.item(), .38, places=6)
        loss.backward()
        np.testing.assert_array_equal(confidence.grad.numpy(), [1., 0., 0., 0., 0., 0., 0., 0., 0., -1.])
        empty = coverage_rank_loss(confidence, coverage_pairs(confidence, torch.zeros_like(errors)))
        self.assertEqual(empty.item(), 0.)
        torch.testing.assert_close(torch.autograd.grad(empty, confidence)[0], torch.zeros_like(confidence))

    def test_smoothed_cdf_forward_and_gradient(self):
        x = np.array([.17, .27, .48, .72, .96], np.float64)
        variable = torch.tensor(x, requires_grad=True)
        weights = soft_aurc_weights(variable)
        centers = (np.arange(20) + .5) / 20
        counts = np.histogram(x, bins=np.linspace(0, 1, 21))[0]
        cutoff = np.quantile(x, .8)
        def cdf(value):
            return np.sum(counts / len(x) / (1 + np.exp(-(value - centers) / .1)))
        expected = [-np.log1p(-cdf(min(cutoff, score))) / cdf(cutoff) for score in x]
        np.testing.assert_allclose(weights.detach().numpy(), expected, atol=1e-14)
        grad = torch.autograd.grad(weights[1], variable)[0][1].item()
        step = np.eye(5)[1] * 1e-6
        finite = (soft_aurc_weights(torch.tensor(x + step))[1]
                  - soft_aurc_weights(torch.tensor(x - step))[1]).item() / 2e-6
        self.assertAlmostEqual(grad, finite, places=8)
        self.assertEqual(torch.autograd.grad(soft_aurc_weights(variable)[-1], variable)[0][-1].item(), 0.)

    def test_selective_penalizes_undercoverage(self):
        g = torch.full((4,), .80, requires_grad=True)
        ce = torch.ones(4)
        self.assertAlmostEqual(selection_loss(g, ce).item(), 1.32, places=6)
        self.assertTrue((torch.autograd.grad(selection_loss(g, ce), g)[0] < 0).all())
        g = torch.full((4,), .95, requires_grad=True)
        torch.testing.assert_close(torch.autograd.grad(selection_loss(g, ce), g)[0], torch.zeros_like(g))
