"""Critical invariants for the APR alpha-distribution pilot."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from src.round27_ablation import Streams
from src.round27_alpha_ablation import (
    DISTRIBUTIONS, apr_with_alpha, auxiliary_batch_alpha, auxiliary_loss, sample_alpha,
)


class Round27AlphaAblationTests(unittest.TestCase):
    def test_alpha_distributions_are_bounded_and_match_moments(self):
        for distribution, spec in DISTRIBUTIONS.items():
            generator = torch.Generator().manual_seed(142)
            samples = sample_alpha(
                (20000,), distribution, generator, torch.device('cpu'), torch.float32)
            self.assertGreaterEqual(float(samples.min()), 0.0)
            self.assertLessEqual(float(samples.max()), 1.0)
            self.assertAlmostEqual(float(samples.mean()), spec['mean'], delta=0.01)
            self.assertAlmostEqual(float(samples.var(unbiased=False)), spec['variance'], delta=0.01)
            replay = sample_alpha(
                (20000,), distribution, torch.Generator().manual_seed(142),
                torch.device('cpu'), torch.float32)
            torch.testing.assert_close(samples, replay, rtol=0, atol=0)

    def test_one_uniform_draw_keeps_streams_and_partners_paired(self):
        images = torch.rand(80, 3, 32, 32) * 2 - 1
        labels = torch.arange(80) % 10
        metas, streams = [], []
        for distribution in DISTRIBUTIONS:
            state = Streams('cpu')
            _, meta = auxiliary_batch_alpha(images, labels, distribution, state)
            metas.append(meta)
            streams.append(state)
        for meta, state in zip(metas[1:], streams[1:]):
            for key in ('mix_partner', 'apr_partner'):
                torch.testing.assert_close(meta[key], metas[0][key], rtol=0, atol=0)
            self.assertEqual(meta['lam'], metas[0]['lam'])
            torch.testing.assert_close(meta['alpha'].shape, metas[0]['alpha'].shape)
            torch.testing.assert_close(
                state.state_dict()['generators']['alpha'],
                streams[0].state_dict()['generators']['alpha'],
                rtol=0, atol=0)

    def test_recombination_preserves_source_phase_and_requested_amplitude(self):
        coordinate = torch.arange(32, dtype=torch.float32)[None, :].expand(32, -1)
        first = 0.5 + 0.04 * torch.sin(2 * torch.pi * coordinate / 8)
        other = 0.5 + 0.12 * torch.sin(2 * torch.pi * coordinate / 8 + 0.7)
        images = torch.stack((first, other))[:, None].expand(-1, 3, -1, -1) * 2 - 1
        partner = images.flip(0)
        alpha = torch.tensor([[[[0.3]]], [[[0.8]]]])
        output = torch.zeros_like(images)
        for index in range(2):
            output[index] = apr_with_alpha(
                images[index:index + 1], partner[index:index + 1], alpha[index:index + 1])
        source = (images + 1) / 2
        reference = (partner + 1) / 2
        freq_source = torch.fft.rfft2(source, norm='ortho')
        freq_reference = torch.fft.rfft2(reference, norm='ortho')
        reconstructed = torch.fft.rfft2((output + 1) / 2, norm='ortho')
        mask = freq_source.abs() > 1e-4
        torch.testing.assert_close(
            reconstructed[mask] / reconstructed[mask].abs(),
            freq_source[mask] / freq_source[mask].abs(),
            atol=2e-5, rtol=2e-5)
        expected_amp = (
            (1 - alpha.reshape(2, 1, 1, 1)) * freq_source.abs()
            + alpha.reshape(2, 1, 1, 1) * freq_reference.abs()
        )
        torch.testing.assert_close(
            reconstructed.abs(), expected_amp.abs(), atol=3e-6, rtol=3e-6)

    def test_auxiliary_loss_and_gradient_match_independent_target(self):
        images = torch.rand(80, 3, 32, 32) * 2 - 1
        labels = torch.arange(80) % 10
        for distribution in DISTRIBUTIONS:
            aux, meta = auxiliary_batch_alpha(
                images, labels, distribution, Streams('cpu'))
            logits = torch.randn(80, 10, dtype=torch.float64, requires_grad=True)
            actual, branch = auxiliary_loss(logits, labels, meta)
            target = F.one_hot(labels, 10).double()
            target[:40] = (
                meta['lam'] * target[:40]
                + (1.0 - meta['lam']) * F.one_hot(meta['other_targets'][:40], 10).double())
            independent = -(target * logits.log_softmax(1)).sum(1).mean()
            torch.testing.assert_close(actual, independent, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits, retain_graph=True)[0],
                torch.autograd.grad(independent, logits)[0],
                rtol=1e-12, atol=1e-12)
            self.assertGreater(float(branch[0].detach()), 0.0)
            self.assertGreater(float(branch[1].detach()), 0.0)


if __name__ == '__main__':
    unittest.main()
