"""Critical invariants of the real six-cell entry point, using independent targets."""

import copy
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.round27_ablation import (MATRIX, Streams, auxiliary_batch, auxiliary_loss,
    augmentation, train_epoch, validation, metrics, save_resume, restore_resume)
from src.sure_training import CorrectnessHistory


class Round27AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_six_cells_actual_batch_soft_target_loss_and_gradient(self):
        for n in (128, 80):
            images = torch.rand(n, 3, 32, 32) * 2 - 1
            labels = torch.arange(n) % 10
            for cell, (r, weight) in MATRIX.items():
                aux, meta = auxiliary_batch(images, labels, r, Streams('cpu'))
                m = n - int(n * r)
                self.assertEqual(aux.shape, images.shape)
                self.assertEqual(meta['split'], m)
                logits = torch.randn(n, 10, dtype=torch.float64, requires_grad=True)
                actual, branch = auxiliary_loss(logits, labels, meta)
                target = F.one_hot(labels, 10).double()
                if m:
                    target[:m] = meta['lam'] * target[:m] + (1-meta['lam']) * F.one_hot(meta['other_targets'], 10).double()
                independent = -(target * logits.log_softmax(1)).sum(1).mean()
                torch.testing.assert_close(weight * actual, weight * independent, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(torch.autograd.grad(weight * actual, logits, retain_graph=True)[0],
                    torch.autograd.grad(weight * independent, logits)[0], rtol=1e-12, atol=1e-12)
                self.assertEqual(float(branch[0].detach()) if m == 0 else 0., 0.)
                self.assertEqual(float(branch[1].detach()) if m == n else 0., 0.)

    def test_full_position_random_draws_and_augmentation_are_paired(self):
        pixels = torch.randint(0, 256, (80, 3, 32, 32), dtype=torch.uint8)
        labels = torch.arange(80) % 10
        results = []
        for cell, (r, _) in MATRIX.items():
            streams = Streams('cpu')
            images, params = augmentation(pixels, streams['augment'])
            _, meta = auxiliary_batch(images, labels, r, streams)
            results.append((params, meta, streams))
        for params, meta, streams in results[1:]:
            torch.testing.assert_close(params, results[0][0], rtol=0, atol=0)
            for key in ('mix_partner', 'apr_partner', 'alpha'):
                torch.testing.assert_close(meta[key], results[0][1][key], rtol=0, atol=0)
            self.assertEqual(meta['lam'], results[0][1]['lam'])
            for key, state in streams.state_dict()['generators'].items():
                torch.testing.assert_close(state, results[0][2].state_dict()['generators'][key], rtol=0, atol=0)

    def test_apr_source_phase_and_label(self):
        coordinate = torch.arange(32, dtype=torch.float32)[None, :].expand(32, -1)
        first = .5 + .04 * torch.sin(2 * torch.pi * coordinate / 8)
        other = .5 + .12 * torch.sin(2 * torch.pi * coordinate / 8 + .7)
        images = torch.stack((first, other))[:, None].expand(-1, 3, -1, -1) * 2 - 1
        labels = torch.tensor([2, 7])
        output, meta = auxiliary_batch(images, labels, 1., Streams('cpu'))
        src = torch.fft.rfft2((images + 1) / 2, norm='ortho')
        ref = src[meta['apr_partner']]
        expected = (1-meta['alpha']) * src.abs() + meta['alpha'] * ref.abs()
        transformed = torch.fft.rfft2((output + 1) / 2, norm='ortho')
        mask = src.abs() > 1e-4
        torch.testing.assert_close(transformed[mask] / transformed[mask].abs(), src[mask] / src[mask].abs(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(transformed.abs(), expected, atol=3e-6, rtol=3e-6)
        logits = torch.randn(2, 10)
        actual, _ = auxiliary_loss(logits, labels, meta)
        altered = {**meta, 'other_targets': labels.flip(0)}
        torch.testing.assert_close(actual, auxiliary_loss(logits, labels, altered)[0])
        self.assertNotEqual(float(actual), float(auxiliary_loss(logits, labels.flip(0), meta)[0]))
        high_contrast = torch.stack((torch.zeros(3, 32, 32), torch.ones(3, 32, 32))) * 2 - 1
        clipped, _ = auxiliary_batch(high_contrast, labels, 1., Streams('cpu'))
        self.assertTrue(bool(torch.isfinite(clipped).all()))
        self.assertGreaterEqual(float(clipped.min()), -1.)
        self.assertLessEqual(float(clipped.max()), 1.)

    def test_real_training_four_forwards_local_crl_and_validation_isolation(self):
        pixels = torch.randint(0, 256, (10, 3, 32, 32), dtype=torch.uint8)
        labels = torch.arange(10)
        ids = np.array([1, 7, 39, 300, 812, 1100, 4900, 13000, 25000, 49999])
        reference = None
        for cell in MATRIX:
            torch.manual_seed(142)
            model = nn.Sequential(nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))
            opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
            history, streams = CorrectnessHistory(10, 'cpu'), Streams('cpu')
            calls = []
            handle = model.register_forward_hook(lambda *args: calls.append(1))
            stats = train_epoch(model, pixels, labels, ids, opt, history, streams, cell, 1, batch_size=4)
            handle.remove()
            self.assertEqual(len(calls), 12)
            self.assertEqual(stats['steps'], 3)
            self.assertEqual(stats['bn_forward_updates'], 12)
            self.assertTrue(bool((history.counts <= 1).all()))
            pairing = stats['train_order_sha256'], stats['augmentation_sha256']
            if reference is None:
                reference = pairing
            self.assertEqual(reference, pairing)
            before = copy.deepcopy(model.state_dict())
            rng = streams.state_dict()
            val, scores = validation(model, pixels, labels, batch_size=4)
            for key in before:
                torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)
            for key in rng['generators']:
                torch.testing.assert_close(rng['generators'][key], streams.state_dict()['generators'][key], rtol=0, atol=0)
            self.assertEqual(val['correct'], int((scores.argmax(1) == labels.numpy()).sum()))

    def test_resume_config_rejection_and_all_stream_restoration(self):
        torch.manual_seed(142)
        model = nn.Linear(3, 10)
        opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
        swa = torch.optim.swa_utils.AveragedModel(model)
        schedule = torch.optim.swa_utils.SWALR(opt, .05)
        history, streams = CorrectnessHistory(10, 'cpu'), Streams('cpu')
        model(torch.ones(2, 3)).square().sum().backward()
        opt.step()
        cosine.step()
        config = {'cell': 'B', 'source_sha256': 'frozen', 'stage': 'smoke'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resume.pt'
            save_resume(path, model, opt, cosine, swa, schedule, history, streams, 2, [], None, config)
            expected = (torch.randperm(10, generator=streams['order']), streams.beta.beta(10, 10), torch.rand(3))
            finished, _, _ = restore_resume(path, model, opt, cosine, swa, schedule, history, streams, config)
            self.assertEqual(finished, 2)
            torch.testing.assert_close(torch.randperm(10, generator=streams['order']), expected[0], rtol=0, atol=0)
            self.assertEqual(streams.beta.beta(10, 10), expected[1])
            torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_resume(path, model, opt, cosine, swa, schedule, history, streams, {**config, 'cell': 'E'})


if __name__ == '__main__':
    unittest.main()
