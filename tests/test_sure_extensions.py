import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from src.sure_training import CorrectnessHistory
from src.sure_extensions import (RandomStreams, phase_recipe, perturb_views, pair_context, pair_loss,
                                 two_view_jsd, loss_step, train_epoch, VARIANTS)


class SUREExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_perturbations_match_shared_crop_ranges_and_reference_blur(self):
        weak = torch.linspace(-1., 1., 20 * 3 * 32 * 32).reshape(20, 3, 32, 32)
        streams = RandomStreams(142, 'cpu')
        saved = copy.deepcopy(streams.state_dict())
        augmented, plans = perturb_views(weak, streams.torch['perturbation'])
        self.assertEqual(augmented.shape, weak.shape)
        self.assertGreaterEqual(float(augmented.min()), -1.)
        self.assertLessEqual(float(augmented.max()), 1.)
        self.assertEqual(set(plans['kind'].tolist()), {0, 1, 2})
        for index in range(len(weak)):
            pixels = (weak[index] + 1.) / 2.
            kind = int(plans['kind'][index])
            if kind == 1:
                sigma = float(plans['blur_sigma'][index])
                expected = gaussian_blur(pixels, [5, 5], [sigma, sigma]).clamp(0., 1.) * 2. - 1.
                torch.testing.assert_close(augmented[index], expected, rtol=1e-5, atol=5e-7)
            elif kind == 2:
                expected = (pixels * plans['brightness_factor'][index]).clamp(0., 1.) * 2. - 1.
                torch.testing.assert_close(augmented[index], expected, rtol=0., atol=0.)
        streams.load_state_dict(saved)
        torch.testing.assert_close(perturb_views(weak, streams.torch['perturbation'])[0], augmented, rtol=0., atol=0.)

    def test_direction_reverses_and_zero_valid_pairs_keep_gradients(self):
        labels = torch.tensor([0, 0, 0, 0])
        weak = torch.tensor([[4., 0.], [0., 4.], [4., 0.], [0., 4.]], requires_grad=True)
        augmented = torch.tensor([[0., 1.], [1., 0.], [1., 0.], [0., 1.]], requires_grad=True)
        context = pair_context(weak, augmented, labels, 1, 'paired')
        torch.testing.assert_close(context['direction'], torch.tensor([1., -1., 0., 0.]))
        a = weak.softmax(1).amax(1)
        b = augmented.softmax(1).amax(1)
        expected = (torch.relu(.05 - (a[0] - b[0])) + torch.relu(.05 + a[1] - b[1])) / 2.
        loss = pair_loss(weak, augmented, context, 'paired', .05)
        torch.testing.assert_close(loss, expected)
        self.assertFalse(context['direction'].requires_grad)
        gradients = torch.autograd.grad(loss, (weak, augmented), retain_graph=True)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        context['direction'].zero_()
        zero = pair_loss(weak, augmented, context, 'paired', .05)
        self.assertEqual(float(zero.detach()), 0.)
        self.assertTrue(all(torch.equal(g, torch.zeros_like(g)) for g in torch.autograd.grad(zero, (weak, augmented))))

    def test_cross_uses_endpoint_labels_and_fixed_uses_positive_direction(self):
        labels = torch.tensor([0, 1, 0])
        weak = torch.tensor([[4., 0.], [4., 0.], [4., 0.]])
        augmented = torch.tensor([[4., 0.], [4., 0.], [0., 4.]])
        cross = pair_context(weak, augmented, labels, 1, 'cross')
        torch.testing.assert_close(cross['direction'], torch.tensor([1., -1., 1.]))
        fixed = pair_context(weak, augmented, labels, 1, 'fixed')
        torch.testing.assert_close(fixed['direction'], torch.tensor([0., 0., 1.]))
        one = pair_context(weak[:1], augmented[:1], labels[:1], 0, 'cross')
        self.assertEqual(float(one['direction'].sum()), 0.)

    def test_jsd_and_configured_loss_use_actual_phase_weights(self):
        z = torch.randn(6, 10, requires_grad=True)
        q = torch.randn(6, 10, requires_grad=True)
        p, r = z.softmax(1), q.softmax(1)
        mid = (p + r) / 2.
        expected = .5 * ((p * (p.log() - mid.log())).sum(1) + (r * (r.log() - mid.log())).sum(1)).mean()
        torch.testing.assert_close(two_view_jsd(z, q), expected)
        torch.testing.assert_close(two_view_jsd(z, z), torch.tensor(0.), atol=2e-7, rtol=0.)
        model = nn.Linear(4, 10)
        images = torch.randn(6, 4)
        labels = torch.arange(6)
        history = CorrectnessHistory(6, 'cpu')
        recipe = phase_recipe('pilot')
        recipe.update(mixup_weight=.3, crl_weight=.2, pair_weight=.7)
        loss, components, *_ = loss_step(model, images, images * .7, labels, labels, history,
                                         RandomStreams(142, 'cpu'), recipe, 'combined', True, 1)
        expected = components['ce'] + .3 * components['mixup'] + .2 * components['crl'] + .5 * components['augmented_ce'] + .7 * components['pair']
        torch.testing.assert_close(loss, expected)
        self.assertEqual(recipe['cosine_T_max'], 60)
        self.assertEqual(recipe['swa_start'], 36)
        self.assertEqual(recipe['auxiliary_warmup_epochs'], 6)

    def test_two_sam_steps_freeze_correctness_and_align_all_sampling_streams(self):
        torch.manual_seed(142)
        initial = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        pixels = torch.randint(256, (9, 3, 32, 32), dtype=torch.uint8)
        labels = torch.arange(9)
        digests = []
        from src import sure_extensions
        original_step = sure_extensions.loss_step
        seen = []

        def traced_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            seen.append(result[4])
            return result

        for variant in VARIANTS:
            model = copy.deepcopy(initial)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
            history = CorrectnessHistory(9, 'cpu')
            streams = RandomStreams(142, 'cpu')
            recipe = phase_recipe('smoke')
            recipe.update(batch_size=4, auxiliary_warmup_epochs=0)
            with patch('src.sure_extensions.loss_step', side_effect=traced_step):
                record = train_epoch(model, pixels, labels, streams, optimizer, history, 1, recipe, variant)
            self.assertEqual(record['bn_forward_updates'], 12 if variant == 'sure' else 18)
            self.assertEqual(record['samples'], 9)
            self.assertEqual(record['sam_steps'], 3)
            self.assertEqual(int(history.counts.sum()), record['correct_predictions'])
            digests.append((record['first_batch_sha256'], streams.digests()))
            if variant != 'sure':
                self.assertIs(seen[-4], seen[-3])
                self.assertIs(seen[-2], seen[-1])
        for digest in digests[1:]:
            self.assertEqual(digest, digests[0])

    def test_first_sam_direction_survives_changed_second_step_answers(self):
        model = nn.Linear(4, 10)
        weak = torch.randn(5, 4)
        augmented = torch.randn(5, 4)
        labels = torch.arange(5)
        history = CorrectnessHistory(5, 'cpu')
        context = {'direction': torch.tensor([1., -1., 0., 1., 0.]),
                   'shift': 1, 'correct_weak': torch.zeros(5, dtype=torch.bool),
                   'correct_augmented': torch.ones(5, dtype=torch.bool),
                   'same_image_direction': torch.tensor([1., -1., 0., 1., 0.])}
        with patch('src.sure_extensions.pair_context', side_effect=AssertionError('First-step correctness was recomputed')):
            _, components, logits, augmented_logits, saved = loss_step(
                model, weak, augmented, labels, labels, history, RandomStreams(142, 'cpu'),
                phase_recipe('pilot'), 'combined', True, 1, context)
        self.assertIs(saved, context)
        expected = pair_loss(logits, augmented_logits, context, 'paired', .05)
        torch.testing.assert_close(components['pair'], expected)


if __name__ == '__main__':
    unittest.main()
