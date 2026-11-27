import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.sure_training import (CorrectnessHistory, CosineClassifier, SAM, ranking_loss,
                               mixup_data, sure_loss, update_swa_bn, save_resume, restore_resume)


class SURETrainingTests(unittest.TestCase):
    def test_cosine_and_regmixup_use_true_class_labels(self):
        torch.manual_seed(142)
        head = CosineClassifier(nn.Linear(4, 10))
        x = torch.randn(6, 4)
        expected = 8 * torch.nn.functional.normalize(x, dim=1) @ torch.nn.functional.normalize(head.weight, dim=1).T
        torch.testing.assert_close(head(x), expected)
        np.random.seed(3)
        y = torch.arange(6)
        mixed, other, lam = mixup_data(x, y)
        self.assertEqual(sorted(other.tolist()), y.tolist())
        torch.testing.assert_close(mixed, lam * x + (1 - lam) * x[other])
        history = CorrectnessHistory(6, 'cpu')
        with patch('src.sure_training.mixup_data', return_value=(mixed, other, lam)):
            loss, (ce, mix, crl), logits = sure_loss(head, x, y, y, history)
        z = head(mixed)
        expected_mix = lam * nn.functional.cross_entropy(z, y) + (1 - lam) * nn.functional.cross_entropy(z, other)
        torch.testing.assert_close(mix, expected_mix)
        torch.testing.assert_close(loss, ce + .5 * mix + .5 * crl)
        self.assertEqual(crl.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_rank_history_matches_author_value_and_gradient(self):
        history = CorrectnessHistory(5, 'cpu')
        history.counts.copy_(torch.tensor([0, 1, 4, 2, 4]))
        history.max_correctness = 4
        ids = torch.tensor([4, 0, 2, 1])
        z = torch.randn(4, 10, requires_grad=True)
        a = ranking_loss(z, ids, history)
        conf = z.softmax(1).amax(1)
        target, margin = history.target_margin(ids)
        b = nn.MarginRankingLoss(margin=0)(conf, conf.roll(-1) + margin / (target + 1e-7), target)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, z, retain_graph=True)[0], torch.autograd.grad(b, z)[0])
        history.update(ids, torch.tensor([True, False, True, False]))
        self.assertEqual(history.counts.tolist(), [0, 1, 5, 2, 5])
        history.counts.fill_(4)
        self.assertEqual(ranking_loss(z, ids, history).item(), 0)

    def test_sam_restores_perturbation_and_saves_sgd_momentum(self):
        parameter = nn.Parameter(torch.tensor([1., -2.]))
        optimizer = torch.optim.SGD([parameter], lr=.1, momentum=.9, weight_decay=.01)
        sam = SAM(optimizer)
        original = parameter.detach().clone()
        parameter.square().sum().backward()
        norm = sam.first_step()
        self.assertAlmostEqual(float((parameter.detach() - original).norm()), .05, places=6)
        second_grad = 2 * parameter.detach().clone()
        parameter.square().sum().backward()
        sam.second_step()
        torch.testing.assert_close(parameter, original - .1 * (second_grad + .01 * original))
        self.assertTrue('momentum_buffer' in optimizer.state[parameter])
        self.assertEqual(sam.original, {})

    def test_swa_bn_is_train_only_and_validation_does_not_update(self):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
        swa = torch.optim.swa_utils.AveragedModel(model)
        swa.update_parameters(model)
        train = torch.full((5, 3, 32, 32), 32, dtype=torch.uint8)
        gen = torch.Generator().manual_seed(142)
        receipt = update_swa_bn(swa, train, gen, batch_size=2)
        self.assertEqual(receipt['samples'], 5)
        self.assertEqual(int(swa.module[0].num_batches_tracked), 3)
        before = copy.deepcopy(swa.state_dict())
        swa.eval()
        with torch.no_grad():
            swa(torch.ones(3, 3, 32, 32))
        for name in before:
            torch.testing.assert_close(before[name], swa.state_dict()[name], rtol=0, atol=0)

    def test_recovery_preserves_sgd_swa_history_and_random_states(self):
        torch.manual_seed(4)
        np.random.seed(4)
        model = nn.Linear(4, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 200)
        swa = torch.optim.swa_utils.AveragedModel(model)
        sched = torch.optim.swa_utils.SWALR(optimizer, .05)
        gen = torch.Generator().manual_seed(4)
        history = CorrectnessHistory(8, 'cpu')
        model(torch.ones(2, 4)).square().sum().backward()
        optimizer.step(); cosine.step(); swa.update_parameters(model)
        history.counts[3] = 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'resume.pt'
            config = {'train_ids': [1, 7, 9], 'recipe': 'fixed'}
            save_resume(path, model, optimizer, cosine, swa, sched, gen, history, 1, [{'epoch': 1}], None, config)
            expected = (torch.rand(4), np.random.rand(4), torch.randperm(8, generator=gen))
            history.counts.zero_()
            finished, records, _ = restore_resume(path, model, optimizer, cosine, swa, sched, gen, history, config)
            self.assertEqual(finished, 1)
            self.assertEqual(records, [{'epoch': 1}])
            torch.testing.assert_close(torch.rand(4), expected[0], rtol=0, atol=0)
            np.testing.assert_array_equal(np.random.rand(4), expected[1])
            torch.testing.assert_close(torch.randperm(8, generator=gen), expected[2], rtol=0, atol=0)
            self.assertEqual(history.counts[3], 1)
            self.assertEqual(int(swa.n_averaged), 1)
            self.assertTrue(all('momentum_buffer' in x for x in optimizer.state.values()))
            with self.assertRaises(ValueError):
                restore_resume(path, model, optimizer, cosine, swa, sched, gen, history, {'train_ids': [2]})


if __name__ == '__main__':
    unittest.main()
