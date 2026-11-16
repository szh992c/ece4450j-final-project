import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from src.confidence_heads import (
    ConfidenceHead, FAMILIES, SEEDS, family_metrics, initialize_head, objective,
    predict_head, targets_from_logits, train_head,
)


class ConfidenceHeadTests(unittest.TestCase):
    def test_audit_rejects_omitted_conditions_even_with_valid_manifest(self):
        from scripts.audit_confidence_heads import audit
        for kind, missing_results in [('full-representation-head-followup-v1', {}),
            ('full-representation-head-development-v1', {'validation_clean': {}})]:
            with tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                config = json.dumps({'kind': kind}).encode()
                (run/'config.json').write_bytes(config)
                manifest = json.dumps({'config.json': hashlib.sha256(config).hexdigest()}).encode()
                (run/'manifest.json').write_bytes(manifest)
                (run/'summary.json').write_text(json.dumps({'manifest_sha256': hashlib.sha256(manifest).hexdigest(),
                                                          'results': missing_results}), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'condition set'):
                    audit(SimpleNamespace(run=run, device='cpu'), run/'audit', None)

    def test_tcp_is_true_class_probability_not_maximum(self):
        correct, tcp = targets_from_logits(np.log([[.9, .1], [.9, .1]]), np.array([0, 1]))
        np.testing.assert_array_equal(correct, [1, 0])
        np.testing.assert_allclose(tcp, [.9, .1])
        with self.assertRaises(ValueError):
            targets_from_logits([[1., 0.]], np.array([2]))

    def test_mlp_targets_share_identical_initialization(self):
        a = initialize_head('MLP-BCE', 512, 42, .95, 'cpu')
        b = initialize_head('MLP-TCP', 512, 42, .95, 'cpu')
        for key in a.state_dict():
            torch.testing.assert_close(a.state_dict()[key], b.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(sum(x.numel() for x in a.parameters()), 32897)
        self.assertEqual(sum(x.numel() for x in ConfidenceHead('Linear-BCE').parameters()), 513)

    def test_objectives_use_different_supervision(self):
        logits = torch.tensor([0., 0.], requires_grad=True)
        y = torch.tensor([1., 0.]); tcp = torch.tensor([.6, .2])
        self.assertAlmostEqual(objective(logits, y, tcp, 'MLP-TCP').item(), .05, places=6)
        self.assertAlmostEqual(objective(logits, y, tcp, 'MLP-BCE').item(), np.log(2), places=6)
        objective(logits, y, tcp, 'MLP-TCP').backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_training_scaler_and_predictions_are_reproducible_without_rng_side_effect(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(40, 5)); y = np.tile([0, 1], 20); tcp = .1+.8*y
        first = train_head(x, y, tcp, 'MLP-BCE', 42, (2, 4))
        second = train_head(x, y, tcp, 'MLP-BCE', 42, (4,))
        np.testing.assert_allclose(first[4]['mean'].numpy(), x.mean(axis=0), atol=1e-14)
        np.testing.assert_array_equal(predict_head(first[4], x), predict_head(second[4], x))
        before = torch.get_rng_state().clone()
        predict_head(first[4], x+100)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)

    def test_family_aggregation_averages_metrics_without_ensembling_scores(self):
        metrics = {'C-LR': {'risk': .2}, 'MSP': {'risk': .3}, 'Margin': {'risk': .3}, 'Prototype-only': {'risk': .3}}
        for family in FAMILIES:
            for seed, risk in zip(SEEDS, [.1, .2, .3]):
                metrics[f'{family}-s{seed}'] = {'risk': risk}
        draws = np.tile(np.array([m['risk'] for m in metrics.values()])[None, :, None], (4, 1, 1))
        families, comparisons = family_metrics(metrics, draws, ('risk',))
        self.assertAlmostEqual(families['MLP-BCE']['risk']['mean'], .2)
        self.assertAlmostEqual(families['MLP-BCE']['risk']['seed_std'], .1)
        self.assertAlmostEqual(comparisons['MLP-BCE minus C-LR']['risk']['delta'], 0)

    def test_undefined_risk_is_preserved_for_one_or_all_seeds(self):
        for undefined in (1, 3):
            metrics = {'C-LR': {'frozen_risk': .1}, 'MSP': {'frozen_risk': .1},
                       'Margin': {'frozen_risk': .1}, 'Prototype-only': {'frozen_risk': .1}}
            for family in FAMILIES:
                for index, seed in enumerate(SEEDS):
                    metrics[f'{family}-s{seed}'] = {'frozen_risk': None if index < undefined else .2}
            draws = np.zeros((2, len(metrics), 1))
            for index, values in enumerate(metrics.values()):
                draws[:, index, 0] = np.nan if values['frozen_risk'] is None else values['frozen_risk']
            families, comparisons = family_metrics(metrics, draws, ('frozen_risk',))
            self.assertIsNone(families['MLP-TCP']['frozen_risk']['mean'])
            self.assertIsNone(families['MLP-TCP']['frozen_risk']['seed_std'])
            self.assertEqual(families['MLP-TCP']['frozen_risk']['undefined_models'], undefined)
            self.assertEqual(len(families['MLP-TCP']['frozen_risk']['per_seed_or_baseline']), 3)
            self.assertIsNone(comparisons['MLP-TCP minus C-LR']['frozen_risk']['delta'])
            self.assertEqual(comparisons['MLP-TCP minus C-LR']['frozen_risk']['undefined_replicates'], 2)


if __name__ == '__main__':
    unittest.main()
