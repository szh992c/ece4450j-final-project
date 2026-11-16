import ast
import copy
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from src.early_exit import FrozenEarlyExit, SDNInternalClassifier, author_sdn_predictions
from src.early_exit_reliability import cutoff_at_90, risk90, simulate, split_reliability
from src.models import build_classifier


def reference_head():
    root = Path(__file__).resolve().parents[1] / 'third_party/sdn'
    source = root / 'upstream/aux_funcs.py'
    expected = json.loads((root / 'UPSTREAM.json').read_text())['files']['aux_funcs.py']['sha256']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    tree = ast.parse(source.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in ('feature_reduction_formula', 'InternalClassifier')]
    scope = {'nn': nn, 'torch': torch}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), scope)
    return scope['InternalClassifier']


class EarlyExitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_author_output_loss_gradient_and_adam_step(self):
        reference = reference_head()
        for position, size, channels in [('layer2', 16, 128), ('layer3', 8, 256)]:
            head = SDNInternalClassifier(position).double()
            original = reference(size, channels, 10).double()
            original.load_state_dict(head.state_dict())
            x, target = torch.randn(4, channels, size, size, dtype=torch.float64), torch.arange(4)
            a, b = head(x), original(x)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            loss_a, loss_b = nn.functional.cross_entropy(a, target), nn.CrossEntropyLoss()(b, target)
            torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
            oa = torch.optim.Adam(head.parameters(), lr=.001, weight_decay=.0001)
            ob = torch.optim.Adam(original.parameters(), lr=.001, weight_decay=.0001)
            loss_a.backward(); loss_b.backward()
            for p, q in zip(head.parameters(), original.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
            oa.step(); ob.step()
            for p, q in zip(head.parameters(), original.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_frozen_training_and_disabled_exit_equivalence(self):
        for position in ('layer2', 'layer3'):
            backbone = build_classifier()
            before = copy.deepcopy(backbone.state_dict())
            model = FrozenEarlyExit(backbone, SDNInternalClassifier(position)).train()
            x = torch.randn(3, 3, 32, 32)
            early, final, _ = model(x)
            nn.functional.cross_entropy(early, torch.arange(3)).backward()
            optimizer = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.0001)
            optimizer.step()
            self.assertFalse(backbone.training)
            self.assertTrue(all(p.grad is None for p in backbone.parameters()))
            for key, value in before.items():
                torch.testing.assert_close(value, backbone.state_dict()[key], rtol=0, atol=0)
            result = model.infer(x, lambda z: np.ones(len(z)), None,
                                 lambda z, h, e: np.zeros(len(z)), 0)
            with torch.no_grad():
                reference = backbone(x).numpy()
            np.testing.assert_allclose(result['logits'], reference, rtol=0, atol=0)
            np.testing.assert_array_equal(result['prediction'], reference.argmax(1))

    def test_real_prefix_once_suffix_only_survivors_and_order(self):
        model = FrozenEarlyExit(build_classifier(), SDNInternalClassifier('layer2')).eval()
        x = torch.randn(5, 3, 32, 32)
        early, final, _ = model(x)
        for probabilities, survivor_count in [(np.ones(5), 0), (np.zeros(5), 5),
                                                (np.array([1., 0., 1., 0., 1.]), 2)]:
            calls = []
            a = model.backbone.conv1.register_forward_hook(lambda m, i, o: calls.append(('prefix', len(i[0]))))
            b = model.backbone.layer3.register_forward_hook(lambda m, i, o: calls.append(('suffix', len(i[0]))))
            result = model.infer(x, lambda z: probabilities, .9,
                                 lambda z, h, e: np.zeros(len(z)), 0)
            a.remove(); b.remove()
            self.assertEqual(calls, [('prefix', 5)] + ([('suffix', survivor_count)] if survivor_count else []))
            expected = np.where((probabilities >= .9)[:, None], early.detach().numpy(), final.numpy())
            np.testing.assert_allclose(result['logits'], expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(result['prediction'], expected.argmax(1))
            simulated = simulate(early.detach().numpy(), final.numpy(), probabilities, .9, np.zeros(5), 0)
            np.testing.assert_array_equal(result['accepted'], simulated['accepted'])
        empty = model.infer(x[:0], lambda z: None, .9, lambda *args: None, 0)
        self.assertEqual(empty['logits'].shape, (0, 10))

    def test_author_fallback_differs_from_project(self):
        early = np.array([[10., 0.], [0., 0.]])
        final = np.array([[0., 1.], [0., 10.]])
        np.testing.assert_array_equal(author_sdn_predictions(early, final, 1.), [0, 1])
        result = simulate(early, final, np.array([.99, .5]), None, np.zeros(2), 0)
        np.testing.assert_array_equal(result['prediction'], [1, 1])

    def test_early_answers_protected_and_new_correctness_used(self):
        targets = np.zeros(10, dtype=int)
        prediction = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        early = np.array([True] + [False] * 9)
        scores = np.arange(10, dtype=float)
        self.assertAlmostEqual(risk90(prediction, targets, early, scores), 1 / 9)
        early[:] = True
        self.assertIsNone(risk90(prediction, targets, early, scores))
        with self.assertRaises(ValueError):
            cutoff_at_90(early, scores)
        early[-1] = False
        self.assertEqual(cutoff_at_90(early, scores), -np.inf)

    def test_grouped_split_is_fixed_and_disjoint(self):
        ids = np.arange(6000)
        labels = np.repeat(np.arange(10), 600)
        correct = (ids % 20 != 0).astype(int)
        split, scheme = split_reliability(ids, labels, correct)
        self.assertEqual(scheme, 'true_class_x_original_correctness')
        self.assertEqual([len(split[k]) for k in ('fit', 'policy', 'check')], [3000, 1500, 1500])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), ids)
        repeated, _ = split_reliability(ids, labels, correct)
        for key in split:
            np.testing.assert_array_equal(split[key], repeated[key])


if __name__ == '__main__':
    unittest.main()
