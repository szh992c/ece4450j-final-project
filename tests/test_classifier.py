import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data import load_or_create_splits, make_splits
from src.models import build_classifier
from src.train_classifier import run_epoch


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.targets = np.repeat(np.arange(10), 5000).tolist()

    def test_disjoint_complete_stratified_and_reproducible(self):
        splits = make_splits(self.targets, seed=42)
        self.assertEqual(splits, make_splits(self.targets, seed=42))
        self.assertNotEqual(splits, make_splits(self.targets, seed=43))
        all_indices = []
        for name, size in [('classifier_train', 40000),
                           ('reliability_train', 6000), ('validation', 4000)]:
            self.assertEqual(len(splits[name]), size)
            counts = np.bincount(np.asarray(self.targets)[splits[name]])
            np.testing.assert_array_equal(counts, np.full(10, size // 10))
            all_indices.extend(splits[name])
        self.assertEqual(sorted(all_indices), list(range(50000)))

    def test_existing_manifest_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'splits.json'
            expected = load_or_create_splits(path, self.targets, 42)
            self.assertEqual(expected, load_or_create_splits(path, self.targets, 42))
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                load_or_create_splits(path, self.targets, 43)
            self.assertEqual(path.read_bytes(), original)

    def test_unexpected_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            make_splits([0] * 50000, 42)


class ModelTests(unittest.TestCase):
    def test_cifar_shape_and_training_gradient(self):
        model = build_classifier()
        self.assertEqual(model.conv1.kernel_size, (3, 3))
        self.assertEqual(model.conv1.stride, (1, 1))
        self.assertIsInstance(model.maxpool, torch.nn.Identity)
        logits = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (2, 10))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 9])).backward()
        self.assertTrue(torch.isfinite(model.fc.weight.grad).all())

    def test_validation_preserves_parameters_and_batchnorm_state(self):
        model = build_classifier()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        images = torch.randn(2, 3, 32, 32)
        result = run_epoch(model, [(images, torch.tensor([0, 9]))], torch.device('cpu'))
        self.assertEqual(result['samples'], 2)
        self.assertFalse(model.training)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)


if __name__ == '__main__':
    unittest.main()
