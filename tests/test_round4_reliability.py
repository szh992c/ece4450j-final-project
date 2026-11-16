import unittest

import numpy as np
import torch

from src.auxiliary_classifier import build_auxiliary, training_views

from src.round4_reliability import auxiliary_signals, checked_pairs, fit_fusion, grouped_folds, predict_fusion


class GroupedFusionTests(unittest.TestCase):
    def records(self):
        rng = np.random.default_rng(42)
        return {'features': rng.normal(size=(300, 8)), 'correct': np.tile([0, 1, 1], 100),
                'targets': np.repeat(np.arange(10), 30), 'original_image_id': np.arange(500, 800)}

    def test_paired_views_remain_in_same_original_fold(self):
        clean = self.records()
        augmented = {**clean, 'features': clean['features']+1}
        checked_pairs(clean, augmented)
        seen = []
        for train, held in grouped_folds(clean, 5, 123):
            self.assertEqual(len(set(clean['original_image_id'][train])&set(augmented['original_image_id'][held])), 0)
            seen.extend(held)
        np.testing.assert_array_equal(np.sort(seen), np.arange(300))
        with self.assertRaises(ValueError):
            checked_pairs(clean, {**augmented, 'original_image_id': augmented['original_image_id'][::-1]})

    def test_scaler_uses_only_training_fold_and_inference_does_not_change_it(self):
        r = self.records()
        train = np.arange(200)
        model = fit_fusion(r['features'][train], r['correct'][train], [0, 1, 2])
        np.testing.assert_array_equal(model['scaler'].mean_, r['features'][train].mean(axis=0))
        before = model['scaler'].mean_.copy()
        predict_fusion(model, r['features'][200:]+1000)
        np.testing.assert_array_equal(before, model['scaler'].mean_)

    def test_shallow_tree_can_learn_conditional_signal_missed_by_linear_fusion(self):
        rng = np.random.default_rng(19)
        x = rng.uniform(-1, 1, size=(1500, 2))
        y = (x[:, 0]*x[:, 1] > 0).astype(int)
        linear = fit_fusion(x[:1000], y[:1000], [0, 1])
        tree = fit_fusion(x[:1000], y[:1000], [0, 1], {'max_depth': 3, 'min_samples_leaf': 30, 'max_iter': 200})
        self.assertLess(np.mean((predict_fusion(linear, x[1000:]) >= .5) == y[1000:]), .65)
        self.assertGreater(np.mean((predict_fusion(tree, x[1000:]) >= .5) == y[1000:]), .85)


class AuxiliarySignalTests(unittest.TestCase):
    def test_auxiliary_is_small_and_training_views_are_seeded_without_mutation(self):
        torch.set_num_threads(2)
        model = build_auxiliary()
        self.assertLess(sum(p.numel() for p in model.parameters()), 300000)
        pixels = torch.arange(3*32*32, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(1, 3, 32, 32).repeat(2, 1, 1, 1)
        before = pixels.clone()
        torch.manual_seed(72)
        first = training_views(pixels)
        torch.manual_seed(72)
        torch.testing.assert_close(first, training_views(pixels), rtol=0, atol=0)
        torch.testing.assert_close(pixels, before, rtol=0, atol=0)
        self.assertGreaterEqual(first.min(), -1)
        self.assertLessEqual(first.max(), 1)
        logits = model(first)
        self.assertEqual(tuple(logits.shape), (2, 10))
        logits.square().mean().backward()
        self.assertGreater(model.stem[0].weight.grad.abs().sum(), 0)

    def test_support_refers_to_main_prediction_and_disagreement_has_right_direction(self):
        main = np.log([[.9, .1], [.9, .1]])
        auxiliary = np.log([[.9, .1], [.1, .9]])
        x = auxiliary_signals(main, auxiliary)
        np.testing.assert_allclose(x[:, 0], [.9, .1])
        np.testing.assert_array_equal(x[:, 1], [0, 1])
        self.assertAlmostEqual(x[0, 2], 0)
        self.assertGreater(x[1, 2], 0)
        with self.assertRaises(ValueError):
            auxiliary_signals(main, auxiliary[:1])


if __name__ == '__main__':
    unittest.main()
