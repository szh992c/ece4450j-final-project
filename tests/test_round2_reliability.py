import unittest

import numpy as np
import torch

from src.geometry_reliability import build_reference, fit_models as fit_round1, predict_models as predict_round1
from src.round2_reliability import (
    class_distance_signals, fixed_views, fit_models, predict_models, stability_signals,
)


class DistanceTests(unittest.TestCase):
    def test_per_class_search_preserves_prediction_and_breaks_saturated_vote(self):
        bank = build_reference([[1., 0.], [.8, .6], [0., 1.], [-.6, .8]], [0, 0, 1, 1], [4, 2, 3, 1])
        result = class_distance_signals(bank, [[1., 0.], [1., 0.]], [0, 1], [10, 11], k=2)
        np.testing.assert_allclose(result['class_mean_distances'], [[.1, 1.3], [.1, 1.3]], atol=1e-14)
        np.testing.assert_allclose(result['predicted_class_distance'], [.1, 1.3], atol=1e-14)
        np.testing.assert_allclose(result['class_distance_margin'], [1.2, -1.2], atol=1e-14)

    def test_equal_neighbors_follow_ids_and_overlap_is_rejected(self):
        bank = build_reference([[1., 0.]] * 4, [0, 0, 1, 1], [4, 2, 3, 1])
        result = class_distance_signals(bank, [[1., 0.]], [0], [9], k=1)
        np.testing.assert_array_equal(result['neighbor_ids'], [[[2], [1]]])
        self.assertEqual(result['boundary_ties'], 2)
        with self.assertRaises(ValueError):
            class_distance_signals(bank, [[1., 0.]], [0], [2], k=1)
        with self.assertRaises(ValueError):
            class_distance_signals(bank, [[1., 0.]], [0], [9], k=3)


class StabilityTests(unittest.TestCase):
    def test_fixed_views_are_reproducible_and_do_not_mutate_pixels(self):
        pixels = torch.arange(3 * 32 * 32, dtype=torch.float32).reshape(1, 3, 32, 32) / (3 * 32 * 32 - 1)
        before = pixels.clone()
        views = fixed_views(pixels)
        self.assertEqual(tuple(views.shape), (1, 4, 3, 32, 32))
        torch.testing.assert_close(views[:, 0], pixels.flip(-1), rtol=0, atol=0)
        torch.testing.assert_close(views[:, 1, :, :, 2:], pixels[:, :, :, :-2], rtol=0, atol=0)
        torch.testing.assert_close(views[:, 1, :, :, 0], pixels[:, :, :, 2], rtol=0, atol=0)
        torch.testing.assert_close(views[:, 2], pixels * .9, rtol=0, atol=0)
        torch.testing.assert_close(views[:, 3], (pixels * 1.1).clamp(0, 1), rtol=0, atol=0)
        torch.testing.assert_close(pixels, before, rtol=0, atol=0)
        torch.testing.assert_close(views, fixed_views(pixels), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fixed_views(pixels + 2)

    def test_stability_uses_original_class_and_js_has_correct_direction(self):
        base = np.log([[.8, .2], [.8, .2]])
        transformed = np.log([[[.2, .8]] * 4, [[.9, .1]] * 4])
        result = stability_signals(base, transformed)
        np.testing.assert_allclose(result['probability_drop'], [.6, -.1], atol=1e-14)
        expected = .8 * np.log(.8 / .5) + .2 * np.log(.2 / .5)
        self.assertAlmostEqual(result['mean_js'][0], expected)
        self.assertTrue(np.all((result['mean_js'] >= 0) & (result['mean_js'] <= np.log(2))))
        unchanged = stability_signals(base, np.repeat(base[:, None], 4, axis=1))
        np.testing.assert_allclose(unchanged['probability_drop'], 0, atol=1e-15)
        np.testing.assert_allclose(unchanged['mean_js'], 0, atol=1e-15)
        with self.assertRaises(ValueError):
            stability_signals(base, transformed * np.nan)


class ModelTests(unittest.TestCase):
    def test_group_a_reproduces_previous_model_and_excludes_new_columns(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 8))
        y = (x[:, 2] + rng.normal(size=100) > 0).astype(int)
        fitted = fit_models(x, y)
        old = fit_round1(np.column_stack([x[:, :4], np.zeros(len(x))]), y)
        np.testing.assert_allclose(predict_models(fitted, x)['A'], predict_round1(old, np.column_stack([x[:, :4], np.zeros(len(x))]))['RM-3+Prototype'], atol=1e-10, rtol=0)
        altered = x.copy()
        altered[:, 4:] += 10
        np.testing.assert_array_equal(predict_models(fitted, x)['A'], predict_models(fitted, altered)['A'])
        means = fitted['scaler'].mean_.copy()
        predict_models(fitted, x + 20)
        np.testing.assert_array_equal(means, fitted['scaler'].mean_)
        self.assertEqual(fitted['scaler'].n_samples_seen_, 100)
        self.assertEqual([len(columns) for columns in fitted['columns'].values()], [4, 6, 6, 8])


if __name__ == '__main__':
    unittest.main()
