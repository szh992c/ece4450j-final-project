import unittest

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from src import early_error_runtime
from src.early_error import predict_error, summary_features
from src.reliability_features import make_reliability_features


def frozen_lr(coefficients, intercept):
    model = LogisticRegression()
    model.coef_ = np.asarray([coefficients], dtype=np.float64)
    model.intercept_ = np.array([intercept], dtype=np.float64)
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = len(coefficients)
    return model


def bundles():
    detector = {'family': 'D1', 'target': 'final_error',
        'scaler': StandardScaler().fit([[-1.] * 3, [1.] * 3]),
        'model': frozen_lr([0., 0., 1.], -2.)}
    rm = {'scaler': StandardScaler().fit([[-1.] * 4, [1.] * 4]),
        'models': {'RM-Clean': frozen_lr([.1, -.2, .3, .4], -.5)},
        'feature_indices': {'RM-Clean': [0, 1, 2, 3]}}
    return detector, rm


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix_bn = torch.nn.BatchNorm2d(256)
        self.layer4 = torch.nn.Identity()
        self.fc = torch.nn.Linear(512, 10)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.bias.zero_()
            self.fc.weight[0, 0] = 1.
            self.fc.bias[0], self.fc.bias[1] = .3, .2


class TinyRoute(torch.nn.Module):
    position = 'layer3'

    def __init__(self):
        super().__init__()
        self.backbone = TinyBackbone()
        self.head = torch.nn.Sequential(torch.nn.Flatten(1), torch.nn.Linear(256, 10))
        with torch.no_grad():
            self.head[1].weight.zero_()
            self.head[1].bias.zero_()
            self.head[1].weight[0, 0] = 2.
            self.head[1].bias[0] = 2.

    def prefix(self, images):
        signal = images[:, :1, :1, :1].expand(-1, 256, -1, -1)
        return self.backbone.prefix_bn(signal)

    def suffix(self, features):
        remaining = self.backbone.layer4(features).flatten(1)
        pooled = torch.cat((remaining, remaining), dim=1)
        return self.backbone.fc(pooled), pooled


class EarlyErrorRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_full_score_is_formal_rm_error_probability(self):
        _, rm = bundles()
        logits = np.array([[2., 1., 0.], [-1., 3., .5]], dtype=np.float32)
        pooled = np.array([[3., 4.], [0., 2.]], dtype=np.float32)
        features = make_reliability_features(logits, pooled)
        expected = 1 - expit(features @ np.array([.1, -.2, .3, .4]) - .5)
        actual = early_error_runtime.full_score(rm, logits, pooled)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)

    def test_all_rejection_and_empty_inputs_never_execute_the_suffix_or_invent_final_outputs(self):
        detector, rm = bundles()
        route = TinyRoute()
        state = {name: value.clone() for name, value in route.state_dict().items()}
        runtime = early_error_runtime.EarlyErrorRuntime(route, detector, rm, 0., .5)
        calls = {'prefix': [], 'head': [], 'layer4': [], 'fc': []}
        hooks = [module.register_forward_hook(
            lambda module, inputs, output, key=key: calls[key].append(len(inputs[0])))
            for key, module in (('prefix', route.backbone.prefix_bn), ('head', route.head),
                                ('layer4', route.backbone.layer4), ('fc', route.backbone.fc))]
        try:
            images = torch.full((3, 3, 32, 32), 128, dtype=torch.uint8)
            result = runtime.infer(images)
            self.assertEqual(calls, {'prefix': [3], 'head': [3], 'layer4': [], 'fc': []})
            np.testing.assert_array_equal(result['early_rejected'], [True] * 3)
            np.testing.assert_array_equal(result['accepted'], [False] * 3)
            np.testing.assert_array_equal(result['prediction_valid'], [False] * 3)
            self.assertEqual(result['prediction'].tolist(), [None] * 3)
            self.assertEqual(result['decision_stage'].tolist(), ['layer3'] * 3)
            self.assertTrue(np.isnan(result['logits']).all())
            self.assertTrue(np.isnan(result['final_error_score']).all())
            self.assertTrue(np.isfinite(result['early_error_score']).all())
            empty = runtime.infer(images[:0])
            self.assertEqual(empty['logits'].shape, (0, 10))
            self.assertEqual(empty['prediction'].shape, (0,))
            self.assertEqual(calls, {'prefix': [3], 'head': [3], 'layer4': [], 'fc': []})
        finally:
            for hook in hooks:
                hook.remove()
        self.assertFalse(route.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in route.parameters()))
        for name, value in route.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]), name)

    def test_partial_and_closed_gates_reuse_one_prefix_and_preserve_original_order(self):
        detector, rm = bundles()
        route = TinyRoute().eval()
        pixels = torch.tensor([192, 0, 255, 64, 128], dtype=torch.uint8)
        images = pixels[:, None, None, None].expand(-1, 3, 32, 32).clone()
        with torch.inference_mode():
            feature = route.prefix(images.float() / 255 * 2 - 1)
            head = route.head(feature).numpy()
            final, pooled = route.suffix(feature)
        expected_early_score = predict_error(detector, summary_features(head))
        expected_final_score = early_error_runtime.full_score(rm, final.numpy(), pooled.numpy())
        early_cutoff = float(np.sort(expected_early_score)[2])
        rejected = expected_early_score >= early_cutoff
        self.assertEqual(int(rejected.sum()), 3)
        final_cutoff = float(np.median(expected_final_score))
        runtime = early_error_runtime.EarlyErrorRuntime(route, detector, rm, early_cutoff, final_cutoff)
        calls = {'prefix': [], 'head': [], 'layer4': [], 'fc': []}
        hooks = [module.register_forward_hook(
            lambda module, inputs, output, key=key: calls[key].append(len(inputs[0])))
            for key, module in (('prefix', route.backbone.prefix_bn), ('head', route.head),
                                ('layer4', route.backbone.layer4), ('fc', route.backbone.fc))]
        try:
            result = runtime.infer(images)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(calls, {'prefix': [5], 'head': [5], 'layer4': [2], 'fc': [2]})
        np.testing.assert_array_equal(result['early_rejected'], rejected)
        np.testing.assert_array_equal(result['prediction_valid'], ~rejected)
        np.testing.assert_allclose(result['early_error_score'], expected_early_score, rtol=0, atol=0)
        np.testing.assert_allclose(result['logits'][~rejected], final.numpy()[~rejected], rtol=0, atol=1e-6)
        np.testing.assert_allclose(result['final_error_score'][~rejected],
                                   expected_final_score[~rejected], rtol=0, atol=1e-8)
        self.assertTrue(np.isnan(result['logits'][rejected]).all())
        self.assertEqual(result['prediction'][rejected].tolist(), [None] * 3)
        np.testing.assert_array_equal(result['prediction'][~rejected], final.numpy().argmax(1)[~rejected])
        np.testing.assert_array_equal(result['accepted'], ~rejected & (expected_final_score <= final_cutoff))
        closed = early_error_runtime.EarlyErrorRuntime(route, detector, rm, None, final_cutoff)
        result_closed = closed.infer(images.float() / 255)
        np.testing.assert_array_equal(result_closed['early_rejected'], np.zeros(5, dtype=bool))
        np.testing.assert_allclose(result_closed['logits'], final.numpy(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(result_closed['final_error_score'], expected_final_score, rtol=0, atol=1e-8)
        single_results = [runtime.infer(images[index:index + 1]) for index in range(5)]
        for key in ('prediction', 'prediction_valid', 'accepted', 'early_rejected', 'decision_stage'):
            np.testing.assert_array_equal(result[key], np.concatenate([value[key] for value in single_results]))

    def test_full_baseline_omits_detector_and_preserves_rm_threshold_equality(self):
        detector, rm = bundles()
        route = TinyRoute()
        runtime = early_error_runtime.EarlyErrorRuntime(route, detector, rm, 0., .5)
        images = np.full((2, 3, 32, 32), 64, dtype=np.uint8)
        calls = {'prefix': [], 'head': [], 'layer4': [], 'fc': []}
        hooks = [module.register_forward_hook(
            lambda module, inputs, output, key=key: calls[key].append(len(inputs[0])))
            for key, module in (('prefix', route.backbone.prefix_bn), ('head', route.head),
                                ('layer4', route.backbone.layer4), ('fc', route.backbone.fc))]
        try:
            full = runtime.full(images)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(calls, {'prefix': [2], 'head': [], 'layer4': [2], 'fc': [2]})
        self.assertTrue(full['prediction_valid'].all())
        self.assertFalse(full['early_rejected'].any())
        self.assertTrue(np.isnan(full['early_error_score']).all())
        self.assertTrue(np.isfinite(full['final_error_score']).all())
        self.assertEqual(runtime.early_cutoff, 0.)
        runtime.final_cutoff = float(full['final_error_score'][0])
        equality = runtime.full(images[:1])
        self.assertTrue(equality['accepted'][0])
        self.assertEqual(equality['decision'][0], 'accept')
        self.assertEqual(equality['decision_stage'][0], 'final')
        self.assertEqual(runtime.full(images[:0])['logits'].shape, (0, 10))

    def test_invalid_pixels_fail_before_model_execution(self):
        detector, rm = bundles()
        route = TinyRoute()
        runtime = early_error_runtime.EarlyErrorRuntime(route, detector, rm, None, .5)
        calls = []
        hook = route.backbone.prefix_bn.register_forward_hook(lambda module, inputs, output: calls.append(1))
        invalid = [np.zeros((1, 3, 32, 32), np.float64),
                   np.zeros((1, 32, 32, 3), np.uint8),
                   np.full((1, 3, 32, 32), -1., np.float32),
                   np.full((1, 3, 32, 32), 1.01, np.float32),
                   np.full((1, 3, 32, 32), np.nan, np.float32)]
        try:
            for pixels in invalid:
                with self.subTest(dtype=pixels.dtype, shape=pixels.shape):
                    with self.assertRaises(ValueError):
                        runtime.infer(pixels)
        finally:
            hook.remove()
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
