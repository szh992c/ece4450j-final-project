import unittest
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
import torch

from src.early_exit import FrozenEarlyExit, SDNInternalClassifier
from src.early_exit_reliability import a_features, output_features
from src.early_exit_runtime import EarlyExitRuntime, FixedAScorer, cpu_msp, cpu_margin
from src.models import build_classifier


def scorer_fixture():
    rng = np.random.default_rng(71)
    prototypes = rng.normal(size=(10, 512))
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    model = SimpleNamespace(coef_=np.array([[.7, -.2, .4, 1.1]]), intercept_=np.array([-.3]))
    bundle = {'columns': {'A': [0, 1, 2, 3]}, 'models': {'A': model},
              'scaler': SimpleNamespace(mean_=np.array([.8, .4, 3., .1]), scale_=np.array([.2, .3, 2., .5]))}
    return FixedAScorer(bundle, prototypes, 'cpu'), bundle, prototypes


class EarlyExitRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fixed_scores_match_reference_and_tensor_float64(self):
        scorer, bundle, prototypes = scorer_fixture()
        rng = np.random.default_rng(99)
        z = rng.normal(size=(33, 10)).astype(np.float32) * 9
        h = rng.normal(size=(33, 512)).astype(np.float32)
        x = a_features(z, h, prototypes)
        expected = 1 - expit(((x-bundle['scaler'].mean_)/bundle['scaler'].scale_)
                            @ bundle['models']['A'].coef_[0] + bundle['models']['A'].intercept_[0])
        np.testing.assert_allclose(scorer.cpu(z, h), expected, rtol=0, atol=1e-12)
        value = scorer.tensor(torch.from_numpy(z), torch.from_numpy(h))
        self.assertEqual(value.dtype, torch.float64)
        np.testing.assert_allclose(value.numpy(), expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(cpu_msp(z), output_features(z)[:, 0], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(cpu_margin(z), -output_features(z)[:, 2])

    def test_variants_preserve_branch_outputs_and_skip_suffix(self):
        scorer, _, _ = scorer_fixture()
        teacher = build_classifier().eval().requires_grad_(False)
        head = SDNInternalClassifier('layer3').eval()
        model = FrozenEarlyExit(teacher, head)
        images = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
        for version in ('v1', 'v2'):
            runtime = EarlyExitRuntime(teacher, {42: model}, scorer, version, threshold=.15)
            for mode in ('all', 'closed', 'normal'):
                calls = []
                hook = teacher.layer4.register_forward_hook(lambda m, i, o: calls.append(len(i[0])))
                got = runtime.infer('E-A', images, mode=mode)
                hook.remove()
                survivors = int((~got['early']).sum())
                self.assertEqual(calls, [survivors] if survivors else [])
                x = images.float()/255*2-1
                threshold = 0. if mode == 'all' else None if mode == 'closed' else .15
                reference = model.infer(x, lambda z: cpu_msp(z), threshold,
                                        lambda z, h, e: scorer.cpu(z, h), np.inf)
                for key in ('prediction', 'early', 'accepted', 'exit'):
                    np.testing.assert_array_equal(got[key], reference[key])
                np.testing.assert_allclose(got['logits'], reference['logits'], rtol=0, atol=1e-5)
                np.testing.assert_allclose(got['final_score'], reference['final_score'], rtol=0,
                                           atol=1e-8, equal_nan=True)
            self.assertEqual(runtime.infer('E-A', images[:0])['logits'].shape, (0, 10))

    def test_zero_norm_features_fail_instead_of_silent_nan_rejection(self):
        scorer, _, _ = scorer_fixture()
        teacher = build_classifier().eval().requires_grad_(False)
        routes = {42: FrozenEarlyExit(teacher, SDNInternalClassifier('layer3')).eval()}
        for version in ('v1', 'v2'):
            runtime = EarlyExitRuntime(teacher, routes, scorer, version)
            with self.assertRaises(ValueError):
                runtime.score('F-A', torch.ones(2, 10), torch.zeros(2, 512))


if __name__ == '__main__':
    unittest.main()
