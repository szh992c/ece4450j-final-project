import pickle
import unittest

import numpy as np
from scipy.special import expit
import torch

from src import cross_layer_reliability as scoring


class CrossLayerTests(unittest.TestCase):
    def fixture(self, n=20):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(2, n, 16))
        y = (x[:, :, 0] > 0).astype(np.uint8)
        return x, y, np.arange(n)

    def test_features_use_three_aligned_heads_and_independent_js(self):
        z = np.zeros((2, 10))
        z[1, 0] = np.log(3)
        other = z.copy()
        other[1] = np.roll(other[1], 1)
        h = np.ones((2, 512))
        actual = scoring.cross_layer_features(z, other, z, h)
        self.assertEqual(actual.shape, (2, 16))
        self.assertAlmostEqual(actual[0, 0], .1)
        self.assertAlmostEqual(actual[0, 1], np.log(10))
        self.assertAlmostEqual(actual[0, 3], np.sqrt(512))
        p = np.full(10, 1 / 12)
        p[0] = .25
        q = np.roll(p, 1)
        mid = (p + q) / 2
        expected = .5 * np.sum(p * np.log(p / mid) + q * np.log(q / mid))
        self.assertAlmostEqual(actual[1, 10], expected)
        self.assertEqual(actual[1, 11], 0)
        self.assertEqual(actual[1, 12], 0)
        self.assertEqual(actual[1, 13], 1)
        self.assertEqual(scoring.cross_layer_features(np.empty((0, 10)), np.empty((0, 10)),
            np.empty((0, 10)), np.empty((0, 512))).shape, (0, 16))
        with self.assertRaises(ValueError):
            scoring.cross_layer_features(z, z[:1], z, h)
        with self.assertRaises(ValueError):
            scoring.cross_layer_features(z, z, z, h * np.nan)

    def test_hash_ties_ignore_labels_row_order_and_keep_exact_copy_budget(self):
        ids = np.array([12, 3, 8, 45, 91])
        scores = np.zeros(5)
        mask = scoring.ranked_acceptance(ids, scores, coverage=.6)
        permutation = [4, 2, 0, 1, 3]
        again = scoring.ranked_acceptance(ids[permutation], scores, coverage=.6)
        self.assertEqual(set(ids[mask]), set(ids[permutation][again]))
        self.assertEqual(int(mask.sum()), 3)
        counts = np.array([2, 3, 1, 0, 4])
        selected = scoring.ranked_acceptance(ids, scores, counts=counts)
        self.assertEqual(int(selected.sum()), 9)
        self.assertTrue(np.all(selected <= counts))
        self.assertEqual(scoring.cutoff_at_90(scores), 0.)
        with self.assertRaises(ValueError):
            scoring.ranked_acceptance(ids, scores, counts=np.full(5, .5))

    def test_train_only_scaler_lr_reload_and_error_score_direction(self):
        x, y, ids = self.fixture()
        model = scoring.fit_lr(x, y, ids, 'B0')
        np.testing.assert_allclose(model['scaler'].mean_, x[:, :, :4].reshape(-1, 4).mean(0))
        before = model['scaler'].mean_.copy()
        actual = scoring.predict_score(model, x.reshape(-1, 16))
        self.assertGreater(actual[y.reshape(-1) == 1].mean(), actual[y.reshape(-1) == 0].mean())
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(actual, scoring.predict_score(restored, x.reshape(-1, 16)))
        scoring.predict_score(model, np.full((2, 16), 10000.))
        np.testing.assert_array_equal(before, model['scaler'].mean_)
        self.assertEqual(scoring.predict_score(model, np.empty((0, 16))).shape, (0,))
        with self.assertRaises(ValueError):
            scoring.fit_lr(x, np.zeros_like(y), ids, 'B0')

    def test_deployed_model_rejects_wrong_contract_and_nonfinite_coefficients(self):
        import copy
        x,y,ids=self.fixture()
        model=scoring.fit_lr(x,y,ids,'B0')
        for key,value in (('schema','wrong'),('target','correct'),('feature_names',tuple(reversed(model['feature_names'])))):
            invalid={**model,key:value}
            with self.assertRaises(ValueError):scoring.FrozenScorer(invalid)
        invalid=copy.deepcopy(model)
        invalid['model'].coef_[0,0]=np.nan
        with self.assertRaises(FloatingPointError):scoring.FrozenScorer(invalid)(x.reshape(-1,16))

    def test_selective_loss_normalizes_each_domain_and_retains_bce(self):
        z = torch.tensor([[0., 2.], [-1., 3.]], requires_grad=True)
        y = torch.tensor([[0., 1.], [1., 0.]])
        g = torch.sigmoid(-z)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
        expected += ((g * y).sum(1) / g.sum(1).clamp_min(1e-8) + 32 * (.9 - g.mean(1)).clamp_min(0).square()).mean()
        actual = scoring.paired_loss(z, y, 'B3')
        self.assertAlmostEqual(float(actual.detach()), float(expected.detach()))
        actual.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertAlmostEqual(float(scoring.paired_loss(z, y, 'B2').detach()),
                               float(torch.nn.functional.binary_cross_entropy_with_logits(z, y).detach()))

    def test_mlp_same_initialization_reproducible_and_rng_isolated(self):
        x, y, ids = self.fixture()
        torch.manual_seed(921)
        original = torch.random.get_rng_state().clone()
        cuda_original = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        a = scoring.MLPTrainer(x, y, ids, 'B2', 42)
        b = scoring.MLPTrainer(x, y, ids, 'B3', 42)
        for name, value in a.bundle()['state'].items():
            self.assertTrue(torch.equal(value, b.bundle()['state'][name]))
        self.assertTrue(torch.equal(original, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(cuda_original,torch.cuda.get_rng_state_all())))
        a.step()
        a.step()
        self.assertTrue(torch.equal(original, torch.random.get_rng_state()))
        repeated = scoring.fit_mlp_epochs(x, y, ids, 'B2', 42, 2)
        actual = scoring.predict_score(a.bundle(), x.reshape(-1, 16))
        np.testing.assert_array_equal(actual, scoring.predict_score(repeated, x.reshape(-1, 16)))
        restored = pickle.loads(pickle.dumps(a.bundle()))
        np.testing.assert_array_equal(actual, scoring.predict_score(restored, x.reshape(-1, 16)))
        deployed=scoring.FrozenScorer(restored)
        np.testing.assert_array_equal(actual,deployed(x.reshape(-1,16)))
        np.testing.assert_array_equal(actual,deployed(x.reshape(-1,16)))
        self.assertEqual(scoring.model_metrics(restored, x, y, ids)['clean']['at_90']['accepted'], 18)

    def test_epoch_selection_only_accepts_disjoint_inner_originals(self):
        x, y, ids = self.fixture(30)
        baseline_model = scoring.fit_lr(x[:, :20], y[:, :20], ids[:20], 'B0')
        baseline = scoring.model_metrics(baseline_model, x[:, 20:], y[:, 20:], ids[20:])
        selected = scoring.select_mlp_epochs(x[:, :20], y[:, :20], ids[:20],
            x[:, 20:], y[:, 20:], ids[20:], baseline, 'B2', max_epochs=2)
        self.assertEqual(len(selected['curves']), 2)
        self.assertEqual(set(selected['curves'][0]['seeds']), {'42', '142', '242'})
        with self.assertRaises(ValueError):
            scoring.select_mlp_epochs(x, y, ids, x, y, ids, baseline, 'B2', max_epochs=2)

    def test_paired_bootstrap_replicates_views_and_cluster_dependencies(self):
        ids = np.arange(6)
        targets = np.array([0, 0, 0, 1, 1, 1])
        y = np.array([[0, 1, 0, 1, 0, 1]] * 2)
        scores = np.array([[.1, .8, .2, .9, .3, .7]] * 2)
        groups = np.array([0, 0, 1, 2, 3, 3])
        actual = scoring.paired_bootstrap(ids, targets, y, {'A': scores, 'B': scores},
                                          groups=groups, draws=12)
        np.testing.assert_array_equal(actual['A'], actual['B'])
        np.testing.assert_array_equal(actual['A'][:, 0], actual['A'][:, 1])
        with self.assertRaises(ValueError):
            scoring.paired_bootstrap(ids, targets, y, {'A': scores}, groups=np.zeros(6), draws=2)


if __name__ == '__main__':
    unittest.main()
