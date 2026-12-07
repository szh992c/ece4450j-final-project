"""Unit tests for Round 28 post-hoc orthogonal scoring and temperature scaling."""

import unittest

import numpy as np
from scipy.special import softmax

from src.round27_mechanisms import calibrate_sirc_gate
from src.round28_posthoc import (
    angular_residual_shift,
    fit_normalized_pca_subspace,
    fit_temperature,
    multiplicative_dual_sirc_risk,
    normalized_entropy_risk,
)


class TestRound28Posthoc(unittest.TestCase):
    def test_fit_temperature_reduces_overconfident_nll_and_preserves_argmax(self):
        rng = np.random.default_rng(7)
        targets = rng.integers(0, 10, size=400)
        logits = rng.normal(scale=1.5, size=(400, 10))
        # Make logits strongly overconfident
        for i, y in enumerate(targets):
            if i % 5 != 0:
                logits[i, y] += 6.0
        logits *= 4.0

        info = fit_temperature(logits, targets)
        self.assertGreater(info['temperature'], 1.0)
        self.assertLessEqual(info['nll_after'], info['nll_before'])
        probs_raw = softmax(logits, axis=1)
        probs_t = softmax(logits / info['temperature'], axis=1)
        np.testing.assert_array_equal(probs_t.argmax(axis=1), probs_raw.argmax(axis=1))

    def test_angular_residual_is_scale_invariant_and_detects_off_manifold_shift(self):
        rng = np.random.default_rng(11)
        # Lie primarily inside a 4D subspace of R^32
        basis = np.linalg.qr(rng.normal(size=(32, 4)))[0]
        coeffs = rng.normal(loc=2.0, scale=0.4, size=(500, 4))
        feats = coeffs @ basis.T + rng.normal(scale=0.01, size=(500, 32))

        subspace = fit_normalized_pca_subspace(feats, variance_threshold=0.95)
        self.assertLessEqual(subspace['k'], 4)
        self.assertGreater(subspace['residual_dim'], 20)

        probe = feats[:10]
        s_base = angular_residual_shift(probe, subspace)
        # Radial scaling by 0.25 or 5.0 must leave normalized angular residual invariant
        np.testing.assert_allclose(angular_residual_shift(probe * 0.25, subspace), s_base, atol=1e-12)
        np.testing.assert_allclose(angular_residual_shift(probe * 5.0, subspace), s_base, atol=1e-12)

        # Adding orthogonal off-manifold component strictly lowers (worsens) shift score
        orth_dir = np.ones((10, 32))
        orth_dir = orth_dir - (orth_dir @ basis) @ basis.T
        shifted = probe + 2.0 * orth_dir
        s_shifted = angular_residual_shift(shifted, subspace)
        self.assertTrue(np.all(s_shifted < s_base))

    def test_multiplicative_dual_gate_prevents_bright_norm_cancellation(self):
        rng = np.random.default_rng(23)
        gate_norm = calibrate_sirc_gate(rng.normal(loc=2.0, scale=0.5, size=200))
        gate_res = calibrate_sirc_gate(rng.normal(loc=-0.3, scale=0.05, size=200))

        base_risk = np.array([0.05, 0.05, 0.05], dtype=np.float64)
        # Case 0: clean ID; Case 1: bright frost-like inflated norm (+3 std) + off-manifold residual (-3 std)
        # Case 2: normal norm + same off-manifold residual (-3 std)
        s_norm = np.array([gate_norm['mean'], gate_norm['mean'] + 3.0 * gate_norm['std'], gate_norm['mean']])
        s_res = np.array([gate_res['mean'], gate_res['mean'] - 3.0 * gate_res['std'], gate_res['mean'] - 3.0 * gate_res['std']])
        risk = multiplicative_dual_sirc_risk(base_risk, s_norm, gate_norm, s_res, gate_res)
        # Residual gate triggers strongly even when s_norm is inflated by +3 std
        self.assertGreater(risk[1], 4.0 * risk[0])
        # Norm gate factor is >= 1.0, so inflated s_norm never attenuates the residual penalty
        self.assertGreater(risk[1], base_risk[1] * (1.0 + np.exp(2.0)))
        self.assertGreater(risk[2], risk[1])

    def test_normalized_entropy_bounds(self):
        p = np.array([[1.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]], dtype=np.float64)
        ent = normalized_entropy_risk(p)
        self.assertAlmostEqual(ent[0], 0.0, places=12)
        self.assertAlmostEqual(ent[1], 1.0, places=12)


if __name__ == '__main__':
    unittest.main()
