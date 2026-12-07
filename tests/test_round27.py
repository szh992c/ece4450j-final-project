"""Unit tests for Round 27 mechanisms (M1 Clean-APR, M2 SIRC, M3 ELogitNorm & FriendlyLookSAM)."""

import unittest

import numpy as np
import torch
from torch import nn

from src.round27_mechanisms import (FriendlyLookSAM, build_elogitnorm_model,
                                    calibrate_sirc_gate, clean_apr_mix,
                                    elogitnorm_cross_entropy, elogitnorm_scale,
                                    elogitnorm_scaled_logits, fit_clean_centroids,
                                    hybrid_mixup_apr_batch, sirc_risk_scores,
                                    sirc_shift_scores)


class TestRound27Mechanisms(unittest.TestCase):
    def test_clean_apr_mix_range_determinism_and_identity(self):
        gen1 = torch.Generator().manual_seed(7)
        x = torch.rand((8, 3, 32, 32), generator=gen1) * 2.0 - 1.0
        # Identity mixing (same image as partner) must reconstruct almost identically
        out_id = clean_apr_mix(x, generator=torch.Generator().manual_seed(11), partner_images=x)
        self.assertEqual(out_id.shape, x.shape)
        self.assertTrue(torch.isfinite(out_id).all())
        self.assertTrue(torch.allclose(out_id, x, atol=1e-4))

        # Determinism under same generator seed
        out_a = clean_apr_mix(x, generator=torch.Generator().manual_seed(99))
        out_b = clean_apr_mix(x, generator=torch.Generator().manual_seed(99))
        self.assertTrue(torch.equal(out_a, out_b))
        self.assertGreaterEqual(float(out_a.min()), -1.0)
        self.assertLessEqual(float(out_a.max()), 1.0)

        # Constant/zero image must not produce NaN
        zeros = torch.full((4, 3, 32, 32), -1.0)
        out_z = clean_apr_mix(zeros, generator=torch.Generator().manual_seed(5))
        self.assertTrue(torch.isfinite(out_z).all())

    def test_hybrid_mixup_apr_batch_even_odd_and_singleton(self):
        for n in (1, 5, 8):
            g = torch.Generator().manual_seed(42)
            imgs = torch.rand((n, 3, 32, 32), generator=g) * 2.0 - 1.0
            targets = torch.arange(n) % 10
            aux, meta = hybrid_mixup_apr_batch(imgs, targets, generator=g)
            self.assertEqual(aux.shape, imgs.shape)
            self.assertEqual(meta['split'], n // 2)
            self.assertTrue(torch.isfinite(aux).all())

    def test_sirc_monotonicity_and_clean_calibration(self):
        rng = np.random.default_rng(123)
        feats = rng.normal(loc=5.0, scale=0.5, size=(100, 16))
        targets = np.arange(100) % 10
        centroids = fit_clean_centroids(feats, targets, num_classes=10)
        self.assertEqual(centroids.shape, (10, 16))

        val_shifts = sirc_shift_scores(feats, centroids)
        gate = calibrate_sirc_gate(val_shifts['sirc_norm'])
        self.assertAlmostEqual(gate['a'], 1.0 / gate['std'], places=12)
        self.assertAlmostEqual(gate['b'], gate['mean'] - gate['std'], places=12)

        # Lower shift score s2 must strictly increase risk for identical softmax probabilities
        probs = np.array([[0.9, 0.1], [0.9, 0.1]], dtype=np.float64)
        s2 = np.array([gate['mean'] + 1.0, gate['mean'] - 3.0], dtype=np.float64)
        risks = sirc_risk_scores(probs, s2, gate['a'], gate['b'])
        self.assertTrue(np.isfinite(risks).all())
        self.assertLess(risks[0], risks[1])

        # Edge case: MSP == 1.0 must remain finite and strictly positive
        probs_one = np.array([[1.0, 0.0]], dtype=np.float64)
        risk_one = sirc_risk_scores(probs_one, np.array([-100.0]), gate['a'], gate['b'])
        self.assertTrue(np.isfinite(risk_one).all())
        self.assertGreater(risk_one[0], 0.0)

    def test_elogitnorm_scale_preserves_argmax_and_matches_eq7(self):
        torch.manual_seed(0)
        fc = nn.Linear(16, 10)
        h = torch.randn(6, 16, requires_grad=True)
        logits = fc(h)
        scale = elogitnorm_scale(logits, fc.weight)
        self.assertEqual(scale.shape, (6, 1))
        self.assertTrue(torch.all(scale > 0))

        # Manual Eq. 7 verification on sample 0
        with torch.no_grad():
            z0 = logits[0]
            fmax = int(z0.argmax().item())
            w = fc.weight
            dists = []
            for i in range(10):
                if i == fmax:
                    continue
                dists.append(abs(float(z0[fmax] - z0[i])) / float(torch.linalg.norm(w[fmax] - w[i]).clamp_min(1e-8)))
            self.assertAlmostEqual(float(scale[0, 0].item()), sum(dists) / 9.0, places=5)

        scaled = elogitnorm_scaled_logits(logits, fc.weight)
        self.assertTrue(torch.equal(logits.argmax(1), scaled.argmax(1)))

        loss = elogitnorm_cross_entropy(logits, fc.weight, torch.tensor([0, 1, 2, 3, 4, 5]))
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertIsNotNone(fc.weight.grad)
        self.assertTrue(torch.isfinite(fc.weight.grad).all())

    def test_friendly_looksam_period_and_resume_exactness(self):
        def make_setup():
            torch.manual_seed(17)
            net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
            opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
            sam = FriendlyLookSAM(opt, rho=0.05, beta=0.9, sigma=1.0, period=5, alpha=0.7)
            return net, opt, sam

        torch.manual_seed(123)
        batches = [(torch.randn(12, 8), torch.randint(0, 4, (12,))) for _ in range(7)]

        def run_step(net, opt, sam, x, y):
            opt.zero_grad(set_to_none=True)
            if sam.is_full_sam_step():
                nn.functional.cross_entropy(net(x), y).backward()
                sam.first_step()
                nn.functional.cross_entropy(net(x), y).backward()
                sam.second_step()
            else:
                nn.functional.cross_entropy(net(x), y).backward()
                sam.look_step()

        # Continuous 7 steps (full SAM on steps 0 and 5, LookSAM on steps 1,2,3,4,6)
        net_a, opt_a, sam_a = make_setup()
        for x, y in batches:
            run_step(net_a, opt_a, sam_a, x, y)

        # Split at step 3, serialize/restore state_dict, continue steps 3..6
        net_b, opt_b, sam_b = make_setup()
        for x, y in batches[:3]:
            run_step(net_b, opt_b, sam_b, x, y)
        saved_net = {k: v.clone() for k, v in net_b.state_dict().items()}
        saved_opt = opt_b.state_dict()
        saved_sam = sam_b.state_dict()

        net_c, opt_c, sam_c = make_setup()
        net_c.load_state_dict(saved_net)
        opt_c.load_state_dict(saved_opt)
        sam_c.load_state_dict(saved_sam)
        for x, y in batches[3:]:
            run_step(net_c, opt_c, sam_c, x, y)

        self.assertEqual(sam_a.step_count, 7)
        self.assertEqual(sam_c.step_count, 7)
        for p1, p2 in zip(net_a.parameters(), net_c.parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_weighted_risk90_and_auroc_matches_bruteforce_with_ties(self):
        from sklearn.metrics import roc_auc_score
        from src.round27_sirc_eval import _weighted_risk90_and_auroc

        rng = np.random.default_rng(77)
        n = 80
        # Include intentional ties in scores
        scores = np.round(rng.uniform(0.0, 1.0, size=n), 1)
        errors = rng.integers(0, 2, size=n).astype(np.int64)
        keys = np.array([f'{i:04d}' for i in range(n)])
        order = np.lexsort((keys, scores))
        weights = rng.integers(0, 4, size=n).astype(np.int64)
        weights[0] = 2

        fast_r90, fast_auc = _weighted_risk90_and_auroc(order, scores[order], errors[order], weights)

        # Brute-force expanded bootstrap sample
        expanded_idx = np.repeat(np.arange(n), weights)
        exp_scores = scores[expanded_idx]
        exp_errors = errors[expanded_idx]
        exp_keys = keys[expanded_idx]
        exp_order = np.lexsort((exp_keys, exp_scores))
        keep = int(np.ceil(0.9 * len(expanded_idx)))
        brute_r90 = float(exp_errors[exp_order[:keep]].sum()) / keep
        brute_auc = float(roc_auc_score(exp_errors, exp_scores))

        self.assertAlmostEqual(fast_r90, brute_r90, places=12)
        self.assertAlmostEqual(fast_auc, brute_auc, places=12)

    def test_timing_infer_contract_matches_sirc_reference(self):
        from src.models import build_classifier
        from src.round27_timing import timing_infer
        from src.sure_training import build_sure

        torch.manual_seed(21)
        model = build_sure().eval().requires_grad_(False)
        pixels = np.random.default_rng(7).integers(0, 256, size=(5, 3, 32, 32), dtype=np.uint8)
        gate = {'a': 2.5, 'b': 18.0}

        pred_msp, risk_msp = timing_infer('sure_apr_msp', [model], pixels, device='cpu')
        pred_sirc, risk_sirc = timing_infer('sure_apr_sirc_norm', [model], pixels, device='cpu', sirc_gate=gate)
        np.testing.assert_array_equal(pred_msp, pred_sirc)
        self.assertTrue(np.all(np.isfinite(risk_msp)) and np.all(np.isfinite(risk_sirc)))

        # Compare against independent feature extraction + sirc_risk_scores
        x = (torch.from_numpy(pixels).float() / 255.0 - 0.5) / 0.5
        with torch.no_grad():
            h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
            h = model.avgpool(h).flatten(1)
            logits = model.fc(h)
        probs = torch.softmax(logits.double(), dim=1).numpy()
        norms = np.linalg.norm(h.numpy().astype(np.float64), axis=1)
        ref_risk = sirc_risk_scores(probs, norms, gate['a'], gate['b'])
        np.testing.assert_allclose(risk_sirc, ref_risk, rtol=1e-5, atol=1e-5)

        # Ensemble contract
        m1, m2, m3 = build_classifier().eval(), build_classifier().eval(), build_classifier().eval()
        pred_ens, risk_ens = timing_infer('r16_ensemble', [m1, m2, m3], pixels, device='cpu')
        self.assertEqual(pred_ens.shape, (5,))
        self.assertEqual(risk_ens.shape, (5,))

        with self.assertRaises(ValueError):
            timing_infer('sure_apr_msp', [model], pixels.astype(np.float32), device='cpu')

    def test_independent_audit_b3_metrics_matches_b3_answer_metrics(self):
        from scipy.special import softmax
        from scripts.audit_round27 import _independent_b3_metrics
        from src.b3_metrics import b3_answer_metrics

        rng = np.random.default_rng(99)
        n = 120
        ids = rng.integers(1000, 99999, size=n)
        targets = rng.integers(0, 10, size=n)
        logits = rng.normal(size=(n, 10))
        probs = softmax(logits, axis=-1)
        # Include exact ties in risk scores
        scores = np.round(1.0 - probs.max(axis=1), 2)

        ref_metrics, _ = b3_answer_metrics(
            ids, targets, np.stack((probs, probs), axis=0), np.stack((scores, scores), axis=0)
        )
        v = ref_metrics['clean']
        audit_m = _independent_b3_metrics(ids, targets, probs, scores)
        for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
            self.assertAlmostEqual(audit_m[k], v[k], places=12)
        self.assertEqual(audit_m['total_errors'], v['total_errors'])
        self.assertEqual(audit_m['hc99_errors'], v['high_confidence']['errors'])
        self.assertEqual(audit_m['hc99_predictions'], v['high_confidence']['predictions'])

    def test_blind_eval_contracts_disjoint_overwrite_and_gate_check(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.eval_blind_round27 import (
            BLIND_CORRUPTIONS, BLIND_DOMAINS, _verify_frozen_gate, evaluate_blind_round27
        )
        from src.final_data import CORRUPTIONS as HIST_CORRUPTIONS
        from src.sure_round23 import KINDS as EXT_CORRUPTIONS

        self.assertEqual(len(BLIND_CORRUPTIONS), 4)
        self.assertEqual(len(BLIND_DOMAINS), 12)
        self.assertTrue(set(BLIND_CORRUPTIONS).isdisjoint(set(HIST_CORRUPTIONS)))
        self.assertTrue(set(BLIND_CORRUPTIONS).isdisjoint(set(EXT_CORRUPTIONS)))

        # Gate drift rejection
        frozen = {'sure_apr_seed_142': {'checkpoint_sha256': 'abc', 'gates': {'sirc_norm': {'a': 1.0, 'b': 2.0}}}}
        _verify_frozen_gate(frozen, 'sure_apr_seed_142', 'abc', {'sirc_norm': {'a': 1.0, 'b': 2.0}})
        with self.assertRaises(ValueError):
            _verify_frozen_gate(frozen, 'sure_apr_seed_142', 'abc', {'sirc_norm': {'a': 1.5, 'b': 2.0}})

        # Overwrite guard for single-shot evaluation
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / 'summary.json').write_text(json.dumps({'ok': True}), encoding='utf-8')
            with self.assertRaises(FileExistsError):
                evaluate_blind_round27(output_dir=out_dir)


if __name__ == '__main__':
    unittest.main()
