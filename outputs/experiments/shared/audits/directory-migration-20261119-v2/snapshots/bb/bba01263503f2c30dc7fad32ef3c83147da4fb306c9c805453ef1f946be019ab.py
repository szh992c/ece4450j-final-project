import unittest
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from src.round3_reliability import (
    bootstrap_metrics, fit_augmented, fixed_decisions, freeze_cutoffs, paired_training_weights, stratified_counts,
)
from src.round2_reliability import fit_models


class AuditProvenanceTests(unittest.TestCase):
    def test_changed_transitive_cache_is_rejected_before_audit_uses_it(self):
        from scripts.audit_reliability_round3 import audit

        def write_run(folder, files):
            folder.mkdir()
            manifest = {}
            for name, body in files.items():
                (folder/name).write_bytes(body)
                manifest[name] = hashlib.sha256(body).hexdigest()
            content = json.dumps(manifest).encode()
            (folder/'manifest.json').write_bytes(content)
            (folder/'summary.json').write_text(json.dumps({'manifest_sha256': hashlib.sha256(content).hexdigest()}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dependencies = {name: root/name for name in ('round1', 'round2', 'augmented_run')}
            for folder in dependencies.values():
                write_run(folder, {'cached-features.bin': b'original source bytes'})
            config = {'kind': 'round3-development-v1', 'source_sha256': {}, 'input_sha256': {},
                      **{key: str(path) for key, path in dependencies.items()}}
            current = root/'development'
            write_run(current, {'config.json': json.dumps(config).encode()})
            (dependencies['round2']/'cached-features.bin').write_bytes(b'changed source bytes')
            with self.assertRaisesRegex(ValueError, 'Run artifact checksum mismatch'):
                audit(SimpleNamespace(run=current, device='cpu'), root/'audit', None)


class WeightedTrainingTests(unittest.TestCase):
    def test_duplicate_views_with_half_weights_preserve_clean_objective_and_scaler(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(120, 8))
        y = (x[:, 2]+rng.normal(size=120) > 0).astype(int)
        prior = fit_models(x, y)
        records = {'features': x, 'correct': y, 'targets': np.arange(120) % 10,
                   'original_image_id': np.arange(120)}
        augmented = fit_augmented(prior, records, records)
        self.assertIs(augmented['scaler'], prior['scaler'])
        self.assertIs(augmented['models']['C-Clean'], prior['models']['C'])
        np.testing.assert_allclose(augmented['models']['C-Augmented'].coef_, prior['models']['C'].coef_, atol=1e-10, rtol=0)
        self.assertEqual(augmented['weight_sum'], 120)
        shifted = {**records, 'features': x+2}
        fit_augmented(prior, records, shifted)
        np.testing.assert_allclose(prior['scaler'].mean_, x.mean(axis=0), atol=1e-14)

    def test_each_original_has_total_weight_one_and_misalignment_is_rejected(self):
        w = paired_training_weights([10, 30, 20], [10, 30, 20])
        np.testing.assert_array_equal(w[:3]+w[3:], np.ones(3))
        self.assertEqual(w.sum(), 3)
        for changed in ([10, 20, 30], [10, 30], [10, 10, 20]):
            with self.assertRaises(ValueError):
                paired_training_weights([10, 30, 20], changed)


class FrozenDecisionTests(unittest.TestCase):
    def test_ties_all_accepted_and_shift_does_not_recalibrate_threshold(self):
        thresholds = freeze_cutoffs({'s': np.arange(10.), 'constant': np.ones(10)})
        self.assertEqual(thresholds, {'s': 8., 'constant': 1.})
        clean = fixed_decisions(np.ones(10), np.arange(10.), thresholds['s'], np.ones(10))
        shift = fixed_decisions(np.ones(10), np.arange(10.)+5, thresholds['s'], np.ones(10))
        self.assertEqual(clean['frozen_coverage'], .9)
        self.assertEqual(shift['frozen_coverage'], .4)
        tied = fixed_decisions(np.ones(10), np.ones(10), thresholds['constant'], np.ones(10))
        self.assertEqual(tied['frozen_coverage'], 1)

    def test_confusion_zero_acceptance_and_high_confidence_errors(self):
        result = fixed_decisions([0, 0, 1, 1], [.1, .9, .2, .8], .5, [.999, .995, .9, .8])
        self.assertEqual(result['confusion_error_positive'], {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 1})
        self.assertEqual(result['frozen_risk'], .5)
        self.assertEqual(result['high_msp_errors_rejected_frozen'], 1)
        empty = fixed_decisions([0, 1], [2, 3], 1, [.99, .98])
        self.assertIsNone(empty['frozen_risk'])
        self.assertEqual(empty['frozen_risk_undefined_reason'], 'No accepted images.')

    def test_paired_bootstrap_preserves_strata_and_matches_explicit_decisions(self):
        classes = np.repeat(np.arange(3), 4)
        y = np.tile([0, 1, 1, 1], 3)
        scores = {'m': np.arange(12.)}
        counts = stratified_counts(classes, repeats=105)
        np.testing.assert_array_equal(counts, stratified_counts(classes, repeats=105))
        for label in range(3):
            np.testing.assert_array_equal(counts[:, classes == label].sum(axis=1), np.full(105, 4))
        draws = bootstrap_metrics(y, scores, {'m': 5}, counts)
        for i in range(105):
            indices = np.repeat(np.arange(12), counts[i])
            result = fixed_decisions(y[indices], scores['m'][indices], 5, np.ones(12))
            self.assertEqual(draws[i, 0, 3], result['frozen_coverage'])
            self.assertEqual(draws[i, 0, 5], result['frozen_accepted_errors'])
            if result['frozen_risk'] is not None:
                self.assertEqual(draws[i, 0, 4], result['frozen_risk'])


if __name__ == '__main__':
    unittest.main()
