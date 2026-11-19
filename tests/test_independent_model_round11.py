import copy
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.independent_model_reliability import (auxiliary_signals, features, fit_lr, predict_score,
    fit_screens, select_policy, evaluation_gate, point_gate, feature_names)
from scripts.run_independent_model_round11 import ensure_next, assert_auxiliary_training, seal_stage, verify_stage


def point(clean, augmented):
    return {'clean': {'at_90': {'risk': clean / 540, 'accepted_errors': clean, 'accepted': 540}},
            'augmented': {'at_90': {'risk': augmented / 540, 'accepted_errors': augmented, 'accepted': 540}},
            'M': (clean + augmented) / 1080}


class Round11Tests(unittest.TestCase):
    def test_official_grayscale_conversion_preserves_source_pixels_and_archive(self):
        from src.cinic_confirmation import canonical_rgb_pixels, extract_test_images, digest
        gray = np.arange(1024, dtype=np.uint8).reshape(32, 32)
        rgb = canonical_rgb_pixels(Image.fromarray(gray))
        np.testing.assert_array_equal(rgb, np.repeat(gray[:, :, None], 3, axis=2))
        with self.assertRaises(ValueError):
            canonical_rgb_pixels(Image.new('RGB', (31, 32)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'official-sample.tar.gz'
            buffer = io.BytesIO()
            Image.fromarray(gray).save(buffer, format='PNG')
            with tarfile.open(archive, 'w:gz') as contents:
                member = tarfile.TarInfo('test/airplane/n04308273_4242.png')
                member.size = len(buffer.getvalue())
                contents.addfile(member, io.BytesIO(buffer.getvalue()))
            before = digest(archive)
            with patch('src.cinic_confirmation.IMAGENET_TEST_IMAGES', 1), patch('src.cinic_confirmation.CIFAR_TEST_IMAGES', 0):
                records, removed = extract_test_images(archive, root / 'images')
            self.assertEqual(before, digest(archive))
            self.assertEqual(records[0]['native_mode'], 'L')
            with Image.open(records[0]['path']) as image:
                self.assertEqual(image.mode, 'RGB')
                np.testing.assert_array_equal(np.asarray(image), rgb)

    def test_signals_target_original_prediction_and_negative_support_margin(self):
        final = np.zeros((2, 10))
        final[:, 3] = 10
        aux = np.zeros((2, 10))
        aux[0, 3], aux[0, 1], aux[1, 3] = 2, 4, 5
        result = auxiliary_signals(final, aux)
        self.assertEqual(result[0, 1], -2)
        self.assertEqual(result[1, 1], 5)
        np.testing.assert_array_equal(result[:, 3], [0, 1])
        expected = np.exp(2) / (np.exp(2) + np.exp(4) + 8)
        self.assertAlmostEqual(result[0, 0], expected)
        self.assertTrue((result[:, 2] >= 0).all())

    def test_symmetric_combination_and_feature_contract(self):
        rng = np.random.default_rng(5)
        final, a, b, pooled = rng.normal(size=(12, 10)), rng.normal(size=(12, 10)), rng.normal(size=(12, 10)), rng.normal(size=(12, 512))
        x = features(final, pooled, a, b)
        reverse = features(final, pooled, b, a)
        np.testing.assert_array_equal(x['R2'], reverse['R2'])
        np.testing.assert_array_equal(x['R1-43'], reverse['R1-44'])
        self.assertEqual(x['R0'].shape, (12, 4))
        self.assertEqual(x['R2'].shape, (12, 8))
        with self.assertRaises(ValueError):
            auxiliary_signals(final, a[:11])
        a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            features(final, pooled, a, b)

    def test_scaler_is_train_only_paired_weights_and_no_label_input(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(2, 30, 8))
        error = rng.integers(0, 2, (2, 30), dtype=np.uint8)
        model = fit_lr(x, error, np.arange(30), 'R2')
        np.testing.assert_allclose(model['scaler'].mean_, x.mean((0, 1)), rtol=0, atol=1e-14)
        self.assertEqual(model['scaler'].n_samples_seen_, 30)
        self.assertEqual(model['model'].get_params()['C'], .1)
        means = model['scaler'].mean_.copy()
        predict_score(model, np.full((10, 8), 1000.))
        np.testing.assert_array_equal(means, model['scaler'].mean_)
        changed = copy.deepcopy(model)
        changed['settings']['C'] = 1.
        with self.assertRaises(ValueError):
            predict_score(changed, x[0])
        changed = copy.deepcopy(model)
        changed['auxiliary_seeds'] = [44]
        with self.assertRaises(ValueError):
            predict_score(changed, x[0])

    def test_replication_must_pass_and_equal_fold_is_not_improvement(self):
        folds = [{'R0': point(8, 55), 'R1-43': point(8, 51), 'R1-44': point(8, 55), 'R2': point(8, 52)} for _ in range(5)]
        result = fit_screens(folds)
        self.assertTrue(result['methods']['R1-43']['pass'])
        self.assertFalse(result['families']['R1'])
        self.assertTrue(result['families']['R2'])
        self.assertEqual(result['methods']['R1-44']['improved_folds'], 0)

    def test_policy_extra_forward_requires_additional_point_gain(self):
        metrics = {'R0': point(8, 55), 'formal_rm': point(8, 55),
                   'R1-43': point(8, 50), 'R1-44': point(8, 50), 'R2': point(8, 48)}
        self.assertEqual(select_policy(metrics, {'R1': True, 'R2': True})['selected'], 'R1')
        metrics['R2'] = point(8, 47)
        self.assertEqual(select_policy(metrics, {'R1': True, 'R2': True})['selected'], 'R2')
        metrics['R1-44'] = point(10, 55)
        self.assertFalse(select_policy(metrics, {'R1': True, 'R2': False})['continue_check'])

    def test_independent_intervals_and_replication_point_gate_are_required(self):
        metrics = {'R0': point(8, 55), 'formal_rm': point(8, 55), 'R1-43': point(8, 50), 'R1-44': point(8, 50)}
        selection = {'primary': 'R1-43', 'replication': 'R1-44'}
        comparison = {'R1-43 minus formal_rm': {'intervals': {'M': [-.01, .0001], 'clean': [-.001, .001]}}}
        self.assertTrue(evaluation_gate(metrics, selection, comparison)['pass'])
        self.assertFalse(evaluation_gate(metrics, selection, comparison, independent=True)['pass'])
        comparison['R1-43 minus formal_rm']['intervals']['M'][1] = -.0001
        self.assertTrue(evaluation_gate(metrics, selection, comparison, independent=True)['pass'])
        metrics['R1-44'] = point(9, 55)
        self.assertFalse(evaluation_gate(metrics, selection, comparison, independent=True)['pass'])

    def test_failed_gate_blocks_next_data_access_and_completed_run_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'fit').mkdir()
            (root / 'fit/summary.json').write_text('{"continue_policy": false}')
            with patch('scripts.run_independent_model_round11.check_sources'), patch(
                    'scripts.run_independent_model_round11.verify_stage', return_value={'continue_policy': False}):
                with self.assertRaises(ValueError):
                    ensure_next(root, 'policy')
            (root / 'summary.json').write_text('{}')
            with patch('scripts.run_independent_model_round11.check_sources') as checking:
                with self.assertRaises(FileExistsError):
                    ensure_next(root, 'check')
                checking.assert_not_called()

    def test_changed_stage_gate_rejected_before_later_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{}')
            (root / 'check').mkdir()
            (root / 'check/summary.json').write_text('{"pass": false}')
            seal_stage(root, 'check')
            (root / 'check/summary.json').write_text('{"pass": true}')
            with self.assertRaises(ValueError):
                verify_stage(root, 'check')

    def test_grouped_bootstrap_retains_both_views_and_rejects_cross_class_groups(self):
        from src.cross_layer_reliability import paired_bootstrap
        ids = np.arange(6)
        labels = np.array([0, 0, 0, 1, 1, 1])
        errors = np.tile([0, 1, 0, 1, 0, 0], (2, 1))
        scores = {'R0': np.tile(np.arange(6), (2, 1)), 'candidate': np.tile(np.arange(6)[::-1], (2, 1))}
        result = paired_bootstrap(ids, labels, errors, scores, draws=20, seed=20261153, groups=[0, 0, 1, 2, 2, 3])
        np.testing.assert_array_equal(result['R0'][:, 0], result['R0'][:, 1])
        with self.assertRaises(ValueError):
            paired_bootstrap(ids, labels, errors, scores, draws=2, groups=[0, 1, 2, 0, 3, 4])


if __name__ == '__main__':
    unittest.main()
