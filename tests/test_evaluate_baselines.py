import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate_baselines import collect_logits, main, write_results
from src.validation_cache import (
    load_validation_cache, prediction_array_hashes, save_prediction_cache, validation_ids_sha256,
)


class FrozenInferenceTests(unittest.TestCase):
    def test_order_and_classifier_state_are_preserved(self):
        with torch.random.fork_rng():
            torch.manual_seed(7)
            model = nn.Sequential(nn.Flatten(), nn.Linear(4, 4), nn.BatchNorm1d(4),
                                  nn.ReLU(), nn.Linear(4, 2))
        before = {key: value.clone() for key, value in model.state_dict().items()}
        images = torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2) / 16
        targets = torch.tensor([0, 1, 1, 0])
        loader = DataLoader(TensorDataset(images, targets), batch_size=2, shuffle=False)
        logits, actual_targets = collect_logits(model, loader, torch.device('cpu'))
        np.testing.assert_array_equal(actual_targets, targets.numpy())
        with torch.inference_mode():
            np.testing.assert_allclose(logits, model(images).numpy(), atol=1e-7)
        self.assertFalse(model.training)
        for parameter in model.parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)


class ResultArtifactTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(4000)
        self.targets = np.repeat(np.arange(10), 400)
        self.logits = np.eye(10, dtype=np.float32)[self.targets] * 5
        self.logits[0] = np.roll(self.logits[0], 1)  # One confidently wrong prediction.
        metrics = {'samples': 4000, 'accuracy': 3999 / 4000,
                   'loss': math.log1p(9 * math.exp(-5)) + 5 / 4000}
        self.provenance = {
            'dataset': 'CIFAR10/train', 'split': 'validation',
            'validation_ids_sha256': validation_ids_sha256(self.ids),
            'prediction_arrays_sha256': prediction_array_hashes(self.ids, self.targets, self.logits),
            'observed_validation': metrics, 'recorded_validation': metrics,
            'checkpoint_validation_reproduced': True, 'classifier_state_unchanged': True,
            'checkpoint_and_split_files_unchanged': True,
        }

    def test_cli_rejects_truncated_validation_cache_before_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'truncated.npz'
            save_prediction_cache(cache, self.ids[:-1], self.targets[:-1], self.logits[:-1],
                                  self.provenance)
            output = Path(directory) / 'must-not-exist'
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, '4000 images'):
                    main(['--cache', str(cache), '--output-dir', str(output)])
            self.assertFalse(output.exists())

    def test_cache_replay_without_model_or_dataset_reproduces_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'predictions.npz'
            save_prediction_cache(cache, self.ids, self.targets, self.logits, self.provenance)
            output = Path(directory) / 'replay'
            with contextlib.redirect_stdout(io.StringIO()):
                main(['--cache', str(cache), '--output-dir', str(output)])
            summary = json.loads((output / 'summary.json').read_text())
            config = json.loads((output / 'config.json').read_text())
            self.assertEqual(summary['samples'], 4000)
            self.assertEqual(summary['errors'], 1)
            self.assertEqual(config['provenance'], self.provenance)
            self.assertEqual(config['execution']['mode'], 'cache_replay')
            self.assertFalse(config['execution']['model_inference_performed'])
            self.assertTrue(config['execution']['verification']['payload_sha256_verified'])
            self.assertEqual(config['execution']['verification']['recomputed_validation']['accuracy'],
                             summary['accuracy'])
            # Replaying a replay preserves the original inference evidence and arrays.
            ids, targets, logits, provenance, _ = load_validation_cache(output / 'predictions.npz')
            np.testing.assert_array_equal(ids, self.ids)
            np.testing.assert_array_equal(targets, self.targets)
            np.testing.assert_array_equal(logits, self.logits)
            self.assertEqual(provenance, self.provenance)

    def test_modified_payloads_are_rejected_before_any_result_is_written(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'predictions.npz'
            save_prediction_cache(cache, self.ids, self.targets, self.logits, self.provenance)
            with np.load(cache, allow_pickle=False) as saved:
                original = {key: saved[key].copy() for key in saved.files}
            for change in ['labels', 'logits', 'ids', 'provenance']:
                with self.subTest(change=change):
                    values = {key: value.copy() for key, value in original.items()}
                    if change == 'labels':
                        # Preserve class counts; changing aggregate counts is not required to detect this.
                        values['targets'][[1, 400]] = values['targets'][[400, 1]]
                    elif change == 'logits':
                        # Additive shift preserves predictions, probabilities and loss.
                        values['logits'] += 1
                    elif change == 'ids':
                        values['original_image_id'] = np.roll(values['original_image_id'], 1)
                    else:
                        metadata = json.loads(values['provenance_json'].item())
                        metadata['observed_validation']['accuracy'] = 0.5
                        values['provenance_json'] = np.array(json.dumps(metadata))
                    np.savez_compressed(cache, **values)
                    output = Path(directory) / change
                    with self.assertRaisesRegex(ValueError, 'integrity check failed'):
                        main(['--cache', str(cache), '--output-dir', str(output)])
                    self.assertFalse(output.exists())

    def test_new_digest_does_not_bypass_source_ids_or_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'reexported.npz'
            changed_labels = self.targets.copy()
            changed_labels[[1, 400]] = changed_labels[[400, 1]]
            save_prediction_cache(cache, self.ids, changed_labels, self.logits, self.provenance)
            with self.assertRaisesRegex(ValueError, 'metrics differ'):
                load_validation_cache(cache)
            save_prediction_cache(cache, np.roll(self.ids, 1), self.targets, self.logits, self.provenance)
            with self.assertRaisesRegex(ValueError, 'image IDs do not match'):
                load_validation_cache(cache)

    def test_reexported_logits_cannot_reuse_original_inference_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'shifted-logits.npz'
            save_prediction_cache(cache, self.ids, self.targets, self.logits + 1, self.provenance)
            # All class predictions, probabilities and loss still match. Source
            # array fingerprints must catch a re-export with stale evidence.
            with self.assertRaisesRegex(ValueError, 'source prediction arrays'):
                load_validation_cache(cache)

    def test_legacy_cache_has_explicit_regeneration_instruction(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'legacy.npz'
            np.savez_compressed(cache, original_image_id=self.ids, targets=self.targets,
                                logits=self.logits, provenance_json=np.array(json.dumps(self.provenance)))
            output = Path(directory) / 'must-not-exist'
            with self.assertRaisesRegex(ValueError, '--checkpoint'):
                main(['--cache', str(cache), '--output-dir', str(output)])
            self.assertFalse(output.exists())

    def test_wrong_dimensions_dtypes_and_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / 'invalid.npz'
            bad_ids = self.ids.copy()
            bad_ids[0] = -1
            nonfinite = self.logits.copy()
            nonfinite[0, 0] = np.nan
            cases = [
                (self.ids, self.targets, self.logits[:, :2]),
                (self.ids.astype(float), self.targets, self.logits),
                (self.ids, self.targets.astype(float), self.logits),
                (self.ids, self.targets, nonfinite),
                (bad_ids, self.targets, self.logits),
                (np.zeros(4000, dtype=int), self.targets, self.logits),
            ]
            for i, (ids, targets, logits) in enumerate(cases):
                with self.subTest(case=i):
                    save_prediction_cache(cache, ids, targets, logits, self.provenance)
                    with self.assertRaises(ValueError):
                        load_validation_cache(cache)

    def test_saved_predictions_metrics_curves_and_overwrite_protection(self):
        logits = np.array([[3, 0], [2, 0], [0, 1], [0, 4]], dtype=np.float32)
        labels = np.array([0, 0, 0, 1])
        ids = np.array([10, 20, 30, 40])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'evaluation'
            summary = write_results(output, ids, labels, logits, {'checkpoint_epoch': 194})
            self.assertEqual(summary['samples'], 4)
            self.assertEqual(summary['errors'], 1)
            self.assertEqual(summary['accuracy'], 0.75)
            for metrics in summary['methods'].values():
                self.assertEqual(metrics['error_auroc'], 1.0)
                self.assertAlmostEqual(metrics['aurc'], 1 / 16)
            with np.load(output / 'predictions.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['logits'], logits)
                np.testing.assert_array_equal(saved['original_image_id'], ids)
            self.assertEqual(json.loads((output / 'summary.json').read_text()), summary)
            for name in ['metrics.csv', 'predictions.csv', 'risk-coverage.csv',
                         'risk-coverage.png', 'risk-coverage.svg', 'config.json']:
                self.assertGreater((output / name).stat().st_size, 0)
            with self.assertRaises(FileExistsError):
                write_results(output, ids, labels, logits, {})


if __name__ == '__main__':
    unittest.main()
