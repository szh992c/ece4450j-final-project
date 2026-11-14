import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.reliability_features import (
    FEATURE_NAMES, load_reliability_cache, make_reliability_features, save_reliability_cache,
    source_array_hashes,
)


class FeatureDefinitionTests(unittest.TestCase):
    def test_raw_feature_order_probabilities_entropy_margin_and_l2_norm(self):
        logits = np.log([[0.8, 0.2], [0.5, 0.5]])
        pooled = np.array([[3, 4], [5, 12]])
        self.assertEqual(FEATURE_NAMES, ('msp', 'entropy', 'logit_margin', 'feature_norm'))
        expected = [[0.8, 0.5004024235381879, 1.3862943611198906, 5],
                    [0.5, 0.6931471805599453, 0, 13]]
        np.testing.assert_allclose(make_reliability_features(logits, pooled), expected, atol=1e-12)


class ReliabilityCacheTests(unittest.TestCase):
    def test_roundtrip_and_reject_modified_or_reexported_data(self):
        targets = np.repeat(np.arange(10), 600)
        logits = np.eye(10, dtype=np.float32)[targets] * 5
        pooled = np.zeros((6000, 512), dtype=np.float32)
        pooled[:, :2] = [3, 4]
        arrays = {'original_image_id': np.arange(6000), 'targets': targets,
                  'logits': logits, 'pooled_features': pooled, 'predicted_labels': targets.copy(),
                  'correct': np.ones(6000, dtype=np.uint8),
                  'features': make_reliability_features(logits, pooled)}
        provenance = {'dataset': 'CIFAR10/train', 'split': 'reliability_train',
                      'augmentation': {'type': 'none', 'parameters': {}},
                      'source_array_hashes': source_array_hashes(arrays),
                      'classifier_state_unchanged': True, 'fc_projection_verified': True,
                      'checkpoint_and_split_files_unchanged': True,
                      'observed_reliability_train': {'samples': 6000, 'correct': 6000,
                                                     'errors': 0, 'accuracy': 1.0}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.npz'
            save_reliability_cache(path, arrays, provenance)
            restored, source = load_reliability_cache(path)
            self.assertEqual(source, provenance)
            for name, values in arrays.items():
                np.testing.assert_array_equal(restored[name], values)
            with np.load(path, allow_pickle=False) as saved:
                payload = {key: saved[key].copy() for key in saved.files}
            payload['features'][0, 3] = 1.0
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, 'integrity'):
                load_reliability_cache(path)
            changed = dict(arrays, features=arrays['features'].copy())
            changed['features'][0, 3] = 1.0
            save_reliability_cache(path, changed, provenance)
            with self.assertRaisesRegex(ValueError, 'features'):
                load_reliability_cache(path)
            changed = dict(arrays, logits=arrays['logits'] + 1)
            save_reliability_cache(path, changed, provenance)
            with self.assertRaisesRegex(ValueError, 'source arrays'):
                load_reliability_cache(path)
            shortened = {name: values[:-1] for name, values in arrays.items()}
            save_reliability_cache(path, shortened, provenance)
            with self.assertRaisesRegex(ValueError, '6000'):
                load_reliability_cache(path)


if __name__ == '__main__':
    unittest.main()
