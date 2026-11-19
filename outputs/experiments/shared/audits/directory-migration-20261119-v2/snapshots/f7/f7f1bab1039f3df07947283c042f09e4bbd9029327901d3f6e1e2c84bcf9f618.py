import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluate_final import joint_bootstrap, macro_metrics, main
from src.experiment_utils import export_condition, score_records
from src.reliability_features import make_reliability_features
from src.reliability_model import fit_clean_models
from src.final_protocol import POLICIES, save_protocol
from src.augmentation import AUGMENTATION_SETTINGS
from src.reliability_features import FEATURE_NAMES
from src.reliability_model import FIT_SETTINGS


class FinalEvaluationTests(unittest.TestCase):
    def test_macro_keeps_conditions_equal_and_preserves_undefined_metrics(self):
        records = [{'condition': 'noise', 'methods': {'RM-Clean': {'error_auroc': .9, 'aurc': .01}}},
                   {'condition': 'fog', 'methods': {'RM-Clean': {'error_auroc': .5, 'aurc': .09}}}]
        self.assertEqual(macro_metrics(records)['RM-Clean']['error_auroc'], .7)
        records[1]['methods']['RM-Clean']['error_auroc'] = None
        self.assertIsNone(macro_metrics(records)['RM-Clean']['error_auroc'])

    def test_bootstrap_keeps_original_pairs_across_corruption_conditions(self):
        y = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        values = np.array([.1, .8, .2, .7, .3, .6, .4, .5])
        data = {'original_image_id': np.arange(8), 'targets': np.array([0] * 4 + [1] * 4),
                'correct': y, 'scores': {'first': values, 'second': values.copy()}}
        inverse = dict(data, correct=1-y)
        draws, metadata = joint_bootstrap({'a': data, 'b': data, 'c': inverse}, ('first', 'second'), repeats=12, seed=7)
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        np.testing.assert_array_equal(draws[:, :, 0], draws[:, :, 1])
        np.testing.assert_allclose(draws[:, 0, :, 1] + draws[:, 2, :, 1], 1, atol=1e-15)
        self.assertEqual(metadata['requested_replicates'], 12)
        bad = dict(data, original_image_id=data['original_image_id'][::-1])
        with self.assertRaises(ValueError):
            joint_bootstrap({'a': data, 'b': bad}, ('first', 'second'), repeats=12, seed=7)

    def test_changed_protocol_fails_before_loading_test_or_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            protocol = Path(directory) / 'protocol.json'
            protocol.write_text('{}')
            output = Path(directory) / 'result'
            with patch('src.evaluate_final.CIFAR10') as dataset:
                with self.assertRaises(ValueError):
                    main(['--protocol', str(protocol), '--output-dir', str(output)])
                dataset.assert_not_called()
                self.assertFalse(output.exists())

    def test_rehashed_protocol_cannot_omit_or_repoint_frozen_asset_hashes(self):
        for hashes in ({}, {'old-checkpoint.pt': '0' * 64}):
            with self.subTest(hashes=hashes), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                protocol, output = root/'protocol.json', root/'result'
                content = {'kind': 'frozen-final-v1', 'policies': POLICIES, 'final_test_data_used': False,
                           'checkpoint': str(root/'changed.pt'), 'checkpoint_sha256': '0' * 64,
                           'model_run': str(root/'changed-models'), 'train_cache': str(root/'train.npz'),
                           'split_manifest': str(root/'split.json'), 'thresholds': {},
                           'fit_settings': FIT_SETTINGS, 'augmentation': AUGMENTATION_SETTINGS,
                           'feature_names': FEATURE_NAMES, 'input_sha256': hashes, 'source_sha256': {}}
                save_protocol(protocol, content)
                with patch('src.evaluate_final.CIFAR10') as dataset:
                    with self.assertRaises(ValueError):
                        main(['--protocol', str(protocol), '--output-dir', str(output), '--data-dir', str(root/'data')])
                    dataset.assert_not_called()
                    self.assertFalse(output.exists())

    def test_all_rejected_exports_null_risk_and_auditable_per_image_decisions(self):
        logits = np.tile(np.arange(10, dtype=np.float32), (4, 1))
        pooled = np.ones((4, 512), dtype=np.float32)
        records = {'original_image_id': np.arange(4), 'targets': np.array([9, 0, 9, 0]),
                   'logits': logits, 'pooled_features': pooled, 'predicted_labels': logits.argmax(axis=1),
                   'correct': np.array([1, 0, 1, 0], dtype=np.uint8),
                   'features': make_reliability_features(logits, pooled)}
        bundle = fit_clean_models(records['features'], records['correct'])
        scores, _, _ = score_records(bundle, records)
        thresholds = {name: {'error_score_max': -1e9} for name in scores}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, metrics = export_condition(root, 'clean', bundle, records, thresholds,
                                          {'condition': 'clean', 'checkpoint_sha256': 'example'})
            self.assertIsNone(metrics['methods']['RM-Clean']['frozen_risk'])
            self.assertEqual(metrics['methods']['RM-Clean']['frozen_rejected'], 4)
            self.assertEqual(metrics['methods']['RM-Clean']['frozen_risk_undefined_reason'], 'All samples rejected.')
            json.dumps(metrics, allow_nan=False)
            with (root/'clean'/'predictions.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['RM-Clean_accepted'], 'False')
            self.assertEqual(rows[0]['checkpoint_sha256'], 'example')
            self.assertEqual(float(rows[0]['RM-Clean_prob_correct']), .5)


if __name__ == '__main__':
    unittest.main()
