import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_early_error_round9 import (RunTrajectory, check_sources, collect_features, final_cutoff,
                                          screening, stage_b)
from src.evaluate_baselines import file_sha256
from src.experiment_utils import Trajectory


class DiagnosticFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.))

    def prefix(self, x):
        return x[:, :1].expand(-1, 256, -1, -1)

    def suffix(self, features):
        pooled = features.mean(dim=(2, 3))
        return pooled[:, :10], pooled

    def head(self, features):
        return features.mean(dim=(2, 3))[:, :10]


class EarlyErrorRunnerTests(unittest.TestCase):
    def test_feature_retention_preserves_original_split_order_and_pixel_units(self):
        route = DiagnosticFixture().eval()
        values = np.linspace(0, 255, 260).astype(np.uint8)
        pixels = np.broadcast_to(values[:, None, None, None], (260, 3, 2, 2)).copy()
        rows = np.array([259, 3, 128, 0])
        with tempfile.TemporaryDirectory() as temp:
            trajectory = Trajectory(Path(temp))
            actual = collect_features(route, pixels, trajectory, 'clean', rows)
            normalized = pixels.astype(np.float32)/255
            second = collect_features(route, normalized, trajectory, 'augmented', rows)
        expected = torch.from_numpy(pixels[rows]).float()/255*2-1
        np.testing.assert_array_equal(actual['pooled3'][:, 0], expected[:, 0].mean(dim=(1, 2)).numpy())
        np.testing.assert_array_equal(actual['head_logits'], second['head_logits'])
        self.assertEqual(actual['pooled3'].shape, (4, 256))

    def test_completed_or_existing_policy_stage_is_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'stage-b').mkdir()
            with patch('scripts.run_early_error_round9.collect_partition') as collect:
                with self.assertRaises(FileExistsError):
                    stage_b(root)
            collect.assert_not_called()

    def test_final_cutoff_checks_survivor_scores_and_budget(self):
        scores = np.linspace(0, 1, 10)
        self.assertEqual(final_cutoff(scores), scores[8])
        rejected = np.array([True]*2+[False]*8)
        with self.assertRaises(ValueError):
            final_cutoff(scores, rejected)
        with self.assertRaises(ValueError):
            final_cutoff(np.array([np.nan]*10))
        missing = scores.copy()
        missing[-1] = np.nan
        self.assertEqual(final_cutoff(missing, np.arange(10)==9), scores[8])

    def test_phase_trajectory_keeps_contiguous_sequence_and_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            RunTrajectory(root).add('prepared')
            RunTrajectory(root).add('model_fitted')
            events = [json.loads(line) for line in (root/'trajectory.jsonl').read_text().splitlines()]
        self.assertEqual([item['sequence'] for item in events], [1, 2])
        self.assertGreaterEqual(events[1]['elapsed_seconds'], events[0]['elapsed_seconds'])

    def test_equal_error_totals_do_not_count_as_fold_improvement(self):
        def point(clean, augmented):
            pair = {view: {'risk_at_90': errors/540, 'accepted90_errors': errors, 'accepted90': 540}
                    for view, errors in [('clean', clean), ('augmented', augmented)]}
            pair['M'] = (pair['clean']['risk_at_90']+pair['augmented']['risk_at_90'])/2
            return pair
        folds = [{'D2': point(14, 58), 'D1': point(8, 64)} for _ in range(5)]
        result = screening(folds, 'D2', 'D1')
        self.assertEqual(result['M_improved_folds'], 0)
        self.assertEqual(result['M_delta'], 0.)

    def test_core_source_revision_cannot_bypass_the_frozen_fit_implementation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            core = root/'src/early_error.py'
            core.parent.mkdir()
            core.write_text('original core')
            frozen = file_sha256(core)
            run = root/'run'
            snapshot = run/'source/src/early_error.py'
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text('original core')
            (run/'config.json').write_text(json.dumps({'input_sha256': {str(core): frozen}}))
            core.write_text('changed core')
            (run/'source-revisions.json').write_text(json.dumps({'revisions': [{
                'files': [{'path': str(core), 'sha256': file_sha256(core)}]}]}))
            with patch('scripts.run_early_error_round9.ROOT', root):
                with self.assertRaisesRegex(ValueError, 'Core/model source'):
                    check_sources(run)


if __name__ == '__main__':
    unittest.main()
