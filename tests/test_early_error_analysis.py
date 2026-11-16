import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import analyze_early_error_round9 as analysis
from src.evaluate_baselines import file_sha256


class EarlyErrorAnalysisTests(unittest.TestCase):
    def test_d2_candidates_use_their_own_scores_and_record_family(self):
        n = 10
        ids = np.arange(n)
        final = np.tile(np.linspace(0, .8, n), (2, 1))
        logits = np.zeros((2, n, 10), dtype=np.float32)
        data = {'ids': ids, 'targets': np.zeros(n, int), 'y_error': np.zeros((2, n), bool),
                'final_logits': logits, 'head_logits': logits, 'full_scores': final,
                'baseline_A': final, 'baseline_MSP': final, 'baseline_Margin': -final}
        predictions = {'D1': np.zeros((2, n)), 'D2': np.tile(np.linspace(0, 1, n), (2, 1))}
        candidate = {'family': 'D2', 'rho': .1, 'early_cutoff': .9, 'final_cutoff': .8,
                     'M_delta': 0.}
        point = {'clean': {'risk_at_90': 0.}, 'augmented': {'risk_at_90': 0.}, 'M': 0.}
        with tempfile.TemporaryDirectory() as temp:
            run, output = Path(temp)/'run', Path(temp)/'out'
            (run/'stage-a').mkdir(parents=True)
            (run/'stage-b').mkdir()
            (run/'manifest.json').write_text('{}')
            (run/'config.json').write_text('{}')
            (run/'stage-a/summary.json').write_text(json.dumps({'aggregate': {'D2': point}}))
            (run/'stage-b/candidates.json').write_text(json.dumps([candidate]))
            for name in ('input.npz','predictions.npz'):
                (run/'stage-b'/name).write_text('source fixture')
            with patch.object(analysis, 'verify_run', return_value={'stop_stage': 'policy_failed'}), \
                 patch.object(analysis, 'arrays', side_effect=[data, predictions]), \
                 patch.object(analysis, 'load_protocol', return_value={'thresholds': {'RM-Clean': {'error_score_max': .5}}}), \
                 patch.object(analysis, 'policy_point', return_value=point), \
                 patch.object(analysis, 'pair_metrics', return_value=point), \
                 patch.object(analysis, 'original_protocol', return_value=(Path(temp)/'protocol.json', {'thresholds': {'RM-Clean': {'error_score_max': .5}}})):
                (Path(temp)/'protocol.json').write_text('fixture')
                analysis.analyze(run, output)
            with (output/'policy-decisions.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row['family']=='D2' for row in rows))
            self.assertEqual(sum(row['early_rejected']=='True' for row in rows), 2)

    def test_original_threshold_is_bound_to_the_run_protocol_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol = root/'outputs/final-protocol-v1.json'
            protocol.parent.mkdir()
            protocol.write_text('original')
            run = root/'run'
            run.mkdir()
            (run/'config.json').write_text(json.dumps({'input_sha256': {
                str(protocol.resolve()): file_sha256(protocol)}}))
            protocol.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'protocol changed'):
                analysis.original_protocol(run, protocol_path=protocol)


if __name__=='__main__':
    unittest.main()
