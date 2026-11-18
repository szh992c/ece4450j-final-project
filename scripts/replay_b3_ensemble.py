"""Replay frozen B3 prediction caches without dataset images, fitting, or GPU inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.evaluate_b3_ensemble import METHODS, evaluate_probabilities, softmax
from scripts.report_b3_ensemble import verify_audited_run
from src.deep_ensemble import mean_member_probabilities
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/b3-ensemble-20261117-161741/evaluation-v3'))
    parser.add_argument('--audit', type=Path, default=Path('outputs/b3-ensemble-20261117-161741/audit-verified-v2'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary, _ = verify_audited_run(args.run, args.audit)
    protocol = json.loads((args.run/'protocol.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(args.output)
    trajectory.add('started', cache_only=True)
    rows = []
    for name in summary['conditions']:
        with np.load(args.run/name/'records.npz', allow_pickle=False) as saved:
            probabilities = mean_member_probabilities(saved['member_logits'])
            np.testing.assert_allclose(probabilities, saved['mean_probabilities'], rtol=0, atol=5e-16)
            base = softmax(saved['member_logits'][0])
            for index, method in enumerate(METHODS):
                score = saved['error_scores'][:, index]
                values, predicted, correct = evaluate_probabilities(
                    probabilities if method == 'Ensemble-MSP' else base, saved['targets'], score,
                    protocol['thresholds'][method], None if method == 'Margin' else 1-score)
                np.testing.assert_array_equal(predicted, saved['predicted_by_method'][:, index])
                np.testing.assert_array_equal(correct, saved['correct_by_method'][:, index])
                rows.append({'condition': name, 'method': method, **values})
        trajectory.add('condition_replayed', condition=name)
    write_csv(args.output/'metrics.csv', rows)
    if (args.output/'metrics.csv').read_bytes() != (args.run/'metrics.csv').read_bytes():
        raise ValueError('Replayed B3 metrics differ from the frozen CSV.')
    result = {'conditions': len(summary['conditions']), 'test_records': 130000,
              'metric_replay_identical': True, 'member_predictions_and_labels_verified': True,
              'dataset_images_loaded': False, 'models_refitted': False, 'gpu_inference': False,
              'bootstrap_recomputed': False, 'source_manifest_sha256': file_sha256(args.run/'manifest.json')}
    write_json(args.output/'replay.json', result)
    finalize(args.output, result, trajectory)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
