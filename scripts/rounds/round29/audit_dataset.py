"""Independently audit CSV predictions and two-seed statistics without model inference."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import statistics

import numpy as np
from scipy.stats import t


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    output = args.output.resolve()
    report = output / 'report/cifar10n-six-models'
    batch = output / 'evaluation/cifar10n-six-models'
    prepared = output / 'prepared/cifar10n'
    result = json.loads((report / 'results.json').read_text(encoding='utf-8'))
    frozen = json.loads((batch / 'freeze.json').read_text(encoding='utf-8'))
    with (root / 'data/cifar-10-batches-py/test_batch').open('rb') as stream:
        original = pickle.load(stream, encoding='bytes')
    official_labels = original[b'labels']
    official_pixels = original[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    assert len(official_labels) == 10000
    assert np.array_equal(np.load(prepared / 'test_pixels.npy'), official_pixels)
    assert np.array_equal(np.load(prepared / 'test_labels.npy'), official_labels)
    official_ids = np.load(prepared / 'test_ids.npy').tolist()
    assert len(set(official_ids)) == 10000
    checks, values = [], {}
    bindings = {(r['method'], r['seed']): r for r in frozen['runs']}
    assert set(bindings) == {(m, s) for m in ('ce', 'sure', 'sure_apr') for s in (142, 242)}
    for row in result['per_seed']:
        key = row['method'], row['seed']
        path = batch / f'{key[0]}-{key[1]}' / 'predictions.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            predictions = list(csv.DictReader(stream))
        assert [r['id'] for r in predictions] == official_ids
        assert [int(r['label']) for r in predictions] == official_labels
        matrix = [[0] * 10 for _ in range(10)]
        for prediction in predictions:
            label, predicted = int(prediction['label']), int(prediction['prediction'])
            assert 0 <= predicted < 10
            matrix[label][predicted] += 1
        correct = sum(matrix[i][i] for i in range(10))
        assert len(predictions) == row['samples'] == 10000
        assert correct == row['correct']
        accuracy = correct / len(predictions) * 100
        assert math.isclose(accuracy, row['accuracy_pct'], abs_tol=1e-10)
        metric = json.loads(path.with_name('metrics.json').read_text(encoding='utf-8'))
        assert matrix == metric['confusion_matrix']
        for c in range(10):
            assert sum(matrix[c]) == 1000 == metric['per_class_samples'][c]
            assert math.isclose(matrix[c][c] / 1000, metric['per_class_accuracy'][c], abs_tol=1e-12)
        assert sha256(path) == row['predictions_sha256'] == metric['predictions_sha256']
        assert sha256(batch / 'freeze.json') == result['freeze_sha256'] == metric['freeze_sha256']
        binding = bindings[key]
        run = output / f'training/cifar10n/{key[0]}-{key[1]}'
        for filename, field in [('best.pt', 'checkpoint_sha256'), ('config.json', 'config_sha256'),
                                ('summary.json', 'summary_sha256')]:
            assert sha256(run / filename) == binding[field]
        config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
        curves = json.loads((run / 'curves.json').read_text(encoding='utf-8'))
        assert config['batch_size'] == 128 and config['dtype'] == 'float32'
        assert config['recipe']['epochs'] == 200 and len(curves) == 200
        assert config['recipe']['mixup_weight'] == 1.0 and config['recipe']['crl_weight'] == .2
        for metric_name, summary_name, curve_name in [
                ('train_hours', 'training_seconds', 'train_seconds'),
                ('swa_bn_hours', 'swa_bn_seconds', 'swa_bn_seconds'),
                ('total_epoch_hours', 'total_epoch_seconds', 'epoch_seconds')]:
            assert math.isclose(sum(r[curve_name] for r in curves), summary[summary_name], abs_tol=1e-6)
            assert math.isclose(summary[summary_name] / 3600, row[metric_name], abs_tol=1e-10)
        for metric_name, field in [('peak_allocated_gib', 'peak_memory_allocated_bytes'),
                                   ('peak_reserved_gib', 'peak_memory_reserved_bytes')]:
            assert max(r[field] for r in curves) == summary[field]
            assert math.isclose(summary[field] / 1024**3, row[metric_name], abs_tol=1e-10)
        values[key] = accuracy
        checks.append({'method': key[0], 'seed': key[1], 'correct': correct, 'samples': len(predictions),
                       'accuracy_pct': accuracy, 'csv_sha256': sha256(path)})
    assert len(checks) == 6
    for row in result['main_table']:
        samples = [values[row['method'], seed] for seed in (142, 242)]
        assert math.isclose(statistics.mean(samples), row['mean_accuracy_pct'], abs_tol=1e-10)
        assert math.isclose(statistics.stdev(samples), row['sample_std_accuracy_pp'], abs_tol=1e-10)
    differences = [values['sure_apr', seed] - values['sure', seed] for seed in (142, 242)]
    mean = statistics.mean(differences)
    std = statistics.stdev(differences)
    critical = float(t.ppf(.975, 1))
    half = critical * std / math.sqrt(2)
    ci = [mean - half, mean + half]
    paired = result['paired']
    assert paired['n'] == 2 and paired['df'] == 1
    for actual, expected in zip(differences, paired['differences_pp']):
        assert math.isclose(actual, expected, abs_tol=1e-10)
    assert math.isclose(mean, paired['mean_difference_pp'], abs_tol=1e-10)
    for actual, expected in zip(ci, paired['paired_t_95_ci_pp']):
        assert math.isclose(actual, expected, abs_tol=1e-10)
    hashes = json.loads((report / 'artifact-hashes.json').read_text(encoding='utf-8'))
    for name, expected in hashes.items():
        assert sha256(output / name) == expected
    replay = json.loads((batch / 'validation-replay.json').read_text(encoding='utf-8'))
    assert replay['all_six_passed_before_test'] and len(replay['checks']) == 6
    assert all(r['expected'] == r['replayed'] for r in replay['checks'])
    audit = {'pass': True, 'dataset': 'cifar10n', 'models': 6, 'prediction_rows': 60000,
             'per_model': checks, 'original_official_test_images_and_labels_exact': True,
             'confusion_and_per_class_verified': True, 'validation_replay_exact_all_six': True,
             'training_costs_recomputed_from_curves': True, 'batch128_and_noise_recipe_verified': True,
             'artifact_hashes_verified': len(hashes), 'differences_pp': differences,
             'mean_difference_pp': mean, 'sample_std_difference_pp': std,
             't_critical_df1': critical, 'paired_t_95_ci_pp': ci,
             'audit_script_sha256': sha256(Path(__file__)), 'report_sha256': sha256(report / 'results.json')}
    (report / 'independent-audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
