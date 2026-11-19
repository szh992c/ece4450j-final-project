"""Independent artifact, timing, protected-risk and live-routing audit."""

import argparse
import csv
import json
from pathlib import Path
import unittest

import joblib
import numpy as np
import torch

from scripts import benchmark_reliability_cost as cost
from scripts.run_early_exit_round7 import ROOT, new_output
from scripts.run_reliability_round3 import assert_classifier_unchanged
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import finalize, verify_run


def independent_risk(prediction, targets, early, scores, counts=None):
    """Explicitly expand original-image bootstrap copies; no production helper."""
    n = len(targets)
    repeated = np.arange(n) if counts is None else np.repeat(np.arange(n), counts)
    protected = repeated[early[repeated]]
    k = int(np.ceil(.9 * len(repeated)))
    if len(protected) > .9 * len(repeated):
        return None
    remaining = repeated[~early[repeated]]
    remaining = remaining[np.argsort(scores[remaining], kind='stable')]
    selected = np.concatenate((protected, remaining[:k-len(protected)]))
    return float((prediction[selected] != targets[selected]).mean())


def audit_timing(folder):
    summary = cost.read_json(folder / 'timing-summary.json')
    with (folder / 'timing-raw.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    for name, batches in summary.items():
        for batch, metrics in batches.items():
            group = [r for r in rows if r['method'] == name and r['batch'] == batch]
            values = np.array([float(r['milliseconds']) for r in group])
            np.testing.assert_allclose([values.mean(), np.median(values), np.quantile(values, .95)],
                                      [metrics[k] for k in ('mean_ms', 'p50_ms', 'p95_ms')], rtol=0, atol=1e-12)
            assert len(group) == metrics['samples']
            np.testing.assert_allclose(int(batch)*1000/values.mean(), metrics['images_per_second'], rtol=0, atol=1e-10)
            for round_id in set(r['round'] for r in group):
                indices = [r['iteration'] for r in group if r['round'] == round_id]
                assert len(set(indices)) == len(indices)
    return {'measurements': len(rows), 'methods': len(summary), 'statistics_recomputed': True}


def load_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def audit_predictions(directory):
    count = 0
    for path in directory.rglob('metrics.json'):
        folder = path.parent
        if not (folder / 'clean.npz').exists():
            continue
        stats = cost.read_json(path)
        for view in ('clean', 'augmented'):
            saved = load_npz(folder / f'{view}.npz')
            np.testing.assert_array_equal(saved['prediction'], saved['logits'].argmax(1))
            assert not np.any(saved['early'] & ~saved['accepted'])
            risk = independent_risk(saved['prediction'], saved['targets'], saved['early'], saved['final_score'])
            expected = stats[view]['risk_at_90']
            if expected is None:
                assert risk is None
            else:
                np.testing.assert_allclose(risk, expected, rtol=0, atol=1e-14)
            errors = saved['prediction'] != saved['targets']
            assert int((errors & saved['accepted']).sum()) == stats[view]['accepted_errors']
            assert int((~errors & ~saved['accepted']).sum()) == stats[view]['rejected_correct']
            count += len(saved['prediction'])
    return {'predictions_checked': count, 'correctness_recomputed_from_actual_class': True,
            'early_acceptance_never_revoked': True}


def audit_historical_predictions(directory):
    count = 0
    for path in directory.glob('*/metrics.json'):
        stats = cost.read_json(path)
        for name, expected in stats.items():
            saved = load_npz(path.parent / f'{name}.npz')
            np.testing.assert_array_equal(saved['prediction'], saved['logits'].argmax(1))
            value = independent_risk(saved['prediction'], saved['targets'], saved['early'], saved['final_score'])
            if expected['risk_at_90'] is None:
                assert value is None
            else:
                np.testing.assert_allclose(value, expected['risk_at_90'], rtol=0, atol=1e-14)
            assert not np.any(saved['early'] & ~saved['accepted'])
            count += len(saved['prediction'])
    return {'historical_predictions_checked': count, 'actual_classes_verified': True}


def audit_sources(directory):
    config = cost.read_json(directory / 'config.json')
    count = 0
    for original, expected in config.get('input_sha256', {}).items():
        path = Path(original)
        candidates = [path]
        if path.is_relative_to(ROOT):
            relative = path.relative_to(ROOT)
            candidates.insert(0, directory / 'source' / relative)
            if path.suffix == '.py':
                candidates += [p / 'source' / relative for p in
                               (ROOT / 'outputs').glob('early-exit-round7-training-*')]
        assert any(p.exists() and file_sha256(p) == expected for p in candidates), original
        count += 1
    return {'verified_inputs_or_archived_sources': count}


def audit_bootstrap(directory):
    comparisons = cost.read_json(directory / 'comparisons.json') if (directory / 'comparisons.json').exists() else (
        cost.read_json(directory / 'summary.json')['comparisons'])
    baseline = [load_npz(directory / 'A-LR-original' / f'{v}.npz') for v in ('clean', 'augmented')]
    targets = baseline[0]['targets']
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    results = {}
    for name, expected in comparisons.items():
        candidate = [load_npz(directory / name / f'{v}.npz') for v in ('clean', 'augmented')]
        draws = load_npz(directory / name / 'bootstrap.npz')['deltas']
        rng = np.random.default_rng(20261127)
        actual = []
        for i in range(2000):
            counts = np.zeros(len(targets), dtype=int)
            for rows in groups:
                counts[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
            row = []
            for a, b in zip(candidate, baseline):
                x = independent_risk(a['prediction'], targets, a['early'], a['final_score'], counts)
                y = independent_risk(b['prediction'], targets, b['early'], b['final_score'], counts)
                row.append(np.nan if x is None or y is None else x-y)
            actual.append([*row, np.mean(row)])
        np.testing.assert_allclose(actual, draws, rtol=0, atol=1e-14, equal_nan=True)
        results[name] = {'all2000_draws_recomputed': True, 'paired_views_and_classes': True}
    return results


def audit_training(directory):
    summary = verify_run(directory)
    config = cost.read_json(directory / 'config.json')
    with (directory / 'history.csv').open(newline='', encoding='utf-8') as handle:
        history = list(csv.DictReader(handle))
    for seed in config['seeds']:
        for position in config['positions']:
            group = [r for r in history if int(r['seed']) == seed and r['position'] == position]
            assert [int(r['epoch']) for r in group] == list(range(1, 26))
            assert all(float(r['lr']) == .001 for r in group[:15])
            assert all(abs(float(r['lr']) - .0001) < 1e-16 for r in group[15:])
            saved = torch.load(directory / f'{position}-seed{seed}.pt', map_location='cpu', weights_only=True)
            assert saved['epoch'] == 25 and saved['position'] == position and saved['seed'] == seed
    assert summary['classifier_unchanged'] and summary['heads'] <= 6
    # Training copied the code whose checksums were registered at its start.
    snapshots = 0
    for original, digest in config['input_sha256'].items():
        path = Path(original)
        if path.suffix == '.py':
            saved = directory / 'source' / path.relative_to(ROOT)
            assert file_sha256(saved) == digest
            snapshots += 1
        else:
            assert file_sha256(path) == digest
    return {'heads': summary['heads'], 'fixed25_epochs_verified': True,
            'decay_after15_verified': True, 'source_snapshots': snapshots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    summary = verify_run(source)
    output, trajectory = new_output('audit')
    results = {'phase': summary['phase'], 'source': str(source), 'manifest_verified': True}
    results['sources'] = audit_sources(source)
    if summary['phase'] == 'training':
        results['training'] = audit_training(source)
    for folder in [source, *[p for p in source.iterdir() if p.is_dir()]]:
        if (folder / 'timing-summary.json').exists():
            results[str(folder.relative_to(source)) or '.'] = audit_timing(folder)
    results['prediction_audit'] = audit_predictions(source)
    if summary['phase'] == 'history':
        results['history'] = audit_historical_predictions(source)
    if summary['phase'] in ('check', 'confirmation') and summary.get('comparisons'):
        results['bootstrap'] = audit_bootstrap(source)
    # Author parity and structural conditional execution tests run independently
    # of the experiment's cached metric calculations.
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_early_exit')
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Author parity or conditional execution test failed.')
    results['correctness_tests'] = result.testsRun
    finalize(output, results, trajectory)
    print(json.dumps({'audit_output': str(output), 'result': results}), flush=True)


if __name__ == '__main__':
    main()
