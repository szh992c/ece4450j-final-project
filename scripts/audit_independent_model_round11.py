"""Independent formulas, model-gradient checks and gate replay; never refit an LR."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_cross_layer_round10 import (audit_pair, compare_fields, independent_acceptance,
                                             independent_counts, audit_confirmation_selection)
from scripts.organize_experiments import read, write, sha
from src.asset_paths import AssetResolver, logical_path
from src.experiment_utils import Trajectory, finalize


METHODS = ('R0', 'R1-43', 'R1-44', 'R2')
VIEWS = ('clean', 'augmented')
ROOT = Path(__file__).absolute().parents[1]


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def verify_artifacts(run, *, completed):
    if not completed:
        if not (run / 'fit/summary.json').exists():
            raise ValueError('A completed Fit stage is required for pre-Policy audit.')
        return None
    summary = read(run / 'summary.json')
    if sha(run / 'manifest.json') != summary['manifest_sha256']:
        raise ValueError('Run manifest checksum changed.')
    for name, expected in read(run / 'manifest.json').items():
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or sha(path) != expected:
            raise ValueError('Completed artifact checksum mismatch.')
    return summary


def probabilities(logits):
    z = np.asarray(logits, np.float64)
    if z.ndim != 2 or z.shape[1] != 10 or not np.isfinite(z).all():
        raise ValueError('Invalid raw logits in audit.')
    shifted = z - z.max(1, keepdims=True)
    p = np.exp(shifted)
    p /= p.sum(1, keepdims=True)
    return p


def independent_features(data):
    result = {m: [] for m in METHODS}
    for view in range(2):
        z = data['final_logits'][view].astype(np.float64)
        p = probabilities(z)
        order = np.sort(z, axis=1)
        entropy = -np.sum(p * np.log(np.maximum(p, np.finfo(float).tiny)), axis=1)
        base = np.column_stack((p.max(1), entropy, order[:, -1] - order[:, -2],
                                np.sqrt(np.sum(data['pooled'][view].astype(np.float64) ** 2, axis=1))))
        pred = z.argmax(1)
        single = []
        for seed in (43, 44):
            aux = data[f'aux{seed}_logits'][view].astype(np.float64)
            q = probabilities(aux)
            support = q[np.arange(len(pred)), pred]
            margins = np.array([row[c] - max(np.delete(row, c)) for row, c in zip(aux, pred)])
            midpoint = (p + q) / 2
            js = .5 * ((p * np.log(np.maximum(p, np.finfo(float).tiny) / midpoint)).sum(1)
                       + (q * np.log(np.maximum(q, np.finfo(float).tiny) / midpoint)).sum(1))
            single.append(np.column_stack((support, margins, np.maximum(js, 0.), aux.argmax(1) == pred)))
        a, b = single
        symmetric = np.column_stack(((a[:, 0] + b[:, 0]) / 2, np.minimum(a[:, 1], b[:, 1]),
                                     (a[:, 2] + b[:, 2]) / 2, (2 - a[:, 3] - b[:, 3]) / 2))
        reversed_ = np.column_stack(((b[:, 0] + a[:, 0]) / 2, np.minimum(b[:, 1], a[:, 1]),
                                    (b[:, 2] + a[:, 2]) / 2, (2 - b[:, 3] - a[:, 3]) / 2))
        np.testing.assert_array_equal(symmetric, reversed_)
        for method, value in zip(METHODS, (base, np.column_stack((base, a)), np.column_stack((base, b)),
                                         np.column_stack((base, symmetric)))):
            result[method].append(value)
    return {method: np.stack(values) for method, values in result.items()}


def audit_input(run, folder, counter, partition):
    data = arrays(folder / 'input.npz')
    for key, value in data.items():
        if value.dtype.kind in 'fc' and not np.isfinite(value).all():
            raise ValueError(f'Nonfinite saved raw field: {key}')
    ids, targets = data['ids'], data['targets']
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError('Original IDs are not unique.')
    if partition != 'confirmation':
        np.testing.assert_array_equal(ids, arrays(run / 'split-ids.npz')[partition])
        old = arrays(ROOT / 'outputs/early-exit-round8-20261116-111742-084042/reliability-inputs.npz')
        lookup = {int(i): row for row, i in enumerate(old['ids'])}
        selected = [lookup[int(i)] for i in ids]
        np.testing.assert_array_equal(targets, old['targets'][selected])
        for view, name in enumerate(VIEWS):
            previous = arrays(ROOT / f'outputs/early-exit-round8-20261116-111742-084042/quality/reliability-{name}-diagnostic.npz')
            for key in ('final_logits', 'pooled'):
                np.testing.assert_array_equal(data[key][view], previous[key][selected])
    reconstructed = independent_features(data)
    for method, x in reconstructed.items():
        delta = float(np.abs(x - data[f'x_{method}']).max())
        counter['feature_values'] += x.size
        counter['maximum_feature_difference'] = max(counter['maximum_feature_difference'], delta)
        np.testing.assert_allclose(x, data[f'x_{method}'], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data['errors'], data['final_logits'].argmax(2) != targets[None, :])
    protocol = read(ROOT / 'outputs/final-protocol-v1.json')
    bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
    model = bundle['models']['RM-Clean']
    computed = []
    for view in range(2):
        x = (data['x_R0'][view] - bundle['scaler'].mean_) / bundle['scaler'].scale_
        z = x[:, bundle['feature_indices']['RM-Clean']] @ model.coef_[0] + model.intercept_[0]
        computed.append(1 - expit(z))
    np.testing.assert_allclose(data['formal_rm'], computed, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(data['MSP'], 1 - data['x_R0'][:, :, 0])
    np.testing.assert_array_equal(data['Margin'], -data['x_R0'][:, :, 2])
    np.testing.assert_array_equal(data['Entropy'], data['x_R0'][:, :, 1])
    return data


def model_score(bundle, x):
    n = x.shape[-1]
    standardized = (x.reshape(-1, n) - bundle['scaler'].mean_) / bundle['scaler'].scale_
    return (standardized @ bundle['model'].coef_[0] + bundle['model'].intercept_[0]).reshape(x.shape[:2])


def audit_lr(bundle, x, y, ids, counter):
    np.testing.assert_array_equal(bundle['train_ids'], ids)
    rows = x.reshape(-1, x.shape[-1])
    mean, variance = rows.mean(0), rows.var(0)
    np.testing.assert_allclose(bundle['scaler'].mean_, mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(bundle['scaler'].var_, variance, rtol=0, atol=1e-10)
    np.testing.assert_allclose(bundle['scaler'].scale_, np.where(variance == 0, 1., np.sqrt(variance)), rtol=0, atol=1e-10)
    assert bundle['scaler'].n_samples_seen_ == len(ids) == bundle['weight_sum']
    assert bundle['target'] == 'seed42_final_error' and bundle['per_view_weight'] == .5
    method = bundle['method']
    expected_seeds = [] if method == 'R0' else [43, 44] if method == 'R2' else [43] if method == 'R1-43' else [44]
    assert bundle['auxiliary_seeds'] == expected_seeds and bundle['primary_seed'] == 42
    model = bundle['model']
    settings = {'C': .1, 'l1_ratio': 0., 'solver': 'lbfgs', 'max_iter': 5000, 'tol': 1e-6, 'class_weight': None}
    if any(model.get_params()[k] != v for k, v in settings.items()) or bundle['settings'] != settings:
        raise ValueError('Saved LR changed the fixed regularization/settings.')
    if not np.array_equal(model.classes_, [0, 1]) or model.n_iter_.max() >= 5000:
        raise ValueError('Saved LR was unconverged or has invalid classes.')
    standardized = (rows - mean) / bundle['scaler'].scale_
    difference = expit(standardized @ model.coef_[0] + model.intercept_[0]) - y.reshape(-1)
    gradient = standardized.T @ difference / (2 * len(ids)) + model.coef_[0] / (.1 * len(ids))
    residual = float(max(abs(difference.mean()), abs(gradient).max()))
    if residual > 2e-5:
        raise ValueError('Frozen LR fails independent weighted L2 objective gradient check.')
    counter['LR_models_checked'] += 1
    counter['maximum_LR_gradient_residual'] = max(counter['maximum_LR_gradient_residual'], residual)


def audit_decisions(folder, data, scores, counter, cutoffs=None):
    saved = arrays(folder / 'predictions.npz')
    metrics = read(folder / 'metrics.json')
    for method, score in scores.items():
        np.testing.assert_allclose(saved[method], score, rtol=0, atol=1e-12)
        counter['score_values'] += score.size
        for j in range(2):
            np.testing.assert_array_equal(saved[method + '_accepted'][j], independent_acceptance(data['ids'], score[j]).astype(bool))
        if cutoffs is not None:
            np.testing.assert_array_equal(saved[method + '_fixed'], score <= cutoffs[method])
        audit_pair(metrics[method], data['ids'], data['errors'], score, counter,
                   cutoff=cutoffs[method] if cutoffs else None, probability=method in METHODS)
    decomposed = read(folder / 'decomposition.json')
    for key, record in decomposed.items():
        candidate, reference = key.split(' minus ')
        for j, view in enumerate(VIEWS):
            a = independent_acceptance(data['ids'], scores[reference][j]).astype(bool)
            b = independent_acceptance(data['ids'], scores[candidate][j]).astype(bool)
            e = data['errors'][j].astype(bool)
            masks = {'new_rejected_errors': a & ~b & e, 'new_rejected_correct': a & ~b & ~e,
                     'refilled_errors': ~a & b & e, 'refilled_correct': ~a & b & ~e}
            for name, mask in masks.items():
                assert record[view][name]['count'] == int(mask.sum())
                np.testing.assert_array_equal(record[view][name]['ids'], data['ids'][mask])
            assert record[view]['net_errors_removed'] == int((masks['new_rejected_errors']).sum() - masks['refilled_errors'].sum())
    return metrics


def screen_from_metrics(folds):
    records = {}
    for method in METHODS[1:]:
        delta = [row[method]['M'] - row['R0']['M'] for row in folds]
        clean = [row[method]['clean']['at_90']['risk'] - row['R0']['clean']['at_90']['risk'] for row in folds]
        fraction = lambda row, m: sum(Fraction(row[m][v]['at_90']['accepted_errors'], row[m][v]['at_90']['accepted']) for v in VIEWS)
        improved = sum(fraction(row, method) < fraction(row, 'R0') for row in folds)
        records[method] = {'pass': bool(np.mean(delta) <= -.002 + 1e-14 and np.mean(clean) <= .001 + 1e-14 and improved >= 4),
                           'M_delta': float(np.mean(delta)), 'clean_delta': float(np.mean(clean)), 'improved_folds': int(improved),
                           'fold_M_delta': delta, 'fold_clean_delta': clean}
    families = {'R1': records['R1-43']['pass'] and records['R1-44']['pass'], 'R2': records['R2']['pass']}
    return {'methods': records, 'families': families, 'continue_policy': any(families.values())}


def audit_fit(run, counter):
    data = audit_input(run, run / 'fit', counter, 'fit')
    strata = data['targets'] * 2 + (1 - data['errors'][0])
    points = []
    oof = arrays(run / 'fit/oof-predictions.npz')
    fold_ids = np.full(len(data['ids']), -1)
    for fold, (train, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=20261140).split(data['ids'], strata)):
        folder = run / f'fit/fold-{fold}'
        split = read(folder / 'split.json')
        np.testing.assert_array_equal(data['ids'][train], split['train_ids'])
        np.testing.assert_array_equal(data['ids'][held], split['held_ids'])
        np.testing.assert_array_equal(split['held_ids'], read(ROOT / f'outputs/cross-layer-round10-20261119-003000/fit/fold-{fold}/split.json')['held_ids'])
        scores = {}
        train_metrics = read(folder / 'train-metrics.json')
        for method in METHODS:
            model = joblib.load(folder / (method + '.joblib'))
            audit_lr(model, data[f'x_{method}'][:, train], data['errors'][:, train], data['ids'][train], counter)
            scores[method] = model_score(model, data[f'x_{method}'][:, held])
            training_score = model_score(model, data[f'x_{method}'][:, train])
            np.testing.assert_allclose(training_score, arrays(folder / (method + '-training-scores.npz'))['scores'], rtol=0, atol=1e-12)
            audit_pair(train_metrics[method], data['ids'][train], data['errors'][:, train], training_score, counter, probability=True)
            np.testing.assert_allclose(scores[method], oof[method][:, held], rtol=0, atol=1e-12)
        scores.update({name: data[name][:, held] for name in ('formal_rm', 'MSP', 'Margin', 'Entropy')})
        subset = {key: value[:, held] if value.ndim > 1 and value.shape[:2] == (2, len(data['ids'])) else
                  value[held] if value.shape[:1] == data['ids'].shape else value for key, value in data.items()}
        points.append(audit_decisions(folder, subset, scores, counter))
        fold_ids[held] = fold
    np.testing.assert_array_equal(oof['fold'], fold_ids)
    screens = screen_from_metrics(points)
    compare_fields(read(run / 'fit/summary.json'), screens, counter)
    return screens, data


def gate(candidate, baseline):
    return bool(candidate['M'] - baseline['M'] <= -.002 + 1e-14 and
                candidate['clean']['at_90']['risk'] - baseline['clean']['at_90']['risk'] <= .001 + 1e-14)


def audit_policy(run, fit_data, fit_summary, counter):
    stage = run / 'policy'
    data = audit_input(run, stage, counter, 'policy')
    families = fit_summary['families']
    methods = ['R0'] + (['R1-43', 'R1-44'] if families['R1'] else []) + (['R2'] if families['R2'] else [])
    scores = {}
    for method in methods:
        model = joblib.load(stage / 'models' / (method + '.joblib'))
        audit_lr(model, fit_data[f'x_{method}'], fit_data['errors'], fit_data['ids'], counter)
        scores[method] = model_score(model, data[f'x_{method}'])
    scores.update({name: data[name] for name in ('formal_rm', 'MSP', 'Margin', 'Entropy')})
    cutoffs = read(stage / 'cutoffs.json')
    for name, score in scores.items():
        expected = np.sort(score[0])[int(np.ceil(.9 * len(score[0]))) - 1]
        np.testing.assert_allclose(cutoffs[name], expected, rtol=0, atol=1e-12)
    metrics = audit_decisions(stage, data, scores, counter, cutoffs)
    eligible = {'R1': bool(families['R1'] and all(gate(metrics[m], metrics[r]) for m in ('R1-43', 'R1-44') for r in ('R0', 'formal_rm'))),
                'R2': bool(families['R2'] and all(gate(metrics['R2'], metrics[r]) for r in ('R0', 'formal_rm')))}
    selected = 'R1' if eligible['R1'] else 'R2' if eligible['R2'] else None
    if all(eligible.values()) and (metrics['R1-43']['M'] + metrics['R1-44']['M']) / 2 - metrics['R2']['M'] >= .002 - 1e-14:
        selected = 'R2'
    summary = read(stage / 'summary.json')
    assert summary['selected'] == selected and summary['eligible'] == eligible
    assert summary['continue_check'] == (selected is not None)
    if selected:
        assert summary['primary'] == ('R1-43' if selected == 'R1' else 'R2')
        assert summary['replication'] == ('R1-44' if selected == 'R1' else None)
        frozen = read(run / 'frozen-protocol.json')
        for key in ('selected', 'primary', 'replication', 'eligible', 'continue_check'):
            assert frozen['selection'][key] == summary[key]
        assert frozen['bootstrap_seed'] == 20261153 and frozen['augmentation_seed'] == 20261155
        assert frozen['bootstrap_draws'] == 2000
        resolver = AssetResolver()
        for path, digest in frozen['files_sha256'].items():
            try:
                resolver.resolve(path, digest)
            except ValueError:
                original = run / 'source' / logical_path(path)
                if Path(path).suffix not in ('.py', '.md') or not original.exists() or sha(original) != digest:
                    raise
        for method in methods:
            model = stage / 'models' / (method + '.joblib')
            assert frozen['files_sha256'].get(str(model.absolute())) == sha(model)
        for path in (stage / 'cutoffs.json', stage / 'metrics.json', stage / 'summary.json'):
            assert frozen['files_sha256'].get(str(path.absolute())) == sha(path)
    return summary


def independent_bootstrap(ids, labels, errors, scores, groups=None, draws=2000):
    groups = ids if groups is None else groups
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first]
    np.testing.assert_array_equal(group_labels[inverse], labels)
    strata = [np.flatnonzero(group_labels == c) for c in np.unique(group_labels)]
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    order = {name: [np.lexsort((keys, value[j])) for j in range(2)] for name, value in scores.items()}
    result = {name: np.empty((draws, 3)) for name in scores}
    rng = np.random.default_rng(20261153)
    for draw in range(draws):
        clusters = np.zeros(len(unique), np.int64)
        for rows in strata:
            clusters[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        counts = clusters[inverse]
        budget = int(np.ceil(.9 * counts.sum()))
        for name, rankings in order.items():
            risks = []
            for j, ranking in enumerate(rankings):
                cumulative = np.cumsum(counts[ranking])
                accepted = np.minimum(counts[ranking], np.maximum(budget - cumulative + counts[ranking], 0))
                risks.append(float(accepted @ errors[j, ranking] / budget))
            result[name][draw] = (*risks, (risks[0] + risks[1]) / 2)
    return result


def audit_evaluation(run, name, selection, counter):
    stage = run / name
    data = audit_input(run, stage, counter, name)
    names = ['R0', selection['primary']] + ([selection['replication']] if selection.get('replication') else [])
    scores = {m: model_score(joblib.load(run / 'policy/models' / (m + '.joblib')), data[f'x_{m}']) for m in names}
    scores.update({m: data[m] for m in ('formal_rm', 'MSP', 'Margin', 'Entropy')})
    metrics = audit_decisions(stage, data, scores, counter, read(run / 'policy/cutoffs.json'))
    expected_boot = independent_bootstrap(data['ids'], data['targets'], data['errors'], scores, data.get('groups'))
    saved_boot = arrays(stage / 'bootstrap.npz')
    if set(saved_boot) != set(expected_boot) or any(value.shape != (2000, 3) for value in saved_boot.values()):
        raise ValueError('Paired bootstrap methods/draws are incomplete.')
    for key, value in saved_boot.items():
        np.testing.assert_array_equal(value, expected_boot[key])
    counter['bootstrap_draws'] += 2000
    comparisons = read(stage / 'comparisons.json')
    expected_comparisons = {m + ' minus ' + reference for m in names if m != 'R0' for reference in ('R0', 'formal_rm')}
    if set(comparisons) != expected_comparisons:
        raise ValueError('The complete primary/replication paired comparisons were not retained.')
    for key, record in comparisons.items():
        candidate, reference = key.split(' minus ')
        expected = expected_boot[candidate] - expected_boot[reference]
        for j, field in enumerate(('clean', 'augmented', 'M')):
            np.testing.assert_allclose(record['intervals'][field], np.quantile(expected[:, j], [.025, .975]), rtol=0, atol=1e-12)
            point = metrics[candidate]['M'] - metrics[reference]['M'] if field == 'M' else metrics[candidate][field]['at_90']['risk'] - metrics[reference][field]['at_90']['risk']
            np.testing.assert_allclose(record['point'][field], point, rtol=0, atol=1e-12)
    points = {m: all(gate(metrics[m], metrics[r]) for r in ('R0', 'formal_rm')) for m in names if m != 'R0'}
    interval = comparisons[selection['primary'] + ' minus formal_rm']['intervals']
    intervals = interval['M'][1] < 0 and interval['clean'][1] <= .001 + 1e-14
    passed = all(points.values()) and (intervals or name == 'check')
    summary = read(stage / 'summary.json')
    assert summary['pass'] == passed and summary['point_pass'] == points
    if name == 'confirmation':
        selection_evidence = read(stage / 'selection.json')
        assert selection_evidence['augmentation_seed'] == 20261155
        counter['confirmation_selection'] = audit_confirmation_selection(run, stage, counter, augmentation_seed=20261155)
    return summary


def audit_stage_receipts(run, events, *, original_unsealed=False):
    evidence = {}
    stages = [name for name in ('fit', 'policy', 'check', 'confirmation', 'benchmark')
              if (run / name / 'summary.json').exists()]
    for name in stages:
        receipt = run / name / 'stage-receipt.json'
        if not receipt.exists():
            if not original_unsealed:
                raise ValueError('A new execution is missing its completed-stage receipt.')
            evidence[name] = {'receipt_present': False, 'original_execution_unsealed': True,
                              'gate_recomputed_from_saved_predictions': True}
            continue
        value = read(receipt)
        anchors = [e for e in events if e['event'] == 'stage_completed_and_bound' and e['phase'] == name]
        if len(anchors) != 1 or anchors[0]['receipt_sha256'] != sha(receipt):
            raise ValueError('Stage receipt is detached from its trajectory digest anchor.')
        if value['original_config_sha256'] != sha(run / 'config.json') or value['phase'] != name:
            raise ValueError('Stage receipt configuration/phase binding changed.')
        expected_names = {p.relative_to(receipt.parent).as_posix() for p in receipt.parent.rglob('*') if p.is_file() and p != receipt}
        if set(value['files_sha256']) != expected_names:
            raise ValueError('Completed-stage receipt omitted artifacts.')
        for file, checksum in value['files_sha256'].items():
            target = (receipt.parent / file).resolve()
            if not target.is_relative_to(receipt.parent.resolve()) or sha(target) != checksum:
                raise ValueError('Completed-stage receipt bytes changed.')
        later = {'fit': 'policy', 'policy': 'check', 'check': 'confirmation', 'confirmation': 'benchmark'}.get(name)
        next_events = [e for e in events if (e['event'] == 'authorized_partition_auxiliary_logits' and e['partition'] == later)
                       or (later == 'confirmation' and e['event'] in ('cinic_download_progress', 'independent_selection_frozen'))
                       or (later == 'benchmark' and e['event'] == 'timing_pool_completed')]
        if next_events and anchors[0]['sequence'] >= min(e['sequence'] for e in next_events):
            raise ValueError('Stage was bound after subsequent data access.')
        evidence[name] = {'receipt_present': True, 'trajectory_digest_and_chronology_verified': True}
    return evidence


def audit(run, output, *, fit_only=False, partial_failure=False):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    summary = verify_artifacts(run, completed=not fit_only and not partial_failure)
    if summary and summary.get('stop_stage') == 'confirmation_input_contract_failed':
        partial_failure = True
    config = read(run / 'config.json')
    resolver = AssetResolver()
    revisions = []
    declared = read(run / 'source-revisions.json') if (run / 'source-revisions.json').exists() else None
    if declared:
        if declared['original_config_sha256'] != sha(run / 'config.json') or declared['fitted_models_changed']:
            raise ValueError('Source revisions changed the frozen configuration or models.')
        for path, record in declared['files'].items():
            original = run / 'source' / logical_path(path)
            current_snapshot = (run / record['snapshot']).resolve()
            if (path not in config['input_sha256'] or Path(path).suffix not in ('.py', '.md')
                    or record['executed_sha256'] != config['input_sha256'][path]
                    or sha(original) != record['executed_sha256'] or not current_snapshot.is_relative_to(run.resolve())
                    or sha(current_snapshot) != record['current_sha256']):
                raise ValueError('Declared source revision is not bound to original and revised snapshots.')
    for name, expected in config['input_sha256'].items():
        try:
            resolver.resolve(name, expected)
        except ValueError:
            snapshot = run / 'source' / logical_path(name)
            if Path(name).suffix not in ('.py', '.md') or not snapshot.exists() or sha(snapshot) != expected:
                raise
            revisions.append({'path': name, 'executed_sha256': expected, 'current_sha256': sha(Path(name)),
                              'executed_snapshot': str(snapshot), 'later_revision_not_used_for_fitting': True})
    counter = {'fields': 0, 'maximum_difference': 0., 'feature_values': 0, 'score_values': 0,
               'maximum_feature_difference': 0., 'LR_models_checked': 0, 'maximum_LR_gradient_residual': 0., 'bootstrap_draws': 0}
    fit, fit_data = audit_fit(run, counter)
    results = {'fit': fit}
    if not fit_only and (run / 'policy').exists():
        assert fit['continue_policy']
        results['policy'] = audit_policy(run, fit_data, fit, counter)
    if not fit_only and (run / 'check').exists():
        assert results['policy']['continue_check']
        results['check'] = audit_evaluation(run, 'check', results['policy'], counter)
    if not fit_only and (run / 'confirmation/summary.json').exists():
        assert results['check']['pass']
        results['confirmation'] = audit_evaluation(run, 'confirmation', results['policy'], counter)
    if not fit_only and (run / 'benchmark').exists():
        assert results['confirmation']['pass']
        from scripts.benchmark_independent_model_round11 import timing_summary
        import csv
        measured = read(run / 'benchmark/summary.json')
        for pool in ('dev', 'historical'):
            rows = []
            for start in (0, 5):
                with (run / f'benchmark/{pool}-blocks{start}-{start+4}/timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                    rows.extend(csv.DictReader(handle))
            assert measured['pools'][pool] == timing_summary(rows)
        results['benchmark'] = {'raw_timing_statistics_recomputed': True}
    events = [json.loads(line) for line in (run / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    receipts = audit_stage_receipts(run, events, original_unsealed=bool(declared and declared.get('current_confirmation_process_uses_original_source')))
    assert [e['sequence'] for e in events] == list(range(1, len(events) + 1))
    assert all(b['elapsed_seconds'] >= a['elapsed_seconds'] for a, b in zip(events, events[1:]))
    assert sum(e['event'] == 'LR_fit_started' and e['scope'] == 'outer' for e in events) == 20
    assert sum(e['event'] == 'LR_fit_started' and e['scope'] == 'full_Fit' for e in events) <= 4
    if partial_failure:
        failure = read(run / 'failure.json')
        assert failure['phase'] == 'confirm' and results['check']['pass']
        assert not (run / 'confirmation/input.npz').exists() and not (run / 'confirmation/bootstrap.npz').exists()
        assert not (run / 'benchmark').exists()
        assert events[-1]['event'] == 'failed' and events[-1]['error'] == failure['error']
        results['confirmation'] = {'completed': False, 'status': 'input_contract_failure',
                                   'predictions_computed': False, 'bootstrap_computed': False, 'failure_sha256': sha(run / 'failure.json')}
        if summary:
            assert summary['stop_stage'] == 'confirmation_input_contract_failed'
            assert not summary['independent_confirmation_performed'] and not summary['benchmark_executed']
    elif not fit_only:
        stop = ('fit_quality_screen_failed' if not fit['continue_policy'] else
                'policy_quality_screen_failed' if not results.get('policy', {}).get('continue_check', False) else
                'check_quality_screen_failed' if not results.get('check', {}).get('pass', False) else
                'independent_confirmation_not_passed' if not results.get('confirmation', {}).get('pass', False) else
                'quality_confirmed_cost_reported')
        assert summary['stop_stage'] == stop
        expected_next = {'fit_quality_screen_failed': 'policy', 'policy_quality_screen_failed': 'check',
                         'check_quality_screen_failed': 'confirmation', 'independent_confirmation_not_passed': 'benchmark'}
        if stop in expected_next:
            assert not (run / expected_next[stop]).exists()
    result = {'status': 'passed', 'scope': 'Fit_before_Policy' if fit_only else 'all_executed_stages',
              'source': str(run), 'results': results, **counter,
              'current_source_revisions': revisions, 'R2_auxiliary_order_invariant': True,
              'classifier_prediction_and_error_labels_preserved': True, 'training_repeated': False,
              'classifier_forward_repeated': False, 'stop_gates_and_budget_verified': True,
              'stage_receipts': receipts, 'original_stage_receipts_missing': any(not p['receipt_present'] for p in receipts.values()),
              'source_revision_manifest_sha256': sha(run / 'source-revisions.json') if declared else None,
              'source_failure_sha256': sha(run / 'failure.json') if partial_failure else None,
              'source_summary_sha256': sha(run / 'summary.json') if summary else None,
              'source_fit_input_sha256': sha(run / 'fit/input.npz'), 'auditor_sha256': sha(Path(__file__))}
    write(output / 'audit.json', result)
    finalize(output, {'kind': 'independent-model-round11-audit-v1', **result}, trajectory)
    print(json.dumps({k: v for k, v in result.items() if k not in ('results', 'current_source_revisions')}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--partial-failure', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(1):
        torch.set_num_threads(1)
        audit(args.run.absolute(), args.output.absolute(), fit_only=args.fit_only, partial_failure=args.partial_failure)


if __name__ == '__main__':
    main()
