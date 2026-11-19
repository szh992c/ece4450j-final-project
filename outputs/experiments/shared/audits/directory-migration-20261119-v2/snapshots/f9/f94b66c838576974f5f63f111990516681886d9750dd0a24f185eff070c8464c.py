"""Independent, error-positive replay of bounded round-nine artifacts.

No production metric, gate, feature, or probability helper is imported here.
Integer multiplicities represent paired original-image bootstrap copies.
"""

import argparse
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize


ROOT = Path(__file__).resolve().parents[1]
VIEWS = ('clean', 'augmented')
DEVELOPMENT = ROOT / 'outputs/early-exit-round7-development-20261116-005608-600403'
ROUND8 = ROOT / 'outputs/early-exit-round8-20261116-111742-084042'


def arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _inputs(y_error, scores, counts=None):
    raw = np.asarray(y_error)
    values = np.asarray(scores, dtype=float)
    if raw.ndim != 1 or values.shape != raw.shape or not np.isin(raw, [0, 1]).all():
        raise ValueError('Require matching binary errors and one-dimensional scores.')
    if not np.isfinite(values).all():
        raise ValueError('Scores must be finite.')
    weight = np.ones(len(raw), dtype=np.int64) if counts is None else np.asarray(counts)
    if weight.shape != raw.shape or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Require nonnegative original-copy multiplicities.')
    if not np.equal(weight, np.floor(weight)).all() or not weight.sum():
        raise ValueError('Original-copy multiplicities must be integers with positive total.')
    return raw.astype(bool), values, weight.astype(np.int64)


def independent_ranking(y_error, scores, counts=None):
    """Weighted rank-sum AUROC and AP using complete score-tie thresholds."""
    errors, values, weight = _inputs(y_error, scores, counts)
    positives = int(weight[errors].sum())
    negatives = int(weight[~errors].sum())
    if not positives or not negatives:
        return None, None
    order = sorted(np.flatnonzero(weight), key=lambda row: values[row])
    negative_below = 0
    concordant = 0.
    groups = []
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rows = np.asarray(order[cursor:end])
        group_positive = int(weight[rows][errors[rows]].sum())
        group_negative = int(weight[rows][~errors[rows]].sum())
        concordant += group_positive * (negative_below + .5 * group_negative)
        negative_below += group_negative
        groups.append((group_positive, group_negative))
        cursor = end
    seen_positive = seen_total = 0
    ap = 0.
    for group_positive, group_negative in reversed(groups):
        seen_positive += group_positive
        seen_total += group_positive + group_negative
        ap += group_positive / positives * seen_positive / seen_total
    return float(concordant / (positives * negatives)), float(ap)


def independent_calibration(y_error, probability, counts=None):
    errors, probability, weight = _inputs(y_error, probability, counts)
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError('Calibration requires P(final_error) in [0, 1].')
    n = int(weight.sum())
    bin_ids = np.minimum((15 * probability).astype(int), 14)
    ece = 0.
    bin_counts = []
    for index in range(15):
        rows = bin_ids == index
        size = int(weight[rows].sum())
        bin_counts.append(size)
        if size:
            observed = float(np.dot(weight[rows], errors[rows]) / size)
            expected = float(np.dot(weight[rows], probability[rows]) / size)
            ece += size / n * abs(observed - expected)
    return {'brier': float(np.dot(weight, (probability - errors) ** 2) / n),
            'ece15': float(ece), 'bin_counts': bin_counts}


def independent_budget(y_error, early_rejected, final_scores, ids=None, counts=None):
    """Accept ceil(.9*N) survivor copies, ordered by score then original ID."""
    rejected = np.asarray(early_rejected, dtype=bool)
    errors, scores, weight = _inputs(y_error, np.where(rejected, 0., final_scores), counts)
    original_ids = np.arange(len(errors)) if ids is None else np.asarray(ids)
    if rejected.shape != errors.shape or original_ids.shape != errors.shape:
        raise ValueError('Reject mask and original IDs must match errors.')
    if len(np.unique(original_ids)) != len(original_ids):
        raise ValueError('Original IDs must be unique before bootstrap expansion.')
    n = int(weight.sum())
    required = (9 * n + 9) // 10
    survivors = int(weight[~rejected].sum())
    selected = np.zeros(len(errors), dtype=np.int64)
    result = {'samples': n, 'required_count': required, 'survivor_count': survivors,
              'early_rejected_count': n - survivors, 'maximum_coverage': survivors / n,
              'risk_at_90': None, 'accepted_count': None, 'accepted_errors': None,
              'selected_counts': selected, 'unreachable_reason': None}
    if survivors < required:
        result['unreachable_reason'] = 'Survivors fewer than ceil(0.9*N).'
        return result
    remaining = required
    for row in sorted(np.flatnonzero(~rejected), key=lambda i: (scores[i], original_ids[i])):
        selected[row] = min(remaining, int(weight[row]))
        remaining -= int(selected[row])
        if not remaining:
            break
    wrong = int(np.dot(selected, errors))
    result.update(risk_at_90=wrong / required, accepted_count=required, accepted_errors=wrong)
    return result


def explicit_risk90(y_error, early_rejected, final_scores, ids=None, counts=None):
    """Separate bootstrap reference: explicitly repeat and sort original copies."""
    rejected = np.asarray(early_rejected, dtype=bool)
    errors, scores, weight = _inputs(y_error, np.where(rejected, 0., final_scores), counts)
    original_ids = np.arange(len(errors)) if ids is None else np.asarray(ids)
    copies = np.repeat(np.arange(len(errors)), weight)
    need = (9 * len(copies) + 9) // 10
    survivors = [int(i) for i in copies if not rejected[i]]
    if len(survivors) < need:
        return None
    ordered = sorted(survivors, key=lambda i: (scores[i], original_ids[i]))
    return float(sum(bool(errors[i]) for i in ordered[:need]) / need)


def interval_with_count(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    return {'ci95': np.quantile(values[valid], [.025, .975]).tolist() if valid.any() else None,
            'valid_draws': int(valid.sum()), 'undefined_draws': int((~valid).sum())}


def paired_bootstrap(candidate, baseline, draws=2000, seed=20261138):
    """Replay all draws with explicit original copies, shared across both views."""
    if len(candidate) != 2 or len(baseline) != 2 or draws <= 0:
        raise ValueError('Require two paired views and positive bootstrap draws.')
    ids, targets = np.asarray(baseline[0]['ids']), np.asarray(baseline[0]['targets'])
    for record in [*candidate, *baseline]:
        np.testing.assert_array_equal(record['ids'], ids)
        np.testing.assert_array_equal(record['targets'], targets)
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    rng = np.random.default_rng(seed)
    differences = np.full((draws, 3), np.nan)
    for draw in range(draws):
        counts = np.zeros(len(ids), dtype=np.int64)
        for group in groups:
            counts[group] = rng.multinomial(len(group), np.full(len(group), 1 / len(group)))
        for view in range(2):
            risks = [explicit_risk90(r['y_error'], r['early_rejected'], r['final_error_score'], ids, counts)
                     for r in (candidate[view], baseline[view])]
            if all(r is not None for r in risks):
                differences[draw, view] = risks[0] - risks[1]
        differences[draw, 2] = differences[draw, :2].mean()
    validity = {name: interval_with_count(differences[:, column])
                for column, name in enumerate((*VIEWS, 'M'))}
    reachable = np.isfinite(differences).all(axis=1)
    point_risks = [explicit_risk90(r['y_error'], r['early_rejected'], r['final_error_score'], ids)
                   for r in candidate]
    point_reachable = all(value is not None for value in point_risks)
    supported = bool(point_reachable and reachable.all() and validity['M']['ci95'][1] < 0
                     and validity['clean']['ci95'][1] <= .001)
    return {'draws': draws, 'seed': seed, 'intervals': {name: r['ci95'] for name, r in validity.items()},
            'validity': validity, 'valid_draws': int(reachable.sum()),
            'unreachable_draws': int((~reachable).sum()), 'point_risks': point_risks,
            'point_reachable': point_reachable, 'supports_quality_improvement': supported}, differences


def independent_features(head_logits, pooled):
    """Reconstruct only layer3 pooled values and the three confidence summaries."""
    z = np.asarray(head_logits, dtype=np.float64)
    h = np.asarray(pooled, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 10 or h.shape != (len(z), 256):
        raise ValueError('Expected layer3 logits (N,10) and pooled features (N,256).')
    shifted = z - z.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    p = np.exp(logp)
    top = np.sort(z, axis=1)[:, -2:]
    summary = np.column_stack([p.max(axis=1), -(p * logp).sum(axis=1), top[:, 1] - top[:, 0]])
    return np.column_stack([h, summary])


def independent_acceptance(y_error, accepted, early_rejected=None):
    errors = np.asarray(y_error, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    early = np.zeros(len(errors), dtype=bool) if early_rejected is None else np.asarray(early_rejected, dtype=bool)
    if accepted.shape != errors.shape or early.shape != errors.shape or not len(errors):
        raise ValueError('Require aligned nonempty decision arrays.')
    if (accepted & early).any():
        raise ValueError('An early rejected image cannot be accepted.')
    n = len(errors)
    tp = int((errors & ~accepted).sum())
    fp = int((~errors & ~accepted).sum())
    fn = int((errors & accepted).sum())
    answers = int(accepted.sum())
    return {'samples': n, 'coverage': answers / n, 'accepted': answers,
            'early_rejected': int(early.sum()), 'final_rejected': int((~early & ~accepted).sum()),
            'accepted_errors': fn, 'rejected_correct': fp, 'rejected_errors': tp,
            'accepted_correct': answers - fn,
            'risk': fn / answers if answers else None,
            'automatic_accuracy': 1 - fn / answers if answers else None,
            'leaked_errors_per_1000': 1000 * fn / n,
            'takeovers_per_1000': 1000 * (n - answers) / n,
            'error_detection_precision': tp / (tp + fp) if tp + fp else None,
            'error_detection_recall': tp / (tp + fn) if tp + fn else None,
            'error_detection_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'rejected_correct_fraction': fp / (tp + fp) if tp + fp else None,
            'correct_rejection_rate': fp / (n - int(errors.sum())) if n - int(errors.sum()) else None}


def independent_reject_cutoff(scores, rho):
    """Consume whole descending score groups without exceeding the quota."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or not 0 <= rho <= 1:
        raise ValueError('Require nonempty finite error scores and rho in [0,1].')
    if rho == 0:
        return None
    budget = int(np.floor(rho * len(values)))
    used = 0
    for value in sorted(set(values), reverse=True):
        size = int((values == value).sum())
        if used + size > budget:
            return float(np.nextafter(value, np.inf))
        used += size
        if used == budget:
            return float(value)
    return float(values.min())


def independent_policy_candidate(ids, y_error, early_scores, final_scores, rho):
    """Reconstruct the shared Policy quota and clean-only final calibration."""
    ids, errors = np.asarray(ids), np.asarray(y_error, dtype=bool)
    early_scores, final_scores = np.asarray(early_scores), np.asarray(final_scores)
    n = len(ids)
    if errors.shape != (2, n) or early_scores.shape != (2, n) or final_scores.shape != (2, n):
        raise ValueError('Require two paired Policy views.')
    if rho:
        cutoff = max(independent_reject_cutoff(early_scores[v], rho) for v in range(2))
        early = early_scores >= cutoff
    else:
        cutoff, early = None, np.zeros((2, n), dtype=bool)
    need = (9 * n + 9) // 10
    clean_survivors = [row for row in range(n) if not early[0, row]]
    if len(clean_survivors) < need:
        raise ValueError('Policy clean calibration cannot reach the target coverage.')
    threshold = float(sorted(final_scores[0, clean_survivors])[need - 1])
    views = {}
    records = []
    for index, view in enumerate(VIEWS):
        accepted = ~early[index] & (final_scores[index] <= threshold)
        fixed = independent_acceptance(errors[index], accepted, early[index])
        budget = independent_budget(errors[index], early[index], final_scores[index], ids)
        views[view] = {'early_count': int(early[index].sum()), 'risk90': budget['risk_at_90'],
                       'maximum_coverage': budget['maximum_coverage'], 'fixed': fixed}
        records.append({'ids': ids, 'y_error': errors[index], 'early_rejected': early[index],
                        'accepted': accepted, 'final_error_score': final_scores[index]})
    risks = [views[view]['risk90'] for view in VIEWS]
    return {'rho': float(rho), 'early_cutoff': cutoff, 'final_cutoff': threshold,
            **views, 'M': float(np.mean(risks)) if all(r is not None for r in risks) else None}, records


def independent_metrics(y_error, score, ids, early_rejected=None):
    errors, probability, _ = _inputs(y_error, score)
    early = np.zeros(len(errors), dtype=bool) if early_rejected is None else np.asarray(early_rejected, dtype=bool)
    auc, ap = independent_ranking(errors, probability)
    calibration = independent_calibration(errors, probability)
    budget = independent_budget(errors, early, probability, ids)
    return {'samples': len(errors), 'errors': int(errors.sum()), 'error_rate': float(errors.mean()),
            'error_auroc': auc, 'error_ap': ap, 'brier': calibration['brier'],
            'ece15': calibration['ece15'], 'risk_at_90': budget['risk_at_90'],
            'accepted90_count': budget['accepted_count'], 'accepted90_errors': budget['accepted_errors'],
            'maximum_coverage': budget['maximum_coverage'],
            'ranking_undefined_reason': 'Single-class evaluation fold.' if auc is None else None}


def verify_metrics(errors, scores, ids, expected):
    """Compare reported probability and budget metrics to separate formulas."""
    metrics = independent_metrics(errors, scores, ids)
    names = {'samples': 'samples', 'errors': 'errors', 'error_prevalence': 'error_rate',
             'error_average_precision': 'error_ap', 'error_ap': 'error_ap', 'error_auroc': 'error_auroc',
             'binary_brier': 'brier', 'brier': 'brier', 'ece_15_equal_width': 'ece15', 'ece15': 'ece15',
             'risk_at_90': 'risk_at_90', 'risk90': 'risk_at_90',
             'accepted90': 'accepted90_count',
             'accepted90_count': 'accepted90_count', 'accepted90_errors': 'accepted90_errors',
             'maximum_coverage': 'maximum_coverage'}
    for name, internal in names.items():
        if name in expected:
            _assert_close(metrics[internal], expected[name], f'Metric {name}')
    budget = independent_budget(errors, np.zeros(len(ids), bool), scores, ids)
    rejected = budget['selected_counts'] == 0
    y = np.asarray(errors, dtype=bool)
    for name, value in [('rejected90_errors', int((rejected & y).sum())),
                        ('rejected90_correct', int((rejected & ~y).sum()))]:
        if name in expected:
            _assert_close(value, expected[name], name)
    for required in ('error_auroc',):
        if required not in expected:
            raise AssertionError(f'Missing fold metric {required}.')
    if not any(k in expected for k in ('error_average_precision', 'error_ap')):
        raise AssertionError('Missing error-positive average precision.')
    for key in ('bucket_counts', 'bin_counts'):
        if key in expected:
            _assert_close(independent_calibration(errors, scores)['bin_counts'], expected[key], 'ECE counts')
    if 'bce' in expected:
        p = np.clip(np.asarray(scores), np.finfo(float).eps, 1 - np.finfo(float).eps)
        y = np.asarray(errors, dtype=bool)
        bce = float(-sum(np.log(p[y])) - sum(np.log1p(-p[~y]))) / len(y)
        _assert_close(bce, expected['bce'], 'Error-positive BCE')
    if 'undefined_reason' in expected:
        reason = 'single_class' if metrics['error_auroc'] is None else None
        _assert_close(reason, expected['undefined_reason'], 'Undefined ranking reason')
    return metrics


def independent_gate(candidate, reference):
    """The predefined five-fold M gate; fold risks are never globally reranked."""
    if len(candidate) != 5 or len(reference) != 5:
        raise ValueError('The fixed development screen requires all five folds.')
    delta_m, delta_clean = [], []
    for a, b in zip(candidate, reference):
        if any(a[view]['risk_at_90'] is None or b[view]['risk_at_90'] is None for view in VIEWS):
            return {'passed': False, 'mean_M_gain': None, 'mean_clean_degradation': None,
                    'folds_improved': 0, 'undefined_reason': 'Undefined fold risk.'}
        if all('accepted90_errors' in record[v] and 'accepted90_count' in record[v]
               for record in (a, b) for v in VIEWS):
            delta = [Fraction(a[v]['accepted90_errors'], a[v]['accepted90_count'])
                     - Fraction(b[v]['accepted90_errors'], b[v]['accepted90_count']) for v in VIEWS]
            delta_m.append(float(sum(delta) / 2))
            delta_clean.append(float(delta[0]))
        else:
            value = float(np.mean([a[v]['risk_at_90'] - b[v]['risk_at_90'] for v in VIEWS]))
            delta_m.append(0. if abs(value) <= 1e-14 else value)
            delta_clean.append(a['clean']['risk_at_90'] - b['clean']['risk_at_90'])
    gain = float(-np.mean(delta_m))
    degradation = float(np.mean(delta_clean))
    improved = int(sum(delta < 0 for delta in delta_m))
    return {'passed': bool(gain >= .002 - 1e-14 and improved >= 4 and degradation <= .001 + 1e-14),
            'mean_M_gain': gain, 'mean_clean_degradation': degradation,
            'folds_improved': improved, 'undefined_reason': None}


def _assert_close(actual, expected, context, atol=1e-12):
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise AssertionError(f'{context}: expected {expected!r}, independently found {actual!r}')
    elif isinstance(actual, (str, bool)):
        if actual != expected:
            raise AssertionError(f'{context}: expected {expected!r}, independently found {actual!r}')
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=context)


def verify_manifest(directory):
    """Validate saved content without importing a run's production replay."""
    directory = Path(directory).resolve()
    summary = read_json(directory / 'summary.json')
    if file_sha256(directory / 'manifest.json') != summary['manifest_sha256']:
        raise AssertionError('Run manifest hash differs from summary.')
    manifest = read_json(directory / 'manifest.json')
    for name, expected in manifest.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_sha256(path) != expected:
            raise AssertionError(f'Run artifact hash differs: {name}')
    return summary, len(manifest)


def independent_lr(bundle, features):
    """Direct scaler and linear formula; never call sklearn predict_proba."""
    if bundle.get('target') != 'final_error' or bundle['family'] not in ('D1', 'D2'):
        raise AssertionError('Expected an explicitly final-error LR bundle.')
    model, scaler = bundle['model'], bundle['scaler']
    np.testing.assert_array_equal(model.classes_, [0, 1])
    linear = ((features - scaler.mean_) / scaler.scale_) @ model.coef_[0] + model.intercept_[0]
    result = np.empty_like(linear)
    positive = linear >= 0
    result[positive] = 1 / (1 + np.exp(-linear[positive]))
    exponents = np.exp(linear[~positive])
    result[~positive] = exponents / (1 + exponents)
    return result


def verify_lr_training(bundle, x, y_error):
    """Check the training-only scaler, weights, configuration and optimum residual."""
    x, errors = np.asarray(x, dtype=float), np.asarray(y_error, dtype=bool)
    mean = x.mean(axis=0)
    variance = ((x - mean) ** 2).mean(axis=0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1
    scaler, model = bundle['scaler'], bundle['model']
    _assert_close(scaler.mean_, mean, 'Training-only scaler mean', 2e-12)
    _assert_close(scaler.var_, variance, 'Training-only scaler variance', 2e-11)
    _assert_close(scaler.scale_, scale, 'Training-only scaler scale', 2e-12)
    _assert_close(scaler.n_samples_seen_, len(x) * .5, 'Paired scaler total weight')
    _assert_close(bundle['samples'], len(x), 'Training row count')
    _assert_close(bundle['sample_weight_sum'], len(x) * .5, 'Each view weight is 0.5')
    _assert_close(bundle['errors'], int(errors.sum()), 'Training per-view errors')
    params = model.get_params()
    expected = {'C': 1., 'solver': 'lbfgs', 'max_iter': 5000, 'tol': 1e-6, 'class_weight': None}
    for key, value in expected.items():
        if params[key] != value:
            raise AssertionError(f'Wrong fixed LR setting: {key}')
    if params.get('l1_ratio', 0.) != 0. or int(model.n_iter_.max()) >= 5000:
        raise AssertionError('LR regularization or convergence differs from plan.')
    residual = .5 * (independent_lr(bundle, x) - errors)
    standardized = (x - scaler.mean_) / scaler.scale_
    gradient = standardized.T @ residual + model.coef_[0]
    maximum = float(max(np.max(np.abs(gradient)), abs(residual.sum())) / (.5 * len(x)))
    if maximum > 5e-5:
        raise AssertionError(f'LR training objective has an unexplained gradient: {maximum}')
    return {'training_rows': len(x), 'weight_per_view': .5, 'weight_sum': len(x) / 2,
            'max_average_gradient': maximum, 'iterations': int(model.n_iter_.max())}


def independent_full_scores(diagnostic, rm_bundle):
    """Formal frozen RM-Clean reconstructed from the archived final diagnostic."""
    pooled_key = 'pooled_final' if 'pooled_final' in diagnostic else 'pooled'
    logits, pooled = diagnostic['final_logits'].astype(float), diagnostic[pooled_key].astype(float)
    shifted = logits - logits.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    p = np.exp(logp)
    top = np.sort(logits, axis=1)[:, -2:]
    features = np.column_stack([p.max(axis=1), -(p * logp).sum(axis=1), top[:, 1] - top[:, 0],
                                np.sqrt((pooled * pooled).sum(axis=1))])
    scaler = rm_bundle['scaler']
    standardized = (features - scaler.mean_) / scaler.scale_
    columns = rm_bundle['feature_indices']['RM-Clean']
    model = rm_bundle['models']['RM-Clean']
    np.testing.assert_array_equal(model.classes_, [0, 1])
    linear = standardized[:, columns] @ model.coef_[0] + model.intercept_[0]
    return 1 - 1 / (1 + np.exp(-linear))


def verify_sources(run, config):
    hashes = config.get('input_sha256', {})
    if not hashes:
        raise AssertionError('The run must freeze input and source hashes before fitting.')
    revisions_path = run / 'source-revisions.json'
    revisions = read_json(revisions_path)['revisions'] if revisions_path.exists() else []
    revised = {}
    for revision in revisions:
        if revision['model_or_data_revised']:
            raise AssertionError('This bounded continuation cannot revise fitted models or data.')
        for item in revision['files']:
            path = Path(item['path']).resolve()
            snapshot = (run / item['snapshot']).resolve()
            if (item['path'] not in hashes or not snapshot.is_relative_to(run.resolve())
                    or not snapshot.is_file() or file_sha256(snapshot) != item['sha256']):
                raise AssertionError('An explicit execution-source revision has inconsistent provenance.')
            if path.name != 'run_early_error_round9.py' and item['sha256'] != hashes[item['path']]:
                raise AssertionError('A non-runner implementation changed after Stage A fitting.')
            revised[item['path']] = item
    checked = 0
    current_source_differences = []
    for name, expected in hashes.items():
        path = Path(name).resolve()
        current_expected = revised[name]['sha256'] if name in revised else expected
        if path.is_relative_to(ROOT) and path.suffix in ('.py', '.md'):
            snapshot = run / 'source' / path.relative_to(ROOT)
            if not snapshot.is_file() or file_sha256(snapshot) != expected:
                raise AssertionError(f'Run source snapshot differs: {name}')
            if not path.is_file() or file_sha256(path) != current_expected:
                current_source_differences.append(name)
        elif not path.is_file() or file_sha256(path) != current_expected:
            raise AssertionError(f'Frozen data/model asset changed: {name}')
        checked += 1
    return {'source_files_checked': checked, 'explicit_execution_source_revisions': len(revisions),
            'original_fit_source_snapshots_preserved': True, 'model_or_data_revised': False,
            'current_source_files_differ_from_frozen_execution': current_source_differences,
            'historical_statistics_verified_against_archived_execution_sources': True}


def verify_stage_a_input(run):
    split = arrays(run / 'split-ids.npz')
    frozen = arrays(DEVELOPMENT / 'split-ids.npz')
    for name in ('fit', 'policy', 'check'):
        np.testing.assert_array_equal(split[name], frozen[name])
    if any(set(split[a]) & set(split[b]) for a, b in [('fit', 'policy'), ('fit', 'check'), ('policy', 'check')]):
        raise AssertionError('Fit, Policy and Check original IDs overlap.')
    data = arrays(run / 'stage-a/input.npz')
    ids, targets = data['ids'], data['targets']
    np.testing.assert_array_equal(ids, frozen['fit'])
    n = len(ids)
    if n != 3000 or len(np.unique(ids)) != n or data['x'].shape != (2, n, 259):
        raise AssertionError('Expected all 3000 Fit originals with paired 259-dimensional inputs.')
    if data['y_error'].shape != (2, n):
        raise AssertionError('Expected separate final-error labels for both views.')
    pooled_key = 'pooled3' if 'pooled3' in data else 'layer3_pooled'
    if pooled_key not in data or data[pooled_key].shape != (2, n, 256):
        raise AssertionError('Raw layer3 pooled values are required to audit feature provenance.')
    protocol = read_json(ROOT / 'outputs/final-protocol-v1.json')
    rm_bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
    counts = {}
    for view, name in enumerate(VIEWS):
        diagnostic = arrays(ROUND8 / 'quality' / f'reliability-{name}-diagnostic.npz')
        lookup = {int(value): row for row, value in enumerate(diagnostic['ids'])}
        rows = np.asarray([lookup[int(value)] for value in ids])
        np.testing.assert_array_equal(targets, diagnostic['targets'][rows])
        _assert_close(data['final_logits'][view], diagnostic['final_logits'][rows], f'{name} final source logits', 1e-5)
        _assert_close(data['head_logits'][view], diagnostic['layer3-seed42'][rows], f'{name} head source logits', 1e-5)
        np.testing.assert_array_equal(data['final_logits'][view].argmax(axis=1),
                                      diagnostic['final_logits'][rows].argmax(axis=1))
        np.testing.assert_array_equal(data['head_logits'][view].argmax(axis=1),
                                      diagnostic['layer3-seed42'][rows].argmax(axis=1))
        errors = diagnostic['final_logits'][rows].argmax(axis=1) != targets
        np.testing.assert_array_equal(data['y_error'][view], errors)
        features = independent_features(data['head_logits'][view], data[pooled_key][view])
        _assert_close(features, data['x'][view], f'{name} layer3-only input', 2e-13)
        full = independent_full_scores({'final_logits': data['final_logits'][view],
                                        'pooled_final': data['pooled_final'][view]}, rm_bundle)
        _assert_close(full, data['full_scores'][view], f'{name} frozen formal RM score', 2e-14)
        counts[name] = {'originals': n, 'final_errors': int(errors.sum())}
    if counts['clean']['final_errors'] != 147 or counts['augmented']['final_errors'] != 473:
        raise AssertionError('Fit per-view final-error counts differ from the fixed plan.')
    return data, {'splits_match_round7': True, 'paired_per_view_teacher_labels': counts,
                  'layer3_only_features': True, 'formal_RM_frozen_scores_recomputed': True}


def verify_pair_metrics(ids, errors, scores, head_logits, saved):
    derived = {}
    for index, view in enumerate(VIEWS):
        derived[view] = verify_metrics(errors[index], scores[index], ids, saved[view])
        summaries = independent_features(head_logits[index], np.zeros((len(ids), 256)))[:, 256:]
        high = summaries[:, 0] >= .975
        expected_high = saved[view]['high_confidence_slice']
        if not high.any():
            if expected_high is not None:
                raise AssertionError('An empty high-confidence slice must be null.')
            continue
        sliced = verify_metrics(errors[index, high], scores[index, high], ids[high], expected_high)
        budget = independent_budget(errors[index], np.zeros(len(ids), bool), scores[index], ids)
        rejected = budget['selected_counts'] == 0
        detected = int((rejected & high & errors[index]).sum())
        false_rejected = int((rejected & high & ~errors[index]).sum())
        _assert_close(detected, expected_high['errors_detected_at_global_90'], 'High-confidence detected errors')
        _assert_close(false_rejected, expected_high['correct_rejected_at_global_90'], 'High-confidence false rejects')
        sliced.update(errors_detected_at_global_90=detected, correct_rejected_at_global_90=false_rejected,
                      error_detection_fraction=detected / sliced['errors'] if sliced['errors'] else None)
        derived[view]['high_confidence_slice'] = sliced
    derived['M'] = float(np.mean([derived[v]['risk_at_90'] for v in VIEWS]))
    _assert_close(derived['M'], saved['M'], 'Two-view fold M')
    return derived


def verify_stage_a(run, data, trajectory):
    ids, targets, x, y = (data[name] for name in ('ids', 'targets', 'x', 'y_error'))
    saved_splits = read_json(run / 'folds.json')
    strata = targets * 2 + (~y[0]).astype(int)
    expected_splits = list(StratifiedKFold(5, shuffle=True, random_state=20261136).split(ids, strata))
    if len(saved_splits) != 5:
        raise AssertionError('Exactly five fixed original-group folds are required.')
    all_test_ids = []
    independent_folds = []
    training_checks = []
    for fold, ((train, test), saved_split) in enumerate(zip(expected_splits, saved_splits)):
        _assert_close(fold, saved_split['fold'], 'Fold index')
        np.testing.assert_array_equal(ids[train], saved_split['train_ids'])
        np.testing.assert_array_equal(ids[test], saved_split['test_ids'])
        if set(saved_split['train_ids']) & set(saved_split['test_ids']):
            raise AssertionError('The same original image appears in training and held-out views.')
        all_test_ids.extend(saved_split['test_ids'])
        folder = run / 'stage-a' / f'fold-{fold}'
        score = arrays(folder / 'scores.npz')
        train_score = arrays(folder / 'train-scores.npz')
        saved_metrics = read_json(folder / 'metrics.json')
        saved_train_metrics = read_json(folder / 'train-metrics.json')
        for rows, values in [(test, score), (train, train_score)]:
            np.testing.assert_array_equal(values['ids'], ids[rows])
            np.testing.assert_array_equal(values['targets'], targets[rows])
            np.testing.assert_array_equal(values['y_error'], y[:, rows])
            _assert_close(values['constant'], np.full((2, len(rows)), y[:, train].mean()), 'Training constant')
            _assert_close(values['MSP'], 1 - x[:, rows, 256], 'Layer3 1-MSP')
            _assert_close(values['RM-Clean'], data['full_scores'][:, rows], 'Frozen final RM')
        for family in ('D1', 'D2'):
            features = x[:, :, 256:] if family == 'D1' else x
            training_x = features[:, train].reshape(-1, features.shape[-1])
            bundle = joblib.load(folder / f'{family}.joblib')
            if bundle['family'] != family:
                raise AssertionError('Stored family differs from model path.')
            check = verify_lr_training(bundle, training_x, y[:, train].reshape(-1))
            training_checks.append({'fold': fold, 'family': family, **check})
            for rows, values in [(test, score), (train, train_score)]:
                predicted = independent_lr(bundle, features[:, rows].reshape(-1, features.shape[-1])).reshape(2, -1)
                _assert_close(predicted, values[family], f'{family} direct sigmoid fold {fold}', 2e-14)
        methods = set(score) - {'ids', 'targets', 'y_error'}
        if methods != set(saved_metrics) or methods != set(saved_train_metrics):
            raise AssertionError('Every saved method needs train and held-out metrics.')
        derived = {}
        for method in saved_metrics:
            derived[method] = verify_pair_metrics(ids[test], y[:, test], score[method],
                                                  data['head_logits'][:, test], saved_metrics[method])
            verify_pair_metrics(ids[train], y[:, train], train_score[method],
                                data['head_logits'][:, train], saved_train_metrics[method])
        independent_folds.append(derived)
        trajectory.add('fold_recomputed', fold=fold, methods=sorted(methods),
                       train_originals=len(train), held_out_originals=len(test))
    np.testing.assert_array_equal(np.sort(all_test_ids), np.sort(ids))
    summary = read_json(run / 'stage-a/summary.json')
    aggregates = {}
    for method in independent_folds[0]:
        aggregates[method] = {'M': float(np.mean([fold[method]['M'] for fold in independent_folds]))}
        for view in VIEWS:
            aggregates[method][view] = {}
            for metric in ('risk_at_90', 'error_ap', 'error_auroc', 'brier', 'ece15'):
                values = [fold[method][view][metric] for fold in independent_folds]
                mean = float(np.mean(values)) if all(v is not None for v in values) else None
                aggregates[method][view][metric] = mean
                _assert_close(mean, summary['aggregate'][method][view][metric], f'Fold mean {method}/{view}/{metric}')
        _assert_close(aggregates[method]['M'], summary['aggregate'][method]['M'], f'Mean fold M {method}')
    gates = {}
    for family, reference in [('D1', 'MSP'), ('D2', 'MSP'), ('D2', 'D1')]:
        gate = independent_gate([fold[family] for fold in independent_folds],
                                [fold[reference] for fold in independent_folds])
        saved = summary['screens'][family] if reference == 'MSP' else summary['incremental_screens'][family]
        for actual, key in [(gate['passed'], 'pass'), (-gate['mean_M_gain'], 'M_delta'),
                            (gate['mean_clean_degradation'], 'clean_delta'), (gate['folds_improved'], 'M_improved_folds')]:
            _assert_close(actual, saved[key], f'{family} versus {reference} screen {key}')
        gates[f'{family}-versus-{reference}'] = gate
    lr_pass = gates['D1-versus-MSP']['passed'] or gates['D2-versus-MSP']['passed']
    ap_differences = [float(np.mean([fold['D2'][v]['error_ap'] - fold['D1'][v]['error_ap'] for v in VIEWS]))
                      for fold in independent_folds]
    mean_ap = float(np.mean(ap_differences))
    positive = int(sum(value > 0 for value in ap_differences))
    enter_mlp = bool(not lr_pass and mean_ap >= .01 - 1e-14 and positive >= 4)
    _assert_close(mean_ap, summary['D3_entry']['D2_minus_D1_mean_AP'], 'D3 entry AP difference')
    _assert_close(positive, summary['D3_entry']['AP_positive_folds'], 'D3 entry positive folds')
    _assert_close(enter_mlp, summary['D3_entry']['allowed'], 'D3 entry condition')
    _assert_close(lr_pass, summary['continue_policy'], 'LR Policy entry condition')
    if summary['D3_entry']['uses_policy_or_check']:
        raise AssertionError('D3 entry cannot use Policy or Check.')
    return {'aggregate': aggregates, 'screens': gates, 'training_checks': training_checks,
            'D3_entry_allowed': enter_mlp, 'continue_policy': lr_pass,
            'all_five_folds_recomputed': True, 'fold_risks_never_pooled': True}, independent_folds


def verify_trajectory(run, summary):
    with (run / 'trajectory.jsonl').open(encoding='utf-8') as handle:
        events = [json.loads(line) for line in handle if line.strip()]
    if not events or events[-1]['event'] != 'completed':
        raise AssertionError('Run trajectory does not end with completed.')
    if [event['sequence'] for event in events] != list(range(1, len(events) + 1)):
        raise AssertionError('Trajectory sequence must cover all appended phases exactly once.')
    _assert_close(summary['trajectory_events'], len(events), 'Total trajectory events')
    if any(a['elapsed_seconds'] > b['elapsed_seconds'] for a, b in zip(events, events[1:])):
        raise AssertionError('Trajectory elapsed times restarted between phases.')
    raw_path = run/'trajectory-before-normalization.jsonl'
    if raw_path.exists():
        raw = [json.loads(line) for line in raw_path.read_text(encoding='utf-8').splitlines() if line]
        for original, corrected in zip(raw, events):
            for key, value in original.items():
                if key in ('sequence', 'elapsed_seconds'):
                    _assert_close(corrected['original_'+key], value, 'Preserved raw phase '+key)
                else:
                    if corrected[key] != value:
                        raise AssertionError('Normalized trajectory changed raw event details.')
            if not corrected['sequence_repaired_from_raw_phase_events']:
                raise AssertionError('Trajectory correction is not explicitly identified.')
        if len(raw) >= len(events):
            raise AssertionError('The normalized trajectory must include its repair event.')
    return {'trajectory_events_checked': len(events), 'raw_phase_events_preserved': raw_path.exists()}


def verify_stage_b(run, training_data, trajectory):
    """Independently reconstruct the complete finite Policy selection table."""
    stage = run/'stage-b'
    data = arrays(stage/'input.npz')
    split = arrays(run/'split-ids.npz')
    np.testing.assert_array_equal(data['ids'], split['policy'])
    ids, errors = data['ids'], data['y_error']
    if data['x'].shape != (2, 1500, 259):
        raise AssertionError('Policy must contain exactly the fixed 1500 paired originals.')
    protocol = read_json(ROOT/'outputs/final-protocol-v1.json')
    rm_bundle = joblib.load(Path(protocol['model_run'])/'models.joblib')
    for index, view in enumerate(VIEWS):
        diagnostic = arrays(ROUND8/f'quality/reliability-{view}-diagnostic.npz')
        lookup = {int(value): row for row, value in enumerate(diagnostic['ids'])}
        rows = [lookup[int(value)] for value in ids]
        np.testing.assert_array_equal(data['targets'], diagnostic['targets'][rows])
        np.testing.assert_array_equal(data['final_logits'][index], diagnostic['final_logits'][rows])
        np.testing.assert_array_equal(data['head_logits'][index], diagnostic['layer3-seed42'][rows])
        np.testing.assert_array_equal(errors[index], data['final_logits'][index].argmax(1)!=data['targets'])
        _assert_close(independent_features(data['head_logits'][index], data['pooled3'][index]),
                      data['x'][index], 'Policy layer3 features', 2e-13)
        full = independent_full_scores({'final_logits': data['final_logits'][index],
                                       'pooled_final': data['pooled_final'][index]}, rm_bundle)
        _assert_close(full, data['full_scores'][index], 'Policy formal RM formula', 2e-14)
    scores = arrays(stage/'predictions.npz')
    for key in ('ids', 'targets', 'y_error', 'full_scores'):
        np.testing.assert_array_equal(scores[key], data[key])
    source = read_json(stage/'summary.json')
    expected_families = [key for key, value in read_json(run/'stage-a/summary.json')['screens'].items()
                         if value['pass']]
    if source['eligible_families_from_fit'] != expected_families:
        raise AssertionError('Policy fitted a family which did not pass Fit screening.')
    candidates = read_json(stage/'candidates.json')
    if len(candidates) != 4*len(expected_families):
        raise AssertionError('The complete fixed rho table is missing.')
    baseline, _ = independent_policy_candidate(ids, errors, np.zeros_like(data['full_scores']),
                                               data['full_scores'], 0)
    original_baseline = read_json(stage/'baseline.json')
    _assert_close(baseline['M'], original_baseline['M'], 'Policy baseline M')
    _assert_close(baseline['final_cutoff'], original_baseline['final_cutoff'], 'Policy baseline cutoff')
    derived = []
    full_training_checks = []
    for family in expected_families:
        bundle = joblib.load(stage/'models'/f'{family}.joblib')
        xtrain = training_data['x'][:, :, 256:] if family=='D1' else training_data['x']
        xpolicy = data['x'][:, :, 256:] if family=='D1' else data['x']
        check = verify_lr_training(bundle, xtrain.reshape(-1, xtrain.shape[-1]), training_data['y_error'].reshape(-1))
        full_training_checks.append({'family': family, **check})
        prediction = independent_lr(bundle, xpolicy.reshape(-1, xpolicy.shape[-1])).reshape(2, -1)
        _assert_close(prediction, scores[family], 'Policy detector formula', 2e-14)
        members = [item for item in candidates if item['family']==family]
        if sorted(item['rho'] for item in members) != [0., .02, .05, .08]:
            raise AssertionError('Policy rho grid differs from the fixed plan.')
        for saved in members:
            point, records = independent_policy_candidate(ids, errors, prediction, data['full_scores'], saved['rho'])
            for key in ('early_cutoff', 'final_cutoff', 'M'):
                _assert_close(point[key], saved[key], 'Policy candidate '+key)
            for index, view in enumerate(VIEWS):
                record = records[index]
                early = record['early_rejected']
                budget = independent_budget(errors[index], early, data['full_scores'][index], ids)
                at90 = independent_acceptance(errors[index], budget['selected_counts']>0, early) if budget['risk_at_90'] is not None else None
                for key in ('early_count', 'risk90', 'maximum_coverage'):
                    _assert_close(point[view][key], saved[view][key], f'Policy {view} {key}')
                _assert_close(int((early&errors[index]).sum()), saved[view]['early_errors'], 'Early error count')
                _assert_close(int((early&~errors[index]).sum()), saved[view]['early_correct'], 'Early false reject count')
                for actual, original in ((point[view]['fixed'], saved[view]['fixed']), (at90, saved[view]['at_90'])):
                    if actual is None or original is None:
                        if actual is not original:
                            raise AssertionError('Unreachable Policy metric was not preserved.')
                    else:
                        for key, value in original.items():
                            _assert_close(actual[key], value, f'Policy {view} decision metric {key}')
            change = None if point['M'] is None else point['M']-baseline['M']
            clean = None if point['clean']['risk90'] is None else point['clean']['risk90']-baseline['clean']['risk90']
            eligible = bool(saved['rho']>0 and change is not None and clean is not None
                            and change<=-.002+1e-14 and clean<=.001+1e-14)
            _assert_close(change, saved['M_delta'], 'Policy M delta')
            _assert_close(clean, saved['clean_delta'], 'Policy clean delta')
            _assert_close(eligible, saved['eligible'], 'Policy eligible flag')
            derived.append({'family': family, 'rho': saved['rho'], **point,
                            'M_delta': change, 'clean_delta': clean, 'eligible': eligible})
    passed = [item for item in derived if item['eligible']]
    selected = min(passed, key=lambda item: (item['M'], item['rho'], 3 if item['family']=='D1' else 259)) if passed else None
    if selected is None:
        if source['selected'] is not None or source['continue_check']:
            raise AssertionError('Policy incorrectly proceeded without an eligible nonzero early reject.')
        if (run/'stage-c').exists() or (run/'timing').exists():
            raise AssertionError('Check/performance artifacts exist despite the failed Policy gate.')
    else:
        for key in ('family', 'rho', 'early_cutoff', 'final_cutoff', 'M'):
            _assert_close(selected[key], source['selected'][key], 'Frozen Policy selection '+key)
    trajectory.add('policy_recomputed', candidates=len(derived), families=expected_families,
                   continue_check=selected is not None)
    return {'candidate_count': len(derived), 'candidates': derived,
            'continue_check': selected is not None, 'full_fit_training': full_training_checks,
            'selection_uses_policy_only': True, 'check_evaluated': False, 'performance_evaluated': False}


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use a fresh independent audit directory outside the source run.')
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    try:
        summary, artifacts = verify_manifest(source)
        config = read_json(source / 'config.json')
        write_json(output / 'config.json', {'source_run': str(source),
                   'source_manifest_sha256': file_sha256(source / 'manifest.json'),
                   'auditor_sha256': file_sha256(Path(__file__)), 'production_metrics_imported': False})
        shutil.copyfile(Path(__file__), output / 'audit-source.py')
        sources = verify_sources(source, config)
        timeline = verify_trajectory(source, summary)
        data, inputs = verify_stage_a_input(source)
        stage_a, folds = verify_stage_a(source, data, trajectory)
        write_json(output / 'independent-fold-metrics.json', folds)
        write_json(output / 'independent-stage-a.json', stage_a)
        stage_b = verify_stage_b(source, data, trajectory) if (source/'stage-b').exists() else None
        if stage_b is not None:
            write_json(output/'independent-stage-b.json', stage_b)
        result = {'kind': 'early-error-round9-independent-audit-v1', 'status': 'passed',
                  'audit_scope': 'source_provenance_and_executed_stage_a_b',
                  'source_run': str(source), 'source_stop_stage': summary.get('stop_stage'),
                  'artifacts_checked': artifacts, **sources, **timeline, 'inputs': inputs,
                  'stage_a': stage_a, 'stage_b': stage_b, 'new_independent_confirmation': False,
                  'bootstrap_recomputed': False, 'performance_audited': False}
        finalize(output, result, trajectory)
        print(json.dumps({'audit': str(output), 'status': result['status'],
                          'artifacts_checked': artifacts}), flush=True)
        return result
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, error=str(error))
        finalize(output, {'kind': 'early-error-round9-independent-audit-v1', 'status': 'failed',
                          'source_run': str(source), 'error_type': type(error).__name__, 'error': str(error)}, trajectory)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.run, args.output)


if __name__ == '__main__':
    main()
