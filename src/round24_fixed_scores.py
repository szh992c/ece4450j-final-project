"""Fixed-answer external scoring diagnostics for the Round 23 frozen logits."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .rm_evaluation import calibration_ece
from .round19_statistics import accepted_overlap


SEEDS = (142, 242)
SCORE_METHODS = ('sure_msp', 'pair_fixed', 'ce_fixed')
KINDS = ('impulse_noise', 'snow', 'contrast', 'pixelate')
SEVERITIES = (1, 3, 5)
CONDITIONS = ('clean', *(f'{kind}-{severity}' for kind in KINDS
                         for severity in SEVERITIES))
SHIFTED_CONDITIONS = CONDITIONS[1:]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261204


def softmax64(logits):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] != 10 \
            or not np.isfinite(values).all():
        raise ValueError('Expected finite N by 10 logits.')
    shifted = values - values.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def tie_keys(ids):
    return np.asarray([hashlib.sha256(f'round24-fixed-score:{int(value)}'.encode()).hexdigest()
                       for value in np.asarray(ids)], dtype='U64')


def load_aligned_pair(source, seed, condition, scorer):
    """Load SURE answers plus one frozen scorer's probability for that answer."""
    if scorer not in ('sure', 'ce', 'pair'):
        raise ValueError(f'Unknown scorer: {scorer}')
    base = source / f'seed-{seed}' / 'sure' / f'{condition}.npz'
    score_path = source / f'seed-{seed}' / scorer / f'{condition}.npz'
    with np.load(base, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    with np.load(score_path, allow_pickle=False) as data:
        score_arrays = {key: data[key].copy() for key in data.files}
    for key in ('ids', 'targets', 'groups'):
        np.testing.assert_array_equal(arrays[key], score_arrays[key])
    ids, targets = arrays['ids'], arrays['targets']
    prediction = arrays['prediction']
    if ids.ndim != 1 or targets.shape != ids.shape or prediction.shape != ids.shape:
        raise ValueError(f'Unexpected aligned-array shapes: {condition}/{seed}')
    if len(np.unique(ids)) != len(ids) or not np.isin(targets, np.arange(10)).all():
        raise ValueError(f'Expected unique IDs and valid labels: {condition}/{seed}')
    errors = prediction != targets
    np.testing.assert_array_equal(errors, arrays['errors'])
    probabilities = softmax64(arrays['logits'])
    np.testing.assert_allclose(probabilities[np.arange(len(ids)), prediction],
                               arrays['msp'], rtol=0, atol=5e-15)
    score_probabilities = softmax64(score_arrays['logits'])
    confidence = score_probabilities[np.arange(len(ids)), prediction]
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError(f'Invalid fixed-answer confidence: {condition}/{seed}')
    return {
        'ids': ids.astype(np.int64), 'targets': targets.astype(np.int64),
        'groups': arrays['groups'].astype(np.int64), 'prediction': prediction,
        'errors': errors, 'confidence': confidence,
        'error_score': 1.0 - confidence, 'source_prediction': score_arrays['prediction'],
    }


def condition_analysis(records, coverages=(.80, .90, .95)):
    ids, targets = records['ids'], records['targets']
    prediction, errors = records['prediction'], records['errors']
    correct = (~errors).astype(np.int64)
    scores = records['error_score']
    keys = tie_keys(ids)
    order = np.lexsort((keys, scores))
    keep90 = int(np.ceil(.9 * len(ids)))
    accepted90 = np.zeros(len(ids), dtype=bool)
    accepted90[order[:keep90]] = True
    sorted_errors = errors[order]
    curve = sorted_errors.cumsum(dtype=np.int64) / np.arange(1, len(ids) + 1)
    metrics = {
        'samples': len(ids), 'accuracy': float(correct.mean()),
        'error_auroc': float(roc_auc_score(errors, scores)),
        'aurc': float(curve.mean()), 'ece_15_bins': float(calibration_ece(correct, records['confidence'])),
        'accepted_at_90': keep90,
        'accepted_errors_at_90': int(sorted_errors[:keep90].sum()),
        'risk_at_90': float(sorted_errors[:keep90].mean()),
    }
    masks90 = []
    for coverage in coverages:
        keep = int(np.ceil(coverage * len(ids)))
        accepted = np.zeros(len(ids), dtype=bool)
        accepted[order[:keep]] = True
        masks90.append(accepted)
        suffix = int(round(coverage * 100))
        metrics[f'accepted_errors_at_{suffix}'] = int(sorted_errors[:keep].sum())
        metrics[f'risk_at_{suffix}'] = float(sorted_errors[:keep].mean())
    for threshold in (.95, .99):
        high = records['confidence'] >= threshold
        metrics[f'H_at_{threshold}'] = int(high.sum())
        metrics[f'E_at_{threshold}'] = int((high & errors).sum())
        metrics[f'E/H_at_{threshold}'] = (metrics[f'E_at_{threshold}'] / metrics[f'H_at_{threshold}']
                                          if metrics[f'H_at_{threshold}'] else None)
        if threshold == .95:
            metrics['accepted_high_errors_at_0.95'] = int((high & errors & accepted90).sum())
    return metrics, accepted90, curve


def bootstrap_multiplicity(targets, groups, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    targets, groups = np.asarray(targets), np.asarray(groups)
    unique, first_rows, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = targets[first_rows]
    if not np.array_equal(targets, group_labels[inverse]):
        raise ValueError('Bootstrap requires class-pure near-duplicate groups.')
    rng = np.random.default_rng(seed)
    multiplicity = np.ones((draws + 1, len(unique)), dtype=np.int16)
    for label in np.unique(group_labels):
        rows = np.flatnonzero(group_labels == label)
        multiplicity[1:, rows] = rng.multinomial(
            len(rows), np.full(len(rows), 1 / len(rows)), draws)
    return multiplicity, unique, group_labels, inverse


def bootstrap_macro_risk(orders, errors, multiplicity, inverse):
    """Return draws by methods by seeds for the 12-condition macro risk@90."""
    method_names = tuple(orders)
    expected_seeds = set(SEEDS)
    if any(set(orders[method]) != expected_seeds for method in method_names) \
            or any(set(errors[method]) != expected_seeds for method in method_names):
        raise ValueError(f'Bootstrap arrays need seeds {SEEDS}: '
                         f'{[(method, sorted(orders[method]), sorted(errors[method])) for method in method_names]}')
    for method in method_names:
        if any(len(errors[method][seed]) != len(orders[method][seed]) for seed in SEEDS):
            raise ValueError(f'Condition order and error counts differ for {method}.')
    result = np.empty((len(multiplicity), len(method_names), len(SEEDS)), dtype=np.float64)
    counts = multiplicity[:, inverse].astype(np.int64)
    for method_index, method in enumerate(method_names):
        for seed_index, seed in enumerate(SEEDS):
            risks = []
            for order, condition_errors in zip(orders[method][seed], errors[method][seed]):
                accepted_errors, keep = accepted_overlap(counts, order, condition_errors)
                risks.append(accepted_errors / keep)
            result[:, method_index, seed_index] = np.mean(risks, axis=0)
    return result


def interval_summary(draws, method, reference='sure_msp'):
    """Summarize macro corrupted risk deltas for each seed and the seed mean."""
    left = draws[:, SCORE_METHODS.index(method), :]
    right = draws[:, SCORE_METHODS.index(reference), :]
    delta = left - right
    observed, bootstrap = delta[0], delta[1:]
    return {
        'delta_by_seed': observed.tolist(),
        'mean_delta': float(observed.mean()),
        'interval95': np.quantile(bootstrap.mean(axis=1), [.025, .975]).tolist(),
        'seed_interval95': [np.quantile(bootstrap[:, seed], [.025, .975]).tolist()
                            for seed in range(len(SEEDS))],
    }
