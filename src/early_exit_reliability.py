"""Fit-only gates and survivor RMs; protected early acceptance and paired risk."""

import warnings

import numpy as np
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .reliability_features import make_reliability_features
from .reliability_model import FIT_SETTINGS


SEEDS = (42, 20261122, 20261123)
THRESHOLDS = (.80, .90, .95, .975, .99, .995, .999, None)
SPLIT_SEED = 20261126
BOOTSTRAP_SEED = 20261127
TOLERANCE = .001


def output_features(logits):
    return make_reliability_features(logits, np.ones((len(logits), 1)))[:, :3]


def a_features(logits, pooled, prototypes):
    raw = output_features(logits)
    h = np.asarray(pooled, dtype=np.float64)
    norms = np.linalg.norm(h, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero pooled feature norm.')
    sim = (h / norms) @ np.asarray(prototypes, dtype=np.float64).T
    prediction = np.asarray(logits).argmax(1)
    own = sim[np.arange(len(sim)), prediction].copy()
    sim[np.arange(len(sim)), prediction] = -np.inf
    return np.column_stack((raw, own - sim.max(1)))


def confusion(early, final):
    return np.abs(softmax(np.asarray(early, dtype=np.float64), axis=1) -
                  softmax(np.asarray(final, dtype=np.float64), axis=1)).sum(1)


def fit_lr(x, correct):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(correct, dtype=np.uint8)
    if not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('LR requires finite features and both correctness classes.')
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        lr = LogisticRegression(**FIT_SETTINGS).fit(scaler.transform(x), y,
                                                    sample_weight=np.ones(len(y)))
    if lr.n_iter_.max() >= FIT_SETTINGS['max_iter']:
        raise RuntimeError('LR did not converge.')
    return {'scaler': scaler, 'model': lr, 'samples': len(y), 'errors': int((1 - y).sum())}


def probability(bundle, x):
    return bundle['model'].predict_proba(bundle['scaler'].transform(x))[:, 1]


def split_reliability(ids, targets, original_correct):
    ids, targets, correct = map(np.asarray, (ids, targets, original_correct))
    if len(ids) != 6000 or len(np.unique(ids)) != 6000:
        raise ValueError('Expected 6000 unique original images.')
    rows = np.arange(len(ids))
    strata = targets * 2 + correct
    scheme = 'true_class_x_original_correctness'
    try:
        fit, rest = train_test_split(rows, train_size=3000, random_state=SPLIT_SEED, stratify=strata)
        policy, check = train_test_split(rest, train_size=1500, random_state=SPLIT_SEED,
                                        stratify=strata[rest])
    except ValueError:
        scheme = 'true_class_fallback'
        fit, rest = train_test_split(rows, train_size=3000, random_state=SPLIT_SEED, stratify=targets)
        policy, check = train_test_split(rest, train_size=1500, random_state=SPLIT_SEED,
                                        stratify=targets[rest])
    return {'fit': np.sort(fit), 'policy': np.sort(policy), 'check': np.sort(check)}, scheme


def simulate(early_logits, final_logits, gate_probability, exit_threshold, final_scores, cutoff):
    n = len(final_logits)
    early = np.zeros(n, dtype=bool) if exit_threshold is None else gate_probability >= exit_threshold
    logits = np.where(early[:, None], early_logits, final_logits)
    return {'prediction': logits.argmax(1), 'early': early, 'logits': logits,
            'gate_probability': gate_probability, 'final_score': np.asarray(final_scores),
            'accepted': early | (final_scores <= cutoff)}


def cutoff_at_90(early, final_scores):
    early = np.asarray(early, dtype=bool)
    required = int(np.ceil(.9 * len(early))) - int(early.sum())
    if int(early.sum()) > .9 * len(early):
        raise ValueError('Early acceptance exceeds 90%; risk@90 is unreachable.')
    if required == 0:
        return -np.inf
    return float(np.sort(np.asarray(final_scores)[~early])[required - 1])


def risk90(prediction, targets, early, final_scores, counts=None):
    """Rank only survivors; keep every early answer, including bootstrap copies."""
    weights = np.ones(len(targets), dtype=np.int64) if counts is None else np.asarray(counts)
    target = int(np.ceil(.9 * weights.sum()))
    early = np.asarray(early, dtype=bool)
    count = int(weights[early].sum())
    if count > .9 * weights.sum():
        return None
    error = np.asarray(prediction) != targets
    total_errors = float(weights[early & error].sum())
    order = np.flatnonzero(~early)
    order = order[np.argsort(np.asarray(final_scores)[order], kind='stable')]
    cumulative = np.cumsum(weights[order])
    selected = np.clip(target - count - (cumulative - weights[order]), 0, weights[order])
    return float((total_errors + np.dot(selected, error[order])) / target)


def metrics(result, targets):
    prediction, early, accepted = (result[k] for k in ('prediction', 'early', 'accepted'))
    error = prediction != targets
    n, answered = len(targets), int(accepted.sum())
    confident = output_features(result['logits'])[:, 0] >= .99
    return {'samples': n, 'risk_at_90': risk90(prediction, targets, early, result['final_score']),
            'risk90_unreachable': bool(early.sum() > .9 * n),
            'exit_rate': float(early.mean()), 'coverage': answered / n,
            'accepted_errors': int((accepted & error).sum()),
            'leaked_errors_per_1000': float((accepted & error).sum() / n * 1000),
            'automatic_accuracy': float((accepted & ~error).sum() / answered) if answered else None,
            'takeovers_per_1000': float((~accepted).sum() / n * 1000),
            'rejected_correct': int((~accepted & ~error).sum()),
            'rejected_errors': int((~accepted & error).sum()),
            'high_confidence_errors': int((confident & error).sum()),
            'early_high_confidence_errors': int((confident & error & early).sum())}


def paired_bootstrap(results_by_view, baseline_by_view, targets, draws=2000):
    """Same original-image multiplicities in both views and every candidate."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    deltas = np.empty((draws, 3))
    for i in range(draws):
        counts = np.zeros(len(targets), dtype=np.int64)
        for rows in groups:
            counts[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        differences = []
        for candidate, baseline in zip(results_by_view, baseline_by_view):
            a = risk90(candidate['prediction'], targets, candidate['early'], candidate['final_score'], counts)
            b = risk90(baseline['prediction'], targets, baseline['early'], baseline['final_score'], counts)
            differences.append(np.nan if a is None or b is None else a - b)
        deltas[i] = (*differences, np.mean(differences))
    valid = np.isfinite(deltas).all(axis=1)
    intervals = {name: np.quantile(deltas[valid, j], [.025, .975]).tolist() if valid.any() else None
                 for j, name in enumerate(('clean', 'augmented', 'M'))}
    return deltas, {'intervals': intervals, 'unreachable_draws': int((~valid).sum()),
                    'draws': draws, 'seed': BOOTSTRAP_SEED,
                    'supports_noninferiority': bool(valid.all() and
                        intervals['clean'][1] <= TOLERANCE and intervals['M'][1] <= TOLERANCE)}
