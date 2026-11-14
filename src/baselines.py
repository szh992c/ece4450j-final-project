"""Training-free failure scores; larger scores always mean more likely to be wrong."""

import numpy as np
from sklearn.metrics import roc_auc_score


def baseline_error_scores(logits: np.ndarray) -> dict[str, np.ndarray]:
    """MSP, raw-logit margin, DOCTOR-alpha (T=1, no perturbation), entropy."""
    logits = np.asarray(logits, dtype=np.float64)
    if (logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2
            or not np.isfinite(logits).all()):
        raise ValueError('Expected nonempty finite logits with at least two classes.')
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    probs = np.exp(log_probs)
    top_two = np.sort(logits, axis=1)[:, -2:]
    squared_sum = np.clip(np.square(probs).sum(axis=1), 0, 1)
    return {
        'MSP': 1 - probs.max(axis=1),
        'Margin': top_two[:, 0] - top_two[:, 1],
        'DOCTOR': (1 - squared_sum) / squared_sum,
        'Entropy': -(probs * log_probs).sum(axis=1),
    }


def risk_coverage_curve(correct, error_scores) -> tuple[np.ndarray, np.ndarray]:
    """Expected risk at k/n coverage under uniform random ordering within exact ties.

    Keep lowest error scores first. Ground truth only measures risk, never breaks
    score ties. Zero coverage is excluded because its risk is undefined.
    """
    correct = np.asarray(correct)
    scores = np.asarray(error_scores, dtype=np.float64)
    if (correct.ndim != 1 or not len(correct) or correct.shape != scores.shape
            or not np.isin(correct, [0, 1]).all() or not np.isfinite(scores).all()):
        raise ValueError('Expected equal nonempty binary labels and finite score vectors.')
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    errors = 1 - correct[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(scores)]
    expected_errors = np.empty(len(scores), dtype=np.float64)
    start = 0
    preceding_errors = 0
    for end in ends:
        group_errors = errors[start:end].sum()
        expected_errors[start:end] = (
            preceding_errors + np.arange(1, end - start + 1) * group_errors / (end - start)
        )
        preceding_errors += group_errors
        start = end
    accepted = np.arange(1, len(scores) + 1)
    return accepted / len(scores), expected_errors / accepted


def score_metrics(correct, error_scores) -> dict:
    coverage, risk = risk_coverage_curve(correct, error_scores)
    errors = 1 - np.asarray(correct, dtype=np.int64)
    _, counts = np.unique(error_scores, return_counts=True)
    both_classes = len(np.unique(errors)) == 2
    cutoff = int(np.ceil(0.9 * len(errors))) - 1
    return {
        'error_auroc': float(roc_auc_score(errors, error_scores)) if both_classes else None,
        'auroc_undefined_reason': None if both_classes else 'Only one correctness class present.',
        # Right-endpoint sum over k=1..n, with width 1/n at each coverage step.
        'aurc': float(risk.mean()),
        'risk_at_90pct_coverage': float(risk[cutoff]),
        'actual_coverage': float(coverage[cutoff]),
        'unique_scores': int(len(counts)),
        'tied_samples': int(counts[counts > 1].sum()),
    }
