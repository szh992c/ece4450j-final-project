"""Paired scoring and resampling for the frozen SURE head pilot."""

import numpy as np
from sklearn.metrics import roc_auc_score

from .rm_evaluation import calibration_ece


METHODS = ('A', 'B', 'C')


def condition_metrics(errors, scores, probabilities, tie_keys):
    order = np.lexsort((tie_keys, scores))
    keep = (9 * len(errors) + 9) // 10
    curve = errors[order].cumsum() / np.arange(1, len(errors) + 1)
    accepted = np.zeros(len(errors), dtype=bool)
    accepted[order[:keep]] = True
    return {
        'auroc': float(roc_auc_score(errors, scores)) if errors.any() and not errors.all() else None,
        'risk90': float(curve[keep - 1]),
        'accepted': keep,
        'accepted_errors': int(errors[accepted].sum()),
        'brier': float(np.mean((probabilities - errors) ** 2)),
        'ece15': calibration_ece(errors, probabilities),
    }, accepted, curve


def weighted_metrics(errors, scores, tie_keys, counts):
    """Compute exact expanded-sample AUROC and risk without materializing copies."""
    order = np.lexsort((tie_keys, scores))
    ordered_scores = scores[order]
    group_starts = np.r_[0, np.flatnonzero(np.diff(ordered_scores) != 0) + 1]
    weight = counts[:, order]
    positives = weight * errors[order]
    group_pos = np.add.reduceat(positives, group_starts, axis=1)
    group_neg = np.add.reduceat(weight, group_starts, axis=1) - group_pos
    negatives_before = group_neg.cumsum(axis=1) - group_neg
    pairs = group_pos.sum(axis=1) * group_neg.sum(axis=1)
    if np.any(pairs == 0):
        raise ValueError('A bootstrap draw has no error/correct pair.')
    auc = (group_pos * (negatives_before + .5 * group_neg)).sum(axis=1) / pairs
    keep = (9 * counts.sum(axis=1) + 9) // 10
    before = weight.cumsum(axis=1) - weight
    accepted = np.minimum(weight, np.maximum(0, keep[:, None] - before))
    risk = (accepted * errors[order]).sum(axis=1) / keep
    return np.stack((auc, risk), axis=-1)


def paired_intervals(targets, tie_keys, predictions, draws=2000):
    rng = np.random.default_rng(20261130)
    counts = np.tile(np.ones(len(targets), dtype=np.int16), (draws + 1, 1))
    for target in np.unique(targets):
        rows = np.flatnonzero(targets == target)
        counts[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), draws)
    macro = np.zeros((3, draws + 1, 2))
    for errors, scores, metrics in predictions:
        for index, method in enumerate(METHODS):
            for begin in range(0, len(counts), 100):
                batch = slice(begin, begin + 100)
                values = weighted_metrics(errors, scores[index], tie_keys, counts[batch])
                if begin == 0:
                    row = metrics[method]
                    np.testing.assert_allclose(values[0], [row['auroc'], row['risk90']], atol=1e-14, rtol=0)
                macro[index, batch] += values / len(predictions)
    intervals = {}
    for left, right in ((1, 0), (2, 0), (2, 1)):
        delta = macro[left] - macro[right]
        intervals[f'{METHODS[left]}-{METHODS[right]}'] = {
            metric: {'difference': float(delta[0, i]),
                     'percentile95': np.quantile(delta[1:, i], [.025, .975]).tolist()}
            for i, metric in enumerate(('auroc', 'risk90'))
        }
    return intervals
