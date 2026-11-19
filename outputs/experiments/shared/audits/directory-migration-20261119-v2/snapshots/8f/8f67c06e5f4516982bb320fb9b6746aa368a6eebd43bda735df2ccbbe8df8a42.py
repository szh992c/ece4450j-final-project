"""Calibration and paired bootstrap for fixed-model reliability comparisons."""

import numpy as np


BOOTSTRAP_METRICS = ('error_auroc', 'aurc', 'risk_at_90pct_coverage')


def feature_diagnostics(features, standardized, names) -> dict:
    from scipy.stats import rankdata

    x, z = np.asarray(features, dtype=float), np.asarray(standardized, dtype=float)
    if (x.ndim != 2 or not len(x) or x.shape != z.shape or x.shape[1] != len(names)
            or not np.isfinite(x).all() or not np.isfinite(z).all()):
        raise ValueError('Diagnostics require aligned finite raw and standardized features.')
    varying = np.ptp(x, axis=0) != 0
    columns = np.flatnonzero(varying)
    correlations = []
    for values in [x, rankdata(x, axis=0)]:
        matrix = np.full((len(names), len(names)), np.nan)
        if len(columns) == 1:
            matrix[columns[0], columns[0]] = 1.0
        elif len(columns) > 1:
            matrix[np.ix_(columns, columns)] = np.corrcoef(values[:, columns], rowvar=False)
        correlations.append([[float(v) if np.isfinite(v) else None for v in row] for row in matrix])
    rank = int(np.linalg.matrix_rank(z))
    singular = np.linalg.svd(z, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if rank == len(names) and singular[-1] > 0 else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    return {'feature_names': list(names), 'nonzero_fraction': (x != 0).mean(axis=0).tolist(),
            'constant_features': [name for name, present in zip(names, varying) if not present],
            'standardized_rank': rank, 'standardized_condition_number': condition,
            'condition_number_note': None if condition is not None else 'Rank deficient or numerically undefined.',
            'correlation_note': 'Constant columns have undefined correlations, represented by null.',
            'pearson_correlation': correlations[0], 'spearman_correlation': correlations[1]}


def calibration_ece(correct, probabilities, bins=15) -> float:
    y, p = np.asarray(correct), np.asarray(probabilities, dtype=np.float64)
    if (y.ndim != 1 or not len(y) or y.shape != p.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or bins < 1):
        raise ValueError('ECE needs aligned binary correctness and probabilities in [0,1].')
    groups = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(float(y[groups == b].mean()) - float(p[groups == b].mean()))
                     * np.mean(groups == b) for b in range(bins) if np.any(groups == b)))


def weighted_metrics(correct, error_scores, counts) -> np.ndarray:
    """Metrics for integer-multiplicity resamples, with unbiased mixed-label ties.

    Within a tied group, expected prefix risk is q + (E-q*a)/(a+j), where q is
    its error fraction, a/E the preceding count/errors, and j=1..group_count.
    Harmonic sums compute exactly the mean of those discrete prefix risks.
    """
    y, s, c = np.asarray(correct), np.asarray(error_scores, dtype=float), np.asarray(counts)
    if (y.ndim != 1 or not len(y) or y.shape != s.shape or not np.isin(y, [0, 1]).all()
            or not np.isfinite(s).all() or c.ndim != 2 or c.shape[1] != len(y)
            or not np.issubdtype(c.dtype, np.integer) or np.any(c < 0) or np.any(c.sum(axis=1) == 0)):
        raise ValueError('Expected binary labels, finite scores and nonnegative integer sample counts.')
    order = np.argsort(s, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(s[order]) != 0) + 1]
    w = np.add.reduceat(c[:, order], starts, axis=1)
    errors = np.add.reduceat(c[:, order] * (1 - y[order]), starts, axis=1)
    cum_w, cum_e = np.cumsum(w, axis=1), np.cumsum(errors, axis=1)
    n, total_errors = cum_w[:, -1], cum_e[:, -1]
    correct_before_and_half_ties = cum_w - cum_e - (w - errors) / 2
    denominator = total_errors * (n - total_errors)
    auc = np.divide((errors * correct_before_and_half_ties).sum(axis=1), denominator,
                    out=np.full(len(c), np.nan), where=denominator != 0)
    preceding_w, preceding_e = cum_w - w, cum_e - errors
    q = np.divide(errors, w, out=np.zeros_like(errors, dtype=float), where=w != 0)
    harmonic = np.r_[0.0, np.cumsum(1 / np.arange(1, n.max() + 1))]
    risk_sum = q * w + (preceding_e - q * preceding_w) * (harmonic[cum_w] - harmonic[preceding_w])
    aurc = risk_sum.sum(axis=1) / n
    cutoff = np.ceil(n * 0.9).astype(int)
    group = (cum_w >= cutoff[:, None]).argmax(axis=1)
    rows = np.arange(len(c))
    risk90 = (preceding_e[rows, group]
              + q[rows, group] * (cutoff - preceding_w[rows, group])) / cutoff
    return np.column_stack([auc, aurc, risk90])


def paired_bootstrap(correct, error_scores: dict, true_classes, repeats=10000, seed=20261114,
                     on_progress=None) -> tuple[np.ndarray, dict]:
    y, classes = np.asarray(correct), np.asarray(true_classes)
    if classes.shape != y.shape or repeats < 1:
        raise ValueError('Bootstrap requires aligned classes and positive replicate count.')
    n = len(y)
    strata = [np.flatnonzero(classes == label) for label in np.unique(classes)]
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(error_scores), 3))
    for start in range(0, repeats, 100):
        size = min(100, repeats - start)
        indices = np.concatenate([group[rng.integers(len(group), size=(size, len(group)))]
                                  for group in strata], axis=1)
        offset = np.arange(size)[:, None] * n
        counts = np.bincount((indices + offset).ravel(), minlength=size * n).reshape(size, n)
        for column, values in enumerate(error_scores.values()):
            draws[start:start + size, column] = weighted_metrics(y, values, counts)
        if on_progress and ((start + size) % 2000 == 0 or start + size == repeats):
            on_progress(start + size)
    valid = np.isfinite(draws).all(axis=(1, 2))
    if not valid.any():
        raise ValueError('No bootstrap replicate contains both correctness classes.')
    return draws[valid], {'requested_replicates': repeats, 'valid_replicates': int(valid.sum()),
                          'dropped_single_class_replicates': int((~valid).sum()), 'seed': seed,
                          'method_order': list(error_scores), 'metric_order': BOOTSTRAP_METRICS,
                          'sampling': 'Paired original IDs, replacement within each true-class stratum.',
                          'interval': '95% percentile; exploratory, fixed fitted models; no selection correction.'}
