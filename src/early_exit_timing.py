"""Paired block/original-image inference for a fixed two-view timing workload."""

import numpy as np


def weighted_quantile(sorted_values, sorted_weights, q):
    cumulative = np.cumsum(sorted_weights)
    position = q*(int(cumulative[-1])-1)
    lo, hi = int(np.floor(position)), int(np.ceil(position))
    a = sorted_values[np.searchsorted(cumulative, lo, side='right')]
    b = sorted_values[np.searchsorted(cumulative, hi, side='right')]
    return float(a+(b-a)*(position-lo))


def timing_intervals(values, targets, draws=10000, seed=20261131):
    """values: method x block x view x original ID, shared by all methods."""
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 4 or values.shape[2] != 2 or values.shape[3] != len(targets)
            or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError('Expected positive, complete paired timing measurements.')
    m, blocks, _, n = values.shape
    flat = values.reshape(m, -1)
    orders = np.argsort(flat, axis=1, kind='stable')
    sorted_values = np.take_along_axis(flat, orders, axis=1)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(np.asarray(targets) == c) for c in np.unique(targets)]
    means, p95 = np.empty((draws, m)), np.empty((draws, m))
    for draw in range(draws):
        block_counts = rng.multinomial(blocks, np.full(blocks, 1/blocks))
        id_counts = np.zeros(n, dtype=np.int64)
        for group in groups:
            id_counts[group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)))
        weights = np.broadcast_to(block_counts[:, None, None]*id_counts[None, None, :],
                                  (blocks, 2, n)).reshape(-1)
        means[draw] = (flat @ weights)/weights.sum()
        for j in range(m):
            p95[draw, j] = weighted_quantile(sorted_values[j], weights[orders[j]], .95)
    return means, p95


def compare_timing(values, means, tails, methods):
    result = {}
    for name, reference in [('E-Margin', 'F-Margin'), ('E-A', 'F-A')]:
        i, j, k = methods.index(name), methods.index(reference), methods.index('F-MSP')
        gain = 1-means[:, i]/means[:, j]
        tail = tails[:, i]/tails[:, j]-1
        msp_gain = 1-means[:, i]/means[:, k]
        point_gain = 1-values[i].mean()/values[j].mean()
        point_tail = np.quantile(values[i], .95)/np.quantile(values[j], .95)-1
        intervals = {key: np.quantile(x, [.025, .975]).tolist() for key, x in
                     [('mean_gain', gain), ('p95_increase', tail), ('msp_mean_gain', msp_gain)]}
        result[name] = {'reference': reference, 'mean_gain': float(point_gain),
                        'saved_ms': float(values[j].mean()-values[i].mean()),
                        'p95_increase': float(point_tail), 'intervals': intervals,
                        'cost_pass': bool(point_gain >= .15 and intervals['mean_gain'][0] >= .10
                            and point_tail <= .05 and intervals['p95_increase'][1] <= .05
                            and intervals['msp_mean_gain'][0] > 0)}
    return result
