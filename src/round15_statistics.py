"""Shared seed/class-component bootstrap with exact accepted copy budgets."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from .cross_layer_reliability import tie_keys


SEED = 20261183
DRAWS = 10000


def seed_interval(values):
    values = np.asarray(values, np.float64)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError('Final seed intervals require all five complete predeclared repetitions.')
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(t.ppf(.975, df=4) * sd / np.sqrt(5))
    return {'per_seed': values.tolist(), 'mean': mean, 'sd': sd, 'df': 4, 'n_seeds': 5,
            't95': [mean - half, mean + half], 'screening_seeds': values[:2].tolist(),
            'remaining_seeds': values[2:].tolist(), 'remaining_mean': float(values[2:].mean())}


def hierarchical(ids, targets, groups, scores, errors, output, draws=DRAWS, seed=SEED, progress=None):
    scores, errors = np.asarray(scores), np.asarray(errors)
    if scores.ndim != 4 or scores.shape[:1] != (5,) or scores.shape[2:] != (2, len(ids)) or errors.shape != scores.shape:
        raise ValueError('Shared hierarchical bootstrap requires five seeds x methods x two aligned original views.')
    if not np.isfinite(scores).all() or not np.isin(errors, [0, 1]).all():
        raise ValueError('Bootstrap inputs must be finite scores and actual binary errors.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    unique, inverse = np.unique(groups, return_inverse=True)
    labels = np.asarray([targets[np.flatnonzero(inverse == j)[0]] for j in range(len(unique))])
    if not np.array_equal(targets, labels[inverse]):
        raise ValueError('Cross-class near-duplicate groups cannot enter class-stratified bootstrap.')
    seed_counts = np.lib.format.open_memmap(output / 'seed-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, 5))
    group_counts = np.lib.format.open_memmap(output / 'group-counts.npy', mode='w+', dtype=np.uint16, shape=(draws, len(unique)))
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    for draw in range(draws):
        seed_counts[draw] = rng.multinomial(5, np.full(5, .2))
        for rows in strata:
            group_counts[draw, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
    seed_counts.flush(); group_counts.flush()
    keys = tie_keys(ids)
    methods = scores.shape[1]
    rankings = np.empty(scores.shape, np.int32)
    for s in range(5):
        for m in range(methods):
            for v in range(2):
                rankings[s, m, v] = np.lexsort((keys, scores[s, m, v]))
    risks = np.empty((draws, methods, 3), np.float64)
    accuracy = np.empty((draws, methods, 3), np.float64)
    for start in range(0, draws, 32):
        stop = min(draws, start + 32)
        counts = np.asarray(group_counts[start:stop, inverse], np.int32)
        total = counts.sum(1, dtype=np.int64)
        keep = np.ceil(.9 * total).astype(np.int64)
        result, correct = np.zeros((stop - start, methods, 2)), np.zeros((stop - start, methods, 2))
        for s in range(5):
            active = np.flatnonzero(seed_counts[start:stop, s])
            if not len(active):
                continue
            c, k = counts[active], keep[active]
            rejected_budget = total[active] - k
            for m in range(methods):
                for v in range(2):
                    order = rankings[s, m, v]
                    tail = order[::-1][:max(1, int(np.ceil(.2 * len(ids))))]
                    if np.any(c[:, tail].sum(1) < rejected_budget):
                        tail = order[::-1]
                    ranked = c[:, tail]
                    preceding = ranked.cumsum(1, dtype=np.int32) - ranked
                    rejected = np.clip(rejected_budget[:, None] - preceding, 0, ranked)
                    total_errors = c @ errors[s, m, v].astype(np.int64)
                    accepted_errors = total_errors - rejected @ errors[s, m, v, tail].astype(np.int64)
                    seed_weight = seed_counts[start:stop, s][active] / 5
                    result[active, m, v] += accepted_errors / k * seed_weight
                    correct[active, m, v] += (1 - total_errors / total[active]) * seed_weight
        risks[start:stop, :, :2], accuracy[start:stop, :, :2] = result, correct
        risks[start:stop, :, 2], accuracy[start:stop, :, 2] = result.mean(2), correct.mean(2)
        if progress is not None and (stop % 512 == 0 or stop == draws):
            progress(stop)
    np.savez_compressed(output / 'draws.npz', risk=risks, accuracy=accuracy, group_ids=unique, group_inverse=inverse,
                        group_labels=labels, ids=ids, targets=targets, groups=groups, seed=seed)
    return risks, accuracy


def difference(points, risks, accuracies, methods, candidate, reference):
    a, b = methods.index(candidate), methods.index(reference)
    result = {}
    for j, metric in enumerate(('clean', 'augmented', 'M')):
        values = [p[candidate]['M'] - p[reference]['M'] if metric == 'M' else
                  p[candidate][metric]['risk_at_90'] - p[reference][metric]['risk_at_90'] for p in points]
        row = seed_interval(values)
        row['hierarchical95'] = np.quantile(risks[:, a, j] - risks[:, b, j], [.025, .975]).tolist()
        result[metric] = row
    for j, metric in enumerate(('clean', 'augmented', 'mean')):
        values = [p[candidate][metric]['accuracy'] - p[reference][metric]['accuracy'] if metric != 'mean' else
                  np.mean([p[candidate][v]['accuracy'] - p[reference][v]['accuracy'] for v in ('clean', 'augmented')]) for p in points]
        row = seed_interval(values)
        row['hierarchical95'] = np.quantile(accuracies[:, a, j] - accuracies[:, b, j], [.025, .975]).tolist()
        result['accuracy_' + metric] = row
    result['degraded_seeds'] = [142 + i * 100 for i, value in enumerate(result['M']['per_seed']) if value >= 0]
    result['conditional_on_selected_recipe'] = True
    return result


def upper(row):
    return max(row['t95'][1], row['hierarchical95'][1])


def lower(row):
    return min(row['t95'][0], row['hierarchical95'][0])


def quality_verdict(domains, recipe):
    new = domains['stl-new']['comparisons']
    current, msp, always = new['Selected minus Current'], new['Selected minus MSP'], new['Selected minus Selected-always']
    main = new['Selected minus Main-answer']
    history_non_degraded = all(domains[d]['comparisons']['Selected minus Current']['M']['mean'] <= 0
                               for d in ('cinic-valid', 'stl'))
    primary = bool(current['M']['mean'] <= -.002 and upper(current['M']) < 0
                   and msp['M']['mean'] < 0 and upper(msp['M']) < 0 and history_non_degraded)
    correction = bool(lower(main['accuracy_mean']) > 0 and lower(main['accuracy_clean']) >= -.001) if recipe.endswith('/average') else None
    preservation_by_domain = {name: bool(upper(value['comparisons']['Selected minus Selected-always']['M']) <= .002
                                        and upper(value['comparisons']['Selected minus Selected-always']['clean']) <= .001)
                              for name,value in domains.items()}
    preservation = all(preservation_by_domain.values())
    return {'primary_quality_pass': primary, 'historical_mean_non_degradation_pass': history_non_degraded,
            'classification_correction_pass': correction, 'quality_preservation_pass': preservation,
            'quality_preservation_by_domain': preservation_by_domain,
            'joint_quality_pass': bool(primary and preservation and (correction is None or correction)),
            'interval_scope': 'conditional on selected recipe; first two seeds used for screening; last three separately reported'}
