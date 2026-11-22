"""Seed t intervals and shared-weight hierarchical paired risk@90 bootstrap."""

from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import roc_auc_score

from .cross_layer_reliability import tie_keys
from .rm_evaluation import calibration_ece
from .round14_reliability import METHODS, VIEWS


BOOTSTRAP_SEED = 20261172
DRAWS = 10000


def order_scores(ids, scores):
    return np.lexsort((tie_keys(ids), np.asarray(scores, np.float64)))


def point_metrics(ids, targets, scored, cutoffs):
    n, keys = len(ids), tie_keys(ids)
    keep = int(np.ceil(.9 * n))
    result, curves, acceptances = {}, [], []
    classification = {}
    for j, name in enumerate(('main', 'Deep Ensemble')):
        classification[name] = {}
        probability = scored['class_probabilities'][j]
        for v, view in enumerate(VIEWS):
            p, y = probability[v], targets
            prediction = p.argmax(1)
            correct = prediction == y
            classification[name][view] = {'accuracy': float(correct.mean()), 'errors': int((~correct).sum()),
                'ece15': calibration_ece(correct.astype(np.uint8), p.max(1)),
                'nll': float(-np.log(np.clip(p[np.arange(n), y], 1e-15, 1)).mean()),
                'multiclass_brier': float(np.square(p - np.eye(10)[y]).sum(1).mean()),
                'output_classes': 10}
    for m, method in enumerate(METHODS):
        row, method_curves, accepted = {}, [], []
        for v, view in enumerate(VIEWS):
            scores, errors = scored['scores'][m, v], scored['errors'][m, v]
            order = np.lexsort((keys, scores))
            risks = np.cumsum(errors[order], dtype=np.int64) / np.arange(1, n + 1)
            mask = np.zeros(n, bool)
            mask[order[:keep]] = True
            frozen = scores <= cutoffs[method]
            probability = scored['error_probabilities'][m, v]
            both = len(np.unique(errors)) == 2
            error_calibration = {'brier': float(np.square(probability - errors).mean()),
                                  'ece15': calibration_ece(errors, probability),
                                  'nll': float(-(errors * np.log(np.clip(probability, 1e-15, 1)) +
                                     (1 - errors) * np.log(np.clip(1 - probability, 1e-15, 1))).mean())}
            if method in ('Margin', 'Entropy'):
                error_calibration['probability_source'] = 'main MSP; this rank score is not itself a calibrated probability'
            elif method == 'DOCTOR':
                error_calibration['probability_source'] = 'Gini numerator DOCTOR/(1+DOCTOR), diagnostic only'
            else:
                error_calibration['probability_source'] = '1-max class probability' if method in ('MSP', 'Deep Ensemble') else 'fitted error probability'
            row[view] = {'samples': n, 'accepted': keep, 'accepted_errors': int(errors[mask].sum()),
                'risk_at_90': float(errors[mask].mean()), 'coverage_at_90': keep / n,
                'accuracy': float(1 - errors.mean()), 'total_errors': int(errors.sum()),
                'error_auroc': float(roc_auc_score(errors, scores)) if both else None,
                'aurc': float(risks.mean()), 'tie_policy': 'round10-v1 ID SHA256, labels never break ties',
                'error_calibration': error_calibration,
                'frozen': {'accepted': int(frozen.sum()), 'coverage': float(frozen.mean()),
                           'errors': int(errors[frozen].sum()),
                           'risk': float(errors[frozen].mean()) if frozen.any() else None,
                           'threshold': cutoffs[method]}}
            method_curves.append(risks)
            accepted.append(mask)
        row['M'] = (row['clean']['risk_at_90'] + row['augmented']['risk_at_90']) / 2
        result[method] = row
        curves.append(method_curves)
        acceptances.append(accepted)
    return result, classification, np.asarray(curves), np.asarray(acceptances)


def seed_interval(values):
    values = np.asarray(values, np.float64)
    if values.shape != (5,):
        raise ValueError('The primary t interval requires all five complete pipeline seeds.')
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(t.ppf(.975, 4) * sd / np.sqrt(5))
    return {'per_seed': values.tolist(), 'mean': mean, 'sd': sd, 'df': 4,
            't95': [mean - half, mean + half], 'n_seeds': 5}


def hierarchical_draws(ids, targets, groups, scores, errors, output, draws=DRAWS, progress=None):
    """Shared seed/class-group weights, exact integer budget and hash ties.

    scores/errors: [seed,method,view,original]. All five seeds use the same
    original multiplicities. Store the actual seed and group weights, so an
    independent audit can replay intervals without invoking this sampler.
    """
    scores, errors = np.asarray(scores), np.asarray(errors)
    expected = (5, len(METHODS), 2, len(ids))
    if scores.shape != expected or errors.shape != expected or not np.isin(errors, [0, 1]).all():
        raise ValueError('Require all five seeds, declared methods and paired views.')
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    labels = targets[first]
    if not np.array_equal(labels[inverse], targets):
        raise ValueError('Hierarchical resampling group crosses classes.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seed_weights = np.lib.format.open_memmap(output / 'seed-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, 5))
    group_weights = np.lib.format.open_memmap(output / 'group-counts.npy', mode='w+', dtype=np.uint16,
                                             shape=(draws, len(unique)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    for draw in range(draws):
        seed_weights[draw] = rng.multinomial(5, np.full(5, .2))
        for rows in strata:
            group_weights[draw, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
    seed_weights.flush()
    group_weights.flush()
    keys = tie_keys(ids)
    rankings = np.empty(expected, np.int32)
    for seed in range(5):
        for method in range(len(METHODS)):
            for view in range(2):
                rankings[seed, method, view] = np.lexsort((keys, scores[seed, method, view]))
    results = np.empty((draws, len(METHODS), 3), np.float64)
    # Batches amortize Python overhead without retaining N x draw x seed RAM.
    for start in range(0, draws, 32):
        stop = min(draws, start + 32)
        counts = np.asarray(group_weights[start:stop, inverse], dtype=np.int32)
        keep = np.ceil(.9 * counts.sum(1)).astype(np.int64)
        accum = np.zeros((stop - start, len(METHODS), 2), np.float64)
        for seed in range(5):
            active = np.flatnonzero(seed_weights[start:stop, seed])
            if not len(active):
                continue
            c, k = counts[active], keep[active]
            rejected_budget = c.sum(1) - k
            for method in range(len(METHODS)):
                for view in range(2):
                    order = rankings[seed, method, view]
                    # Only the rejected tail needs a cumulative sum. Fall back to
                    # the full exact ranking if this draw's tail has too few copies.
                    tail = order[::-1][:max(1, int(np.ceil(.20 * len(ids))))]
                    if np.any(c[:, tail].sum(1) < rejected_budget):
                        tail = order[::-1]
                    ranked_counts = c[:, tail]
                    preceding = np.cumsum(ranked_counts, axis=1, dtype=np.int32) - ranked_counts
                    rejected = np.minimum(np.maximum(rejected_budget[:, None] - preceding, 0), ranked_counts)
                    total_errors = c @ errors[seed, method, view].astype(np.int64)
                    risk = (total_errors - rejected @ errors[seed, method, view, tail].astype(np.int64)) / k
                    accum[active, method, view] += risk * seed_weights[start:stop, seed][active] / 5
        results[start:stop, :, :2] = accum
        results[start:stop, :, 2] = accum.mean(2)
        if progress is not None and (stop % 512 == 0 or stop == draws):
            progress(stop)
    np.savez_compressed(output / 'draws.npz', risks=results, methods=np.array(METHODS),
                        metrics=np.array(['clean', 'augmented', 'M']), group_ids=unique,
                        group_inverse=inverse, group_labels=labels, original_ids=ids)
    return results


def comparisons(points, draws):
    result = {}
    for candidate, reference in [('C25-A', 'MSP'), ('C25-B', 'MSP'),
                                 ('C25-A', 'R1-A'), ('C25-B', 'R1-B')]:
        a, b = METHODS.index(candidate), METHODS.index(reference)
        row = {}
        for j, metric in enumerate((*VIEWS, 'M')):
            values = np.array([(p[candidate]['M'] - p[reference]['M']) if metric == 'M' else
                               p[candidate][metric]['risk_at_90'] - p[reference][metric]['risk_at_90'] for p in points])
            row[metric] = seed_interval(values)
            row[metric]['hierarchical95'] = np.quantile(draws[:, a, j] - draws[:, b, j], [.025, .975]).tolist()
        row['degraded_seeds'] = [142 + 100 * i for i, delta in enumerate(row['M']['per_seed']) if delta >= 0]
        if reference == 'MSP':
            row['average_gain_pass'] = bool(row['M']['mean'] < 0 and row['M']['t95'][1] < 0
                                            and row['M']['hierarchical95'][1] < 0)
        else:
            row['quality_preservation_pass'] = bool(
                max(row['M']['t95'][1], row['M']['hierarchical95'][1]) <= .002
                and max(row['clean']['t95'][1], row['clean']['hierarchical95'][1]) <= .001)
        result[f'{candidate} minus {reference}'] = row
    return result
