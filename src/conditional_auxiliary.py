"""Fixed conditional use of frozen R0/R1; classification always remains seed42."""

import numpy as np
from fractions import Fraction
import hashlib
from scipy.special import expit

from .baselines import risk_coverage_curve
from .cross_layer_reliability import pair_metrics


BUDGETS = (.10, .25, .40)
VIEWS = ('clean', 'augmented')
MAX_M_INCREASE = .002
MAX_CLEAN_INCREASE = .001
BOOTSTRAP_SEED = 20261163
AUGMENTATION_SEED = 20261155
TIMING_BOOTSTRAP_SEED = 20261164


def method_name(seed, budget):
    if seed not in (43, 44) or budget not in BUDGETS:
        raise ValueError('Require a predeclared auxiliary seed and one of three budgets.')
    return f'C{int(round(budget * 100)):02d}-{seed}'


def call_threshold(scores, budget):
    values = np.asarray(scores, np.float64)
    if (values.ndim != 2 or values.shape[0] != 2 or not values.shape[1]
            or not np.isfinite(values).all() or budget not in BUDGETS):
        raise ValueError('Call calibration requires paired finite development R0 scores.')
    k = int(np.ceil((1 - budget) * values.shape[1])) - 1
    return float(np.sort(values, axis=1)[:, k].max())


def call_mask(scores, threshold):
    values = np.asarray(scores, np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or not np.isfinite(threshold):
        raise ValueError('Routing requires finite aligned scores and a frozen threshold.')
    return values > threshold


def metrics(ids, errors, scores, cutoffs=None):
    result = {}
    for name, score in scores.items():
        probability = score if name == 'MSP' else expit(score)
        row = pair_metrics(ids, errors, score, cutoff=None if cutoffs is None else cutoffs[name],
                           probabilities=probability)
        row['M'] = float(sum(Fraction(row[v]['at_90']['accepted_errors'], row[v]['at_90']['accepted']) for v in VIEWS) / 2)
        for j, view in enumerate(VIEWS):
            row[view]['accuracy'] = float(1 - errors[j].mean())
            row[view]['total_errors'] = int(errors[j].sum())
            row[view]['aurc'] = float(risk_coverage_curve(1 - errors[j], score[j])[1].mean())
        result[name] = row
    return result


def point_gate(candidate, full, msp):
    risk = lambda row, view: Fraction(row[view]['at_90']['accepted_errors'], row[view]['at_90']['accepted'])
    mean = lambda row: sum(risk(row, view) for view in VIEWS) / 2
    m_delta = mean(candidate) - mean(full)
    clean_delta = risk(candidate, 'clean') - risk(full, 'clean')
    return {'pass': bool(m_delta <= Fraction(1, 500)
                         and clean_delta <= Fraction(1, 1000)
                         and mean(candidate) < mean(msp)),
            'M_minus_full': float(m_delta), 'clean_minus_full': float(clean_delta),
            'M_minus_MSP': float(mean(candidate) - mean(msp))}


def paired_draws(ids, targets, errors, scores, groups, seed=BOOTSTRAP_SEED):
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    labels = targets[first]
    if not np.array_equal(labels[inverse], targets):
        raise ValueError('Bootstrap groups cross true classes.')
    strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    orders = {name: [np.lexsort((keys, value[j])) for j in range(2)] for name, value in scores.items()}
    rng = np.random.default_rng(seed)
    result = {name: np.empty((2000, 3)) for name in scores}
    for draw in range(2000):
        group_counts = np.zeros(len(unique), np.int64)
        for rows in strata:
            group_counts[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        counts = group_counts[inverse]
        keep = int(np.ceil(.9 * counts.sum()))
        for name, rankings in orders.items():
            accepted_errors = []
            for j, order in enumerate(rankings):
                accepted = np.clip(keep - (np.cumsum(counts[order]) - counts[order]), 0, counts[order])
                accepted_errors.append(int(accepted @ errors[j, order]))
            result[name][draw] = (accepted_errors[0] / keep, accepted_errors[1] / keep,
                                  sum(accepted_errors) / (2 * keep))
    return result


def select_development(points, thresholds):
    if set(thresholds) != {str(q) for q in BUDGETS}:
        raise ValueError('All three call budgets must remain present.')
    screens, selected = {}, None
    for budget in BUDGETS:
        screen = {str(seed): point_gate(points[method_name(seed, budget)], points[f'R1-{seed}'], points['MSP'])
                  for seed in (43, 44)}
        screen['pass'] = all(screen[str(seed)]['pass'] for seed in (43, 44))
        screens[str(budget)] = screen
        if selected is None and screen['pass']:
            selected = budget
    return {'pass': selected is not None, 'selected_budget': selected,
            'primary': None if selected is None else method_name(43, selected),
            'replication': None if selected is None else method_name(44, selected),
            'call_threshold': None if selected is None else thresholds[str(selected)], 'screens': screens}


def paired_comparisons(points, draws, candidates):
    if any(np.asarray(value).shape != (2000, 3) for value in draws.values()):
        raise ValueError('Require exactly 2000 paired bootstrap draws per method.')
    result = {}
    for name in candidates:
        seed = int(name[-2:])
        for ref in (f'R1-{seed}', 'R0', 'MSP'):
            delta = draws[name] - draws[ref]
            result[f'{name} minus {ref}'] = {
                'point': {**{v: points[name][v]['at_90']['risk'] - points[ref][v]['at_90']['risk'] for v in VIEWS},
                          'M': points[name]['M'] - points[ref]['M']},
                'intervals': {v: np.quantile(delta[:, j], [.025, .975]).tolist()
                              for j, v in enumerate((*VIEWS, 'M'))}}
    return result


def confirmation_gate(points, differences, selection):
    primary, replication = selection['primary'], selection['replication']
    if primary is None or replication is None:
        raise ValueError('Independent confirmation needs a preselected pair.')
    gates = {name: point_gate(points[name], points[f'R1-{int(name[-2:])}'], points['MSP'])
             for name in (primary, replication)}
    full = differences[f'{primary} minus R1-43']['intervals']
    msp = differences[f'{primary} minus MSP']['intervals']
    interval_pass = (full['M'][1] <= MAX_M_INCREASE + 1e-14
                     and full['clean'][1] <= MAX_CLEAN_INCREASE + 1e-14 and msp['M'][1] < 0)
    return {'pass': bool(all(row['pass'] for row in gates.values()) and interval_pass),
            'point_gates': gates, 'primary_interval_pass': bool(interval_pass),
            'primary': primary, 'replication': replication}
