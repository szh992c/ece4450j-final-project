"""Paired group bootstrap and the development-only expansion rule."""

import numpy as np

from .cross_layer_reliability import tie_keys
from .sure_round19 import HIGH_THRESHOLDS, SEEDS


BOOTSTRAP_SEED = 20261198
DRAWS = 2000


def audit_gate(records, gate, clean, shifted):
    """Independently check each gate clause against reloaded prediction arrays."""
    def read_counts(method):
        shifted_data = [records[seed, shifted, method][1] for seed in SEEDS]
        clean_data = [records[seed, clean, method][1] for seed in SEEDS]
        accepted_risk = []
        high_counts = []
        errors = 0
        total = 0
        for a in shifted_data:
            ranked = sorted(zip(a[f'{method}_scores'], tie_keys(a['ids']), a['errors']))
            keep = int(np.ceil(.9 * len(ranked)))
            accepted_risk.append(sum(int(row[2]) for row in ranked[:keep]) / keep)
            high = a['msp'] >= .95
            high_counts.append(int(np.count_nonzero(high)))
            errors += int(np.count_nonzero(high & a['errors']))
            total += len(high)
        return (np.array(accepted_risk), high_counts, errors,
                sum(int((~a['errors']).sum()) for a in clean_data) / total)

    risk0, high0, e0, clean0 = read_counts('sure')
    no_crl_risk, *_ = read_counts('no_crl')
    for method, result in gate.items():
        risk, hits, errors, accuracy = read_counts(method)
        delta = risk - risk0
        audit = {
            'risk90': bool((delta <= 0).all() and delta.mean() <= -.002 + 1e-15),
            'high_confidence': min(hits) > 0 and errors <= e0 and errors / sum(hits) <= e0 / sum(high0),
            'clean_accuracy': accuracy - clean0 >= -.003 - 1e-15,
            'better_than_no_crl': risk.mean() < no_crl_risk.mean() if method in ('coverage_rank', 'soft_aurc') else True,
        }
        if result['conditions'] != audit or result['pass'] != all(audit.values()):
            raise ValueError(f'Independent prediction gate disagrees for {method}: {audit}')
        np.testing.assert_allclose(result['delta_risk90_by_seed'], delta, rtol=0, atol=1e-15)
        np.testing.assert_allclose(result['mean_delta_clean_accuracy'], accuracy - clean0, rtol=0, atol=1e-15)


def expansion_gate(records, variants, clean, shifted):
    def series(method, view):
        return [records[seed, view, method][0] for seed in SEEDS]

    baseline = series('sure', shifted)
    clean_reference = series('sure', clean)
    no_crl = series('no_crl', shifted)
    base_high = [row['high_0.95'] for row in baseline]
    base_h, base_e = sum(row['H'] for row in base_high), sum(row['E'] for row in base_high)
    if not base_h:
        raise ValueError('The pooled baseline 0.95 high-confidence set is empty.')
    result = {}
    for method in variants:
        shift_rows = series(method, shifted)
        clean_rows = series(method, clean)
        high = [row['high_0.95'] for row in shift_rows]
        h, e = sum(row['H'] for row in high), sum(row['E'] for row in high)
        delta_errors = [row['accepted_errors'] - ref['accepted_errors'] for row, ref in zip(shift_rows, baseline)]
        delta_risk = [delta / ref['accepted'] for delta, ref in zip(delta_errors, baseline)]
        delta_correct = [round(row['accuracy'] * row['N']) - round(ref['accuracy'] * ref['N'])
                         for row, ref in zip(clean_rows, clean_reference)]
        sum_budget = sum(row['accepted'] for row in baseline)
        sum_clean = sum(row['N'] for row in clean_reference)
        # Each comparison has identical per-seed sample and acceptance budgets.
        passed = {
            'risk90': max(delta_errors) <= 0 and 500 * sum(delta_errors) <= -sum_budget,
            'high_confidence': all(row['H'] > 0 for row in high) and e <= base_e and e * base_h <= base_e * h,
            'clean_accuracy': 1000 * sum(delta_correct) >= -3 * sum_clean,
            'better_than_no_crl': (sum(row['accepted_errors'] for row in shift_rows)
                                   < sum(row['accepted_errors'] for row in no_crl))
                                  if method in ('coverage_rank', 'soft_aurc') else True,
        }
        result[method] = {'pass': all(passed.values()), 'conditions': passed, 'delta_risk90_by_seed': delta_risk,
                          'mean_delta_risk90': float(np.mean(delta_risk)),
                          'mean_delta_clean_accuracy': sum(delta_correct) / sum_clean,
                          'candidate_H': h, 'baseline_H': base_h, 'candidate_E': e, 'baseline_E': base_e,
                          'delta_high_error_rate': e / h - base_e / base_h if h else None}
    return result


def accepted_overlap(counts, order, mask):
    """Count retained copies with integer top-90% coverage in each expanded draw."""
    sorted_counts = counts[:, order]
    end = sorted_counts.cumsum(1)
    start = end - sorted_counts
    budget = (9 * end[:, -1] + 9) // 10
    retained = np.clip(budget[:, None] - start, 0, sorted_counts)
    return retained @ mask[order], budget


def paired_bootstrap(output, records, conditions, methods, corruption_macro=False):
    first = records[SEEDS[0], conditions[0], methods[0]][1]
    ids, labels, groups = (first[key] for key in ('ids', 'targets', 'groups'))
    unique, first_rows, inv = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first_rows]
    if not np.array_equal(labels, group_labels[inv]):
        raise ValueError('Cannot bootstrap class-impure groups.')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    multiplicity = np.ones((DRAWS + 1, len(unique)), np.int16)
    for label in np.unique(labels):
        rows = np.flatnonzero(group_labels == label)
        multiplicity[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), DRAWS)
    schema = ('risk90', 'accuracy', *(f'{field}@{t}' for t in HIGH_THRESHOLDS
                                     for field in ('E/N', 'H/N', 'E/H', 'accepted_E/N')))
    estimates = np.empty((len(conditions), len(methods), len(multiplicity), len(schema)))
    keys = tie_keys(ids)
    for i, condition in enumerate(conditions):
        for j, method in enumerate(methods):
            entries = [records[seed, condition, method] for seed in SEEDS]
            for _, arr in entries:
                for key in ('ids', 'targets', 'groups'):
                    np.testing.assert_array_equal(arr[key], first[key])
            orders = [np.lexsort((keys, arr[f'{method}_scores'])) for _, arr in entries]
            for begin in range(0, len(multiplicity), 64):
                batch = slice(begin, begin + 64)
                counts = multiplicity[batch][:, inv].astype(np.int64)
                n = counts.sum(1)
                risks, accuracies = [], []
                high_totals = np.zeros((len(HIGH_THRESHOLDS), 3, len(n)), dtype=np.int64)
                for (_, arr), order in zip(entries, orders):
                    errors = arr['errors']
                    accepted_errors, keep = accepted_overlap(counts, order, errors)
                    risks.append(accepted_errors / keep)
                    accuracies.append(1 - counts @ errors / n)
                    for k, threshold in enumerate(HIGH_THRESHOLDS):
                        high = arr['msp'] >= threshold
                        high_errors = high & errors
                        accepted_high, _ = accepted_overlap(counts, order, high_errors)
                        high_totals[k] += np.array([counts @ high_errors, counts @ high, accepted_high])
                metrics = [np.mean(risks, axis=0), np.mean(accuracies, axis=0)]
                for e, h, accepted_e in high_totals:
                    conditional = np.full(len(n), np.nan)
                    np.divide(e, h, out=conditional, where=h > 0)
                    metrics.extend((e / (2*n), h / (2*n), conditional, accepted_e / (2*n)))
                estimates[i, j, batch] = np.stack(metrics, axis=-1)
            expected = [np.mean([r[key] for r, _ in entries]) for key in ('risk90', 'accuracy')]
            for t in HIGH_THRESHOLDS:
                rows = [r[f'high_{t}'] for r, _ in entries]
                total = sum(r['N'] for r, _ in entries)
                e = sum(row['E'] for row in rows)
                h = sum(row['H'] for row in rows)
                expected.extend((e / total, h / total, e / h if h else np.nan,
                                 sum(row['accepted_high_errors'] for row in rows) / total))
            np.testing.assert_allclose(estimates[i, j, 0], expected, atol=1e-14, rtol=0)
    np.savez_compressed(output / 'paired-draws.npz', estimates=estimates, multiplicity=multiplicity,
                        group_ids=unique, group_labels=group_labels, group_inverse=inv,
                        metrics=schema, methods=methods, conditions=conditions, seed=BOOTSTRAP_SEED)
    result = {}
    slices = list(zip(conditions, estimates))
    if corruption_macro:
        slices.append(('cifar10c-macro', estimates[1:].mean(axis=0)))
    for condition, values_by_method in slices:
        result[condition] = {}
        comparisons = [(m, 'sure') for m in methods[1:]] + [
            ('coverage_rank', 'no_crl'), ('soft_aurc', 'no_crl'), ('selective', 'selective_msp')]
        for method, reference in comparisons:
            deltas = values_by_method[methods.index(method)] - values_by_method[methods.index(reference)]
            values = {}
            for k, name in enumerate(schema):
                draw = deltas[1:, k]
                valid = draw[np.isfinite(draw)]
                center = deltas[0, k]
                values[name] = {'delta': float(center) if np.isfinite(center) else None,
                                'interval95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                                'valid_draws': len(valid)}
            result[condition][f'{method} minus {reference}'] = values
    return result
