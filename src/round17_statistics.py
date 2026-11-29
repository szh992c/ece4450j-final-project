"""Class-stratified paired group bootstrap conditional on two fixed model seeds."""

from pathlib import Path

import numpy as np

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_json
from .round17_execution import ROOT, DOCS, bounded, bindings, start, complete, completed, load_npz


BOOTSTRAP_SEED = 20261197
DRAWS = 10000


def fixed_seed_group_bootstrap(ids, targets, groups, scores, errors, output, draws=DRAWS,
                               seed=BOOTSTRAP_SEED, single_view=False, progress=None):
    """Resample whole groups within classes, preserving integer accepted copy counts."""
    ids, targets, groups = map(np.asarray, (ids, targets, groups))
    scores, errors = np.asarray(scores, np.float64), np.asarray(errors, np.int64)
    views = 1 if single_view else 2
    if (scores.ndim != 4 or scores.shape[0] != 2 or scores.shape[2:] != (views, len(ids))
            or errors.shape != scores.shape or not np.isfinite(scores).all() or not np.isin(errors, [0, 1]).all()):
        raise ValueError('Group bootstrap requires two fixed seeds, aligned methods and the actual one or two views.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    unique, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    labels = targets[first]
    if not np.array_equal(targets, labels[inverse]):
        raise ValueError('Class-stratified bootstrap requires class-pure near-duplicate groups.')
    strata = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    group_counts = np.lib.format.open_memmap(output / 'group-counts.npy', mode='w+', dtype=np.uint16,
                                             shape=(draws, len(unique)))
    rng = np.random.default_rng(seed)
    for draw in range(draws):
        for rows in strata:
            group_counts[draw, rows] = rng.multinomial(len(rows), np.full(len(rows), 1. / len(rows)))
    group_counts.flush()
    methods = scores.shape[1]
    rankings = np.empty(scores.shape, np.int32)
    keys = tie_keys(ids)
    for seed_index in range(2):
        for method_index in range(methods):
            for view_index in range(views):
                rankings[seed_index, method_index, view_index] = np.lexsort((keys, scores[seed_index, method_index, view_index]))
    risks = np.zeros((draws, methods, views), np.float64)
    accuracy = np.zeros_like(risks)
    totals = np.zeros(draws, np.int64)
    budgets = np.zeros(draws, np.int64)
    for begin in range(0, draws, 32):
        end = min(draws, begin + 32)
        counts = np.asarray(group_counts[begin:end, inverse], np.int32)
        total = counts.sum(1, dtype=np.int64)
        keep = np.ceil(.9 * total).astype(np.int64)
        reject_budget = total - keep
        totals[begin:end], budgets[begin:end] = total, keep
        for seed_index in range(2):
            for method_index in range(methods):
                for view_index in range(views):
                    order = rankings[seed_index, method_index, view_index]
                    tail = order[::-1][:max(1, int(np.ceil(.2 * len(ids))))]
                    if np.any(counts[:, tail].sum(1) < reject_budget):
                        tail = order[::-1]
                    ranked_counts = counts[:, tail]
                    preceding = ranked_counts.cumsum(1, dtype=np.int64) - ranked_counts
                    rejected_copies = np.clip(reject_budget[:, None] - preceding, 0, ranked_counts)
                    current_errors = errors[seed_index, method_index, view_index]
                    total_errors = counts @ current_errors
                    accepted_errors = total_errors - rejected_copies @ current_errors[tail]
                    risks[begin:end, method_index, view_index] += .5 * accepted_errors / keep
                    accuracy[begin:end, method_index, view_index] += .5 * (1. - total_errors / total)
        if progress is not None and (end % 512 == 0 or end == draws):
            progress(end)
    if not single_view:
        risks = np.concatenate((risks, risks.mean(2, keepdims=True)), axis=2)
        accuracy = np.concatenate((accuracy, accuracy.mean(2, keepdims=True)), axis=2)
    np.savez_compressed(output / 'draws.npz', risk=risks, accuracy=accuracy, group_ids=unique,
                        group_inverse=inverse, group_labels=labels, ids=ids, targets=targets, groups=groups,
                        sample_totals=totals, accepted_budgets=budgets, seed=seed,
                        fixed_model_seeds=np.array([142, 242]), single_view=single_view)
    return risks, accuracy


def summarize(values, draws=None):
    values = np.asarray(values, np.float64)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError('Round17 summaries require exactly two measured seed values.')
    row = {'per_seed': values.tolist(), 'mean': float(values.mean()), 'sample_sd': float(values.std(ddof=1)),
           'seed_min': float(values.min()), 'seed_max': float(values.max()), 'n_seeds': 2}
    if draws is not None:
        row['paired_group_bootstrap95'] = np.quantile(draws, [.025, .975]).tolist()
    return row


def analyze(evaluation, output, phase, domain='validation'):
    evaluation, output = Path(evaluation), bounded(output)
    single_view = domain not in ('validation', 'selection', 'cifar-clean', 'cinic-valid', 'stl')
    if phase == 'pilot':
        from .sure_extensions import VARIANTS
        methods = tuple(VARIANTS)
        directories = {seed: {method: evaluation / method / f'seed-{seed}' for method in methods} for seed in (142, 242)}
    else:
        methods = ('MSP', 'C25-A', 'Deep Ensemble', 'SURE', 'ce', 'combined')
        directories = {seed: {method: evaluation / domain / f'seed-{seed}' for method in methods} for seed in (142, 242)}
    summaries, points, scores, errors = {}, [], [], []
    reference = None
    for seed in (142, 242):
        point, method_scores, method_errors = {}, [], []
        for method in methods:
            directory = directories[seed][method]
            result = completed(directory)
            summaries[directory.relative_to(ROOT).as_posix()] = digest(directory / 'summary.json')
            if result['seed'] != seed or result['domain'] != domain:
                raise ValueError('Statistics received mismatched seed or historical domain.')
            arrays, _ = load_npz(directory / ('decisions.npz' if phase == 'pilot' else f'{method}-decisions.npz'))
            identifiers = tuple(arrays[name] for name in ('ids', 'targets', 'groups'))
            if reference is None:
                reference = identifiers
            else:
                for actual, expected in zip(identifiers, reference):
                    np.testing.assert_array_equal(actual, expected)
            method_scores.append(arrays['scores'][:1] if single_view else arrays['scores'])
            method_errors.append(arrays['errors'][:1] if single_view else arrays['errors'])
            point[method] = result['metrics'] if phase == 'pilot' else result['metrics'][method]
        points.append(point)
        scores.append(method_scores)
        errors.append(method_errors)
    config = {'kind': 'round17-two-fixed-seed-paired-statistics-v1', 'phase': phase, 'domain': domain,
              'evaluation_summaries': summaries, 'draws': DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED,
              'source_sha256': bindings([ROOT / 'src/round17_statistics.py', ROOT / 'src/round17_execution.py',
                                         ROOT / 'src/cross_layer_reliability.py', DOCS / 'plan.md']),
              'fixed_model_seeds': [142, 242], 'official_corruption_single_view': single_view}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    risk_draws, accuracy_draws = fixed_seed_group_bootstrap(
        *reference, np.asarray(scores), np.asarray(errors), output / 'bootstrap',
        single_view=single_view,
        progress=lambda count: print({'phase': phase, 'domain': domain, 'bootstrap_draws': count}, flush=True))
    views = ('clean',) if single_view else ('clean', 'augmented')
    labels = ('corrupted',) if single_view else ('clean', 'augmented', 'M')
    method_summaries = {}
    for method_index, method in enumerate(methods):
        method_summaries[method] = {}
        if not single_view:
            method_summaries[method]['M'] = summarize([point[method]['M'] for point in points], risk_draws[:, method_index, 2])
        for view_index, view in enumerate(views):
            view_label = 'corrupted' if single_view else view
            method_summaries[method][view_label] = {
                metric: summarize([point[method][view][metric] for point in points],
                                  accuracy_draws[:, method_index, view_index] if metric == 'accuracy' else
                                  risk_draws[:, method_index, view_index] if metric == 'risk_at_90' else None)
                for metric in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'aurc', 'excess_aurc')}
            method_summaries[method][view_label]['high_confidence_by_seed'] = [point[method][view]['high_confidence'] for point in points]
    comparison_pairs = [('combined', method) for method in methods if method != 'combined']
    if phase == 'pilot':
        comparison_pairs.extend([('bn', 'sure'), ('ce', 'sure'), ('pair', 'sure'),
                                 ('jsd', 'ce'), ('fixed', 'ce'), ('cross', 'ce')])
    comparisons = {}
    for candidate_method, reference_method in comparison_pairs:
        candidate_index, reference_index = methods.index(candidate_method), methods.index(reference_method)
        result = {}
        for view_index, metric in enumerate(labels):
            source_view = views[view_index] if view_index < len(views) else None
            values = [point[candidate_method]['M'] - point[reference_method]['M'] if metric == 'M' else
                      point[candidate_method][source_view]['risk_at_90'] - point[reference_method][source_view]['risk_at_90'] for point in points]
            result[metric] = summarize(values, risk_draws[:, candidate_index, view_index] - risk_draws[:, reference_index, view_index])
        for view_index, view in enumerate(views):
            result[('corrupted' if single_view else view) + '_accuracy'] = summarize(
                [point[candidate_method][view]['accuracy'] - point[reference_method][view]['accuracy'] for point in points],
                accuracy_draws[:, candidate_index, view_index] - accuracy_draws[:, reference_index, view_index])
        comparisons[candidate_method + ' minus ' + reference_method] = result
    summary = {'kind': config['kind'], 'phase': phase, 'domain': domain, 'methods': list(methods),
               'method_summaries': method_summaries, 'comparisons': comparisons, 'draws': DRAWS,
               'fixed_model_seeds': [142, 242], 'bootstrap_seed': BOOTSTRAP_SEED,
               'official_corruption_single_view': single_view,
               'interval_scope': 'conditional on two fixed seeds, selected configuration and historical data',
               'whole_class_pure_groups_resampled': True, 'shared_draws_across_methods_and_views': True,
               'integer_acceptance_budgets_recomputed': True}
    write_json(output / 'statistics.json', summary)
    return complete(output, summary, trajectory)
