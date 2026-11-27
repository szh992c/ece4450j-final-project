"""Five fixed seeds and paired whole-group bootstrap, conditional on screening."""

from pathlib import Path

import numpy as np

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round15_statistics import hierarchical, seed_interval
from .round16_evaluation import CORRUPTION_DOMAINS, METHODS, VIEWS
from .round16_execution import ROOT, DOCS, bindings, start, complete, completed, load_npz


BOOTSTRAP_SEED = 20261192
DRAWS = 10000


def analyze(domain, evaluation, output):
    directories = [Path(evaluation).resolve() / domain / f'group-{g}' for g in range(1, 6)]
    summaries = [completed(d) for d in directories]
    if any((s['domain'], s['group'], s['seed'], tuple(s['methods'])) != (domain, g, 100 * g + 42, METHODS)
           for g, s in enumerate(summaries, 1)):
        raise ValueError('Five-seed statistics require all fixed, seed-matched SURE comparisons.')
    single_view = domain in CORRUPTION_DOMAINS
    views = VIEWS[:1] if single_view else VIEWS
    config = {'kind': 'round16-five-seed-historical-statistics-v1', 'domain': domain,
              'evaluation_summaries': {d.relative_to(ROOT).as_posix(): digest(d / 'summary.json') for d in directories},
              'draws': DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED,
              'source_sha256': bindings([ROOT / 'src/round16_statistics.py', ROOT / 'src/round15_statistics.py',
                                         ROOT / 'src/round16_execution.py', DOCS / 'plan.md']),
              'selected_configuration_conditional': True, 'historical_data_only': True}
    if (Path(output) / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    scores, errors, points = [], [], [s['metrics'] for s in summaries]
    reference = None
    for d in directories:
        method_scores, method_errors = [], []
        for name in METHODS:
            arrays, _ = load_npz(d / f'{name}-decisions.npz')
            identifiers = tuple(arrays[k] for k in ('ids', 'targets', 'groups'))
            if reference is None:
                reference = identifiers
            else:
                for a, b in zip(reference, identifiers):
                    np.testing.assert_array_equal(a, b)
            method_scores.append(arrays['scores'])
            method_errors.append(arrays['errors'])
        scores.append(method_scores)
        errors.append(method_errors)
    risks, accuracy = hierarchical(*reference, np.asarray(scores), np.asarray(errors), Path(output) / 'bootstrap',
                                   draws=DRAWS, seed=BOOTSTRAP_SEED,
                                   progress=lambda n: print({'domain': domain, 'paired_bootstrap_draws': n}, flush=True))
    method_points, comparisons = {}, {}
    for name in METHODS:
        method_points[name] = {} if single_view else {'M': seed_interval([p[name]['M'] for p in points])}
        for view in views:
            view_name = 'corrupted' if single_view else view
            method_points[name][view_name] = {metric: seed_interval([p[name][view][metric] for p in points])
                for metric in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'aurc')}
            method_points[name][view_name]['high_confidence_by_seed'] = [p[name][view]['high_confidence'] for p in points]
    for name in METHODS[:3]:
        a, b = METHODS.index('SURE'), METHODS.index(name)
        comparison = {}
        for j, metric in enumerate(views if single_view else (*views, 'M')):
            values = [p['SURE']['M'] - p[name]['M'] if metric == 'M' else
                      p['SURE'][metric]['risk_at_90'] - p[name][metric]['risk_at_90'] for p in points]
            row = seed_interval(values)
            row['paired_group_bootstrap95'] = np.quantile(risks[:, a, j] - risks[:, b, j], [.025, .975]).tolist()
            comparison['corrupted' if single_view else metric] = row
        for j, view in enumerate(views):
            row = seed_interval([p['SURE'][view]['accuracy'] - p[name][view]['accuracy'] for p in points])
            row['paired_group_bootstrap95'] = np.quantile(accuracy[:, a, j] - accuracy[:, b, j], [.025, .975]).tolist()
            comparison[('corrupted' if single_view else view) + '_accuracy'] = row
        comparisons['SURE minus ' + name] = comparison
    result = {'kind': config['kind'], 'domain': domain, 'methods': method_points, 'comparisons': comparisons,
              'draws': DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED, 'seeds': [142, 242, 342, 442, 542],
              'screening_seeds': [142, 242], 'remaining_seeds': [342, 442, 542],
              'historical_data_only': True, 'selected_configuration_conditional': True,
              'official_corruption_single_view': single_view,
              'images_resampled_as_whole_near_duplicate_groups': True}
    write_json(Path(output) / 'statistics.json', result)
    return complete(Path(output), result, trajectory)
