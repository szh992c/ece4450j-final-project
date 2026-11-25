"""Five-seed point and shared hierarchical intervals for the frozen selected recipe."""

import argparse
from pathlib import Path

import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round15_execution import ROOT, bindings, start, complete, completed, load_npz
from src.round15_statistics import hierarchical, difference, seed_interval, quality_verdict
from src.final_data import CORRUPTIONS, SEVERITIES


def analyze(evaluation, selection, output):
    recipe = read_json(selection)['selected']
    if not recipe:
        raise ValueError('No selected formula: five-seed confirmatory statistics are not authorized.')
    auxiliary, gate, answer = recipe.split('/')
    full_name = f'{auxiliary}/all/{answer}'
    config = {'kind': 'round15-five-seed-analysis-v1', 'selection_sha256': digest(selection), 'recipe': recipe,
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_statistics.py', ROOT / 'src/round15_metrics.py']),
              'draws': 10000, 'bootstrap_seed': 20261183,
              'evaluation_manifests': {f'{d}/group-{g}': digest(evaluation / d / f'group-{g}/manifest.json')
                    for d in ('stl-new', 'cinic-valid', 'stl') for g in range(1, 6)}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    domains = {}
    for domain in ('stl-new', 'cinic-valid', 'stl'):
        first = completed(evaluation / domain / 'group-1')
        names = [m for m in first['methods'] if m not in (recipe, full_name) and '/' not in m]
        names += ['Selected', 'Selected-always', 'Main-answer']
        scores, errors, points, labels = [], [], [], None
        for group in range(1, 6):
            summary = completed(evaluation / domain / f'group-{group}')
            row_scores, row_errors, point = [], [], {}
            for name in names:
                actual = recipe if name == 'Selected' else full_name if name == 'Selected-always' else 'MSP' if name == 'Main-answer' else name
                arrays, _ = load_npz(evaluation / domain / f'group-{group}' / (actual.replace('/', '__') + '-decisions.npz'))
                if labels is None:
                    labels = arrays['ids'], arrays['targets']
                np.testing.assert_array_equal(arrays['ids'], labels[0])
                np.testing.assert_array_equal(arrays['targets'], labels[1])
                row_scores.append(arrays['scores']); row_errors.append(arrays['errors'])
                point[name] = summary['metrics'][actual]
            scores.append(row_scores); errors.append(row_errors); points.append(point)
        from src.round14_pipeline import load_records
        records = load_records(evaluation / domain / 'group-1/original-records.npz')
        ids, targets, groups = records['ids'], records['targets'], records['groups']
        destination = output / domain
        risks, accuracy = hierarchical(ids, targets, groups, np.asarray(scores), np.asarray(errors), destination,
                 progress=lambda n: print({'bootstrap_domain': domain, 'draws': n}, flush=True))
        comparisons = {f'Selected minus {ref}': difference(points, risks, accuracy, names, 'Selected', ref)
                       for ref in names if ref != 'Selected'}
        result = {'methods': names, 'samples': len(ids), 'independent_groups': len(np.unique(groups)),
                  'method_M': {name: seed_interval([p[name]['M'] for p in points]) for name in names},
                  'comparisons': comparisons, 'statistical_unit': 'seed and class-stratified whole near-duplicate component',
                  'same_draw_weights_across_methods_and_views': True, 'points': points}
        write_json(destination / 'statistics.json', result)
        domains[domain] = result
        trajectory.add('domain_analyzed', domain=domain, samples=len(ids))
    verdict = quality_verdict(domains, recipe)
    # Official CIFAR-C view reported once, with the duplicated export explicitly excluded from M claims.
    diagnostics = {}
    for domain in ('cifar-clean', *[f'{c}-{s}' for c in CORRUPTIONS for s in SEVERITIES]):
        diagnostics[domain] = [completed(evaluation / domain / f'group-{g}')['metrics'] for g in range(1, 6)]
    summary = {'kind': config['kind'], 'recipe': recipe, 'domains': domains, 'diagnostics': diagnostics,
               'verdict': verdict, 'draws': 10000, 'bootstrap_seed': 20261183,
               'screening_seeds': [142, 242], 'remaining_seeds': [342, 442, 542],
               'conditional_on_selection': True, 'search_uncertainty_covered': False}
    return complete(output, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation', 'selection', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    analyze(args.evaluation.resolve(), args.selection.resolve(), args.output.resolve())
