"""Complete five-seed inference statistics with saved shared resampling weights."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json, write_csv
from src.experiment_utils import Trajectory, finalize, verify_run
from src.round14_data import read_json
from src.round14_reliability import METHODS
from src.round14_statistics import DRAWS, BOOTSTRAP_SEED, comparisons, hierarchical_draws, seed_interval
from src.round14_execution import (archive_incomplete, execution_sources, finish_stage, start_stage,
                                   verify_completed)


def defined_mean(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if len(present) == len(values) else None


def analyze(evaluation, output):
    source = verify_completed(evaluation)
    if (source['complete_groups'] != 5 or not {'cinic-valid', 'stl'} <= set(source['domains'])
            or any(len(entries) != 5 for entries in source['domains'].values())):
        raise ValueError('All five pipeline repetitions are required for the registered comparison.')
    config = {'kind': 'round14-statistics-execution-v1', 'source_sha256': execution_sources(),
              'evaluation_summary_sha256': digest(evaluation / 'summary.json'),
              'evaluation_manifest_sha256': digest(evaluation / 'manifest.json'),
              'draws': DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    trajectory = start_stage(output, config)
    rows, class_rows, domain_results = [], [], {}
    for domain, entries in source['domains'].items():
        for family in ('main', 'Deep Ensemble'):
            for view in ('clean', 'augmented'):
                if entries[0]['official_corruption_single_view'] and view == 'augmented':
                    continue
                metrics = [entry['classification'][family][view] for entry in entries]
                class_rows.append({'domain': domain, 'classifier': family, 'view': view,
                                   'samples_per_seed': entries[0]['samples'], 'output_classes': 10,
                                   'accuracy_percent_mean': 100 * np.mean([m['accuracy'] for m in metrics]),
                                   'accuracy_percent_sd': 100 * np.std([m['accuracy'] for m in metrics], ddof=1),
                                   'class_ECE15_percent_mean': 100 * np.mean([m['ece15'] for m in metrics]),
                                   'class_NLL_mean': np.mean([m['nll'] for m in metrics]),
                                   'class_multiclass_brier_mean': np.mean([m['multiclass_brier'] for m in metrics])})
        for method in METHODS:
            for view in ('clean', 'augmented'):
                if entries[0]['official_corruption_single_view'] and view == 'augmented':
                    continue
                metrics = [entry['metrics'][method][view] for entry in entries]
                rows.append({'domain': domain, 'method': method, 'view': view,
                             'samples_per_seed': entries[0]['samples'],
                             'risk90_percent_mean': 100 * np.mean([m['risk_at_90'] for m in metrics]),
                             'risk90_percent_sd': 100 * np.std([m['risk_at_90'] for m in metrics], ddof=1),
                             'AUROC_mean': defined_mean([m['error_auroc'] for m in metrics]),
                             'AURC_mean': np.mean([m['aurc'] for m in metrics]),
                             'accuracy_percent_mean': 100 * np.mean([m['accuracy'] for m in metrics]),
                             'error_ECE15_percent_mean': 100 * np.mean([m['error_calibration']['ece15'] for m in metrics]),
                             'error_brier_mean': np.mean([m['error_calibration']['brier'] for m in metrics]),
                             'error_NLL_mean': np.mean([m['error_calibration']['nll'] for m in metrics]),
                             'error_probability_source': metrics[0]['error_calibration']['probability_source'],
                             'frozen_coverage_percent_mean': 100 * np.mean([m['frozen']['coverage'] for m in metrics]),
                             'frozen_risk_percent_mean': (None if defined_mean([m['frozen']['risk'] for m in metrics]) is None
                                                          else 100 * defined_mean([m['frozen']['risk'] for m in metrics]))})
        if domain not in ('cinic-valid', 'stl'):
            continue
        folder = output / domain
        if (folder / 'summary.json').exists():
            domain_results[domain] = verify_completed(folder)
            continue
        if folder.exists():
            receipt = archive_incomplete(folder, '按原seed和10,000次抽样恢复未完成统计；失败抽样保留')
            trajectory.add('incomplete_statistics_archived', **receipt)
        scores, errors, points = [], [], []
        ids, targets, groups = None, None, None
        for group in range(1, 6):
            directory = evaluation / domain / f'group-{group}'
            verify_run(directory)
            with np.load(directory / 'scores.npz', allow_pickle=False) as saved:
                if ids is None:
                    ids, targets, groups = saved['ids'].copy(), saved['targets'].copy(), saved['groups'].copy()
                else:
                    np.testing.assert_array_equal(ids, saved['ids'])
                    np.testing.assert_array_equal(targets, saved['targets'])
                    np.testing.assert_array_equal(groups, saved['groups'])
                scores.append(saved['scores'].copy())
                errors.append(saved['errors'].copy())
            points.append(read_json(directory / 'summary.json')['metrics'])
        trajectory.add('hierarchical_bootstrap_started', domain=domain, draws=DRAWS, samples=len(ids))
        def progress(n):
            trajectory.add('bootstrap_progress', domain=domain, draw=n)
            print({'domain': domain, 'draw': n}, flush=True)
        draws = hierarchical_draws(ids, targets, groups, np.stack(scores), np.stack(errors), output / domain,
                                   progress=progress)
        compare = comparisons(points, draws)
        means = {method: seed_interval(np.array([p[method]['M'] for p in points])) for method in METHODS}
        domain_results[domain] = {'samples_per_seed': len(ids), 'independent_groups': len(np.unique(groups)),
                                 'comparisons': compare, 'method_M': means}
        inner = Trajectory(folder)
        finalize(folder, domain_results[domain], inner)
        write_json(output / f'{domain}-statistics.json', domain_results[domain])
        trajectory.add('domain_statistics_completed', domain=domain,
                       primary_pass=compare['C25-A minus MSP']['average_gain_pass'])
    write_csv(output / 'all-quality.csv', rows)
    write_csv(output / 'classification-calibration.csv', class_rows)
    write_csv(output / 'seed-differences.csv', [
        {'domain': domain, 'comparison': comparison, 'main_seed': 142 + 100 * seed,
         'clean_delta_pp': 100 * item['clean']['per_seed'][seed],
         'augmented_delta_pp': 100 * item['augmented']['per_seed'][seed],
         'M_delta_pp': 100 * item['M']['per_seed'][seed]}
        for domain, result in domain_results.items() for comparison, item in result['comparisons'].items() for seed in range(5)])
    summary = {'kind': 'round14-seed-and-image-statistics-v1', 'domains': domain_results,
               'average_gain_pass': all(v['comparisons']['C25-A minus MSP']['average_gain_pass'] for v in domain_results.values())
                                     and len(domain_results) == 2,
               'quality_preservation_A_pass': all(v['comparisons']['C25-A minus R1-A']['quality_preservation_pass'] for v in domain_results.values()),
               'bootstrap_draws': DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED,
               'sampling': 'five-seed multinomial + per-class complete original group multinomial; image weights shared across all seeds/methods/views',
               'saved_weights': True, 'evaluation_summary_sha256': digest(evaluation / 'summary.json'),
               'source_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    print({'average_gain_pass': summary['average_gain_pass'], 'quality_preservation_A_pass': summary['quality_preservation_A_pass']}, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        analyze(args.evaluation.resolve(), args.output.resolve())
