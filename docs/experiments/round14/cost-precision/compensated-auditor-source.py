"""Finish the fixed cost audit with compensated checks for draw mean roundoff."""

import argparse
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_pipeline_cost_round14 import (
    METHODS, aggregate, bootstrap_cost, check_numbers, replay_block_order,
)
from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import (
    ROOT, bounded_round_directory, execution_sources, finish_stage, gpu_settings,
    inference_precision, start_stage, verify_completed, verify_sources,
)
from src.round14_pipeline import frozen_runtime, paired_images, source_rows, verify_member_states


ABSOLUTE_MEAN_TOLERANCE_MS = 2e-12
MEAN_ULP_LIMIT = 32
REFERENCE_AUDITOR = ROOT / 'scripts/audit_pipeline_cost_round14.py'


def check_mean_roundoff(actual, expected):
    """Allow only float64 sum roundoff, retaining the original small-value floor."""
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Independent mean draw dimensions or finite values differ.')
    if np.any(actual <= 0) or np.any(expected <= 0):
        raise ValueError('Independent cost mean draws must stay positive.')
    differences = np.abs(actual - expected)
    spacing = np.spacing(np.maximum(actual, expected))
    allowed = ABSOLUTE_MEAN_TOLERANCE_MS + MEAN_ULP_LIMIT * spacing
    if np.any(differences > allowed):
        raise AssertionError('Cost mean difference exceeds the compensated float64 roundoff limit.')
    return differences


def verify_seed_roundoff(values, targets, independent, saved):
    differences = check_mean_roundoff(independent, saved)
    affected = np.argwhere(differences > ABSOLUTE_MEAN_TOLERANCE_MS)
    evidence = {'affected_fields_above_original_tolerance': len(affected),
                'compensated_fields_checked': 0,
                'maximum_difference_ms': float(differences.max()),
                'maximum_saved_compensated_error_ulps': 0.,
                'maximum_independent_compensated_error_ulps': 0.}
    if not len(affected):
        return evidence
    methods, blocks, views, originals = values.shape
    flattened = np.asarray(values, np.float64).reshape(methods, -1)
    by_draw = {}
    for draw, method in affected:
        by_draw.setdefault(int(draw), []).append(int(method))
    rng = np.random.default_rng(20261173)
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    for draw in range(independent.shape[0]):
        block_counts = rng.multinomial(blocks, np.ones(blocks) / blocks)
        original_counts = np.zeros(originals, np.int64)
        for rows in strata:
            original_counts[rows] = rng.multinomial(len(rows), np.ones(len(rows)) / len(rows))
        if draw not in by_draw:
            continue
        weights = np.repeat((block_counts[:, None] * original_counts).reshape(blocks, originals)[:, None],
                            views, axis=1).reshape(-1)
        for method in by_draw[draw]:
            compensated = math.fsum((flattened[method] * weights).tolist()) / int(weights.sum())
            spacing = math.ulp(compensated)
            independent_error = abs(float(independent[draw, method]) - compensated) / spacing
            saved_error = abs(float(saved[draw, method]) - compensated) / spacing
            if independent_error > 4 or saved_error > MEAN_ULP_LIMIT:
                raise AssertionError('Large-mean roundoff is not supported by compensated original weighted sums.')
            evidence['compensated_fields_checked'] += 1
            evidence['maximum_saved_compensated_error_ulps'] = max(
                evidence['maximum_saved_compensated_error_ulps'], saved_error)
            evidence['maximum_independent_compensated_error_ulps'] = max(
                evidence['maximum_independent_compensated_error_ulps'], independent_error)
    return evidence


def audit(sources, training, fitting, benchmark, output):
    output = bounded_round_directory(output)
    summary = verify_completed(benchmark)
    config = read_json(benchmark / 'config.json')
    verify_sources(config['source_sha256'])
    if (summary['fitting_sha256'] != digest(fitting / 'summary.json')
            or config['sources_manifest_sha256'] != digest(sources / 'manifest.json')):
        raise ValueError('Cost audit input seal/source changed.')
    source_name = Path(__file__).relative_to(ROOT).as_posix()
    inputs = {'sources': sources, 'training': training, 'fitting': fitting, 'benchmark': benchmark}
    execution = {'kind': 'round14-independent-compensated-cost-audit-execution-v1',
                 'source_sha256': {**execution_sources(), source_name: digest(Path(__file__))},
                 'inference_precision': inference_precision(),
                 'inputs': {name: {'path': path.relative_to(ROOT).as_posix(),
                                  'summary_sha256': digest(path / 'summary.json'),
                                  'manifest_sha256': digest(path / 'manifest.json')}
                            for name, path in inputs.items()},
                 'reference_auditor_sha256': digest(REFERENCE_AUDITOR),
                 'mean_check': {'absolute_tolerance_ms': ABSOLUTE_MEAN_TOLERANCE_MS,
                                'additional_float64_ulps': MEAN_ULP_LIMIT,
                                'compensated_check_for_every_affected_seed_draw': True},
                 'experiment_gates_changed': False, 'formal_measurements_changed': False}
    if output.exists():
        raise FileExistsError('The recovered independent cost audit requires a new destination.')
    trajectory = start_stage(output, execution)
    request_count, max_delta, replays, process_count, precision = 0, 0., [], 0, {}
    for domain in ('cinic-valid', 'stl'):
        with np.load(benchmark / f'{domain}-pool.npz', allow_pickle=False) as pool:
            ids, labels, groups = [pool[name].copy() for name in ('ids', 'targets', 'groups')]
            pixels, source_ids, source_labels, source_groups = source_rows(sources, domain)
            rows = pool['source_rows']
            rng, expected_rows = np.random.default_rng(20261174), []
            classes = np.unique(source_labels)
            for index, label in enumerate(classes):
                count = 1024 // len(classes) + (index < 1024 % len(classes))
                available = {}
                for source_row in np.flatnonzero(source_labels == label):
                    available.setdefault(int(source_groups[source_row]), int(source_row))
                ordered = sorted(available)
                expected_rows.extend(available[ordered[int(choice)]]
                                     for choice in rng.choice(len(ordered), count, replace=False))
            np.testing.assert_array_equal(rows, np.sort(expected_rows))
            for actual, expected in [(ids, source_ids[rows]), (labels, source_labels[rows]),
                                     (groups, source_groups[rows])]:
                np.testing.assert_array_equal(actual, expected)
            images = paired_images(pixels[rows], ids)
            np.testing.assert_array_equal(pool['images'], images)
        if len(ids) != 1024 or len(np.unique(groups)) != 1024:
            raise ValueError('Timing pool is not group-isolated 1024 originals.')
        all_rows, per_seed, means_by_seed, tails_by_seed = [], [], [], []
        precision[domain] = {}
        for group in range(1, 6):
            seed_rows, blocks, replay_data, worker_pids = [], [], None, []
            for process_index in range(2):
                worker = benchmark / domain / f'group-{group}/process-{process_index}'
                worker_summary = verify_completed(worker)
                if (worker_summary['group'] != group or worker_summary['process_index'] != process_index
                        or worker_summary['domain'] != domain or worker_summary['blocks'] != 5
                        or worker_summary['methods'] != list(METHODS)
                        or worker_summary['pool_sha256'] != digest(benchmark / f'{domain}-pool.npz')
                        or worker_summary['states_unchanged'] is not True):
                    raise ValueError('Cost worker role differs from its sealed identity.')
                worker_pids.append(worker_summary['pid'])
                for block in range(process_index * 5, process_index * 5 + 5):
                    result = replay_block_order(worker / f'block-{block}', ids, labels, groups,
                                                group, process_index, block)
                    if read_json(worker / f'block-{block}/receipt.json')['pid'] != worker_summary['pid']:
                        raise ValueError('Timing block was not produced by its declared worker process.')
                    seed_rows.extend(result[0])
                    blocks.append(result[1])
                    if block == 0:
                        replay_data = result[2:]
            if len(set(worker_pids)) != 2:
                raise ValueError('The two timing workers must have distinct process identities.')
            process_count += len(worker_pids)
            point = aggregate(seed_rows)
            check_numbers(point, summary['domains'][domain]['per_seed'][group - 1])
            values = np.stack(blocks, axis=1)
            means, tails = bootstrap_cost(values, labels)
            with np.load(benchmark / domain / f'group-{group}-bootstrap.npz', allow_pickle=False) as saved:
                precision[domain][str(group)] = verify_seed_roundoff(values, labels, means, saved['means'])
                np.testing.assert_allclose(tails, saved['p95'], rtol=0, atol=2e-12)
                max_delta = max(max_delta, float(np.abs(means - saved['means']).max()))
            runtime, _, states = frozen_runtime(training, fitting, group)
            lookup, batch_rows, decisions = replay_data
            for view in range(2):
                tensor = torch.from_numpy(images[view])
                for method in METHODS:
                    for original in (0, 1, 511, 1023):
                        answer = runtime.infer(tensor[original:original + 1], method)
                        row = lookup[(method, view, int(ids[original]))]
                        for name, raw in [('prediction', 'prediction'), ('accepted', 'accepted'), ('called', 'called')]:
                            if int(answer[name][0]) != int(row[raw]):
                                raise ValueError('Real single-input replay disagrees with timed CPU decisions.')
                        replays.append({'domain': domain, 'group': group, 'method': method, 'view': view,
                                        'batch': 1, 'id': int(ids[original]), 'called': int(answer['called'][0])})
            for row, selected, index in batch_rows:
                if int(row['iteration']) != 0:
                    continue
                answer = runtime.infer(torch.from_numpy(images[int(row['view']), selected]), row['method'])
                for name, recorded in [('prediction', 'predictions'), ('accepted', 'accepted'), ('called', 'called')]:
                    np.testing.assert_array_equal(answer[name], decisions[recorded][index])
                replays.append({'domain': domain, 'group': group, 'method': row['method'],
                                'view': int(row['view']), 'batch': 128})
            verify_member_states(runtime, states)
            del runtime
            torch.cuda.empty_cache()
            means_by_seed.append(means)
            tails_by_seed.append(tails)
            per_seed.append(point)
            all_rows.extend(seed_rows)
            request_count += len(seed_rows)
            trajectory.add('cost_seed_audited', domain=domain, group=group, requests=len(seed_rows),
                           precision=precision[domain][str(group)])
            print({'cost_audit': domain, 'group': group, 'precision': precision[domain][str(group)]}, flush=True)
        point = aggregate(all_rows)
        check_numbers(point, summary['domains'][domain]['aggregate'])
        rng = np.random.default_rng(20261173)
        counts = rng.multinomial(5, np.full(5, .2), size=10000)
        means = sum(means_by_seed[s] * counts[:, s, None] / 5 for s in range(5))
        tails = sum(tails_by_seed[s] * counts[:, s, None] / 5 for s in range(5))
        with np.load(benchmark / domain / 'hierarchical-cost-bootstrap.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['seed_counts'], counts)
            hierarchy_delta = check_mean_roundoff(saved['means'], means)
            max_delta = max(max_delta, float(hierarchy_delta.max()))
            np.testing.assert_allclose(saved['p95'], tails, rtol=0, atol=2e-12)
            precision[domain]['hierarchical'] = {'maximum_difference_ms': float(hierarchy_delta.max()),
                                                'seed_counts_identical': True}
        for suffix in ('A', 'B'):
            candidate, reference = 'C25-' + suffix, 'R1-' + suffix
            a, b, baseline = METHODS.index(candidate), METHODS.index(reference), METHODS.index('MSP')
            saving = 1 - point[candidate]['1']['mean_ms'] / point[reference]['1']['mean_ms']
            gain95 = np.quantile(1 - means[:, a] / means[:, b], [.025, .975])
            tail95 = np.quantile(tails[:, a] / tails[:, b] - 1, [.025, .975])
            gate = summary['comparisons'][domain][candidate]
            tail_point = (np.mean([seed[candidate]['1']['p95_ms'] for seed in per_seed])
                          / np.mean([seed[reference]['1']['p95_ms'] for seed in per_seed]) - 1)
            np.testing.assert_allclose([saving, *gain95, *tail95],
                [gate['mean_saving'], *gate['saving95'], *gate['p95_increase95']], rtol=0, atol=2e-12)
            np.testing.assert_allclose([tail_point, point[candidate]['1']['mean_ms'] / point['MSP']['1']['mean_ms']],
                                       [gate['p95_increase'], gate['relative_MSP_mean']], rtol=0, atol=2e-12)
            np.testing.assert_allclose(np.quantile(means[:, a] / means[:, baseline], [.025, .975]),
                                       gate['relative_MSP_mean95'], rtol=0, atol=2e-12)
            if gate['pass'] != bool(saving >= .25 and gain95[0] > 0 and tail95[1] <= .05):
                raise ValueError('Cost pass flag differs from the registered gate.')
    if request_count != summary['single_requests'] + summary['batch128_requests']:
        raise ValueError('Overall cost request accounting differs from raw artifacts.')
    if (summary['processes'] != process_count or summary['blocks'] != 100
            or summary['single_requests'] != 2048000 or summary['batch128_requests'] != 40000
            or summary['primary_cost_pass'] != all(summary['comparisons'][domain]['C25-A']['pass']
                                                 for domain in ('cinic-valid', 'stl'))):
        raise ValueError('Overall cost scope or primary pass flag differs from the registered protocol.')
    result = {'kind': 'round14-independent-cost-audit-v1', 'pass': True, 'requests_recomputed': request_count,
              'bootstrap_draws_each': 10000, 'maximum_mean_draw_difference': max_delta,
              'real_weight_reload_decision_replays': replays, 'request_order_and_memberships_reconstructed': True,
              'cost_summary_sha256': digest(benchmark / 'summary.json'), 'auditor_sha256': digest(Path(__file__)),
              'reference_auditor_sha256': digest(REFERENCE_AUDITOR), 'draw_mean_precision_checks': precision,
              'mean_check': execution['mean_check'], 'experiment_gates_changed': False,
              'formal_measurements_changed': False, 'new_timing': False}
    finish_stage(output, result, trajectory)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'fitting', 'benchmark', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    gpu_settings()
    with threadpool_limits(limits=4):
        audit(*[getattr(args, name).resolve() for name in ('sources', 'training', 'fitting', 'benchmark', 'output')])
