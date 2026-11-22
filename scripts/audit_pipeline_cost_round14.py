"""Reconstruct cost request order, saved draws, decisions and comparison gates."""

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize
from src.round14_data import read_json
from src.round14_execution import (bounded_round_directory, finish_stage, gpu_settings, start_audit,
                                   verify_completed, verify_sources)
from src.round14_pipeline import frozen_runtime, paired_images, source_rows, verify_member_states


METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B')
MEMORY = ('peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')


def bootstrap_cost(values, targets, draws=10000):
    methods, blocks, views, originals = values.shape
    flattened = values.reshape(methods, -1)
    orders = np.argsort(flattened, axis=1, kind='stable')
    sorted_values = np.take_along_axis(flattened, orders, axis=1)
    rng = np.random.default_rng(20261173)
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    means, tails = np.empty((draws, methods)), np.empty((draws, methods))
    for draw in range(draws):
        block_counts = rng.multinomial(blocks, np.ones(blocks) / blocks)
        original_counts = np.zeros(originals, np.int64)
        for rows in strata:
            original_counts[rows] = rng.multinomial(len(rows), np.ones(len(rows)) / len(rows))
        weights = np.repeat((block_counts[:, None] * original_counts).reshape(blocks, originals)[:, None], views, axis=1).reshape(-1)
        means[draw] = (flattened * weights).sum(1) / weights.sum()
        position = .95 * (int(weights.sum()) - 1)
        low, high = int(np.floor(position)), int(np.ceil(position))
        for method in range(methods):
            cumulative = weights[orders[method]].cumsum()
            first, second = np.searchsorted(cumulative, [low, high], side='right')
            tails[draw, method] = sorted_values[method, first] + (sorted_values[method, second] - sorted_values[method, first]) * (position - low)
    return means, tails


def aggregate(rows):
    result = {}
    for method in METHODS:
        result[method] = {}
        for batch in (1, 128):
            selected = [row for row in rows if row['method'] == method and int(row['batch']) == batch]
            durations = np.array([float(row['milliseconds']) for row in selected])
            if not len(durations) or not np.isfinite(durations).all() or np.any(durations <= 0):
                raise ValueError('Cost measurements must be complete, finite and positive.')
            result[method][str(batch)] = {
                'requests': len(selected), 'mean_ms': float(durations.mean()),
                'p95_ms': float(np.quantile(durations, .95)),
                'throughput_images_s': float(1000 * batch / durations.mean()),
                'call_fraction': sum(int(row['called']) for row in selected) / (batch * len(selected)),
                **{name: max(float(row[name]) for row in selected) for name in MEMORY}}
    return result


def check_numbers(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError('Cost summary fields differ from independent reconstruction.')
        for name in expected:
            check_numbers(actual[name], expected[name])
    elif isinstance(expected, (int, float)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    elif actual != expected:
        raise ValueError('Cost summary value differs from independent reconstruction.')


def replay_block_order(folder, ids, targets, groups, group, process_index, block):
    with (folder / 'raw.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    receipt = read_json(folder / 'receipt.json')
    if receipt['rows'] != len(rows) or len(rows) != (2048 + 40) * len(METHODS):
        raise ValueError('Raw timing block request count changed.')
    for name, expected in receipt['files_sha256'].items():
        if digest(folder / name) != expected:
            raise ValueError('Timing block artifact changed from completion receipt.')
    with np.load(folder / 'paired.npz', allow_pickle=False) as saved:
        values = saved['values'].copy()
        for name, expected in [('ids', ids), ('targets', targets), ('groups', groups), ('methods', np.array(METHODS))]:
            np.testing.assert_array_equal(saved[name], expected)
    rng = np.random.default_rng(20261175 + group * 100 + block)
    cursor = 0
    lookup = {}
    for case in rng.permutation(2048):
        view, original = divmod(int(case), 1024)
        for order, method_index in enumerate(rng.permutation(len(METHODS))):
            row = rows[cursor]
            identity = (row['method'], int(row['group']), int(row['process']), int(row['block']),
                        int(row['batch']), int(row['view']), int(row['original_id']), int(row['order']))
            expected = (METHODS[method_index], group, process_index, block, 1, view, int(ids[original]), order)
            if identity != expected or float(row['milliseconds']) != values[method_index, view, original]:
                raise ValueError('Raw single-request order or paired measurement differs from its declared RNG.')
            lookup[(row['method'], view, int(ids[original]))] = row
            cursor += 1
    memberships = read_json(folder / 'batch-membership.json')
    decisions = np.load(folder / 'batch-decisions.npz', allow_pickle=False)
    batch_rows, membership_index = [], 0
    try:
        if (set(decisions.files) != {'predictions', 'accepted', 'called'}
                or any(decisions[name].shape != (40 * len(METHODS), 128) for name in decisions.files)
                or not np.isin(decisions['predictions'], np.arange(10)).all()
                or not np.isin(decisions['accepted'], [0, 1]).all()
                or not np.isin(decisions['called'], [0, 1]).all()):
            raise ValueError('Batch CPU decision arrays have invalid dimensions or values.')
        for view in range(2):
            permutation = rng.permutation(1024)
            for iteration in range(20):
                selected = permutation[np.arange(iteration * 128, (iteration + 1) * 128) % 1024]
                expected = {'block': block, 'view': view, 'iteration': iteration, 'ids': ids[selected].tolist()}
                if memberships[membership_index] != expected:
                    raise ValueError('Batch request membership differs from its declared RNG.')
                membership_index += 1
                for order, method_index in enumerate(rng.permutation(len(METHODS))):
                    row = rows[cursor]
                    identity = (row['method'], int(row['group']), int(row['process']), int(row['block']),
                                int(row['batch']), int(row['view']), int(row['iteration']), int(row['order']))
                    if identity != (METHODS[method_index], group, process_index, block, 128, view, iteration, order):
                        raise ValueError('Raw batch request order differs from its declared RNG.')
                    index = cursor - 2048 * len(METHODS)
                    if (int(row['called']) != int(decisions['called'][index].sum())
                            or int(row['accepted']) != int(decisions['accepted'][index].sum())):
                        raise ValueError('Raw batch decisions disagree with saved per-image decisions.')
                    batch_rows.append((row, selected.copy(), index))
                    cursor += 1
        if cursor != len(rows) or membership_index != 40:
            raise ValueError('Timing block has extra or missing requests.')
        batch_decisions = {name: decisions[name].copy() for name in decisions.files}
    finally:
        decisions.close()
    for row in rows:
        peak, resident, incremental = [float(row[name]) for name in MEMORY]
        if abs(incremental - max(0., peak - resident)) > 1e-9:
            raise ValueError('Peak memory accounting disagrees with raw measurements.')
    return rows, values, lookup, batch_rows, batch_decisions


def audit(sources, training, fitting, benchmark, output):
    output = bounded_round_directory(output)
    summary = verify_completed(benchmark)
    config = read_json(benchmark / 'config.json')
    verify_sources(config['source_sha256'])
    if (summary['fitting_sha256'] != digest(fitting / 'summary.json')
            or config['sources_manifest_sha256'] != digest(sources / 'manifest.json')):
        raise ValueError('Cost audit input seal/source changed.')
    trajectory = start_audit(output, 'round14-independent-cost-audit-execution-v1',
                             {'sources': sources, 'training': training, 'fitting': fitting, 'benchmark': benchmark})
    request_count, max_delta, replays, process_count = 0, 0., [], 0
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
            for actual, expected in [(ids, source_ids[rows]), (labels, source_labels[rows]), (groups, source_groups[rows])]:
                np.testing.assert_array_equal(actual, expected)
            images = paired_images(pixels[rows], ids)
            np.testing.assert_array_equal(pool['images'], images)
        if len(ids) != 1024 or len(np.unique(groups)) != 1024:
            raise ValueError('Timing pool is not group-isolated 1024 originals.')
        all_rows, per_seed, means_by_seed, tails_by_seed = [], [], [], []
        for group in range(1, 6):
            seed_rows, blocks, replay_data = [], [], None
            worker_pids = []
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
                    result = replay_block_order(worker / f'block-{block}', ids, labels, groups, group, process_index, block)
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
                np.testing.assert_allclose(means, saved['means'], rtol=0, atol=2e-12)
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
                        replays.append({'domain': domain, 'group': group, 'method': method, 'view': view, 'batch': 1,
                                        'id': int(ids[original]), 'called': int(answer['called'][0])})
            for row, selected, index in batch_rows:
                if int(row['iteration']) != 0:
                    continue
                answer = runtime.infer(torch.from_numpy(images[int(row['view']), selected]), row['method'])
                for name, recorded in [('prediction', 'predictions'), ('accepted', 'accepted'), ('called', 'called')]:
                    np.testing.assert_array_equal(answer[name], decisions[recorded][index])
                replays.append({'domain': domain, 'group': group, 'method': row['method'], 'view': int(row['view']), 'batch': 128})
            verify_member_states(runtime, states)
            del runtime
            torch.cuda.empty_cache()
            means_by_seed.append(means)
            tails_by_seed.append(tails)
            per_seed.append(point)
            all_rows.extend(seed_rows)
            request_count += len(seed_rows)
            trajectory.add('cost_seed_audited', domain=domain, group=group, requests=len(seed_rows))
            print({'cost_audit': domain, 'group': group}, flush=True)
        point = aggregate(all_rows)
        check_numbers(point, summary['domains'][domain]['aggregate'])
        rng = np.random.default_rng(20261173)
        counts = rng.multinomial(5, np.full(5, .2), size=10000)
        means = sum(means_by_seed[s] * counts[:, s, None] / 5 for s in range(5))
        tails = sum(tails_by_seed[s] * counts[:, s, None] / 5 for s in range(5))
        with np.load(benchmark / domain / 'hierarchical-cost-bootstrap.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['seed_counts'], counts)
            np.testing.assert_allclose(saved['means'], means, rtol=0, atol=2e-12)
            np.testing.assert_allclose(saved['p95'], tails, rtol=0, atol=2e-12)
        for suffix in ('A', 'B'):
            candidate, reference = 'C25-' + suffix, 'R1-' + suffix
            a, b, baseline = METHODS.index(candidate), METHODS.index(reference), METHODS.index('MSP')
            saving = 1 - point[candidate]['1']['mean_ms'] / point[reference]['1']['mean_ms']
            gain95 = np.quantile(1 - means[:, a] / means[:, b], [.025, .975])
            tail95 = np.quantile(tails[:, a] / tails[:, b] - 1, [.025, .975])
            gate = summary['comparisons'][domain][candidate]
            tail_point = (np.mean([seed[candidate]['1']['p95_ms'] for seed in per_seed])
                          / np.mean([seed[reference]['1']['p95_ms'] for seed in per_seed]) - 1)
            np.testing.assert_allclose([saving, *gain95, *tail95], [gate['mean_saving'], *gate['saving95'], *gate['p95_increase95']], rtol=0, atol=2e-12)
            np.testing.assert_allclose([tail_point, point[candidate]['1']['mean_ms'] / point['MSP']['1']['mean_ms']],
                                       [gate['p95_increase'], gate['relative_MSP_mean']], rtol=0, atol=2e-12)
            np.testing.assert_allclose(np.quantile(means[:, a] / means[:, baseline], [.025, .975]), gate['relative_MSP_mean95'], rtol=0, atol=2e-12)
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
              'cost_summary_sha256': digest(benchmark / 'summary.json'), 'auditor_sha256': digest(Path(__file__))}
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
