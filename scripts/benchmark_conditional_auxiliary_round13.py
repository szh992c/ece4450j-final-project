"""Four same-round inference paths, three paired pools and bounded cost gates."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from src.conditional_auxiliary_evidence import (ROOT, bounded, read, check_sources, ensure_next,
    verify_stage, verify_audit, RunTrajectory, seal_stage, create_audit_directory, publish_audit)
from src.conditional_auxiliary_evidence import frozen_source_digest, read_events
from src.evaluate_baselines import write_json, write_csv, file_sha256
from src.early_exit_timing import timing_intervals


POOLS = ('dev', 'historical', 'valid')
METHODS = ('MSP', 'R0', 'R1-43', 'conditional')
PAIRED_CALLS_PER_POOL = 10 * (2048 + 40) * 4


def save_completed_block(folder, block, rows, memberships, values, ids, targets):
    """Retain completed measurements even if a later block fails."""
    completed = folder / f'completed-block-{block}'
    completed.mkdir(exist_ok=False)
    write_csv(completed / 'timing-raw.csv', rows)
    write_json(completed / 'batch-membership.json', memberships)
    np.savez_compressed(completed / 'paired-timing.npz', values=values,
                        ids=ids, targets=targets, methods=np.array(METHODS))
    write_json(completed / 'receipt.json', {
        'schema': 'round13-completed-timing-block-v1', 'block': block,
        'files_sha256': {p.name: file_sha256(p) for p in completed.iterdir() if p.is_file()}})


def authorize_worker(run):
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        raise FileExistsError('A terminal run cannot access timing data.')
    check_sources(run)
    if not (run / 'benchmark').is_dir() or (run / 'benchmark/stage-receipt.json').exists():
        raise ValueError('Timing workers require an open, unsealed benchmark.')
    if not verify_stage(run, 'confirm')['pass']:
        raise ValueError('Quality failed; timing data access is forbidden.')
    verify_audit(run, 'develop')
    verify_audit(run, 'confirm')


def choose_valid_ids(records):
    rng = np.random.default_rng(20261165)
    selected = []
    for label in range(10):
        by_group = {}
        for row, record in enumerate(records):
            if record['label'] == label:
                by_group.setdefault(record['group_id'], []).append(row)
        groups = sorted(by_group)
        count = 103 if label < 4 else 102
        if len(groups) < count:
            raise ValueError('Confirmation source has too few distinct timing groups.')
        for index in rng.choice(len(groups), count, replace=False):
            selected.append(by_group[groups[int(index)]][0])
    return np.array(sorted(selected), np.int64)


def timing_pools(run):
    from scripts.run_conditional_auxiliary_round13 import ROUND8, arrays, batch_images
    result = {}
    for pool in ('dev', 'historical'):
        old = arrays(ROUND8 / (pool + '-inputs.npz'))
        result[pool] = {key: old[key][:1024] for key in ('ids', 'targets', 'clean', 'augmented')}
    records = read(run / 'confirm/selection/included.json')
    rows = choose_valid_ids(records)
    ids = 3_000_000 + rows
    chosen = [records[i] for i in rows]
    result['valid'] = {'ids': ids, 'targets': np.array([r['label'] for r in chosen], np.int64),
        'groups': np.array([r['group_id'] for r in chosen], np.int64),
        **{view: batch_images(chosen, ids, view) for view in ('clean', 'augmented')}}
    for pool, values in result.items():
        np.savez_compressed(run / 'benchmark' / (pool + '-inputs.npz'), **values)
    write_json(run / 'benchmark/valid-sampling.json', {'seed': 20261165, 'source_rows': rows.tolist(),
        'groups_unique': len(set(result['valid']['groups'].tolist())), 'class_counts': np.bincount(result['valid']['targets'], minlength=10).tolist(),
        'selection_source_sha256': file_sha256(run / 'confirm/selection/included.json')})


def worker(run, pool, start):
    from scripts.run_conditional_auxiliary_round13 import arrays, load_models, checked_context, verify_frozen
    from src.conditional_auxiliary_runtime import ConditionalAuxiliaryRuntime
    authorize_worker(run)
    original, states, _, _ = checked_context()
    frozen = read(run / 'develop/frozen-routing.json')
    candidate = frozen['selection']['primary']
    routes = {'conditional': frozen['routes'][candidate]}
    cutoffs = {**{name: frozen['cutoffs'][name] for name in ('MSP', 'R0', 'R1-43')},
               'conditional': frozen['cutoffs'][candidate]}
    runtime = ConditionalAuxiliaryRuntime(original, load_models(run), routes, cutoffs)
    resident_mib = torch.cuda.memory_allocated() / 2**20
    data = arrays(run / 'benchmark' / (pool + '-inputs.npz'))
    ids, targets = data['ids'], data['targets']
    images = [torch.from_numpy(data[view]) for view in ('clean', 'augmented')]
    folder = run / 'benchmark' / f'{pool}-blocks{start}-{start + 4}'
    folder.mkdir(exist_ok=False)
    raw, batches = [], []
    timings = np.empty((4, 5, 2, 1024))
    for local in range(5):
        block = start + local
        first_row, first_membership = len(raw), len(batches)
        rng = np.random.default_rng(20261166 + block)
        for method in METHODS:
            for i in range(50):
                runtime.infer(images[i % 2][i:i + 1], method)
            for i in range(10):
                runtime.infer(images[i % 2][:128], method)
        for case in rng.permutation(2048):
            view, row = divmod(int(case), 1024)
            expected = None
            for order, index in enumerate(rng.permutation(4)):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                beginning = time.perf_counter_ns()
                answer = runtime.infer(images[view][row:row + 1], METHODS[index])
                torch.cuda.synchronize()
                duration = (time.perf_counter_ns() - beginning) / 1e6
                timings[index, local, view, row] = duration
                if expected is None:
                    expected = answer['prediction']
                else:
                    np.testing.assert_array_equal(expected, answer['prediction'])
                peak = torch.cuda.max_memory_allocated() / 2**20
                raw.append({'method': METHODS[index], 'block': block, 'batch': 1, 'view': view,
                    'original_image_id': int(ids[row]), 'order': order, 'milliseconds': duration,
                    'prediction': int(answer['prediction'][0]), 'accepted': int(answer['accepted'][0]),
                    'called': int(answer['called'][0]), 'peak_allocated_mib': peak,
                    'shared_resident_mib': resident_mib, 'incremental_peak_mib': max(0., peak - resident_mib)})
        for view in range(2):
            membership = rng.permutation(1024)
            for iteration in range(20):
                chosen = membership[np.arange(iteration * 128, (iteration + 1) * 128) % 1024]
                batches.append({'block': block, 'view': view, 'iteration': iteration, 'ids': ids[chosen].tolist()})
                expected = None
                for order, index in enumerate(rng.permutation(4)):
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    beginning = time.perf_counter_ns()
                    answer = runtime.infer(images[view][chosen], METHODS[index])
                    torch.cuda.synchronize()
                    duration = (time.perf_counter_ns() - beginning) / 1e6
                    if expected is None:
                        expected = answer['prediction']
                    else:
                        np.testing.assert_array_equal(expected, answer['prediction'])
                    peak = torch.cuda.max_memory_allocated() / 2**20
                    raw.append({'method': METHODS[index], 'block': block, 'batch': 128, 'view': view,
                        'original_image_id': None, 'order': order, 'milliseconds': duration,
                        'prediction': None, 'accepted': int(answer['accepted'].sum()), 'called': int(answer['called'].sum()),
                        'peak_allocated_mib': peak, 'shared_resident_mib': resident_mib,
                        'incremental_peak_mib': max(0., peak - resident_mib)})
        save_completed_block(folder, block, raw[first_row:], batches[first_membership:],
                             timings[:, local], ids, targets)
        print({'pool': pool, 'timing_block': block}, flush=True)
    verify_frozen(runtime, states)
    write_csv(folder / 'timing-raw.csv', raw)
    write_json(folder / 'batch-membership.json', batches)
    np.savez_compressed(folder / 'paired-timing.npz', values=timings, ids=ids, targets=targets, methods=np.array(METHODS))
    write_json(folder / 'environment.json', {'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(),
        'process_id': os.getpid(), 'worker_sha256': file_sha256(Path(__file__)), 'primary': candidate,
        'source_sha256': file_sha256(run / 'benchmark' / (pool + '-inputs.npz')),
        'input_boundary': 'resident CPU pixels -> preprocess/transfer/actual forwards/gate/score -> CPU prediction and acceptance',
        'decoder_and_queue_included': False, 'shared_three_model_residency': True})


def summarize(rows):
    result = {}
    for method in METHODS:
        result[method] = {}
        for batch in (1, 128):
            chosen = [r for r in rows if r['method'] == method and int(r['batch']) == batch]
            values = np.array([float(r['milliseconds']) for r in chosen])
            result[method][str(batch)] = {'calls': len(chosen), 'mean_ms': float(values.mean()),
                'p95_ms': float(np.quantile(values, .95)), 'throughput_images_per_second': float(1000 * batch / values.mean()),
                'actual_auxiliary_call_fraction': float(sum(int(r['called']) for r in chosen) / (len(chosen) * batch)),
                **{k: max(float(r[k]) for r in chosen) for k in ('peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')}}
    return result


def cost_gate(summary, means, tails):
    c, f, m = METHODS.index('conditional'), METHODS.index('R1-43'), METHODS.index('MSP')
    saving = 1 - summary['conditional']['1']['mean_ms'] / summary['R1-43']['1']['mean_ms']
    tail = summary['conditional']['1']['p95_ms'] / summary['R1-43']['1']['p95_ms'] - 1
    gain_ci = np.quantile(1 - means[:, c] / means[:, f], [.025, .975]).tolist()
    tail_ci = np.quantile(tails[:, c] / tails[:, f] - 1, [.025, .975]).tolist()
    return {'pass': bool(saving >= .25 and gain_ci[0] > 0 and tail <= .05 and tail_ci[1] <= .05),
        'mean_saving': float(saving), 'mean_saving_interval': gain_ci,
        'p95_increase': float(tail), 'p95_increase_interval': tail_ci,
        'conditional_over_MSP_mean': float(summary['conditional']['1']['mean_ms'] / summary['MSP']['1']['mean_ms']),
        'conditional_over_MSP_interval': np.quantile(means[:, c] / means[:, m], [.025, .975]).tolist()}


def benchmark(run):
    ensure_next(run, 'benchmark')
    (run / 'benchmark').mkdir()
    RunTrajectory(run).add('benchmark_started', confirm_audit_sha256=file_sha256(run / 'confirm-audit.json'))
    timing_pools(run)
    summaries, gates = {}, {}
    for pool in POOLS:
        rows, values = [], []
        for start in (0, 5):
            argv = [sys.executable, '-X', 'utf8', '-B', '-m', 'scripts.benchmark_conditional_auxiliary_round13',
                    '--run', str(run), '--pool', pool, '--start-block', str(start)]
            log = run / 'benchmark' / f'{pool}-blocks{start}.log'
            began = datetime.now().astimezone().isoformat()
            with log.open('x', encoding='utf-8') as handle, subprocess.Popen(argv, cwd=ROOT,
                    stdout=handle, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                exit_code = process.wait()
            write_json(log.with_suffix('.command.json'), {'argv': argv, 'cwd': str(ROOT), 'exit_code': exit_code,
                'started_at': began, 'ended_at': datetime.now().astimezone().isoformat(),
                'process_id': process.pid, 'log_sha256': file_sha256(log)})
            if exit_code:
                raise RuntimeError('Actual timing process failed; raw output retained.')
            folder = run / 'benchmark' / f'{pool}-blocks{start}-{start + 4}'
            with (folder / 'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                rows.extend(csv.DictReader(handle))
            with np.load(folder / 'paired-timing.npz', allow_pickle=False) as data:
                values.append(data['values'])
                targets = data['targets']
        summaries[pool] = summarize(rows)
        paired = np.concatenate(values, axis=1)
        means, tails = timing_intervals(paired, targets, draws=10000, seed=20261164)
        np.savez_compressed(run / 'benchmark' / (pool + '-bootstrap.npz'), means=means, p95=tails)
        gates[pool] = cost_gate(summaries[pool], means, tails)
        RunTrajectory(run).add('timing_pool_completed', pool=pool, calls=len(rows), pass_cost=gates[pool]['pass'])
    result = {'measured': True, 'pass': all(row['pass'] for row in gates.values()), 'pools': summaries,
        'gates': gates, 'paired_calls': PAIRED_CALLS_PER_POOL * 3, 'bootstrap_draws': 10000,
        'processes_per_pool': 2, 'blocks_per_process': 5, 'images_per_pool': 1024}
    write_json(run / 'benchmark/summary.json', result)
    seal_stage(run, 'benchmark')
    return result


def independent_timing_bootstrap(values, targets):
    """Reconstruct paired block/image draws without the production helper."""
    values = np.asarray(values, np.float64)
    if values.shape != (4, 10, 2, 1024) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Independent timing requires all positive paired observations.')
    flattened = values.reshape(4, -1)
    order = np.argsort(flattened, axis=1, kind='stable')
    sorted_values = np.take_along_axis(flattened, order, axis=1)
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    rng = np.random.default_rng(20261164)
    means, tails = np.empty((10000, 4)), np.empty((10000, 4))
    for draw in range(10000):
        block_counts = rng.multinomial(10, np.full(10, .1))
        image_counts = np.zeros(1024, np.int64)
        for stratum in strata:
            image_counts[stratum] = rng.multinomial(len(stratum), np.full(len(stratum), 1 / len(stratum)))
        weights = np.repeat((block_counts[:, None] * image_counts[None, :])[:, None, :], 2, axis=1).reshape(-1)
        means[draw] = np.sum(flattened * weights[None, :], axis=1) / int(weights.sum())
        position = .95 * (int(weights.sum()) - 1)
        lower, upper = int(np.floor(position)), int(np.ceil(position))
        for method in range(4):
            cumulative = np.cumsum(weights[order[method]])
            first = sorted_values[method, np.searchsorted(cumulative, lower, side='right')]
            second = sorted_values[method, np.searchsorted(cumulative, upper, side='right')]
            tails[draw, method] = first + (second - first) * (position - lower)
    return means, tails


def independent_valid_sampling(records):
    rng = np.random.default_rng(20261165)
    selected = []
    first_by_class = {label: {} for label in range(10)}
    for row, record in enumerate(records):
        first_by_class[record['label']].setdefault(record['group_id'], row)
    for label in range(10):
        groups = sorted(first_by_class[label])
        count = 103 if label < 4 else 102
        chosen = rng.choice(len(groups), count, replace=False)
        selected.extend(first_by_class[label][groups[int(index)]] for index in chosen)
    return np.asarray(sorted(selected), np.int64)


def independent_cost_summary(rows):
    result = {}
    for method in METHODS:
        result[method] = {}
        for batch in (1, 128):
            chosen = [row for row in rows if row['method'] == method and int(row['batch']) == batch]
            duration = np.asarray([float(row['milliseconds']) for row in chosen], np.float64)
            if not len(chosen) or not np.isfinite(duration).all() or (duration <= 0).any():
                raise ValueError('Measured requests are incomplete or nonpositive.')
            result[method][str(batch)] = {'calls': len(chosen), 'mean_ms': float(np.mean(duration)),
                'p95_ms': float(np.percentile(duration, 95)),
                'throughput_images_per_second': float(1000 * batch / np.mean(duration)),
                'actual_auxiliary_call_fraction': sum(int(row['called']) for row in chosen) / (len(chosen) * batch),
                **{key: max(float(row[key]) for row in chosen) for key in
                   ('peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')}}
    return result


def independent_cost_gate(summary, means, tails):
    candidate, full = summary['conditional']['1'], summary['R1-43']['1']
    saving = 1 - candidate['mean_ms'] / full['mean_ms']
    increase = candidate['p95_ms'] / full['p95_ms'] - 1
    saving_interval = np.quantile(1 - means[:, 3] / means[:, 2], [.025, .975]).tolist()
    tail_interval = np.quantile(tails[:, 3] / tails[:, 2] - 1, [.025, .975]).tolist()
    return {'pass': bool(saving >= .25 and saving_interval[0] > 0
                         and increase <= .05 and tail_interval[1] <= .05),
        'mean_saving': float(saving), 'mean_saving_interval': saving_interval,
        'p95_increase': float(increase), 'p95_increase_interval': tail_interval,
        'conditional_over_MSP_mean': candidate['mean_ms'] / summary['MSP']['1']['mean_ms'],
        'conditional_over_MSP_interval': np.quantile(means[:, 3] / means[:, 0], [.025, .975]).tolist()}


def replay_timing_decisions(runtime, pool_data, requests):
    """Validate recorded outputs/calls; these post-measurement replays are untimed."""
    images = [torch.from_numpy(pool_data[view]) for view in ('clean', 'augmented')]
    singleton = {}
    for view in range(2):
        for row, identifier in enumerate(pool_data['ids']):
            prediction = None
            for method in METHODS:
                result = runtime.infer(images[view][row:row + 1], method)
                if prediction is not None and prediction != int(result['prediction'][0]):
                    raise ValueError('Untimed validation changed the seed42 prediction across methods.')
                prediction = int(result['prediction'][0])
                singleton[(view, int(identifier), method)] = (
                    prediction, int(result['accepted'][0]), int(result['called'][0]))
    batched = {}
    lookup = {int(identifier): row for row, identifier in enumerate(pool_data['ids'])}
    checked = 0
    for record, membership in requests:
        view, method = int(record['view']), record['method']
        if int(record['batch']) == 1:
            expected = singleton[(view, int(record['original_image_id']), method)]
            observed = tuple(int(record[key]) for key in ('prediction', 'accepted', 'called'))
        else:
            key = (view, tuple(membership), method)
            if key not in batched:
                rows = [lookup[int(identifier)] for identifier in membership]
                result = runtime.infer(images[view][rows], method)
                expected_labels = [singleton[(view, int(identifier), method)][0] for identifier in membership]
                np.testing.assert_array_equal(result['prediction'], expected_labels)
                batched[key] = (int(result['accepted'].sum()), int(result['called'].sum()))
            expected = batched[key]
            observed = tuple(int(record[key]) for key in ('accepted', 'called'))
        if observed != expected:
            raise ValueError('Recorded timed acceptance/calls differ from frozen inference replay.')
        checked += 1
    return checked


def audit_cost(run, output):
    from scripts.run_conditional_auxiliary_round13 import (arrays, ROUND8, batch_images,
        checked_context, load_models, verify_frozen)
    from src.conditional_auxiliary_runtime import ConditionalAuxiliaryRuntime
    create_audit_directory(run, output)
    config = check_sources(run)
    verify_audit(run, 'develop')
    verify_audit(run, 'confirm')
    result = verify_stage(run, 'benchmark')
    audited_receipt = file_sha256(run / 'benchmark/stage-receipt.json')
    records = read(run / 'confirm/selection/included.json')
    original, states, _, _ = checked_context()
    routing = read(run / 'develop/frozen-routing.json')
    primary = routing['selection']['primary']
    runtime = ConditionalAuxiliaryRuntime(original, load_models(run),
        {'conditional': routing['routes'][primary]},
        {**{name: routing['cutoffs'][name] for name in ('MSP', 'R0', 'R1-43')},
         'conditional': routing['cutoffs'][primary]})
    torch.set_num_threads(1)
    selected = independent_valid_sampling(records)
    sampling = read(run / 'benchmark/valid-sampling.json')
    expected_counts = [103 if label < 4 else 102 for label in range(10)]
    if (sampling['source_rows'] != selected.tolist() or sampling['groups_unique'] != 1024
            or sampling['seed'] != 20261165 or sampling['class_counts'] != expected_counts
            or sampling['selection_source_sha256'] != file_sha256(run / 'confirm/selection/included.json')):
        raise ValueError('Timing ID selection changed or near-duplicate groups repeated.')
    gates, summaries = {}, {}
    process_ids, outputs_checked = [], 0
    benchmark_events = [event for event in read_events(run) if event['event'] == 'benchmark_started']
    sealed_events = [event for event in read_events(run) if event['event'] == 'stage_completed_and_bound'
                     and event.get('stage') == 'benchmark']
    if len(benchmark_events) != 1 or len(sealed_events) != 1:
        raise ValueError('Timing must be bounded by one start and one sealing event.')
    began = datetime.fromisoformat(benchmark_events[0]['timestamp'])
    ended = datetime.fromisoformat(sealed_events[0]['timestamp'])
    previous_end = began
    for pool in POOLS:
        rows, paired_parts, replay_requests = [], [], []
        pool_data = arrays(run / 'benchmark' / (pool + '-inputs.npz'))
        if pool in ('dev', 'historical'):
            expected_data = arrays(ROUND8 / (pool + '-inputs.npz'))
            for key in ('ids', 'targets', 'clean', 'augmented'):
                np.testing.assert_array_equal(pool_data[key], expected_data[key][:1024])
        else:
            expected_ids = 3_000_000 + selected
            chosen_records = [records[i] for i in selected]
            np.testing.assert_array_equal(pool_data['ids'], expected_ids)
            np.testing.assert_array_equal(pool_data['targets'], [r['label'] for r in chosen_records])
            np.testing.assert_array_equal(pool_data['groups'], [r['group_id'] for r in chosen_records])
            for view in ('clean', 'augmented'):
                np.testing.assert_array_equal(pool_data[view], batch_images(chosen_records, expected_ids, view))
        for start in (0, 5):
            folder = run / 'benchmark' / f'{pool}-blocks{start}-{start + 4}'
            command = read(run / 'benchmark' / f'{pool}-blocks{start}.command.json')
            environment = read(folder / 'environment.json')
            expected_argv = [sys.executable, '-X', 'utf8', '-B', '-m',
                'scripts.benchmark_conditional_auxiliary_round13', '--run', str(run),
                '--pool', pool, '--start-block', str(start)]
            command_start = datetime.fromisoformat(command['started_at'])
            command_end = datetime.fromisoformat(command['ended_at'])
            if (command['exit_code'] != 0 or command['process_id'] != environment['process_id']
                    or command['log_sha256'] != file_sha256(run / 'benchmark' / f'{pool}-blocks{start}.log')
                    or environment['source_sha256'] != file_sha256(run / 'benchmark' / (pool + '-inputs.npz'))
                    or command['argv'] != expected_argv or Path(command['cwd']).resolve() != ROOT.resolve()
                    or command_start.utcoffset() is None or command_end.utcoffset() is None
                    or not previous_end <= command_start <= command_end <= ended
                    or environment['primary'] != primary or environment['decoder_and_queue_included'] is not False):
                raise ValueError('Timing worker process/source/command evidence changed.')
            previous_end = command_end
            frozen_source_digest(run, logical_worker(), environment['worker_sha256'])
            process_ids.append(command['process_id'])
            paired = arrays(folder / 'paired-timing.npz')
            np.testing.assert_array_equal(paired['ids'], pool_data['ids'])
            np.testing.assert_array_equal(paired['targets'], pool_data['targets'])
            if tuple(paired['methods']) != METHODS or paired['values'].shape != (4, 5, 2, 1024):
                raise ValueError('Paired raw timing scope differs from four paths/five blocks.')
            paired_parts.append(paired['values'])
            with (folder / 'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                part_rows = list(csv.DictReader(handle))
            if len(part_rows) != 5 * (2048 + 40) * 4:
                raise ValueError('Timing process has missing requests.')
            batches = read(folder / 'batch-membership.json')
            expected_batches, cursor = [], 0
            for local in range(5):
                block = start + local
                rng = np.random.default_rng(20261166 + block)
                for case in rng.permutation(2048):
                    view, row = divmod(int(case), 1024)
                    prediction = None
                    for order, method_index in enumerate(rng.permutation(4)):
                        record = part_rows[cursor]
                        cursor += 1
                        if (record['method'] != METHODS[method_index] or int(record['block']) != block
                                or int(record['batch']) != 1 or int(record['view']) != view
                                or int(record['original_image_id']) != pool_data['ids'][row] or int(record['order']) != order):
                            raise ValueError('Timing request identity/order differs from frozen scheduling.')
                        np.testing.assert_equal(float(record['milliseconds']), paired['values'][method_index, local, view, row])
                        if prediction is not None and record['prediction'] != prediction:
                            raise ValueError('Timing paths changed the seed42 answer.')
                        prediction = record['prediction']
                        replay_requests.append((record, None))
                for view in range(2):
                    membership = rng.permutation(1024)
                    for iteration in range(20):
                        chosen = membership[np.arange(iteration * 128, (iteration + 1) * 128) % 1024]
                        expected_batches.append({'block': block, 'view': view, 'iteration': iteration, 'ids': pool_data['ids'][chosen].tolist()})
                        for order, method_index in enumerate(rng.permutation(4)):
                            record = part_rows[cursor]
                            cursor += 1
                            if (record['method'] != METHODS[method_index] or int(record['block']) != block
                                    or int(record['batch']) != 128 or int(record['view']) != view or int(record['order']) != order):
                                raise ValueError('Batched timing order differs from frozen scheduling.')
                            replay_requests.append((record, pool_data['ids'][chosen].tolist()))
            if batches != expected_batches or cursor != len(part_rows):
                raise ValueError('Timing batch membership or raw row scope changed.')
            rows.extend(part_rows)
        outputs_checked += replay_timing_decisions(runtime, pool_data, replay_requests)
        summaries[pool] = independent_cost_summary(rows)
        if summaries[pool] != result['pools'][pool]:
            raise ValueError('Cost summary differs from raw rows.')
        means, tails = independent_timing_bootstrap(np.concatenate(paired_parts, axis=1), pool_data['targets'])
        boot = arrays(run / 'benchmark' / (pool + '-bootstrap.npz'))
        np.testing.assert_allclose(boot['means'], means, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(boot['p95'], tails)
        gates[pool] = independent_cost_gate(summaries[pool], boot['means'], tails)
    verify_frozen(runtime, states)
    if (len(set(process_ids)) != 6 or gates != result['gates'] or result['pass'] != all(row['pass'] for row in gates.values())
            or result['paired_calls'] != PAIRED_CALLS_PER_POOL * 3):
        raise ValueError('Cost gates or six-process scope differ from raw evidence.')
    started = benchmark_events[0]
    if (started['confirm_audit_sha256'] != file_sha256(run / 'confirm-audit.json')
            or result['bootstrap_draws'] != 10000 or result['processes_per_pool'] != 2
            or result['blocks_per_process'] != 5 or result['images_per_pool'] != 1024):
        raise ValueError('Cost scope or preceding quality-audit binding changed.')
    audit = {'status': 'passed', 'LR_refits': 0, 'cost_pass': result['pass'],
             'raw_calls_recomputed': result['paired_calls'], 'timing_order_membership_checked': True,
             'bootstrap_draws_recomputed_per_pool': 10000, 'six_processes_verified': True,
             'independent_timing_formulas_recomputed': True,
             'recorded_predictions_acceptance_calls_replayed': outputs_checked,
             'replay_measured_as_benchmark': False, 'frozen_models_checked_after_replay': True}
    publish_audit(run, output, 'benchmark', audit, audited_receipt)
    return audit


def logical_worker():
    return 'scripts/benchmark_conditional_auxiliary_round13.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--pool', required=True, choices=POOLS)
    parser.add_argument('--start-block', required=True, type=int, choices=(0, 5))
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        torch.set_num_threads(1)
        worker(bounded(args.run), args.pool, args.start_block)


if __name__ == '__main__':
    main()
