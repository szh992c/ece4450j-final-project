"""Two sequential fresh processes x five interleaved blocks, actual conditional decisions."""

import argparse
import csv
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.fit_pipeline_round15 import load_new_aux
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round14_execution import gpu_settings
from src.round14_pipeline import load_members, source_rows, paired_images
from src.round14_reliability import PipelineRuntime
from src.round15_execution import (ROOT, BASE, TRAINING, FITTING, SOURCES, bindings, start, complete, completed,
                                   load_npz, save_npz, run_child, now, WakeGuard)
from src.round15_runtime import Runtime
from src.round15_timing import (COST_METHODS, POOL_SEED, COST_SEED, choose_pool, measure, events, cost_draws, comparisons)


def load_calls(training, fitting, group, recipe):
    auxiliary, gate, output_rule = recipe.split('/')
    members, _, states = load_members(TRAINING, group)
    calibration = read_json(FITTING / f'group-{group}/calibration.json')
    old_bundles = {name: joblib.load(FITTING / f'group-{group}/{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    old = PipelineRuntime(members, old_bundles, calibration['call_threshold'], calibration['cutoffs'])
    new_folder = fitting / f'group-{group}' / auxiliary
    new_bundles = {name: joblib.load(new_folder / f'{name}.joblib') for name in ('R0', 'main', 'average')}
    proto, _ = load_npz(fitting / f'group-{group}/train-reference.npz')
    gates = read_json(new_folder / 'gates.json')
    cutoffs = read_json(fitting / f'group-{group}/cutoffs.json')
    old.cutoffs.update({old_name: cutoffs[new_name] for old_name, new_name in
                       (('MSP', 'MSP'), ('C25-A', 'Current'), ('R1-A', 'Original-always'))})
    model = members['aux-A'] if auxiliary == 'original' else load_new_aux(training, group, auxiliary)[0]
    checkpoint = completed(training/f'group-{group}/{auxiliary}-{100*group+43}')['checkpoint_sha256'] if auxiliary!='original' else calibration['checkpoint_sha256']['aux-A']
    if checkpoint!=completed(fitting/f'group-{group}')['auxiliaries'][auxiliary]['checkpoint_sha256']:
        raise ValueError('Timed auxiliary is different from the frozen fitted recipe.')
    selected = Runtime(members['main'], model, new_bundles, proto['prototypes'], gates[gate], output_rule, cutoffs[recipe])
    full = Runtime(members['main'], model, new_bundles, proto['prototypes'], {'gate': 'all'}, output_rule,
                   cutoffs[f'{auxiliary}/all/{output_rule}'])

    def old_call(method, images):
        row = old.infer(images, method)
        return {'predictions': row['prediction'], 'accepted': row['accepted'], 'called': row['called']}

    return {'MSP': lambda x: old_call('MSP', x), 'Current': lambda x: old_call('C25-A', x),
            'Original-always': lambda x: old_call('R1-A', x), 'Selected': selected.infer,
            'Selected-always': lambda x: full.infer(x, always=True)}, (members, model, states)


def prepare_pools(run):
    for domain in ('cinic-valid', 'stl'):
        file = run / f'{domain}-pool.npz'
        if file.exists():
            load_npz(file)
            continue
        pixels, ids, targets, groups = source_rows(SOURCES, domain)
        selected = choose_pool(ids, targets, groups)
        save_npz(file, {'images': paired_images(pixels[selected], ids[selected]), 'ids': ids[selected],
                 'targets': targets[selected], 'groups': groups[selected], 'source_rows': selected},
                 {'seed': POOL_SEED, 'originals': 1024, 'unique_groups': 1024,
                  'class_counts': np.bincount(targets[selected], minlength=10).tolist(),
                  'source_manifest_sha256': digest(SOURCES / 'manifest.json')})


def worker(training, fitting, run, domain, group, process_index):
    config = read_json(run / 'config.json')
    recipe = config['recipe']
    folder = run / domain / f'group-{group}/process-{process_index}'
    own_config = {'kind': 'round15-cost-worker-v1', 'domain': domain, 'group': group, 'process': process_index,
                  'recipe': recipe, 'parent_config_sha256': digest(run / 'config.json'),
                  'source_sha256': config['source_sha256']}
    if (folder / 'summary.json').exists():
        return completed(folder, own_config)
    trajectory = start(folder, own_config)
    gpu_settings()
    calls, models = load_calls(training, fitting, group, recipe)
    pool, _ = load_npz(run / f'{domain}-pool.npz')
    images = [torch.from_numpy(pool['images'][v]) for v in range(2)]
    resident = torch.cuda.memory_allocated() / 2**20
    attempts = []
    with WakeGuard():
        for local in range(5):
            block = process_index * 5 + local
            block_root = folder / f'block-{block}'
            existing = sorted(block_root.glob('attempt-*')) if block_root.exists() else []
            valid = [p for p in existing if (p / 'summary.json').exists() and completed(p)['valid']]
            if valid:
                attempts.append(valid[-1].relative_to(run).as_posix())
                continue
            if len(existing) >= 3:
                raise RuntimeError('Three technical failures for one cost block require evidence review before resuming.')
            destination = block_root / f'attempt-{len(existing) + 1:03d}'
            block_config = {**own_config, 'kind': 'round15-cost-block-v1', 'block': block,
                            'request_order_seed': 20261186 + group * 100 + block,
                            'pool_sha256': digest(run / f'{domain}-pool.npz')}
            inner = start(destination, block_config)
            rng = np.random.default_rng(block_config['request_order_seed'])
            values = np.empty((5, 2, 1024), np.float64)
            batch_values = np.empty((5, 2, 8), np.float64)
            records, batches, decisions = [], [], []
            started = now()
            try:
                for method in COST_METHODS:
                    for i in range(16):
                        calls[method](images[i % 2][i:i+1])
                    for v in range(2):
                        calls[method](images[v][:128])
                for case in rng.permutation(2048):
                    view, row = divmod(int(case), 1024)
                    for order, method_index in enumerate(rng.permutation(5)):
                        method = COST_METHODS[method_index]
                        result, duration, peak, wall_start, wall_end = measure(calls[method], images[view][row:row+1])
                        values[method_index, view, row] = duration
                        records.append({'method': method, 'group': group, 'process': process_index, 'block': block,
                            'batch': 1, 'view': view, 'request': row, 'original_id': int(pool['ids'][row]),
                            'order': order, 'milliseconds': duration, 'prediction': int(result['predictions'][0]),
                            'accepted': int(result['accepted'][0]), 'called': int(result['called'][0]),
                            'peak_allocated_mib': peak, 'shared_resident_mib': resident,
                            'wall_start_ns': wall_start, 'wall_end_ns': wall_end})
                for view in range(2):
                    permutation = rng.permutation(1024)
                    for request in range(8):
                        chosen = permutation[request * 128:(request + 1) * 128]
                        batches.append({'view': view, 'request': request, 'rows': chosen.tolist(), 'ids': pool['ids'][chosen].tolist()})
                        for order, method_index in enumerate(rng.permutation(5)):
                            method = COST_METHODS[method_index]
                            result, duration, peak, wall_start, wall_end = measure(calls[method], images[view][chosen])
                            batch_values[method_index, view, request] = duration
                            records.append({'method': method, 'group': group, 'process': process_index, 'block': block,
                                'batch': 128, 'view': view, 'request': request, 'original_id': None, 'order': order,
                                'milliseconds': duration, 'prediction': None, 'accepted': int(result['accepted'].sum()),
                                'called': int(result['called'].sum()), 'peak_allocated_mib': peak,
                                'shared_resident_mib': resident, 'wall_start_ns': wall_start, 'wall_end_ns': wall_end})
                            decisions.append({'method': method, 'view': view, 'request': request,
                                              'predictions': result['predictions'].tolist(), 'accepted': result['accepted'].tolist(),
                                              'called': result['called'].tolist()})
                write_csv(destination / 'raw.csv', records)
                write_json(destination / 'batch-membership.json', batches)
                write_json(destination / 'batch-decisions.json', decisions)
                save_npz(destination / 'paired.npz', {'single': values, 'batch': batch_values, 'ids': pool['ids'],
                         'targets': pool['targets'], 'groups': pool['groups']}, {'block': block, 'methods': COST_METHODS})
                event = events(started, destination / 'system-events.json')
                is_valid = not event['explicit_sleep_events']
                row = {'kind': block_config['kind'], 'block': block, 'pid': os.getpid(), 'valid': is_valid,
                       'requests': len(records), 'started': started, 'ended': now(), 'system_event_query_complete': event['complete'],
                       'explicit_sleep_invalidated': bool(event['explicit_sleep_events']), 'unknown_slow_requests_retained': True}
                complete(destination, row, inner)
                if not is_valid:
                    raise RuntimeError('Explicit Windows sleep invalidated a whole cost block; repeat original request order.')
                attempts.append(destination.relative_to(run).as_posix())
                trajectory.add('block_completed', block=block, requests=len(records))
                print({'event': 'cost_block_complete', 'domain': domain, 'group': group, 'process': process_index, 'block': block}, flush=True)
            except Exception as error:
                if not (destination / 'summary.json').exists():
                    write_csv(destination / 'partial-raw.csv', records)
                    message = str(error)
                    cuda_fault = isinstance(error, (RuntimeError, torch.AcceleratorError)) and any(value in message for value in
                        ('CUDA error:', 'CUDA out of memory', 'device-side assert', 'illegal memory access',
                         'CUBLAS_STATUS_', 'CUDNN_STATUS_EXECUTION_FAILED', 'CUDA driver error'))
                    write_json(destination / 'failure.json', {'type': type(error).__name__, 'message': str(error),
                               'clear_cuda_fault': cuda_fault, 'requests_completed': len(records), 'time': now(),
                               'block_invalidated': cuda_fault, 'repeat_original_request_order': cuda_fault})
                    inner.add('failed', message=str(error))
                raise
    members, model, states = models
    for role, member_model in members.items():
        for key, tensor in member_model.state_dict().items():
            if not torch.equal(tensor.cpu(), states[role][key]):
                raise RuntimeError('Timing modified a frozen classifier state.')
    summary = {'kind': own_config['kind'], 'domain': domain, 'group': group, 'process': process_index,
               'pid': os.getpid(), 'valid_blocks': attempts, 'blocks': 5, 'methods': COST_METHODS,
               'input_boundary': 'decoded CPU image -> preprocessing, transfer, real forwards, probability average, LR -> CPU decision',
               'wake_guard_enabled': True, 'shared_resident_mib': resident, 'batch128_statistical_unit': 'whole request'}
    return complete(folder, summary, trajectory)


def aggregate(rows):
    result = {}
    for method in COST_METHODS:
        result[method] = {}
        for batch in (1, 128):
            cases = [r for r in rows if r['method'] == method and int(r['batch']) == batch]
            values = np.asarray([float(r['milliseconds']) for r in cases])
            seed_tails = [float(np.quantile([float(r['milliseconds']) for r in cases if int(r['group']) == g], .95)) for g in range(1, 6)]
            result[method][str(batch)] = {'requests': len(cases), 'mean_ms': float(values.mean()),
                   'pooled_p95_ms': float(np.quantile(values, .95)), 'mean_seed_p95_ms': float(np.mean(seed_tails)),
                   'throughput_images_s': float(batch * 1000 / values.mean()),
                   'call_rate': sum(int(r['called']) for r in cases) / (len(cases) * batch),
                   'peak_allocated_mib': max(float(r['peak_allocated_mib']) for r in cases),
                   'shared_resident_mib': max(float(r['shared_resident_mib']) for r in cases)}
    return result


def benchmark(training, fitting, selection, output):
    recipe = read_json(selection)['selected']
    if not recipe:
        raise ValueError('Formal cost is only measured for the selected recipe.')
    config = {'kind': 'round15-formal-cost-v1', 'recipe': recipe, 'selection_sha256': digest(selection),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_timing.py', ROOT / 'src/round15_runtime.py',
                                        ROOT / 'src/round15_reliability.py', ROOT / 'src/round14_reliability.py',
                                        ROOT / 'scripts/fit_pipeline_round15.py']), 'pool_seed': POOL_SEED, 'bootstrap_seed': COST_SEED,
              'fitted_manifests': {str(g): digest(fitting / f'group-{g}/manifest.json') for g in range(1, 6)}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    prepare_pools(output)
    domains = {}
    for domain in ('cinic-valid', 'stl'):
        all_rows, single, batched, membership = [], [], [], []
        for group in range(1, 6):
            group_single, group_batch = [], []
            for process in (0, 1):
                folder = output / domain / f'group-{group}/process-{process}'
                if not (folder / 'summary.json').exists():
                    for recovery_attempt in range(3):
                        try:
                            run_child('scripts.benchmark_pipeline_round15', ['worker', '--training', training, '--fitting', fitting,
                                '--output', output, '--domain', domain, '--group', group, '--process-index', process],
                                BASE / f'audits/commands/cost/{domain}-group-{group}-process-{process}')
                            break
                        except RuntimeError:
                            attempts = sorted(folder.glob('block-*/attempt-*'))
                            incomplete = [p for p in attempts if not (p/'summary.json').exists() or not completed(p)['valid']]
                            last = incomplete[-1] if incomplete else None
                            clear_sleep = bool(last and (last/'summary.json').exists() and completed(last).get('explicit_sleep_invalidated'))
                            clear_cuda = bool(last and (last/'failure.json').exists() and read_json(last/'failure.json').get('clear_cuda_fault'))
                            if recovery_attempt == 2 or not (clear_sleep or clear_cuda):
                                raise
                            trajectory.add('evidence_based_cost_block_retry', domain=domain, group=group,
                                           process=process, reason='explicit_sleep' if clear_sleep else 'explicit_cuda_fault',
                                           failed_attempt=last.relative_to(output).as_posix())
                summary = completed(folder)
                for name in summary['valid_blocks']:
                    block = output / name
                    completed(block)
                    arrays, _ = load_npz(block / 'paired.npz')
                    group_single.append(arrays['single']); group_batch.append(arrays['batch'])
                    with (block / 'raw.csv').open(encoding='utf-8', newline='') as handle:
                        all_rows.extend(csv.DictReader(handle))
                    membership.append(read_json(block / 'batch-membership.json'))
            single.append(np.stack(group_single, axis=1)); batched.append(np.stack(group_batch, axis=1))
        single, batched = np.stack(single), np.stack(batched)
        pool, _ = load_npz(output / f'{domain}-pool.npz')
        stats = aggregate(all_rows)
        means, tails = cost_draws(single, batched, pool['targets'], np.array(json_dump_membership(membership)),
                                 output / f'{domain}-statistics')
        ci = comparisons(means, tails, stats)
        domains[domain] = {'methods': stats, 'comparisons': ci, 'cost_pass': ci['1']['cost_pass'],
                           'raw_requests': len(all_rows), 'valid_blocks': 50}
        write_json(output / f'{domain}-cost-summary.json', domains[domain])
        trajectory.add('cost_domain_completed', domain=domain, requests=len(all_rows))
    summary = {'kind': config['kind'], 'recipe': recipe, 'domains': domains,
               'cost_pass': all(d['cost_pass'] for d in domains.values()), 'processes_sequential': True,
               'draws': 10000, 'unknown_slow_requests_retained': True}
    return complete(output, summary, trajectory)


def json_dump_membership(value):
    import json
    return json.dumps(value, separators=(',', ':'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'worker'))
    for name in ('training', 'fitting', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--domain', choices=('cinic-valid', 'stl'))
    parser.add_argument('--group', type=int)
    parser.add_argument('--process-index', type=int, choices=(0, 1))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage == 'worker':
            worker(args.training.resolve(), args.fitting.resolve(), args.output.resolve(), args.domain, args.group, args.process_index)
        else:
            benchmark(args.training.resolve(), args.fitting.resolve(), args.selection.resolve(), args.output.resolve())
