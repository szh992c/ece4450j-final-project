"""Actual CPU-input -> CPU-decision cost, five seeds, two processes x five blocks."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from src.cinic_confirmation import digest
from src.early_exit_timing import timing_intervals
from src.evaluate_baselines import write_json, write_csv
from src.experiment_utils import Trajectory, finalize, verify_run
from src.round14_data import read_json
from src.round14_pipeline import (ROOT, frozen_runtime, paired_images, source_rows, verify_member_states)
from src.round14_execution import (archive_incomplete, execution_sources, finish_stage, gpu_settings,
                                   inference_precision, start_stage, verify_completed, verify_sources)


COST_METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B')
COST_BOOTSTRAP_SEED = 20261173
POOL_SEED = 20261174


def choose_pool(ids, targets, groups):
    rng, selected = np.random.default_rng(POOL_SEED), []
    labels = np.unique(targets)
    for j, label in enumerate(labels):
        count = 1024 // len(labels) + (j < 1024 % len(labels))
        available = {}
        for i in np.flatnonzero(targets == label):
            available.setdefault(int(groups[i]), []).append(int(i))
        ordered = sorted(available)
        if len(ordered) < count:
            raise ValueError('Timing pool requires enough isolated per-class groups.')
        for index in rng.choice(len(ordered), count, replace=False):
            selected.append(available[ordered[int(index)]][0])
    selected = np.sort(selected)
    if len(np.unique(groups[selected])) != 1024:
        raise ValueError('Timing pool includes duplicate original components.')
    return selected


def prepare_pools(sources, output):
    for domain in ('cinic-valid', 'stl'):
        pixels, ids, targets, groups = source_rows(sources, domain)
        rows = choose_pool(ids, targets, groups)
        images = paired_images(pixels[rows], ids[rows])
        np.savez_compressed(output / f'{domain}-pool.npz', images=images, ids=ids[rows], targets=targets[rows],
                            groups=groups[rows], source_rows=rows)
        write_json(output / f'{domain}-pool.json', {'seed': POOL_SEED, 'originals': len(rows),
            'unique_groups': len(np.unique(groups[rows])), 'class_counts': np.bincount(targets[rows], minlength=10).tolist(),
            'source_manifest_sha256': digest(sources / 'manifest.json'), 'images_file_sha256': digest(output / f'{domain}-pool.npz')})


def measure(runtime, images, method):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    answer = runtime.infer(images, method)
    torch.cuda.synchronize()
    milliseconds = (time.perf_counter_ns() - started) / 1e6
    return answer, milliseconds, torch.cuda.max_memory_allocated() / 2**20


def worker(training, fitting, run, domain, group, process_index):
    seal = verify_completed(fitting)
    config = read_json(run / 'config.json')
    verify_sources(config['source_sha256'])
    if config['fitting_summary_sha256'] != digest(fitting / 'summary.json'):
        raise ValueError('Cost worker seal changed.')
    folder = run / domain / f'group-{group}' / f'process-{process_index}'
    folder.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(folder)
    runtime, _, states = frozen_runtime(training, fitting, group)
    resident = torch.cuda.memory_allocated() / 2**20
    if digest(run / f'{domain}-pool.npz') != read_json(run / f'{domain}-pool.json')['images_file_sha256']:
        raise ValueError('Frozen timing pool changed before measurement.')
    with np.load(run / f'{domain}-pool.npz', allow_pickle=False) as saved:
        images = [torch.from_numpy(saved['images'][j].copy()) for j in range(2)]
        ids, targets, groups = saved['ids'].copy(), saved['targets'].copy(), saved['groups'].copy()
    for local in range(5):
        block = process_index * 5 + local
        destination = folder / f'block-{block}'
        destination.mkdir()
        rng = np.random.default_rng(20261175 + group * 100 + block)
        rows, memberships = [], []
        batch_predictions, batch_acceptances, batch_calls = [], [], []
        values = np.empty((len(COST_METHODS), 2, 1024), np.float64)
        for method in COST_METHODS:
            for i in range(50):
                runtime.infer(images[i % 2][i:i + 1], method)
            for i in range(10):
                runtime.infer(images[i % 2][:128], method)
        for case in rng.permutation(2048):
            view, row = divmod(int(case), 1024)
            for order, index in enumerate(rng.permutation(len(COST_METHODS))):
                method = COST_METHODS[index]
                answer, duration, peak = measure(runtime, images[view][row:row + 1], method)
                values[index, view, row] = duration
                rows.append({'method': method, 'group': group, 'process': process_index, 'block': block,
                    'batch': 1, 'view': view, 'original_id': int(ids[row]), 'iteration': None, 'order': order,
                    'milliseconds': duration, 'prediction': int(answer['prediction'][0]),
                    'accepted': int(answer['accepted'][0]), 'called': int(answer['called'][0]),
                    'peak_allocated_mib': peak, 'shared_resident_mib': resident, 'incremental_peak_mib': max(0., peak - resident)})
        for view in range(2):
            permutation = rng.permutation(1024)
            for iteration in range(20):
                chosen = permutation[np.arange(iteration * 128, (iteration + 1) * 128) % 1024]
                memberships.append({'block': block, 'view': view, 'iteration': iteration, 'ids': ids[chosen].tolist()})
                for order, index in enumerate(rng.permutation(len(COST_METHODS))):
                    method = COST_METHODS[index]
                    answer, duration, peak = measure(runtime, images[view][chosen], method)
                    rows.append({'method': method, 'group': group, 'process': process_index, 'block': block,
                        'batch': 128, 'view': view, 'original_id': None, 'iteration': iteration, 'order': order,
                        'milliseconds': duration, 'prediction': None, 'accepted': int(answer['accepted'].sum()),
                        'called': int(answer['called'].sum()), 'peak_allocated_mib': peak,
                        'shared_resident_mib': resident, 'incremental_peak_mib': max(0., peak - resident)})
                    batch_predictions.append(answer['prediction'].copy())
                    batch_acceptances.append(answer['accepted'].copy())
                    batch_calls.append(answer['called'].copy())
        write_csv(destination / 'raw.csv', rows)
        write_json(destination / 'batch-membership.json', memberships)
        np.savez_compressed(destination / 'paired.npz', values=values, ids=ids, targets=targets, groups=groups,
                            methods=np.array(COST_METHODS))
        np.savez_compressed(destination / 'batch-decisions.npz', predictions=np.array(batch_predictions),
                            accepted=np.array(batch_acceptances), called=np.array(batch_calls))
        write_json(destination / 'receipt.json', {'block': block, 'pid': os.getpid(), 'rows': len(rows),
                  'files_sha256': {p.name: digest(p) for p in destination.iterdir() if p.is_file()}})
        trajectory.add('block_completed', block=block, requests=len(rows))
        print({'domain': domain, 'group': group, 'process': process_index, 'block': block}, flush=True)
    verify_member_states(runtime, states)
    summary = {'kind': 'round14-cost-worker-v1', 'pid': os.getpid(), 'domain': domain, 'group': group,
               'inference_precision': inference_precision(),
               'process_index': process_index, 'blocks': 5, 'methods': list(COST_METHODS),
               'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'states_unchanged': True,
               'input_boundary': 'decoded CPU float32 [0,1] NCHW -> preprocess/transfer/actual forwards/scaler/LR/gate -> CPU prediction/acceptance',
               'decoder_and_queue_included': False, 'three_members_resident': True,
               'worker_source_sha256': digest(Path(__file__)), 'pool_sha256': digest(run / f'{domain}-pool.npz')}
    verify_sources(config['source_sha256'])
    finalize(folder, summary, trajectory)


def aggregate(rows):
    result = {}
    for method in COST_METHODS:
        result[method] = {}
        for batch in (1, 128):
            chosen = [r for r in rows if r['method'] == method and int(r['batch']) == batch]
            values = np.array([float(r['milliseconds']) for r in chosen])
            result[method][str(batch)] = {'requests': len(chosen), 'mean_ms': float(values.mean()),
                'p95_ms': float(np.quantile(values, .95)), 'throughput_images_s': float(1000 * batch / values.mean()),
                'call_fraction': sum(int(r['called']) for r in chosen) / (len(chosen) * batch),
                **{name: max(float(r[name]) for r in chosen) for name in ('peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')}}
    return result


def seed_cost_draws(seed_mean_draws, seed_tail_draws):
    seed_mean_draws, seed_tail_draws = np.asarray(seed_mean_draws), np.asarray(seed_tail_draws)
    if (seed_mean_draws.shape != seed_tail_draws.shape or seed_mean_draws.ndim != 3
            or seed_mean_draws.shape[0] != 5):
        raise ValueError('Cost intervals require five aligned seed/draw/method arrays.')
    rng = np.random.default_rng(COST_BOOTSTRAP_SEED)
    counts = rng.multinomial(5, np.full(5, .2), size=seed_mean_draws.shape[1])
    means = np.einsum('ds,sdm->dm', counts / 5, seed_mean_draws, optimize=True)
    tails = np.einsum('ds,sdm->dm', counts / 5, seed_tail_draws, optimize=True)
    return means, tails, counts


def cost_comparisons(summary, means, tails, seed_summaries):
    result = {}
    msp = COST_METHODS.index('MSP')
    for suffix in ('A', 'B'):
        candidate, full = f'C25-{suffix}', f'R1-{suffix}'
        a, b = COST_METHODS.index(candidate), COST_METHODS.index(full)
        point_saving = 1 - summary[candidate]['1']['mean_ms'] / summary[full]['1']['mean_ms']
        point_tail = np.mean([s[candidate]['1']['p95_ms'] for s in seed_summaries]) / np.mean([s[full]['1']['p95_ms'] for s in seed_summaries]) - 1
        gain_ci = np.quantile(1 - means[:, a] / means[:, b], [.025, .975]).tolist()
        tail_ci = np.quantile(tails[:, a] / tails[:, b] - 1, [.025, .975]).tolist()
        result[candidate] = {'mean_saving': point_saving, 'saving95': gain_ci, 'p95_increase': point_tail,
                             'p95_increase95': tail_ci, 'relative_MSP_mean': summary[candidate]['1']['mean_ms'] / summary['MSP']['1']['mean_ms'],
                             'relative_MSP_mean95': np.quantile(means[:, a] / means[:, msp], [.025, .975]).tolist(),
                             'pass': bool(point_saving >= .25 and gain_ci[0] > 0 and tail_ci[1] <= .05),
                             'p95_estimand': 'ratio of five-seed mean within-seed P95; pooled P95 also reported'}
    return result


def benchmark(sources, training, fitting, output):
    seal = verify_completed(fitting)
    if (seal['kind'] != 'round14-all-five-pre-scoring-seal-v1'
            or digest(sources / 'manifest.json') != seal['sources_manifest_sha256']
            or digest(training / 'manifest.json') != seal['training_manifest_sha256']):
        raise ValueError('Cost inputs differ from the pre-scoring seal.')
    config = {'kind': 'round14-cost-execution-v1', 'source_sha256': execution_sources(),
              'inference_precision': inference_precision(),
              'fitting_summary_sha256': digest(fitting / 'summary.json'),
              'training_manifest_sha256': seal['training_manifest_sha256'],
              'sources_manifest_sha256': seal['sources_manifest_sha256'],
              'methods': list(COST_METHODS), 'pool_seed': POOL_SEED, 'draws': 10000,
              'bootstrap_seed': COST_BOOTSTRAP_SEED}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    fresh = not output.exists()
    trajectory = start_stage(output, config)
    if fresh:
        prepare_pools(sources, output)
    trajectory.add('cost_started', seeds=5, processes_per_seed_domain=2, blocks_per_process=5,
                   fitting_sha256=digest(fitting / 'summary.json'))
    summaries, comparisons, summary_rows = {}, {}, []
    for domain in ('cinic-valid', 'stl'):
        domain_rows, seed_values, per_seed, mean_draws, tail_draws = [], [], [], [], []
        for group in range(1, 6):
            group_rows, group_values = [], []
            for process_index in range(2):
                folder = output / domain / f'group-{group}/process-{process_index}'
                if not (folder / 'summary.json').exists():
                    if folder.exists():
                        receipt = archive_incomplete(folder, '同seed同池同设置恢复未完成成本worker；原始块保留')
                        trajectory.add('incomplete_cost_worker_archived', **receipt)
                    command = [sys.executable, '-X', 'utf8', '-u', '-m', 'scripts.benchmark_pipeline_round14', 'worker',
                        '--training', str(training), '--fitting', str(fitting), '--output', str(output), '--domain', domain,
                        '--group', str(group), '--process-index', str(process_index)]
                    logs = output / 'commands'
                    logs.mkdir(exist_ok=True)
                    attempt = 0
                    while (logs / f'{domain}-group-{group}-process-{process_index}-attempt-{attempt}.log').exists():
                        attempt += 1
                    log = logs / f'{domain}-group-{group}-process-{process_index}-attempt-{attempt}.log'
                    started = datetime.now().astimezone().isoformat()
                    with log.open('x', encoding='utf-8') as handle, subprocess.Popen(command, cwd=ROOT, stdout=handle,
                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                        code = process.wait()
                    write_json(log.with_suffix('.json'), {'argv': command, 'pid': process.pid, 'exit_code': code,
                        'started_at': started, 'ended_at': datetime.now().astimezone().isoformat(), 'log_sha256': digest(log)})
                    if code:
                        trajectory.add('worker_technical_failure', domain=domain, group=group, process=process_index, code=code)
                        raise RuntimeError('Cost process technical failure; raw completed blocks retained.')
                verify_completed(folder)
                for block in range(process_index * 5, process_index * 5 + 5):
                    block_dir = folder / f'block-{block}'
                    with (block_dir / 'raw.csv').open(encoding='utf-8', newline='') as handle:
                        group_rows.extend(csv.DictReader(handle))
                    with np.load(block_dir / 'paired.npz', allow_pickle=False) as saved:
                        group_values.append(saved['values'].copy())
                        targets = saved['targets'].copy()
            values = np.stack(group_values, axis=1)
            seed_values.append(values)
            point = aggregate(group_rows)
            per_seed.append(point)
            with threadpool_limits(limits=4):
                means, tails = timing_intervals(values, targets, draws=10000, seed=COST_BOOTSTRAP_SEED)
            mean_draws.append(means)
            tail_draws.append(tails)
            np.savez_compressed(output / domain / f'group-{group}-bootstrap.npz', means=means, p95=tails,
                                methods=np.array(COST_METHODS), seed=np.array(COST_BOOTSTRAP_SEED))
            write_json(output / domain / f'group-{group}-summary.json', point)
            domain_rows.extend(group_rows)
            trajectory.add('cost_seed_completed', domain=domain, group=group)
            print({'event': 'cost_seed_completed', 'domain': domain, 'group': group}, flush=True)
        summary = aggregate(domain_rows)
        means, tails, counts = seed_cost_draws(np.stack(mean_draws), np.stack(tail_draws))
        np.savez_compressed(output / domain / 'hierarchical-cost-bootstrap.npz', means=means, p95=tails,
                            seed_counts=counts, methods=np.array(COST_METHODS))
        summaries[domain] = {'aggregate': summary, 'per_seed': per_seed}
        comparisons[domain] = cost_comparisons(summary, means, tails, per_seed)
        for method in COST_METHODS:
            for batch in ('1', '128'):
                summary_rows.append({'domain': domain, 'method': method, 'batch': int(batch), **summary[method][batch]})
    write_csv(output / 'cost-summary.csv', summary_rows)
    summary = {'kind': 'round14-five-seed-cost-v1', 'domains': summaries, 'comparisons': comparisons,
               'primary_cost_pass': all(c['C25-A']['pass'] for c in comparisons.values()),
               'processes': 20, 'blocks': 100, 'single_requests': 5 * 2 * 10 * 2048 * len(COST_METHODS),
               'batch128_requests': 5 * 2 * 10 * 40 * len(COST_METHODS), 'images_per_pool': 1024,
               'methods': list(COST_METHODS), 'bootstrap_draws': 10000, 'bootstrap_seed': COST_BOOTSTRAP_SEED,
               'source_sha256': digest(Path(__file__)), 'fitting_sha256': digest(fitting / 'summary.json')}
    finish_stage(output, summary, trajectory)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'worker'))
    parser.add_argument('--sources', type=Path)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--fitting', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--domain', choices=('cinic-valid', 'stl'))
    parser.add_argument('--group', type=int)
    parser.add_argument('--process-index', type=int, choices=(0, 1))
    args = parser.parse_args()
    gpu_settings()
    with threadpool_limits(limits=4):
        if args.stage == 'run':
            benchmark(args.sources.resolve(), args.training.resolve(), args.fitting.resolve(), args.output.resolve())
        else:
            worker(args.training.resolve(), args.fitting.resolve(), args.output.resolve(), args.domain, args.group, args.process_index)
