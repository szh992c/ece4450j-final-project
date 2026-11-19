"""Conditional complete two-forward timing using the already verified R1 bundle."""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from src.asset_paths import bound_digest
from src.evaluate_baselines import write_json, write_csv, file_sha256


METHODS = ('RM-Clean', 'R0', 'candidate')


def worker(output, dataset, start_block):
    from scripts.run_independent_confirmation_round12 import (ROUND8, check_sources, arrays,
        load_models, read, context, SELECTION, verify_frozen, authorize_timing_worker)
    authorize_timing_worker(output)
    config = check_sources(output)
    primary, models = SELECTION['primary'], load_models(output)
    runtime, states, _, _ = context()
    runtime.scorer, runtime.r0_bundle = models[primary], models['R0']
    cutoffs = read(output / 'cutoffs.json')
    runtime.cutoffs = {'candidate': cutoffs[primary], 'R0': cutoffs['R0'], 'RM-Clean': cutoffs['formal_rm']}
    resident_mib = torch.cuda.memory_allocated() / 2 ** 20
    source = ROUND8 / f'{dataset}-inputs.npz'
    if file_sha256(source) != bound_digest(config['input_sha256'], source):
        raise ValueError('Historical timing pool changed.')
    data = arrays(source)
    ids, targets = data['ids'][:1024], data['targets'][:1024]
    images = [torch.from_numpy(data[view][:1024]) for view in ('clean', 'augmented')]
    folder = output / 'benchmark' / f'{dataset}-blocks{start_block}-{start_block + 4}'
    folder.mkdir(parents=True, exist_ok=False)
    timings = np.empty((3, 5, 2, len(ids)), np.float64)
    rows, batches = [], []
    # The round-eleven measurement loop and random scheduling are unchanged.
    for local in range(5):
        block = start_block + local
        rng = np.random.default_rng(20261132 + block)
        for method in METHODS:
            for i in range(50):
                runtime.infer(images[i % 2][i % len(ids):i % len(ids) + 1], method)
            for i in range(10):
                runtime.infer(images[i % 2][:128], method)
        for case in rng.permutation(2 * len(ids)):
            view, row = divmod(int(case), len(ids))
            predictions = []
            for order, index in enumerate(rng.permutation(3)):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                result = runtime.infer(images[view][row:row + 1], METHODS[index])
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - started) / 1e6
                timings[index, local, view, row] = ms
                predictions.append(result['prediction'])
                rows.append({'method': METHODS[index], 'block': block, 'batch': 1, 'view': view,
                    'original_image_id': int(ids[row]), 'order': order, 'milliseconds': ms,
                    'prediction': int(result['prediction'][0]), 'accepted': bool(result['accepted'][0]),
                    'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20})
                rows[-1]['shared_resident_mib'] = resident_mib
                rows[-1]['incremental_peak_mib'] = max(0., rows[-1]['peak_allocated_mib'] - resident_mib)
            for prediction in predictions[1:]:
                np.testing.assert_array_equal(predictions[0], prediction)
        for view in range(2):
            membership = rng.permutation(len(ids))
            for iteration in range(20):
                chosen = membership[np.arange(iteration * 128, (iteration + 1) * 128) % len(ids)]
                batches.append({'block': block, 'view': view, 'iteration': iteration, 'ids': ids[chosen].tolist()})
                predictions = []
                for order, index in enumerate(rng.permutation(3)):
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    started = time.perf_counter_ns()
                    result = runtime.infer(images[view][chosen], METHODS[index])
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - started) / 1e6
                    predictions.append(result['prediction'])
                    rows.append({'method': METHODS[index], 'block': block, 'batch': 128, 'view': view,
                        'original_image_id': None, 'order': order, 'milliseconds': ms,
                        'prediction': None, 'accepted': int(result['accepted'].sum()),
                        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20})
                    rows[-1]['shared_resident_mib'] = resident_mib
                    rows[-1]['incremental_peak_mib'] = max(0., rows[-1]['peak_allocated_mib'] - resident_mib)
                for prediction in predictions[1:]:
                    np.testing.assert_array_equal(predictions[0], prediction)
        print(json.dumps({'timing_pool': dataset, 'block': block}), flush=True)
    verify_frozen(runtime, states)
    write_csv(folder / 'timing-raw.csv', rows)
    write_json(folder / 'batch-membership.json', batches)
    np.savez_compressed(folder / 'paired-timing.npz', values=timings, ids=ids, targets=targets, methods=np.array(METHODS))
    write_json(folder / 'environment.json', {'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(),
        'source_sha256': file_sha256(source), 'process_start_block': start_block,
        'primary': primary, 'candidate_complete_forwards': 2,
        'boundary': 'resident CPU image -> preprocess/transfer/all classifier forwards/score -> CPU answer and acceptance',
        'decoder_and_queue_included': False, 'worker_sha256': file_sha256(Path(__file__)), 'process_id': os.getpid()})


def benchmark(output):
    from scripts.run_independent_confirmation_round12 import ROOT, ensure_next, seal_stage, RunTrajectory
    from scripts.benchmark_independent_model_round11 import timing_summary
    ensure_next(output, 'benchmark')
    (output / 'benchmark').mkdir()
    RunTrajectory(output).add('benchmark_started', quality_audit_sha256=file_sha256(output / 'quality-audit.json'))
    pools = {}
    for pool in ('dev', 'historical'):
        rows = []
        for start in (0, 5):
            command = [sys.executable, '-X', 'utf8', '-m', 'scripts.benchmark_independent_confirmation_round12',
                       '--output', str(output), '--dataset', pool, '--start-block', str(start)]
            log = output / 'benchmark' / f'{pool}-blocks{start}.log'
            started_at = datetime.now().astimezone().isoformat()
            with log.open('w', encoding='utf-8') as handle:
                with subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                    exit_code = process.wait()
                    process_id = process.pid
            write_json(log.with_suffix('.command.json'), {'argv': command, 'cwd': str(ROOT),
                       'exit_code': exit_code, 'log_sha256': file_sha256(log), 'process_id': process_id,
                       'started_at': started_at, 'ended_at': datetime.now().astimezone().isoformat()})
            if exit_code:
                raise RuntimeError('Timing worker failed; actual command output is retained.')
            with (output / f'benchmark/{pool}-blocks{start}-{start+4}/timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                rows.extend(csv.DictReader(handle))
        pools[pool] = timing_summary(rows)
        RunTrajectory(output).add('timing_pool_completed', pool=pool, calls=len(rows))
    result = {'measured': True, 'pass': True, 'pools': pools, 'processes_per_pool': 2, 'blocks_per_process': 5,
              'images_per_pool': 1024, 'performance_gate': None, 'paired_calls': 2 * 10 * (2048 + 40) * 3}
    write_json(output / 'benchmark/summary.json', result)
    seal_stage(output, 'benchmark')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dataset', choices=('dev', 'historical'), required=True)
    parser.add_argument('--start-block', type=int, choices=(0, 5), required=True)
    args = parser.parse_args()
    worker(args.output.absolute(), args.dataset, args.start_block)


if __name__ == '__main__':
    main()
