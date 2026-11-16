"""Bounded round-eight execution; old confirmation data is historical throughout."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch

from scripts.early_exit_round7_evaluation import image_views, restore_heads
from scripts.run_early_exit_round7 import ROOT, Runtime, setup, snapshot_sources
from scripts.run_reliability_round3 import assert_classifier_unchanged, augmented_pixels, hashes
from src.early_exit import FrozenEarlyExit
from src.early_exit_reliability import SEEDS, a_features, cutoff_at_90, output_features
from src.early_exit_runtime import METHODS, EarlyExitRuntime, FixedAScorer, cpu_margin, cpu_msp
from src.early_exit_timing import compare_timing, timing_intervals
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


DEVELOPMENT = ROOT/'outputs/early-exit-round7-development-20261116-005608-600403'
CONFIRMATION = ROOT/'outputs/early-exit-round7-confirmation-20261116-010057-111908'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def environment():
    result = {'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(), 'backbone_dtype': 'float32',
              'score_dtype': 'float64', 'tf32': False, 'threads': torch.get_num_threads()}
    for key, command in [('gpu_telemetry', ['nvidia-smi', '--query-gpu=name,driver_version,power.draw,temperature.gpu,clocks.sm',
                                          '--format=csv,noheader']), ('power_mode', ['powercfg', '/getactivescheme'])]:
        try:
            result[key] = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            result[key] = {'unavailable': str(error)}
    return result


class ReferenceRuntime:
    """Use the archived algorithm for full paths and direct original A-LR fallback."""

    def __init__(self, teacher, routes, prototypes, bundle, cutoffs):
        self.runtime = Runtime(teacher, prototypes, bundle)
        self.mapping = {'F-MSP': 'MSP', 'F-Margin': 'Margin', 'F-A': 'A-LR-original'}
        for name in METHODS:
            for seed in SEEDS:
                cutoff = cutoffs.get(f'{name}:{seed}', cutoffs.get(name, np.inf))
                if name.startswith('F-'):
                    self.runtime.cutoffs[self.mapping[name]] = cutoff
                else:
                    for mode in ('normal', 'all', 'closed'):
                        key = f'{name}:{seed}:{mode}'
                        self.runtime.routes[key] = {'model': routes[seed], 'family': 'MSP',
                            'threshold': .975 if mode == 'normal' else 0 if mode == 'all' else None,
                            'final': 'Margin' if name == 'E-Margin' else 'A-LR-original'}
                        self.runtime.cutoffs[key] = cutoff

    def infer(self, name, images, seed=42, mode='normal'):
        return self.runtime.infer(self.mapping[name] if name.startswith('F-') else f'{name}:{seed}:{mode}', images)


def context(output=None):
    teacher, state, dataset, splits, records, bundle, prototypes, sources = setup()
    protocol = read_json(DEVELOPMENT/'frozen-protocol.json')
    training = Path(protocol['training'])
    heads = restore_heads(training, teacher)
    routes = {seed: FrozenEarlyExit(teacher, heads[f'layer3-seed{seed}']).eval() for seed in SEEDS}
    scorer = FixedAScorer(bundle, prototypes, 'cuda')
    cutoffs = {new: protocol['baseline_cutoffs'][old] for new, old in
               [('F-MSP', 'MSP'), ('F-Margin', 'Margin'), ('F-A', 'A-LR-original')]}
    for seed in SEEDS:
        cutoffs[f'E-Margin:{seed}'] = protocol['cutoffs'][str(seed)]
    if output is None:
        policy = arrays(DEVELOPMENT/'policy-clean-diagnostic.npz')
        final_scores = scorer.cpu(policy['final_logits'], policy['pooled'])
        for seed in SEEDS:
            early = cpu_msp(policy[f'layer3-seed{seed}']) >= .975
            cutoffs[f'E-A:{seed}'] = cutoff_at_90(early, final_scores)
    else:
        cutoffs = read_json(output/'cutoffs.json')
    tuple_cutoffs = {(key.split(':')[0], int(key.split(':')[1])) if ':' in key else key: value
                     for key, value in cutoffs.items()}
    runtimes = {'reference': ReferenceRuntime(teacher, routes, prototypes, bundle, cutoffs),
                **{v: EarlyExitRuntime(teacher, routes, scorer, v, tuple_cutoffs) for v in ('v1', 'v2')}}
    sources += [DEVELOPMENT/'manifest.json', DEVELOPMENT/'frozen-protocol.json', DEVELOPMENT/'split-ids.npz',
                DEVELOPMENT/'policy-clean-diagnostic.npz', training/'manifest.json',
                *[training/f'layer3-seed{seed}.pt' for seed in SEEDS],
                ROOT/'docs/experiments/round8-cost-first-plan.md', ROOT/'src/early_exit_runtime.py',
                ROOT/'src/early_exit_timing.py', Path(__file__),
                *[ROOT/path for path in ('scripts/early_exit_round7_evaluation.py',
                    'scripts/run_reliability_round3.py', 'scripts/train_confidnet.py',
                    'src/reliability_features.py', 'src/augmentation.py', 'src/experiment_utils.py')]]
    return teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources


def stratified_rows(targets, seed):
    _, chosen = train_test_split(np.arange(len(targets)), test_size=1024, stratify=targets, random_state=seed)
    return np.sort(chosen)


def prepare():
    output = ROOT/'outputs'/f'early-exit-round8-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(exist_ok=False)
    trajectory = Trajectory(output)
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context()
    write_json(output/'cutoffs.json', cutoffs)
    partitions = arrays(DEVELOPMENT/'split-ids.npz')
    ids = np.sort(records['original_image_id'])
    views = image_views(dataset, ids)
    np.savez(output/'reliability-inputs.npz', ids=ids, targets=np.asarray(dataset.targets)[ids],
             clean=views[0].numpy(), augmented=views[1].numpy())
    dev_ids = np.sort(np.concatenate([partitions['fit'], partitions['policy']]))
    selected = stratified_rows(np.asarray(dataset.targets)[dev_ids], 20261129)
    chosen = dev_ids[selected]
    positions = np.searchsorted(ids, chosen)
    np.savez(output/'dev-inputs.npz', ids=chosen, targets=np.asarray(dataset.targets)[chosen],
             clean=views[0][positions].numpy(), augmented=views[1][positions].numpy())
    path = ROOT/'data/cifar10.2/cifar102_train.npz'
    saved = arrays(path)
    rows = stratified_rows(saved['labels'], 20261130)
    hist_ids = 300000+rows
    historical_views = [torch.from_numpy(saved['images'][rows].transpose(0, 3, 1, 2).copy()),
                        augmented_pixels(saved['images'][rows], hist_ids, 20261125)]
    np.savez(output/'historical-inputs.npz', ids=hist_ids, targets=saved['labels'][rows],
             clean=historical_views[0].numpy(), augmented=historical_views[1].numpy())
    sources += [path, CONFIRMATION/'manifest.json']
    source_hashes = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output/'input-sources.json', source_hashes)
    write_json(output/'environment.json', environment())
    write_json(output/'config.json', {'phase': 'round8', 'input_sha256': source_hashes,
        'primary_seed': 42, 'seeds': list(SEEDS), 'exit_threshold': .975, 'new_training': False,
        'datasets': {'dev': {'ids_seed': 20261129, 'augmentation_seed': 20261114},
                     'historical': {'ids_seed': 20261130, 'augmentation_seed': 20261125,
                                    'already_used_confirmation': True}},
        'blocks': 10, 'fresh_processes_per_dataset': 2, 'latency_bootstrap_draws': 10000,
        'latency_bootstrap_seed': 20261131, 'quality_bootstrap_draws': 2000,
        'quality_bootstrap_seed': 20261127, 'not_independent_quality_confirmation': True})
    trajectory.add('prepared', dev_originals=1024, historical_originals=1024,
                   new_lr_fits=0, new_heads=0, new_gate_thresholds=0)
    assert_classifier_unchanged(teacher, state)
    print(str(output), flush=True)
    return output


def collect_method(runtime, name, images, seed=42):
    parts = [runtime.infer(name, images[start:start+128], seed) for start in range(0, len(images), 128)]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def accepted90(result, ids):
    protected = np.flatnonzero(result['early'])
    if len(protected) > .9*len(ids):
        return None
    survivors = np.flatnonzero(~result['early'])
    order = np.lexsort((ids[survivors], result['final_score'][survivors]))
    selected = survivors[order[:int(np.ceil(.9*len(ids)))-len(protected)]]
    mask = result['early'].copy()
    mask[selected] = True
    return mask


def equivalence(output):
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context(output)
    data = arrays(output/'reliability-inputs.npz')
    results = {}
    for view in ('clean', 'augmented'):
        images = torch.from_numpy(data[view])
        for name in METHODS:
            for seed in (SEEDS if name.startswith('E-') else (42,)):
                label = f'{name}-seed{seed}' if name.startswith('E-') else name
                baseline = collect_method(runtimes['reference'], name, images, seed)
                folder = output/'equivalence'/label
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder/f'{view}-reference.npz', ids=data['ids'], targets=data['targets'], **baseline)
                for version in ('v1', 'v2'):
                    actual = collect_method(runtimes[version], name, images, seed)
                    np.savez_compressed(folder/f'{view}-{version}.npz', ids=data['ids'], targets=data['targets'], **actual)
                    differences = {key: int((actual[key] != baseline[key]).sum())
                                   for key in ('prediction', 'early', 'accepted', 'exit')}
                    a, b = accepted90(actual, data['ids']), accepted90(baseline, data['ids'])
                    differences['accepted90'] = int((a != b).sum()) if a is not None and b is not None else int(a is not b)
                    logit_error = float(np.max(np.abs(actual['logits']-baseline['logits'])))
                    score_mask = ~baseline['early']
                    score_error = float(np.max(np.abs(actual['final_score'][score_mask]-baseline['final_score'][score_mask])))
                    results[f'{view}/{label}/{version}'] = {**differences, 'logits_max_abs': logit_error,
                        'online_score_max_abs': score_error, 'passed': not any(differences.values()) and logit_error <= 1e-5}
        print(json.dumps({'equivalence_view': view, 'checks': len(results)}), flush=True)
    z, h = records['logits'], records['pooled_features']
    from scripts.run_early_exit_round7 import original_a_probability
    original = 1-original_a_probability(runtimes['reference'].runtime.original_bundle,
                                       a_features(z, h, scorer.prototypes))
    fixed = scorer.cpu(z, h)
    tensor = scorer.tensor(torch.from_numpy(z).cuda(), torch.from_numpy(h).cuda()).cpu().numpy()
    fixed_score_checks = {'v1_max_abs': float(np.max(np.abs(original-fixed))),
                          'v2_max_abs': float(np.max(np.abs(original-tensor)))}
    assert max(fixed_score_checks.values()) <= 1e-8
    passed = {v: all(r['passed'] for key, r in results.items() if key.endswith('/'+v)) for v in ('v1', 'v2')}
    write_json(output/'equivalence.json', {'checks': results, 'fixed_logits_scores': fixed_score_checks,
                                         'valid_versions': passed, 'images_per_view': len(data['ids'])})
    assert_classifier_unchanged(teacher, state)
    if not any(passed.values()):
        raise RuntimeError('Both versions failed behavioral equivalence; inspect saved failures.')
    return passed


def benchmark(runtime_map, versions, data, output, blocks=3, request_originals=128,
              start_block=0, seed=42, diagnostics=False):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    environment_before = environment()
    ids, targets = data['ids'][:request_originals], data['targets'][:request_originals]
    images = [torch.from_numpy(data[v][:request_originals]) for v in ('clean', 'augmented')]
    labels = list(METHODS)+(['closed', 'all'] if diagnostics else [])
    timing = np.zeros((len(labels), blocks, 2, request_originals), dtype=np.float64)
    early_counts = np.zeros_like(timing, dtype=np.int16)
    rows, batches, batch_rows = [], [], []
    for local_block in range(blocks):
        block = start_block+local_block
        rng = np.random.default_rng(20261132+block)
        for label in labels:
            name = 'E-Margin' if label in ('closed', 'all') else label
            mode = label if label in ('closed', 'all') else 'normal'
            runtime = runtime_map[versions[name]]
            for i in range(50):
                runtime.infer(name, images[i % 2][i % len(ids):i % len(ids)+1], seed, mode)
            for i in range(10):
                runtime.infer(name, images[i % 2][:128], seed, mode)
        torch.cuda.synchronize()
        for case in rng.permutation(2*len(ids)):
            view, row = divmod(int(case), len(ids))
            sample = images[view][row:row+1]
            for order, index in enumerate(rng.permutation(len(labels))):
                label = labels[index]
                name = 'E-Margin' if label in ('closed', 'all') else label
                mode = label if label in ('closed', 'all') else 'normal'
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = runtime_map[versions[name]].infer(name, sample, seed, mode)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns()-start)/1e6
                timing[index, local_block, view, row] = elapsed
                early_counts[index, local_block, view, row] = int(result['early'].sum())
                rows.append({'method': label, 'version': versions[name], 'seed': seed, 'batch': 1,
                    'block': block, 'view': view, 'original_image_id': int(ids[row]),
                    'case': int(case), 'method_order': order, 'milliseconds': elapsed,
                    'early_count': int(result['early'].sum()), 'prediction': int(result['prediction'][0]),
                    'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20})
        for view in (0, 1):
            membership = rng.permutation(len(ids))
            for iteration in range(20):
                chosen = membership[np.arange(iteration*128, (iteration+1)*128) % len(ids)]
                sample = images[view][chosen]
                batches.append({'block': block, 'view': view, 'iteration': iteration,
                                'ids': ids[chosen].tolist()})
                for order, index in enumerate(rng.permutation(len(labels))):
                    label = labels[index]
                    name = 'E-Margin' if label in ('closed', 'all') else label
                    mode = label if label in ('closed', 'all') else 'normal'
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    result = runtime_map[versions[name]].infer(name, sample, seed, mode)
                    torch.cuda.synchronize()
                    batch_rows.append({'method': label, 'version': versions[name], 'seed': seed, 'batch': 128,
                        'block': block, 'view': view, 'iteration': iteration, 'method_order': order,
                        'milliseconds': (time.perf_counter_ns()-start)/1e6,
                        'early_count': int(result['early'].sum()),
                        'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20})
        trajectory.add('timing_block', block=block, originals=len(ids), methods=labels)
        print(json.dumps({'timing_block': block, 'output': str(output)}), flush=True)
    np.savez_compressed(output/'paired-timing.npz', values=timing, early=early_counts, ids=ids,
                        targets=targets, methods=np.array(labels), blocks=np.arange(start_block, start_block+blocks))
    all_rows = rows+batch_rows
    fields = list(dict.fromkeys(key for row in all_rows for key in row))
    write_csv(output/'timing-raw.csv', [{key: row.get(key) for key in fields} for row in all_rows])
    write_json(output/'batch-membership.json', batches)
    summary = {'methods': {}, 'environment_before': environment_before, 'environment_after': environment()}
    for i, label in enumerate(labels):
        summary['methods'][label] = {}
        for batch, values in [(1, timing[i].reshape(-1)), (128, np.array([r['milliseconds'] for r in batch_rows if r['method'] == label]))]:
            summary['methods'][label][str(batch)] = {'mean_ms': float(values.mean()), 'p50_ms': float(np.median(values)),
                'p95_ms': float(np.quantile(values, .95)), 'images_per_second': float(batch*1000/values.mean()), 'samples': len(values)}
    finalize(output, summary, trajectory)
    return summary


def profile(output):
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context(output)
    data = arrays(output/'dev-inputs.npz')
    runtime = runtimes['reference']
    folder = output/'profile'
    folder.mkdir(exist_ok=False)
    micro = []
    for batch in (1, 128):
        images = torch.from_numpy(data['clean'][:batch])
        x = (images.float()/255*2-1).cuda()
        with torch.inference_mode():
            features = routes[42].prefix(x)
            z = routes[42].head(features)
            final, pooled = routes[42].suffix(features)
        for label, fn in [('prefix', lambda: routes[42].prefix(x)), ('head', lambda: routes[42].head(features)),
                          ('suffix', lambda: routes[42].suffix(features))]:
            samples = []
            with torch.inference_mode():
                for _ in range(10): fn()
                for _ in range(50):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); fn(); b.record(); b.synchronize()
                    samples.append(a.elapsed_time(b))
            micro.append({'stage': label, 'batch': batch, 'clock': 'cuda-event',
                          'mean_ms': float(np.mean(samples)), 'p95_ms': float(np.quantile(samples, .95)), 'raw_ms': samples})
        for label, fn in [('cpu_preprocess', lambda: images.float()/255*2-1),
                          ('cpu_gate', lambda: output_features(z.cpu().numpy())[:, 0]),
                          ('cpu_margin_generic', lambda: -output_features(final.cpu().numpy())[:, 2]),
                          ('cpu_A', lambda: runtime.runtime.final_score('A-LR-original', final.cpu().numpy(), pooled.cpu().numpy(), None))]:
            samples = []
            for _ in range(50):
                start = time.perf_counter_ns(); fn(); samples.append((time.perf_counter_ns()-start)/1e6)
            micro.append({'stage': label, 'batch': batch, 'clock': 'cpu-wall-includes-required-copy',
                          'mean_ms': float(np.mean(samples)), 'raw_ms': samples})
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as profiler:
        for name in METHODS:
            for batch in (1, 128):
                with torch.profiler.record_function(f'reference.{name}.batch{batch}'):
                    runtime.infer(name, torch.from_numpy(data['clean'][:batch]))
                    torch.cuda.synchronize()
    profiler.export_chrome_trace(str(folder/'reference-trace.json'))
    events = [{'name': e.key, 'calls': e.count, 'cpu_total_us': e.cpu_time_total,
               'cpu_self_us': e.self_cpu_time_total, 'device_total_us': e.device_time_total,
               'device_self_us': e.self_device_time_total} for e in profiler.key_averages()]
    write_json(folder/'events.json', events)
    write_json(folder/'stage-microbenchmarks.json', micro)
    summary = benchmark(runtimes, {m: 'reference' for m in METHODS}, data, folder/'baseline', diagnostics=True)
    write_json(folder/'summary.json', {'microbenchmarks_are_not_additive_end_to_end': True,
                                     'baseline': summary, 'profiler_events': len(events)})
    assert_classifier_unchanged(teacher, state)


def develop(output):
    valid = equivalence(output)
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context(output)
    data = arrays(output/'dev-inputs.npz')
    summaries = {'reference': read_json(output/'profile'/'baseline'/'summary.json')}
    for version in ('v1', 'v2'):
        if valid[version]:
            summaries[version] = benchmark(runtimes, {m: version for m in METHODS}, data, output/f'development-{version}')
    versions = {name: min(summaries, key=lambda v: summaries[v]['methods'][name]['1']['mean_ms']) for name in METHODS}
    frozen_inputs = sources+[output/f'{name}-inputs.npz' for name in ('dev', 'historical', 'reliability')]+[output/'cutoffs.json']
    snapshot_sources(output/'frozen', sources)
    write_json(output/'frozen-implementation.json', {'versions': versions, 'valid_versions': valid,
        'criterion': 'minimum development batch1 mean including reference and at most two equivalent versions',
        'gate_threshold': .975, 'cutoffs_sha256': file_sha256(output/'cutoffs.json'),
        'source_sha256': hashes([ROOT/'src/early_exit_runtime.py', ROOT/'src/early_exit_timing.py', Path(__file__)]),
        'frozen_input_sha256': hashes(frozen_inputs),
        'historical_performance_opened': False, 'primary_seed': 42})
    assert_classifier_unchanged(teacher, state)
    print(json.dumps({'frozen_versions': versions}), flush=True)


def worker(output, dataset_name, start_block, blocks, seed):
    frozen = read_json(output/'frozen-implementation.json')
    for path, digest in frozen['frozen_input_sha256'].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f'Frozen input changed before timing: {path}')
    if file_sha256(output/'cutoffs.json') != frozen['cutoffs_sha256']:
        raise ValueError('Frozen cutoffs changed before timing.')
    teacher, state, dataset, splits, records, routes, scorer, runtimes, cutoffs, sources = context(output)
    data = arrays(output/f'{dataset_name}-inputs.npz')
    if dataset_name == 'historical':
        for name, version in frozen['versions'].items():
            actual = collect_method(runtimes[version], name, torch.from_numpy(data['clean']), seed)
            baseline = collect_method(runtimes['reference'], name, torch.from_numpy(data['clean']), seed)
            for key in ('prediction', 'early', 'accepted', 'exit'):
                np.testing.assert_array_equal(actual[key], baseline[key])
            np.testing.assert_array_equal(accepted90(actual, data['ids']), accepted90(baseline, data['ids']))
            # Recheck both views, including threshold and tail boundary inputs.
            actual = collect_method(runtimes[version], name, torch.from_numpy(data['augmented']), seed)
            baseline = collect_method(runtimes['reference'], name, torch.from_numpy(data['augmented']), seed)
            for key in ('prediction', 'early', 'accepted', 'exit'):
                np.testing.assert_array_equal(actual[key], baseline[key])
            np.testing.assert_array_equal(accepted90(actual, data['ids']), accepted90(baseline, data['ids']))
    folder = output/'timing'/f'{dataset_name}-seed{seed}-blocks{start_block}-{start_block+blocks-1}'
    benchmark(runtimes, frozen['versions'], data, folder, blocks, 1024, start_block, seed)
    assert_classifier_unchanged(teacher, state)


def aggregate(output, dataset_name, seed):
    folders = [output/'timing'/f'{dataset_name}-seed{seed}-blocks{start}-{start+4}' for start in (0, 5)]
    parts = [arrays(folder/'paired-timing.npz') for folder in folders]
    for a in parts[1:]:
        for key in ('ids', 'targets', 'methods'):
            np.testing.assert_array_equal(a[key], parts[0][key])
    values = np.concatenate([p['values'] for p in parts], axis=1)
    means, tails = timing_intervals(values, parts[0]['targets'])
    comparisons = compare_timing(values, means, tails, list(METHODS))
    folder = output/'timing'/f'{dataset_name}-seed{seed}-aggregate'
    folder.mkdir(exist_ok=False)
    np.savez_compressed(folder/'bootstrap.npz', means=means, p95=tails)
    np.savez_compressed(folder/'paired-timing.npz', values=values,
                        early=np.concatenate([p['early'] for p in parts], axis=1),
                        methods=parts[0]['methods'], ids=parts[0]['ids'], targets=parts[0]['targets'])
    from csv import DictReader
    summaries = {}
    for i, method in enumerate(METHODS):
        summaries[method] = {'per_view': {}, 'per_block_mean_ms': values[i].mean(axis=(1, 2)).tolist(),
                             'mean_ms': float(values[i].mean()), 'p50_ms': float(np.median(values[i])),
                             'p95_ms': float(np.quantile(values[i], .95))}
        for view, key in enumerate(('clean', 'augmented')):
            summaries[method]['per_view'][key] = {'mean_ms': float(values[i, :, view].mean()),
                'p50_ms': float(np.median(values[i, :, view])), 'p95_ms': float(np.quantile(values[i, :, view], .95))}
        batch_values = []
        for source in folders:
            with (source/'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                batch_values += [float(r['milliseconds']) for r in DictReader(handle) if r['method'] == method and r['batch'] == '128']
        summaries[method]['batch128_ips'] = float(128000/np.mean(batch_values))
    write_json(folder/'summary.json', {'dataset': dataset_name, 'seed': seed, 'methods': summaries,
        'comparisons': comparisons, 'draws': 10000, 'bootstrap_seed': 20261131,
        'hardware_uncertainty_only': True, 'new_quality_confirmation': False})
    return comparisons


def measure(output):
    decisions = {}
    for seed in SEEDS:
        comparisons = []
        for dataset_name in ('dev', 'historical'):
            for start in (0, 5):
                command = [sys.executable, '-m', 'scripts.run_early_exit_round8', '--phase', 'worker',
                           '--source', str(output), '--dataset', dataset_name, '--start-block', str(start), '--seed', str(seed)]
                log = output/f'worker-{dataset_name}-seed{seed}-blocks{start}.log'
                print(json.dumps({'launch': log.name}), flush=True)
                with log.open('w', encoding='utf-8') as handle:
                    subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            comparisons.append(aggregate(output, dataset_name, seed))
        write_json(output/f'cost-decision-seed{seed}.json', {m: all(c[m]['cost_pass'] for c in comparisons) for m in ('E-Margin', 'E-A')})
        decisions[str(seed)] = read_json(output/f'cost-decision-seed{seed}.json')
        if seed == 42 and not any(read_json(output/'cost-decision-seed42.json').values()):
            print(json.dumps({'cost_stop': True, 'reason': 'primary seed failed both-dataset continuation rule'}), flush=True)
            break
    overall = {name: bool(decisions['42'][name] and sum(d[name] for d in decisions.values()) >= 2)
               for name in ('E-Margin', 'E-A')}
    write_json(output/'cost-overall.json', {'per_seed': decisions, 'candidate_pass': overall,
        'cost_pass': any(overall.values()), 'unmeasured_seeds': [s for s in SEEDS if str(s) not in decisions],
        'at_least_one_other_seed_required': True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['prepare', 'profile', 'develop', 'worker', 'measure'], required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--dataset', choices=['dev', 'historical'], default='dev')
    parser.add_argument('--start-block', type=int, default=0)
    parser.add_argument('--blocks', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.phase == 'prepare':
            prepare()
            return
        if args.source is None:
            parser.error('--source is required after prepare')
        output = args.source.resolve()
        try:
            if args.phase == 'worker':
                worker(output, args.dataset, args.start_block, args.blocks, args.seed)
            else:
                globals()[args.phase](output)
        except Exception as error:
            with (output/'failures.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'phase': args.phase, 'time': datetime.now().astimezone().isoformat(),
                                         'exception': repr(error)})+'\n')
            raise


if __name__ == '__main__':
    main()
