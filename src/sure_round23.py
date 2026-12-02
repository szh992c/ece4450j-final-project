"""Frozen new-corruption generalization and cost checks for SURE variants."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from torchvision.datasets import CIFAR10

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .evaluate_baselines import file_sha256, write_csv, write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .final_data import validate_labels
from .rm_evaluation import calibration_ece
from .round14_data import array_digest, read_json
from .round14_execution import gpu_settings, inference_precision
from .round14_pipeline import source_rows
from .round15_execution import ROOT, SOURCES as FROZEN_SOURCES, WakeGuard, bindings, verify_bindings
from .round19_evaluation import ROUND18, classify, predict
from .round19_statistics import accepted_overlap
from .sure_training import build_sure


SEEDS = (142, 242)
METHODS = ('sure', 'ce', 'pair', 'pair_asymmetric')
KINDS = ('impulse_noise', 'snow', 'contrast', 'pixelate')
SEVERITIES = (1, 3, 5)
CONDITIONS = ('clean', *(f'{kind}-{severity}' for kind in KINDS for severity in SEVERITIES))
SHIFTED = CONDITIONS[1:]
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261203
ROUND22 = ROOT / 'outputs/experiments/round22/runs/pilot-20261202-v2/training'
ROUND17 = ROOT / 'outputs/experiments/round17/runs/experiment-20261129/pilot/training'
EXTENSION_DIR = ROOT / 'data/cifar10-c-extension'
SOURCE_PATHS = (
    'scripts/run_sure_round23.py', 'src/sure_round23.py', 'scripts/download_cifar10c.py',
    'src/round19_evaluation.py', 'src/round19_statistics.py', 'src/final_data.py',
    'src/rm_evaluation.py', 'src/cross_layer_reliability.py', 'src/deep_ensemble.py',
    'src/sure_training.py', 'src/models.py', 'src/round14_data.py', 'src/round14_pipeline.py',
    'src/round14_execution.py', 'src/round15_execution.py', 'src/experiment_utils.py',
    'src/evaluate_baselines.py', 'src/cinic_confirmation.py',
)


def checkpoint_paths():
    folders = {}
    for seed in SEEDS:
        folders.update({
            ('sure', seed): ROUND22 / 'sure' / f'seed-{seed}',
            ('ce', seed): ROUND17 / 'ce' / f'seed-{seed}',
            ('pair', seed): ROUND22 / 'pair' / f'seed-{seed}',
            ('pair_asymmetric', seed): ROUND22 / 'pair_asymmetric' / f'seed-{seed}',
        })
    return folders


def verify_training_provenance():
    folders = checkpoint_paths()
    provenance = {}
    for (method, seed), folder in folders.items():
        summary = verify_run(folder)
        config = read_json(folder / 'config.json')
        if (summary['variant'] != method or summary['seed'] != seed or summary['epochs'] != 60
                or digest(folder / 'best.pt') != summary['checkpoint_sha256']):
            raise ValueError(f'Incomplete or mismatched checkpoint: {method}/{seed}')
        expected = ('split_sha256', 'subset_seed', 'train_samples', 'validation_samples',
                    'train_ids_sha256', 'validation_ids_sha256', 'train_groups_sha256',
                    'initial_state_sha256')
        provenance[method, seed] = {
            'directory': folder.relative_to(ROOT).as_posix(),
            'summary_sha256': digest(folder / 'summary.json'),
            'checkpoint_sha256': summary['checkpoint_sha256'],
            'selected_epoch': summary['selected_epoch'], 'selected_model': summary['selected_model'],
            'training_seconds': summary['training_seconds'],
            'peak_cuda_allocated_bytes': summary['peak_cuda_allocated_bytes'],
            'recipe': {key: config['recipe'][key] for key in
                       ('epochs', 'batch_size', 'mixup_weight', 'crl_weight', 'sam_rho')},
            **{key: config[key] for key in expected},
        }
    for seed in SEEDS:
        reference = provenance['sure', seed]
        for method in METHODS[1:]:
            row = provenance[method, seed]
            for field in ('split_sha256', 'subset_seed', 'train_samples', 'validation_samples',
                          'train_ids_sha256', 'validation_ids_sha256', 'train_groups_sha256',
                          'initial_state_sha256', 'recipe'):
                if row[field] != reference[field]:
                    raise ValueError(f'Training provenance differs for {method}/{seed}: {field}')
    return provenance


def verify_extension_sources():
    source_path = EXTENSION_DIR / 'source.json'
    metadata = read_json(source_path)
    required = {f'{kind}-{severity}.npy' for kind in KINDS for severity in SEVERITIES} | {'labels.npy'}
    recorded_kinds = tuple(value for value in metadata.get('corruptions', ()) if value != 'labels')
    if (metadata.get('mode') != 'official_archive_ranges' or recorded_kinds != KINDS
            or metadata.get('severity_slices') != list(SEVERITIES)
            or metadata.get('http_content_ranges_verified') is not True
            or set(metadata['extracted']) != required):
        raise ValueError('Extension corruption manifest is incomplete or unverified.')
    hashes = {str(source_path.resolve()): file_sha256(source_path)}
    for name in sorted(required):
        path, expected = EXTENSION_DIR / name, metadata['extracted'][name]
        if path.stat().st_size != expected['bytes'] or file_sha256(path) != expected['sha256']:
            raise ValueError(f'Extension corruption integrity mismatch: {name}')
        hashes[str(path.resolve())] = expected['sha256']
    return hashes


def extension_condition(kind, severity, targets, rows):
    pixels = np.load(EXTENSION_DIR / f'{kind}-{severity}.npy', mmap_mode='r', allow_pickle=False)
    if pixels.shape != (10000, 32, 32, 3) or pixels.dtype != np.uint8:
        raise ValueError(f'Unexpected extension array: {kind}-{severity}')
    values = np.ascontiguousarray(pixels[rows].transpose(0, 3, 1, 2))
    return values


def evaluation_inputs():
    pixels, test_ids, targets, test_groups = source_rows(FROZEN_SOURCES, 'cifar-clean')
    original = CIFAR10(ROOT / 'data', train=False, download=False)
    np.testing.assert_array_equal(pixels, original.data)
    np.testing.assert_array_equal(targets, original.targets)
    verify_run(ROUND18)
    sample = read_json(ROUND18 / 'sample-ids.json')
    rows = np.asarray(sample['test_cifar_rows'], dtype=np.int64)
    for name, values in (('ids', test_ids), ('targets', targets), ('groups', test_groups)):
        np.testing.assert_array_equal(sample['clean'][name], values[rows])
    if len(rows) != 2000 or len(np.unique(rows)) != 2000 or np.bincount(
            targets[rows], minlength=10).tolist() != [200] * 10:
        raise ValueError('Expected the sealed class-balanced 2,000-image sample.')
    labels = np.load(EXTENSION_DIR / 'labels.npy', allow_pickle=False)
    validate_labels(labels, targets)
    common = test_ids[rows], targets[rows], test_groups[rows]
    clean = np.ascontiguousarray(pixels[rows].transpose(0, 3, 1, 2))
    inputs = {'clean': (clean, *common)}
    for kind in KINDS:
        for severity in SEVERITIES:
            inputs[f'{kind}-{severity}'] = extension_condition(kind, severity, targets, rows), *common
    return inputs, rows


def evaluate_checkpoints(output, provenance, inputs, trajectory):
    gpu_settings()
    records = {}
    for seed in SEEDS:
        for method in METHODS:
            path = ROOT / provenance[method, seed]['directory'] / 'best.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            model = build_sure().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            folder = output / f'seed-{seed}' / method
            folder.mkdir(parents=True)
            for condition, (pixels, ids, labels, groups) in inputs.items():
                logits, _ = predict(model, pixels, False)
                stats, decisions = classify(ids, labels, logits)
                arrays = {'ids': ids, 'targets': labels, 'groups': groups, 'logits': logits,
                          'prediction': decisions['prediction'], 'msp': decisions['msp'],
                          'errors': decisions['errors'], 'scores': decisions['scores'],
                          'accepted': decisions['accepted'], 'curve': decisions['curve']}
                for key in ('scores', 'accepted', 'curve'):
                    arrays[f'{method}_{key}'] = decisions[key]
                destination = folder / f'{condition}.npz'
                np.savez_compressed(destination, **arrays)
                with np.load(destination, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['logits'].argmax(1), saved['prediction'])
                    np.testing.assert_array_equal(saved['prediction'] != saved['targets'], saved['errors'])
                    np.testing.assert_array_equal(saved['scores'], 1 - saved['msp'])
                    keys = tie_keys(ids)
                    order = sorted(range(len(ids)), key=lambda index: (saved['scores'][index], keys[index]))
                    keep = int(np.ceil(.9 * len(ids)))
                    accepted = np.zeros(len(ids), dtype=bool)
                    accepted[order[:keep]] = True
                    np.testing.assert_array_equal(accepted, saved['accepted'])
                    assert stats['risk90'] == int(saved['errors'][accepted].sum()) / keep
                records[seed, condition, method] = stats, arrays
            print(f'Evaluated {method} seed {seed}', flush=True)
            del model
    return records


def bootstrap(records, output):
    first = records[SEEDS[0], CONDITIONS[0], METHODS[0]][1]
    ids, labels, groups = first['ids'], first['targets'], first['groups']
    unique, first_rows, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first_rows]
    if not np.array_equal(labels, group_labels[inverse]):
        raise ValueError('Bootstrap groups are not class-pure.')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((BOOTSTRAP_DRAWS + 1, len(unique)), dtype=np.int16)
    for label in np.unique(group_labels):
        rows = np.flatnonzero(group_labels == label)
        weights[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), BOOTSTRAP_DRAWS)
    keys = tie_keys(ids)
    estimates = np.empty((len(SHIFTED), len(METHODS), len(SEEDS), len(weights)), dtype=np.float64)
    for condition_index, condition in enumerate(SHIFTED):
        for method_index, method in enumerate(METHODS):
            seed_risks = []
            for seed in SEEDS:
                seed_index = SEEDS.index(seed)
                _, arrays = records[seed, condition, method]
                order = np.lexsort((keys, arrays['scores']))
                for begin in range(0, len(weights), 64):
                    counts = weights[begin:begin + 64][:, inverse].astype(np.int64)
                    errors, keep = accepted_overlap(counts, order, arrays['errors'])
                    estimates[condition_index, method_index, seed_index,
                              begin:begin + 64] = errors / keep
            seed_risks.append(estimates[condition_index, method_index].mean(axis=0))
    macro = estimates.mean(axis=(0, 2))
    np.savez_compressed(output / 'paired-risk-draws.npz', estimates=estimates, macro_risk=macro,
                        multiplicity=weights, group_ids=unique, group_labels=group_labels,
                        metrics=np.asarray(('risk90', 'seed_mean_risk90')), methods=METHODS,
                        conditions=SHIFTED, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS)
    intervals = {}
    for method in METHODS[1:]:
        left, right = METHODS.index(method), METHODS.index('sure')
        by_seed = estimates[:, left].mean(axis=0) - estimates[:, right].mean(axis=0)
        average = macro[left] - macro[right]
        intervals[f'{method} minus sure'] = {
            'risk90_by_seed': [{'delta': float(values[0]),
                                 'interval95': np.quantile(values[1:], [.025, .975]).tolist()}
                                for values in by_seed],
            'macro_risk90': {'delta': float(average[0]),
                             'interval95': np.quantile(average[1:], [.025, .975]).tolist()},
        }
    return intervals


def decision_gate(records, intervals, provenance):
    clean = {method: np.mean([records[seed, 'clean', method][0]['accuracy'] for seed in SEEDS])
             for method in METHODS}
    high = {}
    for method in METHODS:
        rows = [records[seed, condition, method][0] for seed in SEEDS for condition in SHIFTED]
        counts = [row['high_0.95'] for row in rows]
        high[method] = {'H': sum(row['H'] for row in counts), 'E': sum(row['E'] for row in counts)}
        high[method]['E/H'] = high[method]['E'] / high[method]['H'] if high[method]['H'] else None
    result = {'clean_accuracy': clean, 'high_confidence': high}
    for method in METHODS[1:]:
        risks = np.asarray([records[seed, condition, method][0]['risk90']
                            - records[seed, condition, 'sure'][0]['risk90']
                            for seed in SEEDS for condition in SHIFTED]).reshape(len(SEEDS), len(SHIFTED))
        seed_deltas = risks.mean(axis=1)
        interval = intervals[f'{method} minus sure']['macro_risk90']
        high_ok = high[method]['H'] > 0 and high[method]['E'] <= high['sure']['E'] and (
            high[method]['E/H'] is not None and high['sure']['E/H'] is not None
            and high[method]['E/H'] <= high['sure']['E/H'])
        conditions = {
            'risk_both_seeds': bool((seed_deltas <= 0).all()),
            'risk_mean_0_20pp': bool(seed_deltas.mean() <= -.002 + 1e-15),
            'risk_interval_below_zero': bool(interval['interval95'][1] < 0),
            'clean_accuracy': bool(clean[method] - clean['sure'] >= -.003 - 1e-15),
            'high_confidence': bool(high_ok),
        }
        result[method] = {'delta_by_seed': seed_deltas.tolist(), 'mean_delta': float(seed_deltas.mean()),
                          'conditions': conditions, 'pass': all(conditions.values())}
    return result


def paired_cases(records, method='pair'):
    counts, examples = {}, []
    for seed in SEEDS:
        for condition in SHIFTED:
            _, base = records[seed, condition, 'sure']
            _, candidate = records[seed, condition, method]
            baseline_high = base['errors'] & (base['msp'] >= .95)
            candidate_high = candidate['errors'] & (candidate['msp'] >= .95)
            accepted = candidate[f'{method}_accepted']
            masks = {
                'corrected': baseline_high & ~candidate['errors'],
                'confidence_lowered': baseline_high & candidate['errors'] & ~candidate_high,
                'rejected': baseline_high & candidate_high & ~accepted,
                'accepted': baseline_high & candidate_high & accepted,
                'new_high_error': ~baseline_high & candidate_high,
            }
            baseline_total = sum(int(masks[name].sum()) for name in
                                  ('corrected', 'confidence_lowered', 'rejected', 'accepted'))
            candidate_total = sum(int(masks[name].sum()) for name in
                                  ('rejected', 'accepted', 'new_high_error'))
            if baseline_total != int(baseline_high.sum()) or candidate_total != int(candidate_high.sum()):
                raise ValueError('Paired high-confidence cases do not reconcile.')
            for name, mask in masks.items():
                count = int(mask.sum())
                counts.setdefault(name, 0)
                counts[name] += count
                if count:
                    index = int(np.flatnonzero(mask)[0])
                    examples.append({'seed': seed, 'condition': condition, 'outcome': name,
                                     'id': int(base['ids'][index]), 'target': int(base['targets'][index]),
                                     'sure_class': int(base['prediction'][index]),
                                     'candidate_class': int(candidate['prediction'][index]),
                                     'sure_msp': float(base['msp'][index]),
                                     'candidate_msp': float(candidate['msp'][index]),
                                     'candidate_accepted': bool(accepted[index])})
    return counts, examples


def make_figures(output, records):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method in METHODS:
        curves = [records[seed, condition, method][1][f'{method}_curve']
                  for seed in SEEDS for condition in SHIFTED]
        curve = np.mean(curves, axis=0)
        axis.plot(np.arange(1, len(curve) + 1) / len(curve), curve, label=method)
    axis.axvline(.9, color='grey', linewidth=1)
    axis.set(title='New-corruption paired risk coverage', xlabel='Coverage',
             ylabel='Accepted error risk')
    axis.grid(alpha=.18)
    axis.legend(fontsize=8)
    figure.savefig(output / 'risk-coverage.png', dpi=160)

    figure = Figure(figsize=(7, 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method in METHODS:
        values = []
        for severity in SEVERITIES:
            conditions = tuple(f'{kind}-{severity}' for kind in KINDS)
            values.append(100 * np.mean([records[seed, condition, method][0]['risk90']
                                         for seed in SEEDS for condition in conditions]))
        axis.plot(SEVERITIES, values, marker='o', label=method)
    axis.set(title='Risk at 90% coverage by severity', xlabel='Severity',
             ylabel='Macro risk@90 (%)', xticks=SEVERITIES)
    axis.grid(alpha=.18)
    axis.legend(fontsize=8)
    figure.savefig(output / 'severity.png', dpi=160)


def timing_contract(model, pixels, device):
    values = np.asarray(pixels)
    if values.dtype != np.uint8 or values.shape[1:] != (3, 32, 32):
        raise ValueError('Timing contract requires CPU CHW uint8 pixels.')
    tensor = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    logits = model(((tensor.float() / 255.0) - .5) / .5)
    probabilities = torch.softmax(logits.float(), dim=1)
    confidence, prediction = probabilities.max(dim=1)
    return logits.float().cpu().numpy(), prediction.cpu().numpy(), confidence.cpu().numpy()


def timing_summary(records, originals, repeats):
    rows = np.asarray([row['rows'] for row in records], dtype=np.int64)
    sizes = np.asarray([row['batch_size'] for row in records], dtype=np.int64)
    seconds = np.asarray([row['seconds'] for row in records], dtype=np.float64)
    if not ((sizes == 1) | (sizes == 128)).all() or (seconds <= 0).any():
        raise ValueError('Invalid timing request.')
    batch1 = seconds[sizes == 1]
    throughput = sizes == 128
    if not len(batch1) or not throughput.any():
        raise ValueError('Missing timing requests.')
    return {
        'batch1_mean_ms': float(batch1.mean() * 1000),
        'batch1_p95_ms': float(np.percentile(batch1, 95) * 1000),
        'batch1_requests': int(len(batch1)),
        'batch128_throughput_images_per_second': float(rows[throughput].sum() / seconds[throughput].sum()),
        'batch128_requests': int(throughput.sum()),
    }


def paired_timing_interval(reference, candidate, original_count, repeats):
    if any(row['batch_size'] != 1 for row in reference + candidate):
        raise ValueError('Paired timing intervals require batch1 requests only.')
    keys = lambda row: (row['repeat'], row['begin'])
    if [keys(row) for row in sorted(candidate, key=keys)] != [keys(row) for row in sorted(reference, key=keys)]:
        raise ValueError('Paired timing requests are not aligned.')
    reference = sorted(reference, key=keys)
    candidate = sorted(candidate, key=keys)
    delta = np.asarray([row['seconds'] for row in candidate]) - np.asarray([row['seconds'] for row in reference])
    original_index = np.asarray([row['begin'] // 13 for row in candidate], dtype=np.int64)
    sums = np.bincount(original_index, weights=delta, minlength=original_count)
    if len(sums) != original_count or (np.bincount(original_index, minlength=original_count) == 0).any():
        raise ValueError('Timing originals are incomplete.')
    requests_per_original = len(candidate) / original_count
    if not requests_per_original.is_integer():
        raise ValueError('Every original must have an equal number of timing requests.')
    sums /= requests_per_original
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((BOOTSTRAP_DRAWS + 1, original_count), dtype=np.float64)
    weights[1:] = rng.multinomial(original_count, np.full(original_count, 1 / original_count), BOOTSTRAP_DRAWS)
    samples = weights @ sums / weights.sum(1)
    return {'mean_difference_ms': float(delta.mean() * 1000),
            'interval95_ms': (np.quantile(samples[1:], [.025, .975]) * 1000).tolist()}


def measure_timing(output, inputs, rows, provenance, trajectory):
    ids, targets, _ = inputs['clean'][1:]
    keys = np.asarray(tie_keys(ids))
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        selected.extend(sorted(candidates, key=lambda index: keys[index])[:20])
    rows = np.asarray(selected, dtype=np.int64)
    if len(rows) != 200 or len(np.unique(rows)) != 200 or np.bincount(
            targets[rows], minlength=10).tolist() != [20] * 10:
        raise ValueError('Timing sample must contain 200 distinct balanced originals.')
    views = []
    for condition, (pixels, _, _, _) in inputs.items():
        values = np.asarray(pixels)
        if values.dtype != np.uint8 and values.shape[1:] == (3, 32, 32):
            values = (values * 255).round().astype(np.uint8)
        views.append(np.ascontiguousarray(values[rows]))
    views = np.concatenate(views)
    if views.shape != (2600, 3, 32, 32):
        raise ValueError(f'Unexpected timing workload: {views.shape}')
    timing, raw, intervals = {}, [], {}
    for seed in SEEDS:
        models = {}
        for method in METHODS:
            checkpoint = torch.load(ROOT / provenance[method, seed]['directory'] / 'best.pt',
                                    map_location='cpu', weights_only=True)
            model = build_sure().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            models[method] = model
        for method in list(models):
            model = models[method]
            with torch.inference_mode():
                probe = timing_contract(model, views[:8], 'cuda')
            if probe[0].shape != (8, 10) or not np.isfinite(probe[0]).all():
                raise ValueError(f'Timing smoke failed: {method}/{seed}')
            trajectory.add('timing_started', seed=seed, method=method)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            records = []
            batches = {1: [(i, i + 1) for i in range(len(views))],
                       128: [(begin, min(begin + 128, len(views)))
                             for begin in range(0, len(views), 128)]}
            for size in (1, 128):
                for index in range(50):
                    begin, end = batches[size][index % len(batches[size])]
                    timing_contract(model, views[begin:end], 'cuda')
            for repeat in range(5):
                for size in (1, 128):
                    for begin, end in batches[size]:
                        torch.cuda.synchronize()
                        started = perf_counter()
                        timing_contract(model, views[begin:end], 'cuda')
                        torch.cuda.synchronize()
                        records.append({'seed': seed, 'method': method, 'batch_size': size,
                                        'repeat': repeat, 'begin': begin, 'end': end,
                                        'rows': int(end - begin), 'seconds': perf_counter() - started})
            summary = timing_summary(records, len(views) // 13, 5)
            summary['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
            timing[f'{seed}/{method}'] = summary
            raw.extend(records)
        for method in METHODS[1:]:
            reference = [row for row in raw if row['seed'] == seed and row['method'] == 'sure'
                         and row['batch_size'] == 1]
            candidate = [row for row in raw if row['seed'] == seed and row['method'] == method
                         and row['batch_size'] == 1]
            intervals[f'{seed}/{method}'] = paired_timing_interval(
                reference, candidate, len(rows), 5)
        del models
    write_json(output / 'timing-summary.json', timing)
    write_json(output / 'timing-intervals.json', intervals)
    write_csv(output / 'timing-requests.csv', raw)
    return {'summary': timing, 'intervals': intervals, 'requests': len(raw),
            'views': len(views), 'originals': len(rows), 'warmup_batches': 50, 'repeats': 5}


def write_report(output, records, intervals, gate, provenance, cost, cases, examples):
    metrics = []
    for method in METHODS:
        shifted_rows = [records[seed, condition, method][0] for seed in SEEDS
                        for condition in SHIFTED]
        clean_row = [records[seed, 'clean', method][0] for seed in SEEDS]
        metrics.append({'method': method,
                        'clean_accuracy': float(np.mean([row['accuracy'] for row in clean_row])),
                        'accuracy': float(np.mean([row['accuracy'] for row in shifted_rows])),
                        'risk90': float(np.mean([row['risk90'] for row in shifted_rows])),
                        'auroc': float(np.mean([row['auroc'] for row in shifted_rows])),
                        'ece15': float(np.mean([row['ece15'] for row in shifted_rows])),
                        **gate['high_confidence'][method]})
    interval_for = lambda method: intervals[f'{method} minus sure']['macro_risk90']
    lines = ['# Round 23：新增扰动泛化收尾', '',
             '比较 SURE、受扰 CE、双向 pair 与单向 pair_asymmetric。四组复用冻结权重，评价 impulse noise、snow、contrast、pixelate 的 severity 1/3/5。', '',
             '| 方法 | 干净 accuracy | 新受扰 accuracy | 宏平均 risk@90 | AUROC | ECE15 | HC.95 E/H | 保留门槛 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for row in metrics:
        label = '通过' if method_pass(gate, row['method']) else '未通过'
        lines.append(f"| {row['method']} | {row['clean_accuracy']:.3%} | {row['accuracy']:.3%} | "
                     f"{row['risk90']:.3%} | {row['auroc']:.5f} | {row['ece15']:.3%} | "
                     f"{format_ratio(row['E/H'])} | {label} |")
    lines += ['', '| 方法 − SURE | seed 142 差 | seed 242 差 | 宏平均差 | 95% 配对区间 |', '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS[1:]:
        seed_rows = intervals[f'{method} minus sure']['risk90_by_seed']
        macro = interval_for(method)
        lines.append(f"| {method} | {100*seed_rows[0]['delta']:+.3f} pp | {100*seed_rows[1]['delta']:+.3f} pp | "
                     f"{100*macro['delta']:+.3f} pp | [{100*macro['interval95'][0]:+.3f}, "
                     f"{100*macro['interval95'][1]:+.3f}] pp |")
    lines += ['', '## 高置信错误对照', '',
              '| 方法 | MSP≥0.95 H | E | E/H |', '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        row = gate['high_confidence'][method]
        lines.append(f"| {method} | {row['H']} | {row['E']} | {format_ratio(row['E/H'])} |")
    lines += ['', '## 推理成本（CPU 输入到输出，2,600 视图）', '',
              '| seed / 方法 | batch1 均值 ms | p95 ms | batch128 吞吐 img/s | 峰值分配 GiB |',
              '| --- | ---: | ---: | ---: | ---: |']
    for key, row in cost['summary'].items():
        lines.append(f"| {key} | {row['batch1_mean_ms']:.3f} | {row['batch1_p95_ms']:.3f} | "
                     f"{row['batch128_throughput_images_per_second']:.1f} | {row['peak_cuda_allocated_gib']:.3f} |")
    lines += ['', '## 配对案例', '']
    lines.append('| 结果 | 数量 |')
    lines.append('| --- | ---: |')
    for name, count in cases.items():
        lines.append(f'| {name} | {count} |')
    labels = {'corrected': '原高置信错误被候选改对', 'confidence_lowered': '仍错但置信度降到 0.95 下',
              'rejected': '仍高置信且被拒答', 'accepted': '仍高置信且被放行',
              'new_high_error': '新引入高置信错误'}
    for name in ('corrected', 'rejected', 'accepted'):
        example = min((row for row in examples if row['outcome'] == name),
                      key=lambda row: (row['id'], row['seed']), default=None)
        if example:
            lines.append(f"- {labels[name]}：原图 {example['id']}，seed {example['seed']}，"
                         f"{example['condition']}；SURE MSP {example['sure_msp']:.4f} → "
                         f"candidate MSP {example['candidate_msp']:.4f}。")
    lines += ['', '区间为 2,000 次类别内近重复组配对 bootstrap，条件于八份固定权重和本机测量。'
              '新增扰动是已有 2,000 张原图上的泛化检查。CIFAR-10-C 官方分片来源和权重摘要封存于运行配置。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    metrics_rows = []
    for (seed, condition, method), (stats, _) in records.items():
        metrics_rows.append({'seed': seed, 'condition': condition, 'method': method,
                             **{key: value for key, value in stats.items() if not key.startswith('high_')}})
    write_csv(output / 'metrics.csv', metrics_rows)


def method_pass(gate, method):
    return method in gate and gate[method]['pass']


def format_ratio(value):
    return '不可计算' if value is None else f'{value:.3%}'


def run(output, skip_timing=False):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', skip_timing=skip_timing)
    try:
        gpu_settings()
        provenance = verify_training_provenance()
        corruption_hashes = verify_extension_sources()
        inputs, rows = evaluation_inputs()
        trajectory.add('inputs_ready', conditions=len(inputs), originals=len(rows))
        records = evaluate_checkpoints(output, provenance, inputs, trajectory)
        intervals = bootstrap(records, output)
        gate = decision_gate(records, intervals, provenance)
        cases, examples = paired_cases(records, 'pair')
        cost = {'skipped': True} if skip_timing else measure_timing(output, inputs, rows, provenance, trajectory)
        protocol = {
            'kind': 'round23-new-corruption-generalization-v1', 'seeds': SEEDS, 'methods': METHODS,
            'kinds': KINDS, 'severities': SEVERITIES, 'conditions': CONDITIONS,
            'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'groups': 'within-class near-duplicate groups'},
            'gate': gate, 'corruption_sha256': corruption_hashes,
            'clean_sample_sha256': digest(ROUND18 / 'sample-ids.json'),
            'input_sha256': {condition: array_digest(values[0]) for condition, values in inputs.items()},
            'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                    for seed in SEEDS for method in METHODS},
            'inference_precision': inference_precision(),
            'source_sha256': bindings(ROOT / path for path in SOURCE_PATHS),
            'cost': cost,
        }
        write_json(output / 'gate.json', gate)
        write_json(output / 'protocol.json', protocol)
        source_dir = output / 'source'
        source_dir.mkdir()
        for name, expected in protocol['source_sha256'].items():
            snapshot = source_dir / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
            if digest(snapshot) != expected:
                raise ValueError(f'Execution source snapshot changed: {name}')
        write_json(output / 'sample-ids.json', {'rows': rows.tolist()})
        make_figures(output, records)
        write_report(output, records, intervals, gate, provenance, cost, cases, examples)
        trajectory.add('completed_analysis', gate=gate)
        summary = {'kind': 'round23-frozen-generalization', 'gate': gate, 'intervals': intervals,
                   'cost': cost, 'records': len(records)}
        finalize(output, summary, trajectory)
        verify_bindings(protocol['source_sha256'])
        verify_run(output)
        print(output, flush=True)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def load_saved_records(source):
    records = {}
    for seed in SEEDS:
        for method in METHODS:
            for condition in CONDITIONS:
                path = Path(source) / f'seed-{seed}' / method / f'{condition}.npz'
                with np.load(path, allow_pickle=False) as saved:
                    arrays = {name: saved[name].copy() for name in saved.files}
                for key in ('scores', 'accepted', 'curve'):
                    arrays[f'{method}_{key}'] = arrays[key].copy()
                stats, _ = classify(arrays['ids'], arrays['targets'], arrays['logits'])
                records[seed, condition, method] = stats, arrays
    return records


def continue_run(source, output, skip_timing=False):
    """Complete statistics and timing from sealed round23 predictions."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Continue output must be fresh.')
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    trajectory.add('continue_started', source=str(source))
    try:
        gpu_settings()
        provenance = verify_training_provenance()
        corruption_hashes = verify_extension_sources()
        inputs, rows = evaluation_inputs()
        records = load_saved_records(source)
        intervals = bootstrap(records, output)
        gate = decision_gate(records, intervals, provenance)
        cases, examples = paired_cases(records, 'pair')
        cost = {'skipped': True} if skip_timing else measure_timing(
            output, inputs, rows, provenance, trajectory)
        protocol = {
            'kind': 'round23-new-corruption-continuation-v1', 'source_predictions': str(source),
            'seeds': SEEDS, 'methods': METHODS, 'kinds': KINDS, 'severities': SEVERITIES,
            'conditions': CONDITIONS,
            'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'groups': 'within-class near-duplicate groups'},
            'gate': gate, 'corruption_sha256': corruption_hashes,
            'clean_sample_sha256': digest(ROUND18 / 'sample-ids.json'),
            'input_sha256': {condition: array_digest(values[0]) for condition, values in inputs.items()},
            'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                    for seed in SEEDS for method in METHODS},
            'inference_precision': inference_precision(),
            'source_sha256': bindings(ROOT / path for path in SOURCE_PATHS),
            'cost': cost,
        }
        write_json(output / 'gate.json', gate)
        write_json(output / 'protocol.json', protocol)
        source_dir = output / 'source'
        source_dir.mkdir()
        for name, expected in protocol['source_sha256'].items():
            snapshot = source_dir / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
            if digest(snapshot) != expected:
                raise ValueError(f'Execution source snapshot changed: {name}')
        write_json(output / 'sample-ids.json', {'rows': rows.tolist()})
        make_figures(output, records)
        write_report(output, records, intervals, gate, provenance, cost, cases, examples)
        trajectory.add('completed_analysis', gate=gate)
        summary = {'kind': 'round23-frozen-continuation', 'gate': gate, 'intervals': intervals,
                   'cost': cost, 'records': len(records), 'source_predictions': str(source)}
        finalize(output, summary, trajectory)
        verify_bindings(protocol['source_sha256'])
        verify_run(output)
        print(output, flush=True)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise

