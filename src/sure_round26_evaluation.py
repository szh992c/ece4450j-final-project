"""Frozen evaluation, paired statistics, cost and report for Round 26."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_csv, write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import array_digest, read_json
from .round14_execution import gpu_settings, inference_precision
from .round15_execution import ROOT, WakeGuard, bindings, verify_bindings
from .round19_evaluation import ROUND18, classify, evaluation_inputs as original_inputs, predict
from .round19_statistics import accepted_overlap
from .sure_round23 import (BOOTSTRAP_SEED, paired_timing_interval, timing_contract,
                           timing_summary, verify_extension_sources)
from .sure_training import build_sure


SEEDS = (142, 242)
COMMON = ('sure', 'pair', 'pair_asymmetric')
NEW = ('pair_alpha025', 'pair_bidir_downweight', 'crl_oneway', 'crl_alpha025', 'crl_bidir_downweight')
METHODS = COMMON + NEW
ROUTES = {'pair_alpha025': 'pair_bidir_downweight', 'crl_alpha025': 'crl_bidir_downweight'}
DEV = ('validation-clean', 'validation-augmented')
BOOTSTRAP_DRAWS = 2000
ROUND22 = ROOT / 'outputs/experiments/round22/runs/pilot-20261202-v2/training'
SOURCE_PATHS = (
    'src/sure_round26_evaluation.py', 'scripts/rounds/round26/evaluate_sure_round26.py',
    'src/sure_round22.py', 'src/sure_round26.py', 'src/round19_evaluation.py',
    'src/round19_statistics.py', 'src/sure_round23.py', 'src/final_data.py',
    'src/rm_evaluation.py', 'src/cross_layer_reliability.py', 'src/deep_ensemble.py',
    'src/sure_training.py', 'src/models.py', 'src/round14_data.py',
    'src/round14_pipeline.py', 'src/round14_execution.py', 'src/round15_execution.py',
    'src/experiment_utils.py', 'src/evaluate_baselines.py', 'src/cinic_confirmation.py',
)


def checkpoint_paths(run):
    folders = {}
    for seed in SEEDS:
        for method in COMMON:
            folders[method, seed] = ROUND22 / method / f'seed-{seed}'
        for method in NEW:
            folders[method, seed] = Path(run) / 'training' / method / f'seed-{seed}'
    return folders


def verify_training_provenance(run):
    folders = checkpoint_paths(run)
    provenance = {}
    for (method, seed), folder in folders.items():
        summary = verify_run(folder)
        config = read_json(folder / 'config.json')
        if (summary['variant'] != method or summary['seed'] != seed or summary['epochs'] != 60
                or digest(folder / 'best.pt') != summary['checkpoint_sha256']):
            raise ValueError(f'Incomplete or mismatched checkpoint: {method}/{seed}')
        keys = ('split_sha256', 'subset_seed', 'train_samples', 'validation_samples',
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
            'extension': config['extension'], **{key: config[key] for key in keys},
        }
    for seed in SEEDS:
        reference = provenance['sure', seed]
        for method in METHODS:
            row = provenance[method, seed]
            for field in ('split_sha256', 'subset_seed', 'train_samples', 'validation_samples',
                          'train_ids_sha256', 'validation_ids_sha256', 'train_groups_sha256',
                          'initial_state_sha256', 'recipe'):
                if row[field] != reference[field]:
                    raise ValueError(f'Training provenance differs for {method}/{seed}: {field}')
    new_hashes = {provenance[method, seed]['checkpoint_sha256'] for method in NEW for seed in SEEDS}
    if len(new_hashes) != len(NEW) * len(SEEDS):
        raise ValueError('Round 26 checkpoints are not distinct.')
    return provenance


def evaluation_inputs():
    original, corruption_hashes = original_inputs()
    extension_inputs, rows = verify_extension_inputs()
    shifted = tuple(name for name in extension_inputs if name != 'clean')
    np.testing.assert_array_equal(extension_inputs['clean'][0], original['test-clean'][0])
    for index, key in ((0, 'ids'), (1, 'targets'), (2, 'groups')):
        np.testing.assert_array_equal(extension_inputs['clean'][index], original['test-clean'][index])
    return original, {name: extension_inputs[name] for name in shifted}, shifted, corruption_hashes, rows


def verify_extension_inputs():
    from .sure_round23 import evaluation_inputs as extension_inputs
    return extension_inputs()


def evaluate_checkpoints(output, provenance, original, extension, trajectory):
    gpu_settings()
    records = {}
    for seed in SEEDS:
        for method in METHODS:
            info = provenance[method, seed]
            path = ROOT / info['directory'] / 'best.pt'
            if digest(path) != info['checkpoint_sha256']:
                raise ValueError(f'Checkpoint changed during evaluation: {method}/{seed}')
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            model = build_sure().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            folder = output / f'seed-{seed}' / method
            folder.mkdir(parents=True)
            for group, inputs in (('original', original), ('extension', extension)):
                for condition, (pixels, ids, labels, groups) in inputs.items():
                    logits, _ = predict(model, pixels, False)
                    stats, decisions = classify(ids, labels, logits)
                    arrays = {'ids': ids, 'targets': labels, 'groups': groups, 'logits': logits,
                              **decisions}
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
                    records[seed, group, condition, method] = stats, arrays
            print(f'Evaluated round26 {method} seed {seed}', flush=True)
            del model
            trajectory.add('model_evaluated', method=method, seed=seed)
    return records


def make_weights(ids, labels, groups):
    unique, first_rows, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first_rows]
    if not np.array_equal(labels, group_labels[inverse]):
        raise ValueError('Bootstrap groups are not class-pure.')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((BOOTSTRAP_DRAWS + 1, len(unique)), dtype=np.int16)
    for label in np.unique(group_labels):
        rows = np.flatnonzero(group_labels == label)
        weights[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), BOOTSTRAP_DRAWS)
    return weights, unique, group_labels, inverse


def bootstrap_group(records, conditions, weights, inverse, group_ids, group_labels, group='original'):
    first = records[SEEDS[0], group, conditions[0], METHODS[0]][1]
    keys = tie_keys(first['ids'])
    estimates = np.empty((len(conditions), len(METHODS), len(SEEDS), len(weights)), dtype=np.float64)
    for condition_index, condition in enumerate(conditions):
        for method_index, method in enumerate(METHODS):
            for seed_index, seed in enumerate(SEEDS):
                _, arrays = records[seed, group, condition, method]
                order = np.lexsort((keys, arrays['scores']))
                for begin in range(0, len(weights), 64):
                    counts = weights[begin:begin + 64][:, inverse].astype(np.int64)
                    errors, keep = accepted_overlap(counts, order, arrays['errors'])
                    estimates[condition_index, method_index, seed_index,
                              begin:begin + 64] = errors / keep
    macro = estimates.mean(axis=(0, 2))
    return estimates, macro


def bootstrap(records, original_shifted, extension_shifted):
    dev_conditions = DEV
    _, dev_arrays = records[SEEDS[0], 'original', dev_conditions[0], METHODS[0]]
    dev_weights, dev_ids, dev_labels, dev_inverse = make_weights(
        dev_arrays['ids'], dev_arrays['targets'], dev_arrays['groups'])
    dev_estimates, dev_macro = bootstrap_group(
        records, dev_conditions, dev_weights, dev_inverse, dev_ids, dev_labels)
    _, test_arrays = records[SEEDS[0], 'original', 'test-clean', METHODS[0]]
    history_weights, history_ids, history_labels, history_inverse = make_weights(
        test_arrays['ids'], test_arrays['targets'], test_arrays['groups'])
    original_estimates, original_macro = bootstrap_group(
        records, original_shifted, history_weights, history_inverse, history_ids, history_labels)
    extension_estimates, extension_macro = bootstrap_group(
        records, extension_shifted, history_weights, history_inverse, history_ids, history_labels,
        group='extension')
    return {
        'development': (dev_estimates, dev_macro, dev_conditions, dev_weights, dev_ids, dev_labels),
        'original': (original_estimates, original_macro, original_shifted,
                     history_weights, history_ids, history_labels),
        'extension': (extension_estimates, extension_macro, extension_shifted,
                      history_weights, history_ids, history_labels),
    }


def intervals_from_bootstraps(bootstraps):
    result = {}
    for candidate, reference in ROUTES.items():
        dev = bootstraps['development'][0]
        ci, ri = METHODS.index(candidate), METHODS.index(reference)
        draws = dev[:, ci].mean(axis=0) - dev[:, ri].mean(axis=0)
        observed = [float(dev[:, ci, i].mean() - dev[:, ri, i].mean()) for i in range(len(SEEDS))]
        result[f'{candidate} minus {reference}'] = {
            'validation_augmented_by_seed': observed,
            'validation_augmented_mean': float(draws.mean()),
            'interval95': np.quantile(draws[1:], [.025, .975]).tolist(),
        }
    for group in ('original', 'extension'):
        estimates, _, conditions = bootstraps[group][:3]
        for candidate, reference in ROUTES.items():
            ci, ri = METHODS.index(candidate), METHODS.index(reference)
            draws = estimates.mean(axis=(0, 2))[ci] - estimates.mean(axis=(0, 2))[ri]
            observed = [float(estimates[:, ci, s, :].mean() - estimates[:, ri, s, :].mean())
                        for s in range(len(SEEDS))]
            result[f'{candidate} minus {reference}/{group}'] = {
                'macro_by_seed': observed,
                'macro_mean': float(draws[0]),
                'interval95': np.quantile(draws[1:], [.025, .975]).tolist(),
            }
    return result


def high_confidence(records, conditions, group):
    result = {}
    for method in METHODS:
        rows = [records[seed, group, condition, method][0]
                for seed in SEEDS for condition in conditions]
        h = sum(row['high_0.95']['H'] for row in rows)
        e = sum(row['high_0.95']['E'] for row in rows)
        result[method] = {'H': h, 'E': e, 'E/H': e / h if h else None}
    return result


def decision_gate(records, intervals, validation_conditions):
    clean = {method: np.mean([records[seed, 'original', 'validation-clean', method][0]['accuracy']
                              for seed in SEEDS]) for method in METHODS}
    validation_high = high_confidence(records, validation_conditions, 'original')
    result = {'clean_accuracy': clean, 'validation_high_confidence': validation_high}
    for candidate, reference in ROUTES.items():
        risks = np.asarray([records[seed, 'original', 'validation-augmented', candidate][0]['risk90']
                            - records[seed, 'original', 'validation-augmented', reference][0]['risk90']
                            for seed in SEEDS])
        interval = intervals[f'{candidate} minus {reference}']
        high_ok = (validation_high[candidate]['H'] > 0 and validation_high[reference]['H'] > 0
                   and validation_high[candidate]['E'] <= validation_high[reference]['E']
                   and validation_high[candidate]['E/H'] <= validation_high[reference]['E/H'])
        conditions = {
            'risk_both_seeds': bool((risks <= 0).all()),
            'risk_mean_0_20pp': bool(risks.mean() <= -.002 + 1e-15),
            'risk_interval_below_zero': bool(interval['interval95'][1] < 0),
            'clean_accuracy': bool(clean[candidate] - clean[reference] >= -.003 - 1e-15),
            'high_confidence': bool(high_ok),
        }
        result[candidate] = {'delta_by_seed': risks.tolist(), 'mean_delta': float(risks.mean()),
                             'conditions': conditions, 'pass': all(conditions.values())}
    return result


def measure_timing(output, extension_inputs, test_clean, rows, provenance, trajectory):
    ids, targets, _ = test_clean[1:]
    keys = np.asarray(tie_keys(ids))
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        selected.extend(sorted(candidates, key=lambda index: keys[index])[:20])
    rows = np.asarray(selected, dtype=np.int64)
    views = [np.ascontiguousarray(test_clean[0][rows])]
    for condition in sorted(extension_inputs):
        pixels = extension_inputs[condition][0]
        values = np.asarray(pixels)
        if values.dtype != np.uint8 and values.shape[1:] == (3, 32, 32):
            values = (values * 255).round().astype(np.uint8)
        views.append(np.ascontiguousarray(values[rows]))
    views = np.concatenate(views)
    if views.shape != (13 * len(rows), 3, 32, 32):
        raise ValueError(f'Unexpected timing workload: {views.shape}')
    timing, raw, intervals = {}, [], {}
    for seed in SEEDS:
        for method in METHODS:
            path = ROOT / provenance[method, seed]['directory'] / 'best.pt'
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            model = build_sure().to('cuda').eval().requires_grad_(False)
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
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
            summary = timing_summary(records, len(rows), 5)
            summary['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
            timing[f'{seed}/{method}'] = summary
            raw.extend(records)
            del model
        for method in METHODS[1:]:
            reference = [row for row in raw if row['seed'] == seed and row['method'] == 'sure'
                         and row['batch_size'] == 1]
            candidate = [row for row in raw if row['seed'] == seed and row['method'] == method
                         and row['batch_size'] == 1]
            intervals[f'{seed}/{method}'] = paired_timing_interval(reference, candidate, len(rows), 5)
    write_json(output / 'timing-summary.json', timing)
    write_json(output / 'timing-intervals.json', intervals)
    write_csv(output / 'timing-requests.csv', raw)
    return {'summary': timing, 'intervals': intervals, 'requests': len(raw),
            'views': len(views), 'originals': len(rows), 'warmup_batches': 50, 'repeats': 5}


def make_figures(output, records, original_shifted, extension_shifted):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    curves = []
    for method in METHODS:
        values = [records[seed, 'original', 'validation-augmented', method][1]['curve']
                  for seed in SEEDS]
        curve = np.mean(values, axis=0)
        curves.append(curve)
        axis.plot(np.arange(1, len(curve) + 1) / len(curve), curve, label=method)
    axis.axvline(.9, color='grey', linewidth=1)
    axis.set(title='Validation augmented risk coverage', xlabel='Coverage',
             ylabel='Accepted error risk')
    axis.grid(alpha=.18)
    axis.legend(fontsize=7, ncol=2)
    figure.savefig(output / 'risk-coverage.png', dpi=160)

    figure = Figure(figsize=(10, 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, squeeze=False)
    for axis, group, conditions in ((axes[0][0], 'original', original_shifted),
                                     (axes[0][1], 'extension', extension_shifted)):
        for method in METHODS:
            values = []
            for severity in (1, 3, 5):
                names = [condition for condition in conditions if condition.endswith(f'-{severity}')]
                values.append(100 * np.mean([records[seed, 'original' if group == 'original' else 'extension',
                                                       condition, method][0]['risk90']
                                             for seed in SEEDS for condition in names]))
            axis.plot((1, 3, 5), values, marker='o', label=method)
        axis.set(title=f'{group} severity risk@90', xlabel='Severity', ylabel='Macro risk@90 (%)')
        axis.grid(alpha=.18)
        axis.legend(fontsize=7, ncol=2)
    figure.savefig(output / 'severity.png', dpi=160)


def route_reference(candidate):
    return ROUTES[candidate]


def acceptance_transfer(records, candidate):
    reference = route_reference(candidate)
    counts = {'removed_accepted_errors': 0, 'added_accepted_errors': 0,
              'correct_to_wrong': 0, 'wrong_to_correct': 0}
    for seed in SEEDS:
        _, base = records[seed, 'original', 'validation-augmented', reference]
        _, other = records[seed, 'original', 'validation-augmented', candidate]
        np.testing.assert_array_equal(base['ids'], other['ids'])
        counts['removed_accepted_errors'] += int((base['errors'] & base['accepted'] & ~(other['errors'] & other['accepted'])).sum())
        counts['added_accepted_errors'] += int((other['errors'] & other['accepted'] & ~(base['errors'] & base['accepted'])).sum())
        counts['correct_to_wrong'] += int((~base['errors'] & other['errors']).sum())
        counts['wrong_to_correct'] += int((base['errors'] & ~other['errors']).sum())
    return counts


def mean_rows(records, group, conditions, method, fields):
    rows = [records[seed, group, condition, method][0] for seed in SEEDS for condition in conditions]
    return {field: float(np.mean([row[field] for row in rows if row[field] is not None])) for field in fields}


def write_report(output, records, intervals, gate, provenance, cost, bootstraps,
                 original_shifted, extension_shifted, run):
    dev_macro = bootstraps['development'][1]
    _, _, dev_conditions, _, _, _ = bootstraps['development']
    metrics = []
    for method in METHODS:
        validation_clean = mean_rows(records, 'original', ('validation-clean',), method,
                                     ('accuracy', 'risk90', 'auroc', 'ece15'))
        validation_augmented = mean_rows(records, 'original', ('validation-augmented',), method,
                                         ('accuracy', 'risk90', 'auroc', 'ece15'))
        original = mean_rows(records, 'original', original_shifted, method,
                             ('accuracy', 'risk90', 'auroc', 'ece15'))
        extension = mean_rows(records, 'extension', extension_shifted, method,
                              ('accuracy', 'risk90', 'auroc', 'ece15'))
        high = high_confidence(records, original_shifted, 'original')[method]
        metrics.append({'method': method, **validation_clean, **{f'validation_augmented_{key}': value
                          for key, value in validation_augmented.items()},
                          **{f'original_{key}': value for key, value in original.items()},
                          **{f'extension_{key}': value for key, value in extension.items()},
                          **{f'original_high_{key}': value for key, value in high.items()}})
    lines = ['# Round 26：可调非对称排序', '',
             '两条路线分别检验 α=0.25：同图 pair 排序与原始 SURE CRL。α 只改变正确端/高分端的反向梯度权重；同一路线的 α=1 降权对照匹配 α=0.25 的分数空间梯度绝对值总和。', '',
             '| 方法 | 干净 acc | 干净 risk@90 | 受扰开发 acc | 受扰开发 risk@90 | 原 12 条件 acc | 原 risk@90 | 新 12 条件 acc | 新 risk@90 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in metrics:
        lines.append(f"| {row['method']} | {row['accuracy']:.3%} | {row['risk90']:.3%} | "
                     f"{row['validation_augmented_accuracy']:.3%} | {row['validation_augmented_risk90']:.3%} | "
                     f"{row['original_accuracy']:.3%} | {row['original_risk90']:.3%} | "
                     f"{row['extension_accuracy']:.3%} | {row['extension_risk90']:.3%} |")
    lines += ['', '| 路线比较 | seed 142 | seed 242 | 验证受扰均值 | 95% 区间 |', '| --- | ---: | ---: | ---: | ---: |']
    for comparison, interval in intervals.items():
        if '/original' not in comparison and '/extension' not in comparison:
            seeds = interval['validation_augmented_by_seed']
            lines.append(f"| {comparison} | {100*seeds[0]:+.3f} pp | {100*seeds[1]:+.3f} pp | "
                         f"{100*interval['validation_augmented_mean']:+.3f} pp | "
                         f"[{100*interval['interval95'][0]:+.3f}, {100*interval['interval95'][1]:+.3f}] pp |")
    for group in ('original', 'extension'):
        lines += ['', f'## {group} 宏平均区间', '',
                  '| 路线比较 | seed 142 | seed 242 | 宏平均 | 95% 区间 |', '| --- | ---: | ---: | ---: | ---: |']
        for comparison, interval in intervals.items():
            if comparison.endswith('/' + group):
                seeds = interval['macro_by_seed']
                lines.append(f"| {comparison.removesuffix('/' + group)} | {100*seeds[0]:+.3f} pp | "
                             f"{100*seeds[1]:+.3f} pp | {100*interval['macro_mean']:+.3f} pp | "
                             f"[{100*interval['interval95'][0]:+.3f}, {100*interval['interval95'][1]:+.3f}] pp |")
    lines += ['', '## 预设门槛', '', '| 候选 | 两 seed risk 不升 | 平均降 ≥0.20 pp | 区间上界<0 | 干净 acc 保留 | 高置信不升 | 结论 |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for candidate in ROUTES:
        item = gate[candidate]
        conditions = item['conditions']
        lines.append(f"| {candidate} | {'✓' if conditions['risk_both_seeds'] else '✗'} | "
                     f"{'✓' if conditions['risk_mean_0_20pp'] else '✗'} | "
                     f"{'✓' if conditions['risk_interval_below_zero'] else '✗'} | "
                     f"{'✓' if conditions['clean_accuracy'] else '✗'} | "
                     f"{'✓' if conditions['high_confidence'] else '✗'} | {'通过' if item['pass'] else '未通过'} |")
    lines += ['', '## 高置信错误（原 12 条件合计）', '',
              '| 方法 | MSP≥0.95 H | E | E/H |', '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        row = high_confidence(records, original_shifted, 'original')[method]
        ratio = '未定义' if row['E/H'] is None else f"{row['E/H']:.3%}"
        lines.append(f"| {method} | {row['H']} | {row['E']} | {ratio} |")
    lines += ['', '## 验证集接受错误转移', '']
    for candidate in ROUTES:
        counts = acceptance_transfer(records, candidate)
        lines.append(f"- {candidate} vs {route_reference(candidate)}：移除 {counts['removed_accepted_errors']} 个、"
                     f"新增 {counts['added_accepted_errors']} 个接受错误；分类正确→错误 "
                     f"{counts['correct_to_wrong']}，错误→正确 {counts['wrong_to_correct']}。")
    lines += ['', '## 排序梯度诊断', '',
              '| 变体 / seed | 有效对 | 违例 | 高分端梯度均值 | 低分端梯度均值 |', '| --- | ---: | ---: | ---: | ---: |']
    for method in NEW:
        for seed in SEEDS:
            history = json.loads((Path(run) / 'training' / method / f'seed-{seed}' / 'history.json')
                                 .read_text(encoding='utf-8'))
            if 'ranking_alpha' in provenance[method, seed]['extension']:
                rows = [row['train']['round26_ranking_diagnostics'] for row in history]
                valid = sum(row['valid_pairs'] for row in rows)
                violation = sum(row['violations'] for row in rows)
                high = sum((row['high_endpoint_gradient_mean'] or 0) * row['valid_pairs'] for row in rows) / valid
                low = sum((row['low_endpoint_gradient_mean'] or 0) * row['valid_pairs'] for row in rows) / valid
                lines.append(f"| {method}/{seed} | {valid} | {violation} | {high:.6g} | {low:.6g} |")
            else:
                rows = [row['train']['round22_diagnostics'] for row in history]
                valid = sum(row['valid_pairs'] for row in rows)
                violation = sum(row['violations'] for row in rows)
                high = sum((row['correct_endpoint_gradient_mean'] or 0) * row['valid_pairs'] for row in rows) / valid
                low = sum((row['wrong_endpoint_gradient_mean'] or 0) * row['valid_pairs'] for row in rows) / valid
                lines.append(f"| {method}/{seed} | {valid} | {violation} | {high:.6g} | {low:.6g} |")
    lines += ['', '## 训练开销', '',
              '| 方法 / seed | 60 轮总计 s | 选中轮 | 峰值分配 GiB |', '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        for seed in SEEDS:
            row = provenance[method, seed]
            lines.append(f"| {method}/{seed} | {row['training_seconds']:.2f} | "
                         f"{row['selected_epoch']} | {row['peak_cuda_allocated_bytes'] / 2**30:.3f} |")
    lines += ['', '## GPU 推理开销', '',
              '| seed / 方法 | batch1 均值 ms | batch1 p95 ms | batch128 吞吐 img/s | 峰值分配 GiB |',
              '| --- | ---: | ---: | ---: | ---: |']
    for key, row in cost['summary'].items():
        lines.append(f"| {key} | {row['batch1_mean_ms']:.3f} | {row['batch1_p95_ms']:.3f} | "
                     f"{row['batch128_throughput_images_per_second']:.1f} | {row['peak_cuda_allocated_gib']:.3f} |")
    lines += ['', '真实训练与推理均只做一次主干前向。历史 CIFAR-10-C 条件为固定模型上的配对诊断；'
              '统计区间条件于 14 份冻结权重和本机测量，不声称新的独立泛化确认。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    metric_rows = []
    for (seed, group, condition, method), (stats, _) in records.items():
        metric_rows.append({'seed': seed, 'group': group, 'condition': condition, 'method': method,
                            **{key: value for key, value in stats.items() if not key.startswith('high_')}})
    write_csv(output / 'metrics.csv', metric_rows)


def run(run, output, skip_timing=False):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Round 26 evaluation output must be fresh.')
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    trajectory.add('started', run=str(run))
    try:
        provenance = verify_training_provenance(run)
        corruption_hashes = verify_extension_sources()
        original, extension, extension_shifted, hashes, rows = evaluation_inputs()
        original_shifted = tuple(name for name in original
                                 if name not in DEV and name != 'test-clean')
        trajectory.add('inputs_ready', original_conditions=len(original),
                       extension_conditions=len(extension), originals=len(rows))
        records = evaluate_checkpoints(output, provenance, original, extension, trajectory)
        bootstraps = bootstrap(records, original_shifted, extension_shifted)
        dev_estimates, dev_macro, dev_conditions, dev_weights, dev_ids, dev_labels = bootstraps['development']
        original_estimates, original_macro, original_conditions, history_weights, history_ids, history_labels = bootstraps['original']
        extension_estimates, extension_macro, extension_conditions, _, _, _ = bootstraps['extension']
        np.savez_compressed(output / 'bootstrap.npz',
                            development=dev_estimates, development_macro=dev_macro,
                            development_conditions=dev_conditions,
                            original=original_estimates, original_macro=original_macro,
                            original_conditions=original_conditions,
                            extension=extension_estimates, extension_macro=extension_macro,
                            extension_conditions=extension_conditions,
                            development_weights=dev_weights, history_weights=history_weights,
                            development_group_ids=dev_ids, development_group_labels=dev_labels,
                            history_group_ids=history_ids, history_group_labels=history_labels,
                            methods=METHODS, seeds=SEEDS, seed=BOOTSTRAP_SEED,
                            draws=BOOTSTRAP_DRAWS)
        intervals = intervals_from_bootstraps(bootstraps)
        gate = decision_gate(records, intervals, ('validation-augmented',))
        cost = {'skipped': True} if skip_timing else measure_timing(
            output, extension, original['test-clean'], rows, provenance, trajectory)
        protocol = {
            'kind': 'round26-alpha-ranking-evaluation-v1', 'run': str(run), 'seeds': SEEDS,
            'common_methods': COMMON, 'new_methods': NEW, 'methods': METHODS, 'routes': ROUTES,
            'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED,
                          'groups': 'within-class near-duplicate groups'},
            'gate': gate, 'intervals': intervals, 'corruption_sha256': {**hashes, **corruption_hashes},
            'clean_sample_sha256': digest(ROUND18 / 'sample-ids.json'),
            'input_sha256': {f'{group}/{condition}': array_digest(values[0])
                             for group, inputs in (('original', original), ('extension', extension))
                             for condition, values in inputs.items()},
            'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                    for seed in SEEDS for method in METHODS},
            'inference_precision': inference_precision(), 'source_sha256': bindings(
                ROOT / path for path in SOURCE_PATHS), 'cost': cost,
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
        make_figures(output, records, original_shifted, extension_shifted)
        write_report(output, records, intervals, gate, provenance, cost, bootstraps,
                     original_shifted, extension_shifted, run)
        trajectory.add('completed_analysis', gate=gate)
        summary = {'kind': 'round26-alpha-ranking-evaluation', 'gate': gate,
                   'intervals': intervals, 'cost': cost, 'records': len(records)}
        finalize(output, summary, trajectory)
        verify_bindings(protocol['source_sha256'])
        verify_run(output)
        print(output, flush=True)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise
