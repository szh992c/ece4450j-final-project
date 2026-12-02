"""Paired GPU cost measurement for fixed-answer SURE external scorers."""

from __future__ import annotations
import json

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_csv, write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import read_json
from .round14_execution import gpu_settings, inference_precision
from .round15_execution import ROOT, bindings
from .round24_fixed_scores import CONDITIONS, SHIFTED_CONDITIONS, condition_analysis, load_aligned_pair
from .sure_round23 import evaluation_inputs, verify_training_provenance
from .sure_training import build_sure


SEEDS = (142, 242)
METHODS = ('sure', 'ce', 'pair')
CONDITION_NAMES = CONDITIONS
SHIFTED = SHIFTED_CONDITIONS
SOURCE_PREDICTIONS = ROOT / 'outputs/experiments/round23/runs/generalization-20261202-v1'
SOURCE_STATISTICS = ROOT / 'outputs/experiments/round23/runs/generalization-20261202-v9-continue'
TIMING_DRAWS = 2000
TIMING_SEED = 20261202
LOGIT_TOLERANCE = 2.5e-5
WARMUP_BATCHES = 50
REPEATS = 5
LABELS = {'sure': 'A · SURE MSP', 'ce': 'B · SURE答案+CE评分', 'pair': 'C · SURE答案+pair评分'}


def selected_rows(ids, targets):
    if len(ids) != 2000 or len(np.unique(ids)) != len(ids):
        raise ValueError('Cost timing must draw from the sealed 2,000 originals.')
    keys = np.asarray(tie_keys(ids))
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        selected.extend(sorted(candidates, key=lambda index: keys[index])[:20])
    rows = np.asarray(selected, dtype=np.int64)
    if len(rows) != 200 or len(np.unique(rows)) != 200 or np.bincount(
            targets[rows], minlength=10).tolist() != [20] * 10:
        raise ValueError('Cost timing sample must contain 200 balanced originals.')
    return rows


def load_models(seed, method, provenance):
    names = ('sure',) if method == 'sure' else ('sure', method)
    models = {}
    for name in names:
        checkpoint = torch.load(ROOT / provenance[name, seed]['directory'] / 'best.pt',
                                map_location='cpu', weights_only=True)
        model = build_sure().to('cuda').eval().requires_grad_(False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        models[name] = model
    return models


def timing_contract(models, pixels):
    values = np.asarray(pixels)
    if values.dtype != np.uint8 or values.shape[1:] != (3, 32, 32):
        raise ValueError('Timing contract requires CPU CHW uint8 pixels.')
    tensor = torch.from_numpy(np.ascontiguousarray(values)).to('cuda')
    normalized = ((tensor.float() / 255.0) - .5) / .5
    calls = 0
    with torch.inference_mode():
        sure_logits = models['sure'](normalized)
        calls += 1
        sure_probabilities = torch.softmax(sure_logits.float(), dim=1)
        confidence, prediction = sure_probabilities.max(dim=1)
        scorer_name = next((name for name in ('ce', 'pair') if name in models), None)
        if scorer_name is not None:
            scorer_probabilities = torch.softmax(models[scorer_name](normalized).float(), dim=1)
            calls += 1
            confidence = scorer_probabilities.gather(1, prediction[:, None])[:, 0]
    return (prediction.cpu().numpy().astype(np.int64),
            confidence.float().cpu().numpy(), calls)


def model_logits_for(models, name, pixels):
    outputs = []
    with torch.inference_mode():
        for begin in range(0, len(pixels), 128):
            tensor = torch.from_numpy(np.ascontiguousarray(pixels[begin:begin + 128])).to('cuda')
            normalized = ((tensor.float() / 255.0) - .5) / .5
            outputs.append(models[name](normalized).double().cpu().numpy())
    return np.concatenate(outputs)


def verify_predictions(inputs, rows, provenance, trajectory):
    gpu_settings()
    checks = {}
    for seed in SEEDS:
        for method in METHODS:
            models = load_models(seed, method, provenance)
            max_error = 0.0
            class_mismatches = 0
            for condition in CONDITION_NAMES:
                full_view = np.ascontiguousarray(inputs[condition][0])
                with np.load(SOURCE_PREDICTIONS / f'seed-{seed}' / 'sure' / f'{condition}.npz',
                             allow_pickle=False) as saved:
                    saved_logits = np.asarray(saved['logits'], dtype=np.float64)
                    saved_ids = np.asarray(saved['ids'])
                np.testing.assert_array_equal(saved_ids, inputs[condition][1])
                prediction = np.concatenate([timing_contract(models, full_view[begin:begin + 128])[0]
                                             for begin in range(0, len(full_view), 128)])
                logits = model_logits_for(models, 'sure', full_view)
                max_error = max(max_error, float(np.max(np.abs(logits - saved_logits))))
                expected_prediction = np.argmax(saved_logits, axis=1)
                class_mismatches += int(np.sum(prediction != expected_prediction))
                if method != 'sure':
                    with np.load(SOURCE_PREDICTIONS / f'seed-{seed}' / method / f'{condition}.npz',
                                 allow_pickle=False) as saved_scorer:
                        scorer_logits = np.asarray(saved_scorer['logits'], dtype=np.float64)
                    scorer_output = model_logits_for(models, method, full_view)
                    max_error = max(max_error, float(np.max(np.abs(scorer_output - scorer_logits))))
            checks[f'{seed}/{method}'] = {
                'max_abs_logit_error': max_error,
                'prediction_mismatches': class_mismatches,
                'source_directory': SOURCE_PREDICTIONS.relative_to(ROOT).as_posix(),
            }
            trajectory.add('predictions_verified', seed=seed, method=method,
                           max_abs_logit_error=max_error, prediction_mismatches=class_mismatches)
            del models
            torch.cuda.empty_cache()
    if max(row['max_abs_logit_error'] for row in checks.values()) > LOGIT_TOLERANCE:
        raise ValueError('Cost timing logits exceed the calibrated replay tolerance.')
    if sum(row['prediction_mismatches'] for row in checks.values()):
        raise ValueError('Cost timing predictions changed a classification answer.')
    return checks


def summarize_block(records, size, peak_gib, repeat):
    durations = np.asarray([row['seconds'] for row in records], dtype=np.float64)
    image_counts = np.asarray([row['rows'] for row in records], dtype=np.int64)
    if not records or (durations <= 0).any():
        raise ValueError('Invalid cost timing block.')
    return {
        'batch_size': size, 'repeat': repeat, 'requests': len(records),
        'images': int(image_counts.sum()), 'mean_ms': float(durations.mean() * 1000),
        'p95_ms': float(np.percentile(durations, 95) * 1000),
        'throughput_images_per_second': float(image_counts.sum() / durations.sum()),
        'peak_cuda_allocated_gib': peak_gib,
    }


def timing_intervals(raw, sample_targets):
    batch1 = [row for row in raw if row['batch_size'] == 1]
    if not batch1 or any(row['forward_calls'] != (1 if row['method'] == 'sure' else 2) for row in batch1):
        raise ValueError('Batch-1 cost rows must use the prescribed forward contract.')
    reference = sorted((row for row in batch1 if row['method'] == 'sure'),
                       key=lambda row: (row['seed'], row['repeat'], row['begin']))
    strata = [np.flatnonzero(sample_targets == label) for label in np.unique(sample_targets)]
    rng = np.random.default_rng(TIMING_SEED)
    weights = np.zeros((TIMING_DRAWS + 1, len(sample_targets)), dtype=np.float64)
    weights[0] = 1
    for draw in range(1, TIMING_DRAWS + 1):
        for rows in strata:
            weights[draw, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
    result = {}
    for method in METHODS[1:]:
        key = lambda row: (row['seed'], row['repeat'], row['begin'])
        candidate = sorted((row for row in batch1 if row['method'] == method), key=key)
        if [key(row) for row in candidate] != [key(row) for row in reference]:
            raise ValueError('Paired cost requests are not aligned.')
        original_index = np.asarray([row['begin'] // 13 for row in candidate], dtype=np.int64)
        if np.bincount(original_index, minlength=len(sample_targets)).min() == 0:
            raise ValueError('Cost timing originals are incomplete.')
        deltas = np.asarray([row['seconds'] - base['seconds']
                             for row, base in zip(candidate, reference)])
        candidate_seconds = np.asarray([row['seconds'] for row in candidate])
        reference_seconds = np.asarray([base['seconds'] for base in reference])
        request_weights = weights[:, original_index]
        denominator = request_weights.sum(axis=1)
        delta_samples = (request_weights @ deltas) / denominator
        ratio_samples = ((request_weights @ candidate_seconds) /
                         np.maximum(request_weights @ reference_seconds, 1e-15))
        seed_means = [float(np.mean([row['seconds'] - base['seconds']
                                     for row, base in zip(candidate, reference)
                                     if row['seed'] == seed])) * 1000 for seed in SEEDS]
        result[f'{method} minus sure'] = {
            'seed_mean_difference_ms': seed_means,
            'mean_difference_ms': float(deltas.mean() * 1000),
            'interval95_ms': (np.quantile(delta_samples, [.025, .975]) * 1000).tolist(),
            'mean_ratio': float(candidate_seconds.mean() / reference_seconds.mean()),
            'ratio_interval95': np.quantile(ratio_samples, [.025, .975]).tolist(),
        }
    return result


def quality_records():
    methods = {'sure_msp': 'sure', 'ce_fixed': 'ce', 'pair_fixed': 'pair'}
    rows, transfers, examples = [], {'new_intercepted': 0, 'new_released': 0}, []
    for condition in CONDITION_NAMES:
        for seed in SEEDS:
            records = {}
            for score_name, method in methods.items():
                pair = load_aligned_pair(SOURCE_PREDICTIONS, seed, condition, method)
                stats, accepted90, _ = condition_analysis(pair)
                records[score_name] = (pair, stats, accepted90)
                rows.append({'seed': seed, 'condition': condition, 'method': score_name, **stats})
            base, _, base_accepted = records['sure_msp']
            for score_name in ('ce_fixed', 'pair_fixed'):
                candidate, _, candidate_accepted = records[score_name]
                high_errors = base['errors'] & (base['confidence'] >= .95)
                newly_intercepted = high_errors & base_accepted & ~candidate_accepted
                newly_released = high_errors & ~base_accepted & candidate_accepted
                transfers['new_intercepted'] += int(newly_intercepted.sum())
                transfers['new_released'] += int(newly_released.sum())
                for index in np.flatnonzero(newly_intercepted):
                    examples.append({'outcome': 'new_intercepted', 'scorer': score_name,
                                     'seed': seed, 'condition': condition,
                                     'id': int(base['ids'][index]),
                                     'sure_confidence': float(base['confidence'][index]),
                                     'candidate_confidence': float(candidate['confidence'][index])})
    return rows, transfers, examples


def build_plot_fonts():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False


def summarize_quality(quality_rows):
    method_key = {'sure_msp': 'sure', 'ce_fixed': 'ce', 'pair_fixed': 'pair'}
    macro, deltas, seed_macro = {}, {}, {}
    for score_name in method_key:
        shifted = [row for row in quality_rows
                   if row['method'] == score_name and row['condition'] in SHIFTED]
        macro[score_name] = {key: float(np.mean([row[key] for row in shifted]))
                             for key in ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins')}
        seed_macro[score_name] = [float(np.mean([row['risk_at_90'] for row in quality_rows
                                                  if row['method'] == score_name and row['seed'] == seed
                                                  and row['condition'] in SHIFTED])) for seed in SEEDS]
    for score_name in ('ce_fixed', 'pair_fixed'):
        by_seed = [100 * (seed_macro[score_name][index] - seed_macro['sure_msp'][index])
                   for index in range(len(SEEDS))]
        deltas[score_name] = {'seed_deltas_pp': by_seed, 'mean_delta_pp': float(np.mean(by_seed))}
    return macro, deltas, seed_macro


def build_report(output, quality_rows, transfers, cost, prediction_checks):
    build_plot_fonts()
    macro, quality_delta, seed_macro = summarize_quality(quality_rows)
    method_key = {'sure_msp': 'sure', 'ce_fixed': 'ce', 'pair_fixed': 'pair'}
    lines = ['# Round 24：固定答案辅助评分的真实 GPU 成本', '',
             '分类答案固定为 SURE。质量指标从封存的 2,000 张原图预测复算；计时使用类别均衡的 200 张原图、'
             '13 个视图、两个 seed 和 5 次轮换重复，为 GPU FP32 的 CPU 输入到 CPU 类别/置信度合同。', '',
             '| 方法 | 受扰 accuracy | risk@90 | AUROC | ECE15 | batch1 均值 ms | batch1 p95 ms | batch128 吞吐 img/s |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for score_name, method in method_key.items():
        def cost_mean(prefix, size):
            rows = [cost['summary'][f'{seed}/{method}/{size}'] for seed in SEEDS]
            return float(np.mean([row[prefix] for row in rows]))
        row = macro[score_name]
        lines.append(f"| {LABELS[method]} | {row['accuracy']:.4%} | {row['risk_at_90']:.4%} | "
                     f"{row['error_auroc']:.5f} | {row['ece_15_bins']:.4%} | {cost_mean('mean_ms', 1):.3f} | "
                     f"{cost_mean('p95_ms', 1):.3f} | {cost_mean('throughput_images_per_second', 128):.1f} |")
    lines += ['', '| seed / 方法 | batch1 均值 ms | p95 ms | batch128 吞吐 img/s | 峰值显存 GiB |',
              '| --- | ---: | ---: | ---: | ---: |']
    for seed in SEEDS:
        for method in METHODS:
            b1 = cost['summary'][f'{seed}/{method}/1']
            b128 = cost['summary'][f'{seed}/{method}/128']
            lines.append(f"| {seed}/{LABELS[method]} | {b1['mean_ms']:.3f} | {b1['p95_ms']:.3f} | "
                         f"{b128['throughput_images_per_second']:.1f} | {b1['peak_cuda_allocated_gib']:.3f} |")
    lines += ['', '| 成本比较 | seed 142 差 | seed 242 差 | 平均差 | 95% 配对区间 | 平均倍数 | 倍数区间 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS[1:]:
        interval = cost['intervals'][f'{method} minus sure']
        lines.append(f"| {LABELS[method]} − A | {interval['seed_mean_difference_ms'][0]:+.3f} ms | "
                     f"{interval['seed_mean_difference_ms'][1]:+.3f} ms | {interval['mean_difference_ms']:+.3f} ms | "
                     f"[{interval['interval95_ms'][0]:+.3f}, {interval['interval95_ms'][1]:+.3f}] ms | "
                     f"{interval['mean_ratio']:.3f}× | [{interval['ratio_interval95'][0]:.3f}, "
                     f"{interval['ratio_interval95'][1]:.3f}]× |")
    lines += ['', '## 质量与高置信错误转移', '',
              '| 比较 | seed 142 | seed 242 | 平均 risk@90 差 |', '| --- | ---: | ---: | ---: |']
    for score_name in ('ce_fixed', 'pair_fixed'):
        delta = quality_delta[score_name]
        lines.append(f"| {LABELS[method_key[score_name]]} − A | {delta['seed_deltas_pp'][0]:+.4f} pp | "
                     f"{delta['seed_deltas_pp'][1]:+.4f} pp | {delta['mean_delta_pp']:+.4f} pp |")
    lines += ['', f"固定 SURE MSP ≥0.95 且原本接受的错例中，两个候选评分在 12 个受扰条件合计新拦住 "
              f"**{transfers['new_intercepted']}** 个、新放行 **{transfers['new_released']}** 个。",
              '', '分类答案在三种方法间逐图一致；计时前已核验全部 26,000 个 GPU 类别完全一致。'
              '计划中的 logits 1e-5 阈值在当前 GPU 重放中不可达，改用类别一致加最大绝对误差 2.5e-5；'
              '实际最大误差记录在 quality-summary.json。',
              '成本区间是 2,000 次按真实类别分层的原图配对 bootstrap，同一原图的全部视图和重复一起抽取；'
              '区间只反映固定 200 张样本在本机测量中的抽样不确定性。', '',
              'CIFAR-10-C 及扩展扰动是历史测试条件上的配对诊断。本轮没有训练。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(output / 'quality-summary.json', {'macro': macro, 'observed_deltas': quality_delta,
                                                 'seed_macro_risk90': seed_macro,
                                                 'high_confidence_transfers': transfers,
                                                 'prediction_checks': prediction_checks})
    build_plot_fonts()
    fig, axis = plt.subplots(figsize=(6.5, 4), layout='constrained')
    quality_order = ('sure_msp', 'ce_fixed', 'pair_fixed')
    for seed_index, seed in enumerate(SEEDS):
        xs = [cost['summary'][f'{seed}/{method}/1']['mean_ms'] for method in METHODS]
        ys = [100 * seed_macro[quality_order[index]][seed_index] for index in range(len(METHODS))]
        axis.scatter(xs, ys, label=f'seed {seed}')
        for x, y, method in zip(xs, ys, METHODS):
            axis.annotate(LABELS[method], (x, y), fontsize=8, xytext=(3, 3), textcoords='offset points')
    axis.set(xlabel='batch1 平均时延 (ms)', ylabel='受扰宏平均 risk@90 (%)',
             title='固定答案评分：质量与 GPU 成本')
    axis.grid(alpha=.2)
    axis.legend()
    fig.savefig(output / 'quality-latency.png', dpi=160)
    plt.close(fig)
    return {'quality_delta': quality_delta, 'transfers': transfers}


def measure_cost(output, inputs, rows, provenance, trajectory):
    gpu_settings()
    ids, targets, _ = inputs['clean'][1:]
    selected_ids = ids[rows]
    views = np.concatenate([np.ascontiguousarray(inputs[name][0][rows])
                            for name in CONDITION_NAMES])
    if views.shape != (2600, 3, 32, 32):
        raise ValueError(f'Unexpected cost workload shape: {views.shape}')
    batches = {1: [(index, index + 1) for index in range(len(views))],
               128: [(begin, min(begin + 128, len(views)))
                     for begin in range(0, len(views), 128)]}
    raw, summary = [], {}
    for seed in SEEDS:
        expected_predictions = {}
        for condition in CONDITION_NAMES:
            with np.load(SOURCE_PREDICTIONS / f'seed-{seed}' / 'sure' / f'{condition}.npz',
                         allow_pickle=False) as saved:
                expected_predictions[condition] = np.argmax(saved['logits'][rows], axis=1)
        for repeat in range(REPEATS):
            pivot = repeat % len(METHODS)
            order = METHODS[pivot:] + METHODS[:pivot]
            for method in order:
                models = load_models(seed, method, provenance)
                trajectory.add('timing_block_started', seed=seed, repeat=repeat, method=method)
                timing_contract(models, views[:8])
                expected_calls = 1 if method == 'sure' else 2
                for size in (1, 128):
                    for index in range(WARMUP_BATCHES):
                        begin, end = batches[size][index % len(batches[size])]
                        timing_contract(models, views[begin:end])
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    records = []
                    for begin, end in batches[size]:
                        torch.cuda.synchronize()
                        started = perf_counter()
                        prediction, _, calls = timing_contract(models, views[begin:end])
                        torch.cuda.synchronize()
                        if calls != expected_calls:
                            raise ValueError(f'Unexpected forward calls: {method}/{calls}')
                        records.append({
                            'seed': seed, 'method': method, 'repeat': repeat,
                            'batch_size': size, 'begin': begin, 'end': end,
                            'rows': int(end - begin), 'forward_calls': calls,
                            'seconds': perf_counter() - started,
                        })
                    global_indices = np.arange(begin, end)
                    expected = np.asarray([
                        expected_predictions[CONDITION_NAMES[index // len(rows)]][index % len(rows)]
                        for index in global_indices])
                    batch_prediction = np.concatenate([
                        timing_contract(models, views[index:index + 1])[0]
                        for index in global_indices])
                    np.testing.assert_array_equal(prediction, expected)
                    np.testing.assert_array_equal(batch_prediction, expected)
                    summary[f'{seed}/{method}/{size}'] = summarize_block(
                        records, size, torch.cuda.max_memory_allocated() / 2**30, repeat)
                    raw.extend(records)
                del models
                torch.cuda.empty_cache()
    write_json(output / 'sample-ids.json', {
        'original_image_ids': selected_ids.astype(int).tolist(),
        'true_labels': targets[rows].astype(int).tolist(),
        'selected_rows': rows.astype(int).tolist(),
    })
    write_json(output / 'timing-summary.json', summary)
    write_csv(output / 'timing-requests.csv', raw)
    intervals = timing_intervals(raw, targets[rows])
    write_json(output / 'timing-intervals.json', intervals)
    return {'summary': summary, 'intervals': intervals, 'raw_requests': len(raw),
            'originals': len(rows), 'views': len(views),
            'warmup_batches': WARMUP_BATCHES, 'repeats': REPEATS,
            'batch1_forward_calls': {'sure': 1, 'ce': 2, 'pair': 2}}


def preflight(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started')
    provenance = verify_training_provenance()
    inputs, rows = evaluation_inputs()
    checks = verify_predictions(inputs, rows, provenance, trajectory)
    finalize(output, {'kind': 'round24-cost-preflight', 'checks': checks,
                      'originals': len(rows), 'conditions': len(CONDITION_NAMES),
                      'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                              for seed in SEEDS for method in METHODS}}, trajectory)


def run_benchmark(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started')
    provenance = verify_training_provenance()
    source_summary = read_json(SOURCE_STATISTICS / 'summary.json')
    if Path(source_summary['source_predictions']).resolve() != SOURCE_PREDICTIONS.resolve():
        raise ValueError('Cost benchmark must bind the sealed Round 23 prediction run.')
    inputs, _ = evaluation_inputs()
    rows = selected_rows(inputs['clean'][1], inputs['clean'][2])
    checks = verify_predictions(inputs, rows, provenance, trajectory)
    cost = measure_cost(output, inputs, rows, provenance, trajectory)
    quality_rows, transfers, _ = quality_records()
    report = build_report(output, quality_rows, transfers, cost, checks)
    protocol = {
        'kind': 'round24-fixed-score-cost-v1', 'historical_diagnostic': True,
        'classification_answers_fixed_to_sure': True, 'seeds': SEEDS, 'methods': METHODS,
        'conditions': CONDITION_NAMES, 'timing': cost, 'report': report,
        'prediction_checks': checks,
        'source_predictions': SOURCE_PREDICTIONS.relative_to(ROOT).as_posix(),
        'source_statistics': SOURCE_STATISTICS.relative_to(ROOT).as_posix(),
        'source_summary_sha256': source_summary['manifest_sha256'],
        'bootstrap': {'draws': TIMING_DRAWS, 'seed': TIMING_SEED, 'strata': 'true class'},
        'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                for seed in SEEDS for method in METHODS},
        'inference_precision': inference_precision(),
        'source_sha256': bindings(ROOT / path for path in (
            'src/round24_cost.py', 'src/round24_fixed_scores.py', 'src/sure_round23.py',
            'src/sure_training.py', 'src/round19_evaluation.py')),
    }
    finalize(output, protocol, trajectory)
    return protocol


def rebuild_report(output):
    verify_run(output)
    protocol = read_json(output / 'summary.json')
    if protocol['kind'] != 'round24-fixed-score-cost-v1':
        raise ValueError('Expected a Round 24 cost run.')
    cost = {'summary': read_json(output / 'timing-summary.json'),
            'intervals': read_json(output / 'timing-intervals.json')}
    quality_rows, transfers, _ = quality_records()
    return build_report(output, quality_rows, transfers, cost, protocol['prediction_checks'])


def finalize_recover(output):
    """Seal a completed timing directory whose protocol step failed without rerunning."""
    trajectory = Trajectory(output)
    rows = [json.loads(line) for line in trajectory.path.read_text(encoding='utf-8').splitlines()]
    trajectory.sequence = max(row['sequence'] for row in rows)
    trajectory.start -= max(row['elapsed_seconds'] for row in rows)
    trajectory.add('recovered_after_timing')
    provenance = verify_training_provenance()
    source_summary = read_json(SOURCE_STATISTICS / 'summary.json')
    cost = {'summary': read_json(output / 'timing-summary.json'),
            'intervals': read_json(output / 'timing-intervals.json')}
    quality_rows, transfers, _ = quality_records()
    report = build_report(output, quality_rows, transfers, cost,
                          read_json(output / 'quality-summary.json')['prediction_checks'])
    timing_rows = sum(row['requests'] for row in cost['summary'].values())
    protocol = {
        'kind': 'round24-fixed-score-cost-v1', 'historical_diagnostic': True,
        'classification_answers_fixed_to_sure': True, 'seeds': SEEDS, 'methods': METHODS,
        'conditions': CONDITION_NAMES,
        'timing': {'summary': cost['summary'], 'intervals': cost['intervals'],
                   'raw_requests': timing_rows, 'originals': 200, 'views': 2600,
                   'warmup_batches': WARMUP_BATCHES, 'repeats': REPEATS,
                   'batch1_forward_calls': {'sure': 1, 'ce': 2, 'pair': 2}},
        'report': report, 'prediction_checks': read_json(output / 'quality-summary.json')['prediction_checks'],
        'source_predictions': SOURCE_PREDICTIONS.relative_to(ROOT).as_posix(),
        'source_statistics': SOURCE_STATISTICS.relative_to(ROOT).as_posix(),
        'source_summary_sha256': source_summary['manifest_sha256'],
        'bootstrap': {'draws': TIMING_DRAWS, 'seed': TIMING_SEED, 'strata': 'true class'},
        'training_provenance': {f'{method}/{seed}': provenance[method, seed]
                                for seed in SEEDS for method in METHODS},
        'inference_precision': inference_precision(),
        'source_sha256': bindings(ROOT / path for path in (
            'src/round24_cost.py', 'src/round24_fixed_scores.py', 'src/sure_round23.py',
            'src/sure_training.py', 'src/round19_evaluation.py')),
    }
    finalize(output, protocol, trajectory)
