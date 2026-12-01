"""Compact report, figures and gate diagnostics for the light early-exit pilot."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .early_exit_light import METHODS
from .evaluate_baselines import write_csv
from .final_data import CONDITIONS, CORRUPTIONS, SEVERITIES


NAMES = {
    'A': '完整 SURE', 'B': '普通早退', 'C': '蒸馏早退',
    'D': '普通 + 门控', 'E': '蒸馏 + 门控',
}


def average(results, conditions, key, method):
    values = [results[seed][condition][key][method] for seed in results for condition in conditions]
    return float(np.mean(values))


def metric_average(results, conditions, key, method):
    return float(np.mean([results[seed][condition]['methods'][method][key]
                          for seed in results for condition in conditions]))


def timing_average(timing, key, method):
    return float(np.mean([timing[seed][method][key]['mean_ms'] for seed in timing]))


def save_figures(output, results, timing):
    figure = Figure(figsize=(9, 3.7), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    groups = [('clean',)] + [tuple(condition for condition in CONDITIONS[1:]
                                   if condition.endswith(f'-{severity}')) for severity in SEVERITIES]
    for axis, key, label in zip(axes, ('auroc', 'risk90'),
                                ('Error-detection AUROC', 'Risk at 90% coverage')):
        for method in METHODS:
            axis.plot(range(len(groups)), [metric_average(results, group, key, method) for group in groups],
                      marker='o', label=f'{method} · {NAMES[method]}')
        axis.set(xticks=range(len(groups)), xticklabels=['Clean', *map(str, SEVERITIES)],
                 xlabel='Corruption severity', ylabel=label)
        axis.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    figure.savefig(output / 'severity.png', dpi=160)

    figure = Figure(figsize=(9, 3.7), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for axis, title, conditions in zip(axes, ('CIFAR-10', 'CIFAR-10-C 宏平均'),
                                       (('clean',), CONDITIONS[1:])):
        curves = []
        for seed in results:
            for condition in conditions:
                with np.load(output / f'seed-{seed}/{condition}-predictions.npz', allow_pickle=False) as saved:
                    curves.append(saved['curves'])
        for method, curve in zip(METHODS, np.mean(curves, axis=0)):
            axis.plot(np.arange(1, len(curve) + 1) / len(curve), curve,
                      label=f'{method} · {NAMES[method]}')
        axis.axvline(.9, color='gray', linestyle=':', linewidth=1)
        axis.set(title=title, xlabel='Coverage', ylabel='Accepted error risk')
        axis.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    figure.savefig(output / 'risk-coverage.png', dpi=160)

    figure = Figure(figsize=(6.2, 4.2), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method in METHODS:
        latency = timing_average(timing, 'batch1', method)
        risk = metric_average(results, CONDITIONS[1:], 'risk90', method)
        axis.scatter(latency, risk, s=72)
        axis.annotate(f'{method} · {NAMES[method]}', (latency, risk), xytext=(5, 4),
                      textcoords='offset points')
    axis.set(xlabel='Batch 1 mean latency (ms)', ylabel='Corrupted risk@90')
    axis.grid(alpha=.25)
    figure.savefig(output / 'quality-latency.png', dpi=160)


def gate_cases(output, results):
    cases = {'retained_corrected': None, 'admitted_confident_error': None}
    for condition in reversed(CONDITIONS[1:]):
        for seed in results:
            with np.load(output / f'seed-{seed}/{condition}-predictions.npz', allow_pickle=False) as saved:
                ids, targets, routes = saved['ids'], saved['targets'], saved['routes']
                exit_logits_b, exit_logits_c = saved['exit_logits_B'], saved['exit_logits_C']
                final, probabilities = saved['final_logits'], saved['probabilities']
                from scipy.special import softmax
                final_predictions = final.argmax(1)
                for method, logits in (('D', exit_logits_b), ('E', exit_logits_c)):
                    probabilities_exit = softmax(logits.astype(np.float64), axis=1)
                    fixed = (probabilities_exit.max(1) >= .95) & (logits.argmax(1) != targets)
                    early = routes[METHODS.index(method)]
                    retained = fixed & ~early & (final_predictions == targets)
                    admitted = fixed & early
                    if cases['retained_corrected'] is None and retained.any():
                        i = np.flatnonzero(retained)[0]
                        cases['retained_corrected'] = {
                            'kind': 'retained_corrected', 'method': method, 'seed': seed,
                            'condition': condition, 'id': int(ids[i]), 'target': int(targets[i]),
                            'exit_prediction': int(logits.argmax(1)[i]), 'final_prediction': int(final[i]),
                            'exit_msp': float(probabilities_exit[i].max()), 'returned_msp': float(probabilities[METHODS.index(method), i])}
                    if cases['admitted_confident_error'] is None and admitted.any():
                        i = np.flatnonzero(admitted)[0]
                        cases['admitted_confident_error'] = {
                            'kind': 'admitted_confident_error', 'method': method, 'seed': seed,
                            'condition': condition, 'id': int(ids[i]), 'target': int(targets[i]),
                            'exit_prediction': int(logits.argmax(1)[i]), 'final_prediction': int(final[i]),
                            'exit_msp': float(probabilities_exit[i].max()), 'returned_msp': float(probabilities[METHODS.index(method), i])}
        if all(cases.values()):
            return cases
    return cases


def expansion_gate(results, timing, thresholds):
    checks = []
    for seed in results:
        macro = {method: {key: metric_average({seed: results[seed]}, CONDITIONS[1:], key, method)
                          for key in ('risk90',)} for method in METHODS}
        checks.append({
            'seed': seed,
            'clean_accuracy_drop_pp': 100 * (results[seed]['clean']['accuracy']['A']
                                             - results[seed]['clean']['accuracy']['E']),
            'corrupted_risk90_increase_pp': 100 * (macro['E']['risk90'] - macro['A']['risk90']),
            'high_confidence_095_errors_E': sum(results[seed][condition]['high_confidence']['E']['0.95']['errors']
                                                for condition in CONDITIONS[1:]),
            'high_confidence_095_errors_A': sum(results[seed][condition]['high_confidence']['A']['0.95']['errors']
                                                for condition in CONDITIONS[1:]),
            'batch1_latency_reduction': 1 - timing[seed]['E']['batch1']['mean_ms'] / timing[seed]['A']['batch1']['mean_ms'],
        })
    passed = all(row['clean_accuracy_drop_pp'] <= .30 and row['corrupted_risk90_increase_pp'] <= .20
                 and row['high_confidence_095_errors_E'] <= row['high_confidence_095_errors_A']
                 and row['batch1_latency_reduction'] >= .10 for row in checks)
    return passed, checks


def write_report(output, results, timing, fitting, thresholds, intervals):
    rows = []
    for seed, conditions in results.items():
        for condition, result in conditions.items():
            for method in METHODS:
                rows.append({'seed': seed, 'condition': condition, 'method': method,
                             'samples': result['samples'],
                             **{key: result[key][method] for key in ('accuracy', 'class_ece15')},
                             **result['methods'][method],
                             'early': result['routes'].get(method, {}).get('early', 0),
                             'early_wrong_final_correct': result['routes'].get(method, {}).get('early_wrong_final_correct', 0),
                             'early_correct_final_wrong': result['routes'].get(method, {}).get('early_correct_final_wrong', 0)})
    write_csv(output / 'metrics.csv', rows)

    high_confidence_rows = []
    for seed, conditions in results.items():
        for condition, result in conditions.items():
            for method in METHODS:
                for cutoff, values in result['high_confidence'][method].items():
                    high_confidence_rows.append({'seed': seed, 'condition': condition, 'method': method,
                                                 'msp_threshold': cutoff, **values})
    write_csv(output / 'high-confidence.csv', high_confidence_rows)

    macro = {method: {key: metric_average(results, CONDITIONS[1:], key, method)
                      for key in ('auroc', 'risk90', 'ece15', 'brier')} for method in METHODS}
    clean = {method: {key: metric_average(results, ('clean',), key, method)
                      for key in ('auroc', 'risk90')} for method in METHODS}
    gate = {method: {'fixed': sum(results[s][c]['gates'][method]['fixed_exit_confident_errors']
                                  for s in results for c in CONDITIONS[1:]),
                     'sent': sum(results[s][c]['gates'][method]['sent_to_final']
                                 for s in results for c in CONDITIONS[1:]),
                     'corrected': sum(results[s][c]['gates'][method]['final_corrected']
                                      for s in results for c in CONDITIONS[1:]),
                     'admitted': sum(results[s][c]['gates'][method]['admitted_confident_errors']
                                     for s in results for c in CONDITIONS[1:])}
            for method in ('D', 'E')}
    passed, checks = expansion_gate(results, timing, thresholds)
    cases = gate_cases(output, results)
    save_figures(output, results, timing)

    lines = ['# 轻量 early-exit：蒸馏出口与学习式门控', '',
             f'**预设保留门槛{"通过" if passed else "未通过"}。** 复用第十六轮 seed 142、242 冻结 SURE，'
             '在 layer3 后各训练两个 2,570 参数线性出口；门控只在第十八轮干净 Fit 上拟合。'
             '干净 Holdout 上四组早退率均固定为 30%，CIFAR-10-C 是历史测试条件。', '',
             '| 方法 | 受扰 AUROC ↑ | 受扰 risk@90 ↓ | 干净 AUROC ↑ | 干净 risk@90 ↓ | 受扰 ECE15 ↓ |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        lines.append(f'| {method} · {NAMES[method]} | {macro[method]["auroc"]:.5f} | '
                     f'{macro[method]["risk90"]:.3%} | {clean[method]["auroc"]:.5f} | '
                     f'{clean[method]["risk90"]:.3%} | {macro[method]["ece15"]:.3%} |')
    lines += ['', '受扰指标先按 12 个条件等权平均，再按两个 seed 等权平均。风险分数为实际返回类别的 MSP。', '']
    for pair, metrics in intervals.items():
        auc, risk = metrics['auroc'], metrics['risk90']
        lines.append(f'- {pair} 的受扰 AUROC 差为 {auc["difference"]:+.5f}，'
                     f'95% 区间 [{auc["percentile95"][0]:+.5f}, {auc["percentile95"][1]:+.5f}]；'
                     f'risk@90 差为 {100*risk["difference"]:+.3f} pp，'
                     f'区间 [{100*risk["percentile95"][0]:+.3f}, {100*risk["percentile95"][1]:+.3f}] pp。')
    lines += ['', '区间来自 2,000 次按类别分层、跨全部受扰条件与 seed 共享的原图配对 bootstrap。', '',
              '| 干净 Holdout 阈值检查 | B | C | D | E |', '| --- | ---: | ---: | ---: | ---: |']
    lines.append('| seed 142+242 平均实际早退率 | ' + ' | '.join(
        f'{np.mean([fitting[seed]["holdout"][method]["holdout_early"] / 2921 for seed in fitting]):.2%}'
        for method in ('B', 'C', 'D', 'E')) + ' |')
    lines += ['', '实际路由与高置信错误', '', '| 方法 | 受扰早退率 | 浅错深对 | 浅对深错 | 系统 MSP≥.95 错误 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        early_rate = np.mean([results[s][c]['routes'].get(method, {}).get('early', 0) / results[s][c]['samples']
                              for s in results for c in CONDITIONS[1:]])
        wrong_right = sum(results[s][c]['routes'].get(method, {}).get('early_wrong_final_correct', 0)
                          for s in results for c in CONDITIONS[1:])
        right_wrong = sum(results[s][c]['routes'].get(method, {}).get('early_correct_final_wrong', 0)
                          for s in results for c in CONDITIONS[1:])
        confident = sum(results[s][c]['high_confidence'][method]['0.95']['errors']
                        for s in results for c in CONDITIONS[1:])
        lines.append(f'| {method} · {NAMES[method]} | {early_rate:.2%} | {wrong_right} | {right_wrong} | {confident} |')
    lines += ['', '固定出口 MSP≥.95 错误集合上，门控的分流结果如下。', '',
              '| 门控 | 固定错误数 | 送回深层 | 深层纠正 | 放行的浅层高置信错误 |', '| --- | ---: | ---: | ---: | ---: |']
    for method in ('D', 'E'):
        lines.append(f'| {method} | {gate[method]["fixed"]} | {gate[method]["sent"]} | '
                     f'{gate[method]["corrected"]} | {gate[method]["admitted"]} |')
    lines += ['', '真实条件计时使用同一批 200 张类别均衡原图及其 13 个视图。', '',
              '| 方法 | batch 1 均值 ms | batch 1 p95 ms | batch 1 节省 | batch 128 吞吐 img/s |',
              '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        baseline = timing_average(timing, 'batch1', 'A')
        latency = timing_average(timing, 'batch1', method)
        throughput = np.mean([timing[s][method]['batch128']['throughput_images_per_second'] for s in timing])
        saving = 1 - latency / baseline
        lines.append(f'| {method} | {latency:.3f} | {np.mean([timing[s][method]["batch1"]["p95_ms"] for s in timing]):.3f} | '
                     f'{saving:.2%} | {throughput:.1f} |')
    lines += ['', '| seed | 干净 acc 差 pp | 受扰 risk@90 差 pp | HC.95 错误 E/A | batch1 节省 |', '| --- | ---: | ---: | ---: | ---: |']
    for row in checks:
        lines.append(f'| {row["seed"]} | {row["clean_accuracy_drop_pp"]:+.3f} | '
                     f'{row["corrupted_risk90_increase_pp"]:+.3f} | '
                     f'{row["high_confidence_095_errors_E"]}/{row["high_confidence_095_errors_A"]} | '
                     f'{row["batch1_latency_reduction"]:.2%} |')
    lines += ['', '![扰动强度下的质量](severity.png)', '', '![风险覆盖率曲线](risk-coverage.png)', '',
              '![质量—时延分布](quality-latency.png)', '', '门控配对案例（类别为 CIFAR-10 的 0–9 标签）。', '']
    labels = {'retained_corrected': '门控留下后深层纠正', 'admitted_confident_error': '门控放行浅层高置信错误'}
    for key, case in cases.items():
        if case is None:
            lines.append(f'- **{labels[key]}**：0 例。')
        else:
            lines.append(f'- **{labels[key]}**。{case["method"]}，seed {case["seed"]}，{case["condition"]}，'
                         f'ID {case["id"]}。真类 {case["target"]}，浅层预测 {case["exit_prediction"]}，'
                         f'深层预测 {case["final_prediction"]}，浅层 MSP {case["exit_msp"]:.4f}，'
                         f'返回 MSP {case["returned_msp"]:.4f}。')
    lines += ['', '每个 seed 拟合正例：' + '；'.join(
        f'seed {seed} D={fitting[seed]["gates"]["D"]["exit_wrong_final_correct"]}，'
        f'E={fitting[seed]["gates"]["E"]["exit_wrong_final_correct"]}' for seed in fitting) + '。', '',
              '逐图预测、接受集合、阈值、出口和门控参数、逐条件指标与计时保存在本地运行目录。'
              'AUROC、risk@90 和接受集合由保存预测独立复算。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'kind': 'round20-light-early-exit-pilot', 'historical_test': True,
            'new_backbone_training_epochs': 0, 'new_gpu_backward_epochs': 0,
            'macro': macro, 'clean': clean, 'paired_intervals': intervals,
            'gate_totals': gate, 'expansion_gate': passed, 'gate_checks': checks,
            'cases': cases, 'fitting': fitting, 'timing': timing, 'conditions': results}
