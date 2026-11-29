"""Compact report and figures for the frozen SURE head pilot."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .evaluate_baselines import write_csv
from .final_data import CONDITIONS, CORRUPTIONS, SEVERITIES
from .sure_head_metrics import METHODS


NAMES = {'A': 'SURE + MSP', 'B': 'MSP-only head', 'C': 'MSP + PCA head'}


def average(results, conditions, key, method=None):
    rows = [results[seed][condition] for seed in results for condition in conditions]
    values = [r[key] if method is None else r['methods'][method][key] for r in rows]
    return float(np.mean(values))


def save_plots(output, results):
    figure = Figure(figsize=(9, 3.7), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    groups = [('clean',)] + [tuple(c for c in CONDITIONS[1:] if c.endswith(f'-{s}')) for s in SEVERITIES]
    for axis, metric, label in zip(axes, ('auroc', 'risk90'), ('Error-detection AUROC', 'Risk at 90% coverage')):
        for method in METHODS:
            axis.plot(range(len(groups)), [average(results, g, metric, method) for g in groups],
                      marker='o', label=NAMES[method])
        axis.set(xticks=range(len(groups)), xticklabels=['Clean', *map(str, SEVERITIES)],
                 xlabel='Corruption severity', ylabel=label)
        axis.grid(alpha=.25)
    axes[0].legend()
    figure.savefig(output / 'severity.png', dpi=160)

    figure = Figure(figsize=(9, 3.7), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for axis, title, conditions in zip(axes, ('CIFAR-10', 'CIFAR-10-C macro average'),
                                      (CONDITIONS[:1], CONDITIONS[1:])):
        curves = []
        for seed in results:
            for condition in conditions:
                with np.load(output / f'seed-{seed}/{condition}-predictions.npz', allow_pickle=False) as saved:
                    curves.append(saved['curves'])
        for method, curve in zip(METHODS, np.mean(curves, axis=0)):
            axis.plot(np.arange(1, len(curve) + 1) / len(curve), curve, label=NAMES[method])
        axis.axvline(.9, color='gray', linestyle=':', linewidth=1)
        axis.set(title=title, xlabel='Coverage', ylabel='Error risk among accepted predictions')
        axis.grid(alpha=.25)
    axes[0].legend()
    figure.savefig(output / 'risk-coverage.png', dpi=160)


def paired_cases(output, results):
    cases = {}
    for condition in reversed(CONDITIONS[1:]):
        for seed in results:
            folder = output / f'seed-{seed}'
            with (np.load(folder / 'clean-predictions.npz', allow_pickle=False) as clean,
                  np.load(folder / f'{condition}-predictions.npz', allow_pickle=False) as corrupt):
                np.testing.assert_array_equal(clean['ids'], corrupt['ids'])
                changes = results[seed][condition]['C_vs_A']
                for kind, ids in changes.items():
                    rows = np.flatnonzero(np.isin(corrupt['ids'], ids) & ~clean['errors'])
                    if kind in cases or not len(rows):
                        continue
                    i = rows[0]
                    cases[kind] = {'id': int(clean['ids'][i]), 'seed': seed, 'condition': condition,
                                   'target': int(clean['targets'][i]),
                                   'clean_prediction': int(clean['prediction'][i]),
                                   'corrupt_prediction': int(corrupt['prediction'][i]),
                                   'clean_A_C': clean['probabilities'][[0, 2], i].tolist(),
                                   'corrupt_A_C': corrupt['probabilities'][[0, 2], i].tolist()}
        if len(cases) == 2:
            break
    return cases


def write_report(output, results, costs, fitting, intervals):
    rows = []
    for seed, conditions in results.items():
        for condition, row in conditions.items():
            for method, metrics in row['methods'].items():
                base = {k: row[k] for k in ('samples', 'errors', 'correct', 'accuracy', 'class_ece15')}
                rows.append(dict(seed=seed, condition=condition, method=method, **base, **metrics))
    write_csv(output / 'metrics.csv', rows)
    macro = {method: {metric: average(results, CONDITIONS[1:], metric, method)
                      for metric in ('auroc', 'risk90', 'ece15', 'brier')} for method in METHODS}
    seed_macro = {seed: {method: {metric: average({seed: results[seed]}, CONDITIONS[1:], metric, method)
                                 for metric in ('auroc', 'risk90')} for method in METHODS} for seed in results}
    for comparison, metrics in intervals.items():
        left, right = comparison.split('-')
        for metric, interval in metrics.items():
            np.testing.assert_allclose(interval['difference'], macro[left][metric] - macro[right][metric],
                                       atol=1e-14, rtol=0)
    accepted_errors = {m: sum(results[s][c]['methods'][m]['accepted_errors']
                              for s in results for c in CONDITIONS[1:]) for m in METHODS}
    # Every corrupted seed-condition cell accepts 1,800 images.
    passed = (all(row['C']['auroc'] > max(row['A']['auroc'], row['B']['auroc']) for row in seed_macro.values())
              and accepted_errors['C'] <= accepted_errors['A'])
    cases = paired_cases(output, results)
    save_plots(output, results)
    lines = [
        '# SURE 冻结特征错误预测头预实验', '',
        f'**扩展门槛{"通过" if passed else "未通过"}。** 两个 SURE 权重冻结，两个线性头分别用每个权重在'
        '同一批 2,926 张干净拟合原图上产生的特征训练。CIFAR-10-C 使用历史条件与固定配对测试子集，'
        '每类 200 张原图，共 2,000 张。受扰结果在两组权重的头全部冻结后才读取。', '',
        '| 方法 | 受扰 AUROC ↑ | 受扰 risk@90 ↓ | 干净 AUROC ↑ | 干净 risk@90 ↓ | 受扰错误 ECE15 ↓ | 受扰错误 Brier ↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method, row in macro.items():
        clean_auc = average(results, ('clean',), 'auroc', method)
        clean_risk = average(results, ('clean',), 'risk90', method)
        lines.append(f'| {method} · {NAMES[method]} | {row["auroc"]:.5f} | {row["risk90"]:.3%} | '
                     f'{clean_auc:.5f} | {clean_risk:.3%} | {row["ece15"]:.3%} | {row["brier"]:.5f} |')
    lines += ['', '表中受扰指标先按 12 个条件等权平均，再按 seed 等权平均。risk@90 每个测试条件接受 1,800 张。'
              '错误概率校准采用 15 个等宽箱。', '']
    for comparison, metrics in intervals.items():
        a, r = metrics['auroc'], metrics['risk90']
        alo, ahi = a['percentile95']
        rlo, rhi = r['percentile95']
        lines.append(f'- {comparison} 的受扰 AUROC 差为 {a["difference"]:+.5f}，95% 区间 [{alo:+.5f}, {ahi:+.5f}]。'
                     f'risk@90 差为 {100*r["difference"]:+.3f} 个百分点，区间 [{100*rlo:+.3f}, {100*rhi:+.3f}]。')
    lines += ['', '区间来自 2,000 次按类别分层的原图配对 bootstrap，受扰条件和两个固定 seed 共享抽样。', '']
    for seed, row in seed_macro.items():
        lines.append(f'- Seed {seed} 的 C−A / C−B 受扰 AUROC 差为 '
                     f'{row["C"]["auroc"]-row["A"]["auroc"]:+.5f} / {row["C"]["auroc"]-row["B"]["auroc"]:+.5f}。'
                     f'拟合识错标签 {fitting[seed]["errors"]}/{fitting[seed]["samples"]}，'
                     f'独立干净 holdout 错误 {results[seed]["holdout"]["errors"]}/{results[seed]["holdout"]["samples"]}。')
    if not passed:
        accepted_events = sum(results[s][c]['methods']['A']['accepted'] for s in results for c in CONDITIONS[1:])
        lines += ['', f'C 在 {accepted_events:,} 个受扰接受事件中放行 {accepted_errors["C"]:,} 个错误，'
                  f'A 放行 {accepted_errors["A"]:,} 个。各类干扰的 C−A 差值如下。', '',
                  '| 干扰 | AUROC 差 | 90% 覆盖率接受错误数差 |',
                  '| --- | ---: | ---: |']
        for corruption in CORRUPTIONS:
            group = tuple(c for c in CONDITIONS[1:] if c.startswith(f'{corruption}-'))
            auc_delta = average(results, group, 'auroc', 'C') - average(results, group, 'auroc', 'A')
            errors_delta = sum(results[s][c]['methods']['C']['accepted_errors']
                               - results[s][c]['methods']['A']['accepted_errors'] for s in results for c in group)
            lines.append(f'| {corruption} | {auc_delta:+.5f} | {errors_delta:+d} |')
    lines += ['', '分类准确率及分类 MSP ECE15 在 A/B/C 间共享。干净和强度 1、3、5 的两 seed 平均值如下。', '',
              '| 条件 | 分类 Accuracy | 分类 ECE15 |', '| --- | ---: | ---: |']
    for label, group in [('干净', ('clean',)), *((str(s), tuple(c for c in CONDITIONS[1:] if c.endswith(f'-{s}')))
                                      for s in SEVERITIES)]:
        lines.append(f'| {label} | {average(results, group, "accuracy"):.3%} | '
                     f'{average(results, group, "class_ece15"):.3%} |')
    lines += ['', '![强度下的识错 AUROC 与 risk@90](severity.png)', '',
              '![完整风险覆盖率曲线](risk-coverage.png)', '', '同图配对案例，类别采用 CIFAR-10 的 0–9 标签。'
              '风险值按 A、C 的顺序列出。', '']
    for kind, case in cases.items():
        action = '新增拦截' if kind == 'caught' else '新放行'
        a, c = case['clean_A_C']
        b, d = case['corrupt_A_C']
        lines.append(f'- **{action}**。ID {case["id"]}，seed {case["seed"]}，{case["condition"]}。'
                     f'真实类别 {case["target"]}，预测从 {case["clean_prediction"]} 变为 {case["corrupt_prediction"]}。'
                     f'干净风险 {a:.3f}/{c:.3f}，受扰风险 {b:.3f}/{d:.3f}。')
    for seed, values in costs.items():
        view_count = sum(v['views'] for v in values.values())
        seconds = sum(v['seconds'] for v in values.values())
        peak = max((v['peak_cuda_allocated_bytes'] or 0) for v in values.values())
        lines += ['', f'Seed {seed} 提取 {view_count:,} 个视图用时 {seconds:.2f} 秒（含缓存写盘），'
                      f'峰值 CUDA 分配 {peak / 2**20:.1f} MiB，CPU 拟合 {fitting[seed]["cpu_fit_seconds"]:.2f} 秒。']
    lines += ['', '逐条件接受数、错误数和指标见 [metrics.csv](metrics.csv)。逐图分数、接受集合、'
              '头参数与样本清单保存在运行目录。AUROC、risk@90、接受集合和曲线由保存预测独立复算，'
              '宏平均差值与 bootstrap 的原始样本结果交叉核对。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'kind': 'round18-sure-frozen-error-head-pilot', 'historical_test': True, 'new_gpu_training_epochs': 0,
            'macro': macro, 'seed_macro': seed_macro, 'paired_intervals': intervals, 'expansion_gate': passed,
            'corrupted_accepted_errors': accepted_errors,
            'cases': cases, 'fitting': fitting, 'extraction': costs, 'conditions': results}
