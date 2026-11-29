"""Round19 B3 tables, paired cases and scientific figures."""

from collections import Counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .evaluate_baselines import write_csv, write_json
from .round19_evaluation import DEV, HISTORY, METHODS
from .round19_statistics import audit_gate, expansion_gate, paired_bootstrap
from .sure_round19 import HIGH_THRESHOLDS, SEEDS, VARIANTS


LABELS = {'sure': 'SURE', 'no_crl': 'SURE without CRL', 'coverage_rank': 'Coverage ranking',
          'soft_aurc': 'Differentiable risk', 'selective': 'Selective head',
          'selective_msp': 'Selective model (MSP)'}
CASE_LABELS = {'corrected': '类别纠正', 'below_threshold': '仍错误，MSP 降到阈值以下',
               'high_rejected': '仍高置信，被拒绝', 'high_accepted': '仍高置信，被放行',
               'new_high_error': '新引入高置信错误'}


def measure(records, method, conditions, field):
    values = [records[seed, condition, method][0][field] for seed in SEEDS for condition in conditions]
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def high_summary(records, method, conditions, threshold):
    rows = [records[seed, condition, method][0] for seed in SEEDS for condition in conditions]
    h = [row[f'high_{threshold}'] for row in rows]
    n, preds, errors = sum(r['N'] for r in rows), sum(r['H'] for r in h), sum(r['E'] for r in h)
    return {'N': n, 'H': preds, 'E': errors, 'E/N': errors / n, 'H/N': preds / n,
            'E/H': errors / preds if preds else None,
            'accepted_high_errors': sum(r['accepted_high_errors'] for r in h)}


def paired_cases(records):
    cases = []
    matrix = {}
    for seed in SEEDS:
        for condition in (*DEV, *HISTORY):
            _, base = records[seed, condition, 'sure']
            for method in VARIANTS[1:]:
                _, cand = records[seed, condition, method]
                for k in ('ids', 'targets', 'groups'):
                    np.testing.assert_array_equal(base[k], cand[k])
                accepted = cand[f'{method}_accepted']
                for threshold in HIGH_THRESHOLDS:
                    baseline = base['errors'] & (base['msp'] >= threshold)
                    candidate = cand['errors'] & (cand['msp'] >= threshold)
                    masks = {
                        'corrected': baseline & ~cand['errors'],
                        'below_threshold': baseline & cand['errors'] & ~candidate,
                        'high_rejected': baseline & candidate & ~accepted,
                        'high_accepted': baseline & candidate & accepted,
                        'new_high_error': ~baseline & candidate,
                    }
                    counter = Counter({k: int(v.sum()) for k, v in masks.items()})
                    if sum(counter[k] for k in tuple(masks)[:4]) != int(baseline.sum()):
                        raise ValueError('Baseline case transitions are not exhaustive.')
                    if sum(counter[k] for k in tuple(masks)[2:]) != int(candidate.sum()):
                        raise ValueError('Candidate high-confidence cases do not reconcile.')
                    if condition in DEV:
                        matrix.setdefault(f'{condition}/{method}/{threshold}', Counter()).update(counter)
                    for name, mask in masks.items():
                        for i in np.flatnonzero(mask):
                            cases.append({'seed': seed, 'condition': condition, 'method': method, 'threshold': threshold,
                                          'outcome': name, 'id': int(base['ids'][i]), 'target': int(base['targets'][i]),
                                          'baseline_class': int(base['prediction'][i]), 'candidate_class': int(cand['prediction'][i]),
                                          'baseline_msp': float(base['msp'][i]), 'candidate_msp': float(cand['msp'][i]),
                                          'baseline_accepted': bool(base['sure_accepted'][i]),
                                          'candidate_accepted': bool(accepted[i])})
    return cases, matrix


def save_figures(output, records):
    figure = Figure(figsize=(11, 4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    for ax, domains, title in zip(axes, (DEV[1:], HISTORY[1:]), ('Paired validation corruption', 'CIFAR-10-C macro')):
        for method in METHODS:
            curves = [records[s, c, method][1][f'{method}_curve'] for s in SEEDS for c in domains]
            curve = np.mean(curves, axis=0)
            ax.plot(np.arange(1, len(curve) + 1) / len(curve), curve, label=LABELS[method],
                    linestyle='--' if method == 'selective_msp' else '-')
        ax.axvline(.9, color='grey', linewidth=1)
        ax.set(title=title, xlabel='Coverage', ylabel='Error risk among accepted predictions')
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    figure.savefig(output / 'risk-coverage.png', dpi=160)

    figure = Figure(figsize=(11, 4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    stages = [('test-clean',)] + [tuple(c for c in HISTORY[1:] if c.endswith(f'-{s}')) for s in (1, 3, 5)]
    for method in METHODS:
        axes[0].plot(range(4), [100 * measure(records, method, g, 'risk90') for g in stages],
                     marker='o', label=LABELS[method], linestyle='--' if method == 'selective_msp' else '-')
    for method in VARIANTS:
        axes[1].plot(range(4), [1000 * high_summary(records, method, g, .95)['E/N'] for g in stages],
                     marker='o', label=LABELS[method])
    for ax, label in zip(axes, ('Risk at 90% coverage (%)', 'Errors with MSP ≥ 0.95 per 1,000 predictions')):
        ax.set(xticks=range(4), xticklabels=('Clean', '1', '3', '5'), xlabel='Corruption severity', ylabel=label)
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    figure.savefig(output / 'severity.png', dpi=160)


def pct(value):
    return '—' if value is None else f'{value:.3%}'


def finish_analysis(output, records, checkpoints):
    gate = expansion_gate(records, VARIANTS[1:], *DEV)
    audit_gate(records, gate, *DEV)
    intervals = paired_bootstrap(output, records, DEV, METHODS)
    historical_bootstrap = output / 'bootstrap-history'
    historical_bootstrap.mkdir()
    intervals.update(paired_bootstrap(historical_bootstrap, records, HISTORY, METHODS, corruption_macro=True))
    cases, transitions = paired_cases(records)
    if cases:
        write_csv(output / 'paired-cases.csv', cases)
    metrics, high_table = [], []
    for (seed, condition, method), (row, _) in records.items():
        metrics.append({'seed': seed, 'condition': condition, 'method': method,
                        **{k: v for k, v in row.items() if not k.startswith('high_')}})
        for threshold in HIGH_THRESHOLDS:
            high_table.append({'seed': seed, 'condition': condition, 'method': method, 'threshold': threshold,
                               'N': row['N'], **row[f'high_{threshold}']})
    write_csv(output / 'metrics.csv', metrics)
    write_csv(output / 'high-confidence.csv', high_table)
    write_json(output / 'intervals.json', intervals)
    save_figures(output, records)
    passed = [LABELS[m] for m, g in gate.items() if g['pass']]
    hours = sum(c['training_seconds'] for c in checkpoints.values() if not c['reused']) / 3600
    lines = ['# 第十九轮 SURE 高置信错误预实验', '',
             f'完成五组、两个固定种子的对照。四组变体共八次新训练，训练循环耗时 {hours:.2f} GPU 小时。'
             f'达到预设扩展门槛的组别为 {", ".join(passed) if passed else "无"}。'
             '开发验证使用 3,901 张原图及其模拟受扰版本。历史评价使用 2,000 张固定原图及 12 个 CIFAR-10-C 条件。', '',
             '| 计算风险的分数 | 干净验证准确率 | 受扰验证 risk@90 ↓ | 受扰验证 AUROC ↑ | 历史 CIFAR-10-C risk@90 ↓ | 门槛 |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    for method in METHODS:
        label = ('通过' if gate[method]['pass'] else '未通过') if method in gate else '—'
        auroc = measure(records, method, DEV[1:], 'auroc')
        lines.append(f'| {LABELS[method]} | {pct(measure(records, method, DEV[:1], "accuracy"))} | '
                     f'{pct(measure(records, method, DEV[1:], "risk90"))} | '
                     f'{f"{auroc:.5f}" if auroc is not None else "—"} | '
                     f'{pct(measure(records, method, HISTORY[1:], "risk90"))} | {label} |')
    lines.extend(['', '受扰验证在每个 seed 保留 3,511 张，风险按两个 seed 等权平均。'
                  '选择头与同一分类器的 MSP 共用分类答案和高置信定义，接受集合以各自分数计算。', '',
                  '| 受扰验证方法 | MSP 阈值 | 高置信错误 / 高置信预测 | 每千次预测的高置信错误 | 高置信预测比例 | 高置信内错误率 | 90% 接受内高置信错误 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for method in METHODS:
        for t in HIGH_THRESHOLDS:
            r = high_summary(records, method, DEV[1:], t)
            lines.append(f'| {LABELS[method]} | {t:.2f} | {r["E"]} / {r["H"]} | {1000*r["E/N"]:.2f} | '
                         f'{pct(r["H/N"])} | {pct(r["E/H"])} | {r["accepted_high_errors"]} |')
    lines.extend(['', '上表分母为每种方法的 7,802 次预测，其他条件见 [逐条件高置信计数](high-confidence.csv)。', '',
                  '| 方法相对 SURE | 受扰 risk@90 差（百分点） | 95% 配对区间（百分点） | 门槛失败项 |',
                  '| --- | ---: | ---: | --- |'])
    criteria = {'risk90': '受扰 risk@90', 'high_confidence': '高置信错误',
                'clean_accuracy': '干净准确率', 'better_than_no_crl': '相对去 CRL 的增量'}
    for method in VARIANTS[1:]:
        delta = intervals[DEV[1]][f'{method} minus sure']['risk90']
        lo, hi = delta['interval95']
        failed = '、'.join(criteria[k] for k, ok in gate[method]['conditions'].items() if not ok) or '—'
        lines.append(f'| {LABELS[method]} | {100*delta["delta"]:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {failed} |')
    lines.extend(['', '区间来自 2,000 次类别内近重复组配对 bootstrap，条件于这两个固定模型种子。'
                  '历史 CIFAR-10-C 的 12 个条件共享原图抽样，宏平均差值区间随表保存。'
                  '稀疏阈值下无分母的抽样会标为无定义，并在区间记录中报告有效抽样数。', '',
                  '![风险覆盖率曲线](risk-coverage.png)', '', '![扰动强度对风险与高置信错误的影响](severity.png)',
                  '', '| 配对受扰验证（MSP ≥ 0.95） | 类别纠正 | 置信度降低 | 仍高置信但拒绝 | 仍高置信且放行 | 新引入 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for method in VARIANTS[1:]:
        counts = transitions[f'{DEV[1]}/{method}/0.95']
        lines.append('| ' + LABELS[method] + ' | ' + ' | '.join(str(counts[k]) for k in CASE_LABELS) + ' |')
    lines.extend(['', '案例按原图 ID 配对，以下每类至多展示一个受扰验证例。'])
    for key, label in CASE_LABELS.items():
        candidates = [r for r in cases if r['outcome'] == key and r['condition'] == DEV[1] and r['threshold'] == .95]
        if candidates:
            row = min(candidates, key=lambda x: (x['id'], x['seed'], x['method']))
            lines.append(f'- {label}。原图 {row["id"]}，seed {row["seed"]}，{LABELS[row["method"]]}。'
                         f'真类 {row["target"]}，预测 {row["baseline_class"]} → {row["candidate_class"]}，'
                         f'MSP {row["baseline_msp"]:.4f} → {row["candidate_msp"]:.4f}。')
    lines.extend(['', '完整 [逐 seed 指标](metrics.csv)、[区间](intervals.json)及所有逐图输出保存在本次运行目录。'])
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'kind': 'round19-pilot-complete-v1', 'gate': gate, 'cases': len(cases), 'new_gpu_training_runs': 8,
            'new_training_gpu_hours': hours, 'checkpoints': checkpoints, 'sample_audit': True,
            'validation_and_historical_conditions': list((*DEV, *HISTORY)), 'bootstrap_draws': 2000}
