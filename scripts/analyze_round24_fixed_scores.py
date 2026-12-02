"""Evaluate frozen external scores while keeping every SURE answer fixed."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize
from src.round14_data import read_json
from src.sure_round23 import checkpoint_paths, verify_training_provenance
from src.round24_fixed_scores import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CONDITIONS, SCORE_METHODS, SEEDS,
    SHIFTED_CONDITIONS, bootstrap_macro_risk, bootstrap_multiplicity,
    condition_analysis, interval_summary, load_aligned_pair,
)


SCORERS = {'sure_msp': 'sure', 'pair_fixed': 'pair', 'ce_fixed': 'ce'}
SOURCE_PREDICTIONS = Path('outputs/experiments/round23/runs/generalization-20261202-v1')
SOURCE_STATISTICS = Path('outputs/experiments/round23/runs/generalization-20261202-v9-continue')


def verify_frozen_inputs():
    summary = read_json(SOURCE_STATISTICS / 'summary.json')
    if summary.get('kind') != 'round23-frozen-continuation':
        raise ValueError('Round 24 requires the sealed Round 23 continuation run.')
    source = Path(summary['source_predictions']).resolve()
    if source != SOURCE_PREDICTIONS.resolve():
        raise ValueError('Round 23 statistics do not bind the expected prediction run.')
    verify_training_provenance()
    trajectory = [json.loads(line) for line in
                  (SOURCE_STATISTICS / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    if not any(row.get('event') == 'completed_analysis' for row in trajectory):
        raise ValueError('Round 23 continuation trajectory is incomplete.')
    return summary


def build_plot_fonts():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False


def make_plots(output, items):
    build_plot_fonts()
    curves = {method: [] for method in SCORE_METHODS}
    for condition in SHIFTED_CONDITIONS:
        for seed in SEEDS:
            for method in SCORE_METHODS:
                curves[method].append(items[condition][seed][method]['curve'])
    fig, axis = plt.subplots(figsize=(7, 4.5), layout='constrained')
    coverage = np.arange(1, len(items[SHIFTED_CONDITIONS[0]][SEEDS[0]]['sure_msp']['curve']) + 1) / 2000
    labels = {'sure_msp': 'A · SURE MSP', 'pair_fixed': 'B · SURE答案+pair评分',
              'ce_fixed': 'C · SURE答案+CE评分'}
    for method in SCORE_METHODS:
        axis.plot(coverage, np.mean(curves[method], axis=0) * 100, label=labels[method])
    axis.set(xlabel='覆盖率', ylabel='接受集错误率 (%)', xlim=(0, 1),
             title='固定答案外部评分：新增扰动平均')
    axis.grid(alpha=.2)
    axis.legend()
    fig.savefig(output / 'risk-coverage.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout='constrained', sharey=True)
    for axis, kind in zip(axes, ('impulse_noise', 'snow', 'contrast', 'pixelate')):
        for method in SCORE_METHODS:
            values = [np.mean([items[f'{kind}-{severity}'][seed][method]['metrics']['risk_at_90']
                               for seed in SEEDS]) * 100 for severity in (1, 3, 5)]
            axis.plot((1, 3, 5), values, marker='o', label=labels[method])
        axis.set(title=kind, xlabel='severity', xticks=(1, 3, 5))
        axis.grid(alpha=.2)
    axes[0].set_ylabel('risk@90 (%)')
    axes[-1].legend()
    fig.savefig(output / 'risk-by-severity.png', dpi=160)
    plt.close(fig)


def transfer_cases(items, method='ce_fixed', threshold=.95):
    result = {'new_intercepted': [], 'new_released': []}
    for condition in SHIFTED_CONDITIONS:
        for seed in SEEDS:
            base = items[condition][seed]['sure_msp']
            candidate = items[condition][seed][method]
            selected = base['errors'] & (base['confidence'] >= threshold)
            for kind, mask in (('new_intercepted', selected & base['accepted90'] & ~candidate['accepted90']),
                               ('new_released', selected & ~base['accepted90'] & candidate['accepted90'])):
                for index in np.flatnonzero(mask):
                    result[kind].append({
                        'seed': seed, 'condition': condition, 'id': int(base['ids'][index]),
                        'target': int(base['targets'][index]), 'prediction': int(base['prediction'][index]),
                        'sure_confidence': float(base['confidence'][index]),
                        f'{method}_confidence': float(candidate['confidence'][index]),
                    })
    return result


def build_report(output, gate, intervals, metrics_rows, cases):
    macro_rows = [row for row in metrics_rows if row['condition'] != 'clean']
    methods = SCORE_METHODS
    macro = {method: {} for method in methods}
    for method in methods:
        rows = [row for row in macro_rows if row['method'] == method]
        macro[method] = {key: float(np.mean([row[key] for row in rows]))
                         for key in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95',
                                     'error_auroc', 'ece_15_bins')}
        macro[method]['H_at_0.95'] = int(sum(row['H_at_0.95'] for row in rows))
        macro[method]['E_at_0.95'] = int(sum(row['E_at_0.95'] for row in rows))
    clean = {method: float(np.mean([row['risk_at_90'] for row in metrics_rows
                                    if row['condition'] == 'clean' and row['method'] == method]))
             for method in methods}
    labels = {'sure_msp': 'A · SURE MSP', 'pair_fixed': 'B · SURE答案+pair评分',
              'ce_fixed': 'C · SURE答案+CE评分'}
    lines = [
        '# Round 24：固定 SURE 答案的外部评分诊断', '',
        '分类答案和错误标签仍来自冻结 SURE；候选高置信判断用另一个冻结模型给该答案的概率。'
        '本轮不加载权重、不训练、不新增 GPU 推理。新增四类扰动是 Round 23 已封存预测上的配对诊断。', '',
        '| 评分 | 干净 risk@90 | 受扰 accuracy | risk@80 | risk@90 | risk@95 | error AUROC | ECE15 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method in methods:
        row = macro[method]
        lines.append(f"| {labels[method]} | {clean[method]:.4%} | {row['accuracy']:.4%} | "
                     f"{row['risk_at_80']:.4%} | {row['risk_at_90']:.4%} | {row['risk_at_95']:.4%} | "
                     f"{row['error_auroc']:.5f} | {row['ece_15_bins']:.4%} |")
    lines += ['', '| 比较 | seed 142 差 | seed 242 差 | 宏平均差 | 95% 配对区间 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for method in ('pair_fixed', 'ce_fixed'):
        row = intervals[f'{method} minus sure_msp']
        lines.append(f"| {labels[method]} − A | {100*row['delta_by_seed'][0]:+.4f} pp | "
                     f"{100*row['delta_by_seed'][1]:+.4f} pp | {100*row['mean_delta']:+.4f} pp | "
                     f"[{100*row['interval95'][0]:+.4f}, {100*row['interval95'][1]:+.4f}] pp |")
    lines += ['', '| 高置信（≥0.95） | H | E | E/H | 90%接受内E |', '| --- | ---: | ---: | ---: | ---: |']
    for method in methods:
        rows = [row for row in metrics_rows if row['condition'] != 'clean' and row['method'] == method]
        accepted_e = sum(row['accepted_high_errors_at_0.95'] for row in rows)
        h, e = macro[method]['H_at_0.95'], macro[method]['E_at_0.95']
        ratio = f'{e/h:.4%}' if h else '不适用'
        lines.append(f"| {labels[method]} | {h} | {e} | {ratio} | {accepted_e} |")
    lines += ['', f"预设拒答门槛：**{'通过' if gate['ce_fixed']['pass'] else '未通过'}**。"
              f"CE 固定答案评分的宏平均 risk@90 变化 {100*intervals['ce_fixed minus sure_msp']['mean_delta']:+.4f} pp；"
              '干净分类 accuracy 按构造与 SURE 逐位相同。', '',
              '## 基准高置信错例转移（CE 评分相对 SURE MSP）', '',
              f"- A 拒绝、C 放行的高置信错误事件：{len(cases['new_released'])}。",
              f"- A 放行、C 新拦住的高置信错误事件：{len(cases['new_intercepted'])}。"]
    for kind, title in (('new_intercepted', '新拦截'), ('new_released', '新放行')):
        example = min(cases[kind], key=lambda row: (row['condition'], row['id'])) if cases[kind] else None
        if example:
            lines.append(f"- {title}案例：seed {example['seed']}，{example['condition']}，原图 {example['id']}；"
                         f"真实/预测 {example['target']}/{example['prediction']}；"
                         f"分数 {example['sure_confidence']:.4f} → {example['ce_fixed_confidence']:.4f}。")
        else:
            lines.append(f'- {title}案例：零例。')
    lines += ['', '区间是 2,000 次真实类别内近重复组配对 bootstrap；同一次重抽复用于全部条件、方法和 seed。'
              '结论只条件于 Round 23 的八份固定权重、2,000 张固定原图和新增扰动视图。', '',
              '![风险覆盖率](risk-coverage.png)', '', '![扰动强度](risk-by-severity.png)', '',
              '```powershell', f'python -m scripts.analyze_round24_fixed_scores --output {output.as_posix()}',
              '```', '']
    (output / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def run_analysis(output, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    source_summary = verify_frozen_inputs()
    trajectory.add('started', source_predictions=str(SOURCE_PREDICTIONS),
                   source_statistics=str(SOURCE_STATISTICS))
    items = {condition: {seed: {} for seed in SEEDS} for condition in CONDITIONS}
    metrics_rows = []
    answers_preserved = True
    for condition in CONDITIONS:
        for seed in SEEDS:
            loaded = {}
            for method, scorer in SCORERS.items():
                loaded[method] = load_aligned_pair(SOURCE_PREDICTIONS, seed, condition, scorer)
                # All candidates must preserve the exact SURE classifier answer.
                same_answer = np.array_equal(loaded[method]['prediction'],
                                             loaded['sure_msp']['prediction'])
                np.testing.assert_array_equal(loaded[method]['prediction'],
                                              loaded['sure_msp']['prediction'])
                answers_preserved &= bool(same_answer)
                metrics, accepted90, curve = condition_analysis(loaded[method])
                items[condition][seed][method] = {**loaded[method], 'metrics': metrics,
                                                  'accepted90': accepted90, 'curve': curve}
                metrics_rows.append({'condition': condition, 'seed': seed, 'method': method, **metrics})
        print(f'analyzed {condition}', flush=True)
    write_csv(output / 'metrics.csv', metrics_rows)

    first = items['clean'][SEEDS[0]]['sure_msp']
    multiplicity, unique, group_labels, inverse = bootstrap_multiplicity(
        first['targets'], first['groups'], bootstrap_draws, bootstrap_seed)
    for seed in SEEDS:
        saved = items['clean'][seed]['sure_msp']
        np.testing.assert_array_equal(saved['targets'], first['targets'])
        np.testing.assert_array_equal(saved['groups'], first['groups'])
    orders = {method: {seed: [np.lexsort((tie_keys_local(items[c][seed][method]['ids']),
                                              items[c][seed][method]['error_score']))
                               for c in SHIFTED_CONDITIONS]
                       for seed in SEEDS}
              for method in SCORE_METHODS}
    errors = {method: {seed: [items[c][seed][method]['errors'] for c in SHIFTED_CONDITIONS]
                       for seed in SEEDS} for method in SCORE_METHODS}
    draws = bootstrap_macro_risk(orders, errors, multiplicity, inverse)
    np.savez_compressed(output / 'bootstrap.npz', draws=draws,
                        multiplicity=multiplicity, group_ids=unique,
                        group_labels=group_labels, group_inverse=inverse,
                        methods=np.array(SCORE_METHODS), seeds=np.array(SEEDS),
                        conditions=np.array(SHIFTED_CONDITIONS), seed=bootstrap_seed)
    intervals = {f'{method} minus sure_msp': interval_summary(draws, method)
                 for method in SCORE_METHODS[1:]}
    write_json(output / 'intervals.json', intervals)

    gate = {}
    for method in SCORE_METHODS[1:]:
        rows = [row for row in metrics_rows if row['method'] == method and row['condition'] != 'clean']
        base_rows = [row for row in metrics_rows if row['method'] == 'sure_msp' and row['condition'] != 'clean']
        candidate_h = sum(row['H_at_0.95'] for row in rows)
        candidate_e = sum(row['E_at_0.95'] for row in rows)
        baseline_h = sum(row['H_at_0.95'] for row in base_rows)
        baseline_e = sum(row['E_at_0.95'] for row in base_rows)
        interval = intervals[f'{method} minus sure_msp']
        conditions = {
            'risk_both_seeds': bool(np.all(np.asarray(interval['delta_by_seed']) <= 0)),
            'risk_mean_0_20pp': bool(interval['mean_delta'] <= -.002 + 1e-15),
            'risk_interval_below_zero': bool(interval['interval95'][1] < 0),
            'high_confidence': bool(candidate_h > 0 and candidate_e <= baseline_e
                                    and candidate_e / candidate_h <= baseline_e / baseline_h),
            'clean_answers_preserved': bool(answers_preserved),
        }
        gate[method] = {'conditions': conditions, 'pass': all(conditions.values()),
                        'candidate_H': candidate_h, 'candidate_E': candidate_e,
                        'baseline_H': baseline_h, 'baseline_E': baseline_e,
                        **interval}

    cases = {method: transfer_cases(items, method) for method in SCORE_METHODS[1:]}
    write_json(output / 'high-confidence-transfers.json', cases)
    make_plots(output, items)
    build_report(output, gate, intervals, metrics_rows, cases['ce_fixed'])
    finalize(output, {
        'kind': 'round24-fixed-answer-external-scores',
        'source_predictions': str(SOURCE_PREDICTIONS),
        'source_statistics': str(SOURCE_STATISTICS),
        'source_summary_sha256': file_sha256(SOURCE_STATISTICS / 'summary.json'),
        'new_training_or_gpu_inference': False,
        'classification_answers_fixed_to_sure': True,
        'historical_diagnostic': True,
        'bootstrap_draws': bootstrap_draws, 'bootstrap_seed': bootstrap_seed,
        'gate': gate,
        'analysis_source_sha256': file_sha256(Path(__file__)),
        'module_source_sha256': file_sha256(Path('src/round24_fixed_scores.py')),
    }, trajectory)
    print('bootstrap complete', flush=True)


def tie_keys_local(ids):
    from src.round24_fixed_scores import tie_keys
    return tie_keys(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('outputs/experiments/round24/analysis/fixed-scores-20261202-v1'))
    parser.add_argument('--bootstrap-repeats', type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument('--bootstrap-seed', type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        raise ValueError('bootstrap repeats must be positive')
    run_analysis(args.output, args.bootstrap_repeats, args.bootstrap_seed)


if __name__ == '__main__':
    main()
