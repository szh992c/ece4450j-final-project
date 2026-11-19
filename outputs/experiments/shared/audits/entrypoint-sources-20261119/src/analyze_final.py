"""Replay frozen prediction records into figures, tables and deterministic failure cases."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from torchvision.datasets import CIFAR10

from .baselines import risk_coverage_curve
from .evaluate_baselines import file_sha256, write_csv, write_json
from .experiment_utils import Trajectory, finalize, score_records, verify_run
from .evaluate_final import macro_metrics
from .final_data import CONDITIONS, CORRUPTIONS, SEVERITIES, condition_dataset, validate_labels, verify_corruption_files
from .final_protocol import PRIMARY_METHODS, load_protocol, verify_assets
from .reliability_features import ARRAY_KEYS, make_reliability_features


COLORS = {'MSP': '#0072B2', 'Margin': '#E69F00', 'RM-Clean': '#009E73', 'RM-Augmented': '#CC79A7'}
CASE_LABELS = {'wrong_MSP_at_least_099': '高 MSP 的错误预测',
               'wrong_MSP_accept_RMClean_reject': 'RM 识别出 MSP 漏检的错误',
               'wrong_MSP_accept_RMClean_accept': 'MSP 与 RM 同时漏检',
               'correct_RMClean_reject': 'RM 拒绝了正确预测',
               'wrong_RMClean_accept_RMAugmented_reject': '增强 RM 识别出的错误',
               'wrong_RMClean_reject_RMAugmented_accept': '增强 RM 漏检的错误'}


def select_cases(conditions, thresholds, policies):
    selected, used_ids = [], set()
    for category in policies['case_selection']['categories']:
        found = None
        for condition in policies['conditions']:
            item = conditions[condition]
            scores, correct = item['scores'], item['correct']
            msp_accept = scores['MSP'] <= thresholds['MSP']['error_score_max']
            clean_accept = scores['RM-Clean'] <= thresholds['RM-Clean']['error_score_max']
            aug_accept = scores['RM-Augmented'] <= thresholds['RM-Augmented']['error_score_max']
            masks = {'wrong_MSP_at_least_099': (correct == 0) & (1 - scores['MSP'] >= .99),
                     'wrong_MSP_accept_RMClean_reject': (correct == 0) & msp_accept & ~clean_accept,
                     'wrong_MSP_accept_RMClean_accept': (correct == 0) & msp_accept & clean_accept,
                     'correct_RMClean_reject': (correct == 1) & ~clean_accept,
                     'wrong_RMClean_accept_RMAugmented_reject': (correct == 0) & clean_accept & ~aug_accept,
                     'wrong_RMClean_reject_RMAugmented_accept': (correct == 0) & ~clean_accept & aug_accept}
            candidates = np.flatnonzero(masks[category])
            candidates = candidates[np.argsort(item['original_image_id'][candidates], kind='stable')]
            for index in candidates:
                original_id = int(item['original_image_id'][index])
                if original_id in used_ids:
                    continue
                found = {'category': category, 'found': True, 'condition': condition, 'original_image_id': original_id,
                         'true_label': int(item['targets'][index]), 'predicted_label': int(item['predicted_labels'][index]),
                         'MSP': float(1-scores['MSP'][index]), 'Margin': float(-scores['Margin'][index]),
                         'RM-Clean': float(1-scores['RM-Clean'][index]), 'RM-Augmented': float(1-scores['RM-Augmented'][index]),
                         'RM-Clean_accepted': bool(clean_accept[index]), 'RM-Augmented_accepted': bool(aug_accept[index])}
                used_ids.add(original_id)
                break
            if found:
                break
        selected.append(found or {'category': category, 'found': False,
                                  **{key: None for key in ('condition', 'original_image_id', 'true_label', 'predicted_label',
                                                         'MSP', 'Margin', 'RM-Clean', 'RM-Augmented',
                                                         'RM-Clean_accepted', 'RM-Augmented_accepted')}})
    return selected


def replay_records(run, protocol, trajectory):
    bundle = joblib.load(Path(protocol['model_run'])/'models.joblib')
    conditions, metrics = {}, {}
    for name in CONDITIONS:
        with np.load(run/name/'records.npz', allow_pickle=False) as saved:
            records = {key: saved[key].copy() for key in ARRAY_KEYS}
            saved_scores, method_names = saved['error_scores'].copy(), saved['score_names'].tolist()
            metadata = json.loads(saved['metadata_json'].item())
        if (records['logits'].shape != (10000, 10) or records['pooled_features'].shape != (10000, 512)
                or not np.array_equal(records['original_image_id'], np.arange(10000))
                or metadata['condition'] != name or metadata['checkpoint_sha256'] != protocol['checkpoint_sha256']):
            raise ValueError('Final prediction records have wrong shape, originals or checkpoint identity.')
        np.testing.assert_array_equal(records['predicted_labels'], records['logits'].argmax(axis=1))
        np.testing.assert_array_equal(records['correct'], records['predicted_labels'] == records['targets'])
        np.testing.assert_array_equal(records['features'], make_reliability_features(records['logits'], records['pooled_features']))
        scores, _, methods = score_records(bundle, records)
        np.testing.assert_array_equal(np.column_stack([scores[method] for method in method_names]), saved_scores)
        for method, values in scores.items():
            accept = values <= protocol['thresholds'][method]['error_score_max']
            methods[method].update(frozen_coverage=float(accept.mean()), frozen_accepted=int(accept.sum()),
                                   frozen_rejected=int((~accept).sum()), frozen_accepted_errors=int((1-records['correct'][accept]).sum()),
                                   frozen_risk=float((1-records['correct'][accept]).mean()) if accept.any() else None,
                                   frozen_risk_undefined_reason=None if accept.any() else 'All samples rejected.')
        expected = json.loads((run/name/'metrics.json').read_text(encoding='utf-8'))
        if expected['methods'] != methods or expected['accuracy'] != float(records['correct'].mean()):
            raise ValueError(f'Replayed metrics differ from original inference: {name}')
        metrics[name] = expected
        conditions[name] = {key: records[key] for key in ('original_image_id', 'targets', 'predicted_labels', 'correct')}
        conditions[name]['scores'] = scores
        if not np.array_equal(conditions['clean']['targets'], conditions[name]['targets']):
            raise ValueError('Conditions must retain the same original class labels.')
        trajectory.add('records_replayed', condition=name, samples=10000, identical_scores_and_metrics=True)
    return conditions, metrics


def configure_plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def save_figure(fig, output, stem, plt):
    fig.savefig(output/f'{stem}.png', dpi=180)
    fig.savefig(output/f'{stem}.svg')
    plt.close(fig)


def core_figures(output, metrics, conditions, protocol):
    plt = configure_plotting()
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout='constrained')
    for column, kind in enumerate(CORRUPTIONS):
        names = [f'{kind}-{level}' for level in SEVERITIES]
        axes[0, column].plot(SEVERITIES, [metrics[name]['accuracy'] for name in names], marker='o', color='#333333')
        axes[0, column].axhline(metrics['clean']['accuracy'], color='gray', linestyle='--', label='干净测试')
        axes[0, column].set(title=kind, xticks=SEVERITIES, ylim=(0, 1), ylabel='共享分类器 Accuracy', xlabel='Severity')
        for method in ('MSP', 'RM-Clean', 'RM-Augmented'):
            axes[1, column].plot(SEVERITIES, [metrics[name]['methods'][method]['ece_15_bins'] for name in names],
                                 marker='o', color=COLORS[method], label=method)
        axes[1, column].set(xticks=SEVERITIES, ylabel='ECE（15 个等宽分箱）', xlabel='Severity', ylim=(0, None))
        for row in range(2):
            axes[row, column].grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle('干扰强度、原始分类准确率与概率校准')
    save_figure(fig, output, 'accuracy-ece-severity', plt)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    axes = axes.ravel()
    axes[0].bar(PRIMARY_METHODS, [metrics['clean']['methods'][method]['error_auroc'] for method in PRIMARY_METHODS],
                color=[COLORS[method] for method in PRIMARY_METHODS])
    axes[0].set(title='干净测试', ylabel='Error AUROC')
    for panel, kind in enumerate(CORRUPTIONS, 1):
        for method in PRIMARY_METHODS:
            axes[panel].plot(SEVERITIES, [metrics[f'{kind}-{level}']['methods'][method]['error_auroc'] for level in SEVERITIES],
                             marker='o', color=COLORS[method], label=method)
        axes[panel].set(title=kind, xticks=SEVERITIES, xlabel='Severity', ylabel='Error AUROC')
    macro = [np.mean([metrics[name]['methods'][method]['error_auroc'] for name in CONDITIONS[1:]]) for method in PRIMARY_METHODS]
    axes[5].bar(PRIMARY_METHODS, macro, color=[COLORS[method] for method in PRIMARY_METHODS])
    axes[5].set(title='12 个受扰条件：等权宏平均', ylabel='Error AUROC')
    for panel in (0, 5):
        axes[panel].tick_params(axis='x', rotation=15, labelsize=8)
    for ax in axes:
        ax.set_ylim(.5, 1)
        ax.grid(axis='y', alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('错误检测 AUROC 对照（越高越好）')
    save_figure(fig, output, 'auroc-comparison', plt)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for ax, name in zip(axes.ravel(), protocol['policies']['representative_rc']):
        item = conditions[name]
        for method in PRIMARY_METHODS:
            coverage, risk = risk_coverage_curve(item['correct'], item['scores'][method])
            ax.plot(coverage, risk, color=COLORS[method], label=method, linewidth=1.5)
            point = metrics[name]['methods'][method]
            if point['frozen_risk'] is not None:
                ax.scatter(point['frozen_coverage'], point['frozen_risk'], color=COLORS[method], marker='s', s=30)
        ax.axhline(1-metrics[name]['accuracy'], color='gray', linestyle=':', label='原始错误率')
        ax.set(title=name, xlabel='Coverage（保留比例）', ylabel='Risk（保留样本错误率）', xlim=(0, 1), ylim=(0, None))
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Risk-Coverage：预先选定条件；方点为冻结阈值运行点')
    save_figure(fig, output, 'risk-coverage', plt)


def case_figure(output, cases, data_dir, expected_hashes):
    from PIL import Image
    plt = configure_plotting()
    pre_sliced, _, actual_hashes = verify_corruption_files(data_dir/'cifar10-c')
    batch = data_dir/'cifar-10-batches-py'/'test_batch'
    actual_hashes[str(batch.resolve())] = file_sha256(batch)
    if ({Path(path).name: digest for path, digest in actual_hashes.items()}
            != {Path(path).name: digest for path, digest in expected_hashes.items()}):
        raise ValueError('Failure-case images must match the exact final inference data.')
    data = CIFAR10(data_dir, train=False, download=False)
    validate_labels(np.load(data_dir/'cifar10-c'/'labels.npy', allow_pickle=False), np.array(data.targets))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout='constrained')
    for number, (ax, case) in enumerate(zip(axes.ravel(), cases), 1):
        ax.set_title(CASE_LABELS[case['category']], fontsize=10)
        if not case['found']:
            ax.text(.5, .5, '未找到匹配案例', ha='center', va='center')
            ax.set_axis_off()
            continue
        idx = case['original_image_id']
        original = data.data[idx]
        if case['condition'] == 'clean':
            evaluated = original
        else:
            kind, level = case['condition'].rsplit('-', 1)
            evaluated = condition_dataset(data_dir/'cifar10-c', kind, int(level), np.array(data.targets), pre_sliced).pixels[idx]
        ax.imshow(np.concatenate([original, evaluated], axis=1), interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"ID {idx} | {case['condition']}\n真实：{data.classes[case['true_label']]}；预测：{data.classes[case['predicted_label']]}\n"
                      f"MSP {case['MSP']:.3f} | RM-Clean {case['RM-Clean']:.3f} | RM-Aug {case['RM-Augmented']:.3f}", fontsize=8)
        Image.fromarray(evaluated).save(output/f'case-{number}-{case["condition"]}-id{idx}.png')
    fig.suptitle('按预先定义规则选取的六类案例（左：原图；右：评估输入）')
    save_figure(fig, output, 'failure-cases', plt)


def fmt(value, digits=6):
    return f'{value:.{digits}f}' if value is not None else '未定义'


def validate_corruption_macro(metrics, summary):
    conditions = [metrics[name] for name in CONDITIONS[1:]]
    macro = {'conditions': list(CONDITIONS[1:]), 'weight_per_condition': 1/12,
             'accuracy': float(np.mean([item['accuracy'] for item in conditions])),
             'methods': macro_metrics(conditions)}
    if summary.get('corruption_macro') != macro:
        raise ValueError('Run summary macro does not match replayed final predictions.')
    return macro


def write_report(output, metrics, core_summary, comparisons, cases, run):
    lines = ['# 冻结协议下的最终实验结果', '',
             f'推理运行：`{run}`。共享第 194 轮分类器；10,000 张原图对应干净及 12 个受扰条件，共 130,000 条记录。', '',
             '## 主方法结果', '', '| 方法 | 干净 AUROC ↑ | 受扰宏平均 AUROC ↑ | 干净 AURC ↓ | 受扰宏平均 AURC ↓ | 受扰宏平均 ECE ↓ |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    macro = validate_corruption_macro(metrics, core_summary)['methods']
    for method in PRIMARY_METHODS:
        clean = metrics['clean']['methods'][method]
        lines.append(f"| {method} | {fmt(clean['error_auroc'])} | {fmt(macro[method]['error_auroc'])} | "
                     f"{fmt(clean['aurc'])} | {fmt(macro[method]['aurc'])} | {fmt(macro[method]['ece_15_bins'])} |")
    lines += ['', '## 两个研究问题', '']
    for key in ('RM-Clean minus MSP', 'RM-Clean minus Margin', 'RM-Augmented minus RM-Clean'):
        values = comparisons['comparisons'][key]['error_auroc']
        estimate = values['corruption_macro']
        ci = estimate['ci95']
        interval = f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci is not None else '未定义'
        lines.append(f"- {key}：干净差值 {fmt(values['clean']['delta'])}；受扰宏平均差值 {fmt(estimate['delta'])}，"
                     f"95% 配对区间 {interval}；受扰改善 {values['improved_conditions']}/12 条件。")
    lines += ['', 'AUROC 是预定主指标；ECE 降低不代表错误排序改善。固定阈值下不同方法的 coverage 可能不同，不能直接把接受错误数的差值解释为等覆盖率收益。', '',
              '## Norm 消融', '', '| 条件 | RM-Clean | RM-NoNorm | RM-Augmented | RM-Augmented-NoNorm |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name in CONDITIONS:
        lines.append('| '+name+' | '+' | '.join(fmt(metrics[name]['methods'][method]['error_auroc'])
                                               for method in ('RM-Clean', 'RM-NoNorm', 'RM-Augmented', 'RM-Augmented-NoNorm'))+' |')
    lines += ['', '## 图表与案例', '',
              '![Accuracy／ECE vs Severity](accuracy-ece-severity.png)', '', '![AUROC 对照](auroc-comparison.png)', '',
              '![Risk-Coverage](risk-coverage.png)', '', '![六类案例](failure-cases.png)', '',
              '案例按冻结协议中的条件顺序和原图 ID 选取；不按改善幅度挑图，同一原图不重复选取。空类别如实报告。', '',
              '## 复现与解释范围', '',
              'metrics.csv 包含全部 13 条件和 8 种方法；failure-cases.csv 包含案例身份、标签、分数与接受状态。', '',
              '配对 bootstrap 在真实类别内重采样原图，所有受扰条件和方法共用抽样。区间只反映固定已训练模型的测试图片不确定性，没有覆盖训练运行差异或校正多重比较。', '',
              '代表性 RC 条件和案例规则在测试前冻结，模型、增强、阈值与主指标没有根据最终结果调整。CIFAR-10-C 采用官方 HTTP Range 切片下载，发布的整个归档 MD5 未验证；本地文件 SHA-256、标签／原图顺序和推理状态已核验。', '']
    (output/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    core_summary = verify_run(args.run)
    protocol = load_protocol(args.run/'protocol.json')
    verify_assets(protocol)
    if core_summary['conditions'] != list(CONDITIONS) or core_summary['test_records'] != 130000:
        raise ValueError('The final run must contain the full frozen experiment.')
    output = args.output_dir or Path('outputs')/f'final-analysis-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Replay saved final predictions; no fitting or threshold selection.')
    inputs = {str((args.run/'manifest.json').resolve()): file_sha256(args.run/'manifest.json'),
              str((args.run/'protocol.json').resolve()): file_sha256(args.run/'protocol.json')}
    write_json(output/'config.json', {'input_sha256': inputs, 'source_sha256': file_sha256(Path(__file__)),
                                     'source_run': str(args.run.resolve()), 'refitted_models': False})
    try:
        conditions, metrics = replay_records(args.run, protocol, trajectory)
        validate_corruption_macro(metrics, core_summary)
        write_csv(output/'metrics.csv', [{'condition': name, 'samples': item['samples'], 'accuracy': item['accuracy'],
                                         'method': method, **values}
                                        for name, item in metrics.items() for method, values in item['methods'].items()])
        if (output/'metrics.csv').read_bytes() != (args.run/'metrics.csv').read_bytes():
            raise ValueError('Exported final metric table differs from saved prediction replay.')
        core_figures(output, metrics, conditions, protocol)
        cases = select_cases(conditions, protocol['thresholds'], protocol['policies'])
        write_csv(output/'failure-cases.csv', cases)
        case_figure(output, cases, args.data_dir,
                    json.loads((args.run/'config.json').read_text(encoding='utf-8'))['test_data_sha256'])
        comparison = json.loads((args.run/'comparisons.json').read_text(encoding='utf-8'))
        write_report(output, metrics, core_summary, comparison, cases, args.run)
        verify_run(args.run)
        verify_assets(protocol)
        finalize(output, {'source_run': str(args.run.resolve()), 'cases_found': sum(case['found'] for case in cases),
                          'prediction_metrics_reproduced': True, 'core_figures': 3, 'models_unchanged': True}, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), 'cases_found': sum(case['found'] for case in cases),
                      'core_figures': 3, 'metric_replay_identical': True}, indent=2), flush=True)


if __name__ == '__main__':
    main()
