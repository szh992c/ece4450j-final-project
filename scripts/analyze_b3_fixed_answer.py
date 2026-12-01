"""Analyze whether ensemble probabilities detect fixed single-model errors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.metrics import roc_auc_score

from src.evaluate_baselines import write_csv, write_json
from src.experiment_utils import Trajectory, finalize
from src.rm_evaluation import calibration_ece, weighted_metrics
from scripts.report_b3_ensemble import verify_audited_run


METHODS = ('single_msp', 'fixed_answer_ensemble', 'full_ensemble')
METHOD_LABELS = {
    'single_msp': 'A · 单模型 MSP',
    'fixed_answer_ensemble': 'B · 固定答案，集成评分',
    'full_ensemble': 'C · 完整集成',
}
COVERAGES = (.80, .90, .95)


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    axis = values.ndim - 1
    shifted = values - values.max(axis=axis, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=axis, keepdims=True)


def tie_keys(ids):
    import hashlib
    return np.asarray([hashlib.sha256(f'b3-fixed-answer:{int(value)}'.encode()).hexdigest()
                       for value in ids], dtype='U64')


def ordered_risk(correct, error_scores, keys):
    errors = 1 - np.asarray(correct, dtype=np.int64)
    order = np.lexsort((keys, error_scores))
    risk = errors[order].cumsum(dtype=np.int64) / np.arange(1, len(errors) + 1)
    return order, risk


def answer_metrics(ids, targets, prediction, confidence, error_scores, keys, coverage):
    correct = (prediction == targets).astype(np.int64)
    order, risks = ordered_risk(correct, error_scores, keys)
    errors = 1 - correct
    positives = int(errors.sum())
    both_classes = 0 < positives < len(errors)
    result = {
        'samples': len(ids), 'accuracy': float(correct.mean()),
        'total_errors': positives,
        'error_auroc': float(roc_auc_score(errors, error_scores)) if both_classes else None,
        'aurc': float(risks.mean()),
    }
    accepted_masks = []
    for value in COVERAGES:
        keep = int(np.ceil(value * len(ids)))
        accepted = np.zeros(len(ids), dtype=bool)
        accepted[order[:keep]] = True
        accepted_masks.append(accepted)
        suffix = int(round(value * 100))
        accepted_errors = int((errors * accepted).sum())
        result.update({
            f'risk_at_{suffix}': accepted_errors / keep,
            f'accepted_at_{suffix}': keep,
            f'accepted_errors_at_{suffix}': accepted_errors,
        })
    result['ece_15_bins'] = calibration_ece(correct, confidence, bins=15)
    return result, accepted_masks


def condition_analysis(saved, source_metrics):
    ids = np.asarray(saved['original_image_id'], dtype=np.int64)
    targets = np.asarray(saved['targets'], dtype=np.int64)
    member_logits = np.asarray(saved['member_logits'], dtype=np.float64)
    if member_logits.shape != (3, len(ids), 10) or len(np.unique(ids)) != len(ids):
        raise ValueError('Expected three members aligned to unique original IDs.')
    member_probabilities = softmax(member_logits)
    average_probabilities = member_probabilities.mean(axis=0)
    np.testing.assert_allclose(average_probabilities, saved['mean_probabilities'],
                               rtol=0, atol=5e-16)
    prediction_a = member_probabilities[0].argmax(axis=1)
    prediction_c = average_probabilities.argmax(axis=1)
    np.testing.assert_array_equal(prediction_a, saved['predicted_by_method'][:, 0])
    np.testing.assert_array_equal(prediction_c, saved['predicted_by_method'][:, -1])
    confidence_a = member_probabilities[0, np.arange(len(ids)), prediction_a]
    confidence_b = average_probabilities[np.arange(len(ids)), prediction_a]
    confidence_c = average_probabilities[np.arange(len(ids)), prediction_c]
    answers = {
        'single_msp': (prediction_a, confidence_a, 1 - confidence_a),
        'fixed_answer_ensemble': (prediction_a, confidence_b, 1 - confidence_b),
        'full_ensemble': (prediction_c, confidence_c, 1 - confidence_c),
    }
    keys = tie_keys(ids)
    metrics, acceptances, curves = {}, {}, {}
    for name, (prediction, confidence, error_score) in answers.items():
        metrics[name], masks = answer_metrics(ids, targets, prediction, confidence,
                                              error_score, keys, COVERAGES)
        acceptances[name] = dict(zip(COVERAGES, masks))
        correct = (prediction == targets).astype(np.int64)
        curves[name] = ordered_risk(correct, error_score, keys)[1]
    prediction_ab_identical = np.array_equal(prediction_a, answers['fixed_answer_ensemble'][0])
    if not prediction_ab_identical:
        raise ValueError('Fixed-answer ensemble changed the seed-42 predictions.')
    errors_a = prediction_a != targets
    diagnostics = high_confidence_diagnostics(ids, targets, member_logits, prediction_a,
                                              confidence_a, errors_a, acceptances)
    transfer = answer_transfer_diagnostics(ids, targets, prediction_a, prediction_c,
                                           acceptances, curves)
    recomputed = historical_match(saved, source_metrics, metrics)
    return {
        'ids': ids, 'targets': targets, 'member_probabilities': member_probabilities,
        'average_probabilities': average_probabilities, 'prediction_a': prediction_a,
        'prediction_c': prediction_c, 'errors_a': errors_a,
        'metrics': metrics, 'acceptances': acceptances, 'curves': curves,
        'diagnostics': diagnostics, 'transfer': transfer, 'historical_match': recomputed,
    }


def high_confidence_diagnostics(ids, targets, member_logits, prediction_a, confidence_a,
                                errors_a, acceptances):
    selected = errors_a & (confidence_a >= .95)
    member_predictions = member_logits.argmax(axis=2)
    consensus = np.all(member_predictions == prediction_a[None, :], axis=0)
    result = {
        'selection': 'seed-42 prediction is wrong and its MSP is at least 0.95',
        'threshold': .95, 'coverage': .90, 'selected_errors': int(selected.sum()),
        'rejected_by_single_msp': int((selected & ~acceptances['single_msp'][.90]).sum()),
        'rejected_by_fixed_answer_ensemble': int((selected & ~acceptances['fixed_answer_ensemble'][.90]).sum()),
        'rejected_by_full_ensemble': int((selected & ~acceptances['full_ensemble'][.90]).sum()),
        'new_intercepted_high_confidence_errors': int((selected & ~acceptances['fixed_answer_ensemble'][.90]
                                                       & acceptances['single_msp'][.90]).sum()),
        'new_released_high_confidence_errors': int((selected & acceptances['fixed_answer_ensemble'][.90]
                                                    & ~acceptances['single_msp'][.90]).sum()),
    }
    for name, mask in (('consensus_wrong', selected & consensus), ('dissenting_member', selected & ~consensus)):
        rejected = mask & ~acceptances['fixed_answer_ensemble'][.90]
        released = mask & acceptances['fixed_answer_ensemble'][.90] & ~acceptances['single_msp'][.90]
        result[name] = {
            'errors': int(mask.sum()),
            'rejected_by_single_msp': int((mask & ~acceptances['single_msp'][.90]).sum()),
            'rejected_by_fixed_answer_ensemble': int(rejected.sum()),
            'new_released_errors': int(released.sum()),
        }
    result['member_consensus_definition'] = 'All three members argmax to the seed-42 predicted class.'
    return result


def answer_transfer_diagnostics(ids, targets, prediction_a, prediction_c, acceptances, curves):
    errors_a, errors_c = prediction_a != targets, prediction_c != targets
    accepted_a = acceptances['single_msp'][.90]
    accepted_c = acceptances['full_ensemble'][.90]
    common = accepted_a & accepted_c
    return {
        'changed_predictions': int((prediction_a != prediction_c).sum()),
        'errors_corrected': int((errors_a & ~errors_c).sum()),
        'correct_answers_broken': int((~errors_a & errors_c).sum()),
        'common_accepted_samples': int(common.sum()),
        'common_accepted_a_errors': int((common & errors_a).sum()),
        'common_accepted_c_errors': int((common & errors_c).sum()),
        'risk_at_90': {name: float(curve[int(np.ceil(.90 * len(ids))) - 1])
                       for name, curve in curves.items()},
    }


def historical_match(saved, source_metrics, computed):
    differences = {}
    for method in METHODS:
        if source_metrics.get(method) is None:
            continue
        differences[method] = {}
        for field in ('accuracy', 'error_auroc', 'aurc', 'risk_at_90pct_coverage', 'ece_15_bins'):
            expected = source_metrics[method][field]
            computed_field = {'risk_at_90pct_coverage': 'risk_at_90'}.get(field, field)
            actual = computed[method][computed_field]
            if expected is None or actual is None:
                differences[method][field] = None if expected is None and actual is None else 'mismatch'
            else:
                differences[method][field] = float(abs(actual - expected))
    maximum = max(value for row in differences.values() for value in row.values()
                  if isinstance(value, float))
    if maximum > 2e-12:
        raise ValueError(f'Recomputed historical A/C metrics differ by {maximum}.')
    return {'maximum_absolute_difference': maximum, 'fields': differences}


def paired_bootstrap(items, repeats, seed):
    first = items[0]
    ids, targets = first['ids'], first['targets']
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    rng = np.random.default_rng(seed)
    differences = np.empty((repeats, len(items)))
    for start in range(0, repeats, 50):
        size = min(50, repeats - start)
        sampled = np.concatenate([group[rng.integers(len(group), size=(size, len(group)))]
                                  for group in strata], axis=1)
        counts = np.bincount((sampled + np.arange(size)[:, None] * len(ids)).ravel(),
                             minlength=size * len(ids)).reshape(size, len(ids))
        for condition_index, item in enumerate(items):
            correct = (~item['errors_a']).astype(np.int64)
            risk_a = weighted_metrics(correct, item['scores']['single_msp'], counts)[:, 2]
            risk_b = weighted_metrics(correct, item['scores']['fixed_answer_ensemble'], counts)[:, 2]
            differences[start:start + size, condition_index] = risk_b - risk_a
        if start + size in (500, 1000, 1500, repeats):
            print(json.dumps({'bootstrap_completed': start + size}), flush=True)
    if not np.isfinite(differences).all():
        raise FloatingPointError('A bootstrap risk difference is undefined.')
    return differences


def severity_figure(items, output):
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font_path)).get_name(),
                         'font.size': 11, 'axes.unicode_minus': False})
    kinds = ('gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression')
    colors = {'single_msp': '#687789', 'fixed_answer_ensemble': '#0072b2',
              'full_ensemble': '#009e73'}
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), sharex=True, sharey=True,
                             layout='constrained')
    for axis, kind in zip(axes.ravel(), kinds):
        for name in METHODS:
            values = [items[f'{kind}-{severity}']['metrics'][name]['risk_at_90']
                      for severity in (1, 3, 5)]
            axis.plot((1, 3, 5), values, marker='o', color=colors[name],
                      label=METHOD_LABELS[name])
        axis.set(title=kind, xticks=(1, 3, 5), xlabel='CIFAR-10-C severity',
                 ylabel='risk@90')
        axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / 'risk-by-severity.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def risk_figure(items, output):
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font_path)).get_name(),
                         'font.size': 11, 'axes.unicode_minus': False})
    names = ('clean', 'gaussian_noise-3', 'motion_blur-3', 'fog-3', 'jpeg_compression-3')
    colors = {'single_msp': '#687789', 'fixed_answer_ensemble': '#0072b2',
              'full_ensemble': '#009e73'}
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 3.4), sharex=True, sharey=True,
                             layout='constrained')
    for axis, condition in zip(axes, names):
        curves = items[condition]['curves']
        for name in METHODS:
            axis.plot(np.arange(1, len(curves[name]) + 1) / len(curves[name]), curves[name],
                      color=colors[name], linewidth=1.5, label=METHOD_LABELS[name])
        axis.set(title=condition, xlabel='coverage', ylim=(0, .8))
        axis.grid(alpha=.2)
    axes[0].set(ylabel='acceptance risk')
    axes[0].legend(fontsize=8)
    fig.savefig(output / 'risk-coverage.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def case_rows(condition, item):
    errors = item['errors_a']
    accepted_a = item['acceptances']['single_msp'][.90]
    accepted_b = item['acceptances']['fixed_answer_ensemble'][.90]
    rows = []
    for position in np.flatnonzero(errors & (accepted_a != accepted_b)):
        intercepted = accepted_a & ~accepted_b
        rows.append({
            'condition': condition, 'transition': 'new_intercept' if intercepted[position] else 'new_release',
            'original_image_id': int(item['ids'][position]), 'true_label': int(item['targets'][position]),
            'seed_42_prediction': int(item['prediction_a'][position]),
            'seed_42_msp': float(item['member_probabilities'][0, position, item['prediction_a'][position]]),
            'ensemble_probability_for_seed_42_prediction': float(
                item['average_probabilities'][position, item['prediction_a'][position]]),
            'risk_single_msp': float(item['scores']['single_msp'][position]),
            'risk_fixed_answer_ensemble': float(item['scores']['fixed_answer_ensemble'][position]),
            'accepted_single_msp': bool(accepted_a[position]), 'accepted_fixed_answer_ensemble': bool(accepted_b[position]),
        })
    return rows


def selected_case_rows(all_cases):
    selected = []
    used = set()
    for condition in dict.fromkeys(row['condition'] for row in all_cases):
        for transition in ('new_intercept', 'new_release'):
            candidates = [row for row in all_cases
                          if row['condition'] == condition and row['transition'] == transition
                          and row['original_image_id'] not in used]
            if candidates:
                chosen = min(candidates, key=lambda row: row['original_image_id'])
                selected.append(chosen)
                used.add(chosen['original_image_id'])
    return selected


def aggregate_metrics(items, corruption_conditions):
    result = {}
    for method in METHODS:
        result[method] = {
            'corruption_macro_accuracy': float(np.mean([items[name]['metrics'][method]['accuracy']
                                                        for name in corruption_conditions])),
            'corruption_macro_error_auroc': float(np.mean([items[name]['metrics'][method]['error_auroc']
                                                           for name in corruption_conditions])),
            'corruption_macro_ece_15_bins': float(np.mean([items[name]['metrics'][method]['ece_15_bins']
                                                           for name in corruption_conditions])),
            'corruption_macro_risk_at_90': float(np.mean([items[name]['metrics'][method]['risk_at_90']
                                                          for name in corruption_conditions])),
        }
    return result


def report(summary):
    methods = tuple(METHOD_LABELS.values())
    fields = ('accuracy', 'error_auroc', 'ece_15_bins', 'risk_at_90')
    titles = {'accuracy': 'Accuracy', 'error_auroc': 'Error AUROC',
              'ece_15_bins': 'ECE15', 'risk_at_90': 'risk@90'}
    lines = ['# B3 固定单模型答案的集成评分对照', '',
        '本实验只读取 seed 42、43、44 的封存逐图概率。A 和 B 都报告 seed 42 的类别和错误标签；B 的风险分数是三个成员给该类别的平均概率的补数。C 是已审计的完整集成对照。历史 CIFAR-10-C 结果只作固定模型的配对诊断，不用作调参或新的独立确认。', '',
        '## 受扰宏平均主表', '',
        '| 方法 | Accuracy | Error AUROC | ECE15 | risk@90 |', '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        values = summary['corruption_macro'][method]
        def formatted(field):
            value = values[field.replace('risk_at_90', 'corruption_macro_risk_at_90')] \
                if field == 'risk_at_90' else values['corruption_macro_' + field]
            return f"{value:.6f}" if field == 'error_auroc' else f"{value * 100:.4f}%"
        lines.append('| ' + METHOD_LABELS[method] + ' | '
                     + ' | '.join(formatted(field) for field in fields) + ' |')
    comparison = summary['paired_comparison']['fixed_answer_ensemble_minus_single_msp']
    lines += ['', '## B−A 配对差值', '',
        '| 条件范围 | risk@90 差值 | 95% 区间 |', '| --- | ---: | ---: |']
    for scope in ('clean', 'corruption_macro'):
        item = comparison[scope]
        lines.append(f"| {scope} | {item['delta'] * 100:.4f} pp | "
                     f"[{item['ci95'][0] * 100:.4f}, {item['ci95'][1] * 100:.4f}] pp |")
    high = summary['high_confidence_corruption_totals']
    lines += ['', '## A 的高置信错误', '',
        '选出的错误是 seed 42 分类错误且其 MSP ≥ 0.95；每张图计入一次，12 个受扰条件合计。',
        '', '| 项目 | 张数 |', '| --- | ---: |']
    for key in ('selected_errors', 'rejected_by_single_msp', 'rejected_by_fixed_answer_ensemble',
                'new_intercepted_high_confidence_errors', 'new_released_high_confidence_errors'):
        lines.append(f'| {key} | {high[key]} |')
    transfer = summary['corruption_answer_transfer']
    lines += ['', '## C 相对 A 的答案迁移', '',
        f"- A 的错误被 C 改对：{transfer['errors_corrected']}", f"- A 的正确答案被 C 改错：{transfer['correct_answers_broken']}",
        f"- A、C 共同接受的 90% 样本：{transfer['common_accepted_samples']}", '']
    lines.append('完整逐条件指标、高置信错误分解和配对案例见运行目录。')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/evaluation-v3'))
    parser.add_argument('--audit', type=Path,
                        default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/audit-verified-v2'))
    parser.add_argument('--output', type=Path,
                        default=Path('outputs/experiments/b3-ensemble/analysis/b3-fixed-answer-20261201-v1'))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261201)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        raise ValueError('Bootstrap repeats must be positive.')
    summary, audit = verify_audited_run(args.run, args.audit)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    trajectory = Trajectory(args.output)
    trajectory.add('started', cache_only=True, methods=list(METHODS))
    corruption_conditions = [name for name in summary['conditions'] if name != 'clean']
    items, all_cases = {}, []
    try:
        for condition in summary['conditions']:
            with np.load(args.run / condition / 'records.npz', allow_pickle=False) as saved:
                arrays = {name: saved[name].copy() for name in
                          ('original_image_id', 'targets', 'member_logits', 'mean_probabilities',
                           'predicted_by_method')}
                historical_names = {'single_msp': 'MSP', 'full_ensemble': 'Ensemble-MSP'}
                saved_metrics = json.loads((args.run / condition / 'metrics.json')
                                           .read_text(encoding='utf-8'))
                source_metrics = {method: saved_metrics.get(historical_name)
                                  for method, historical_name in historical_names.items()}
                item = condition_analysis(arrays, source_metrics)
                member_predictions = item['member_probabilities'].argmax(axis=2)
                accepted_a = item['acceptances']['single_msp'][.90]
                accepted_b = item['acceptances']['fixed_answer_ensemble'][.90]
                item['scores'] = {
                    'single_msp': 1 - item['member_probabilities'][0, np.arange(len(item['ids'])),
                                      item['prediction_a']],
                    'fixed_answer_ensemble': 1 - item['average_probabilities'][np.arange(len(item['ids'])),
                                                                             item['prediction_a']],
                }
                np.savez_compressed(args.output / f'{condition}-decisions.npz',
                                    ids=item['ids'], targets=item['targets'],
                                    prediction_a=item['prediction_a'], errors_a=item['errors_a'],
                                    accepted_single_msp=accepted_a,
                                    accepted_fixed_answer_ensemble=accepted_b,
                                    scores_single_msp=item['scores']['single_msp'],
                                    scores_fixed_answer_ensemble=item['scores']['fixed_answer_ensemble'])
                write_json(args.output / f'{condition}-diagnostics.json',
                           {'high_confidence': item['diagnostics'], 'answer_transfer': item['transfer'],
                           'historical_match': item['historical_match'],
                           'member_predictions_consensus': int(np.all(member_predictions == item['prediction_a'][None, :],
                                                                      axis=0).sum())})
                metrics = {method: item['metrics'][method] for method in METHODS}
                write_json(args.output / f'{condition}-metrics.json', metrics)
                all_cases.extend(case_rows(condition, item))
                items[condition] = item
                trajectory.add('condition_completed', condition=condition,
                               fixed_answer_risk90=metrics['fixed_answer_ensemble']['risk_at_90'])
        write_csv(args.output / 'all-error-transitions.csv', all_cases)
        write_csv(args.output / 'selected-error-transitions.csv', selected_case_rows(all_cases))
        differences = paired_bootstrap([items[name] for name in summary['conditions']],
                                       args.bootstrap_repeats, args.bootstrap_seed)
        np.savez_compressed(args.output / 'bootstrap.npz', b_minus_a_risk_at_90=differences,
                            condition_names=np.array(summary['conditions']),
                            repeats=np.array(args.bootstrap_repeats), seed=np.array(args.bootstrap_seed))
        clean_delta = float(differences[:, 0].mean())
        macro_delta = float(differences[:, 1:].mean())
        comparison = {'fixed_answer_ensemble_minus_single_msp': {
            'clean': {'delta': clean_delta,
                      'ci95': np.quantile(differences[:, 0], [.025, .975]).tolist()},
            'corruption_macro': {'delta': macro_delta,
                                 'ci95': np.quantile(differences[:, 1:].mean(axis=1), [.025, .975]).tolist()}}}
        high_totals = {}
        for key in ('selected_errors', 'rejected_by_single_msp', 'rejected_by_fixed_answer_ensemble',
                    'new_intercepted_high_confidence_errors', 'new_released_high_confidence_errors'):
            high_totals[key] = sum(items[name]['diagnostics'][key] for name in corruption_conditions)
        transfer_keys = ('changed_predictions', 'errors_corrected', 'correct_answers_broken',
                         'common_accepted_samples', 'common_accepted_a_errors', 'common_accepted_c_errors')
        transfer = {key: sum(items[name]['transfer'][key] for name in corruption_conditions)
                    for key in transfer_keys}
        result = {
            'kind': 'b3-fixed-answer-ensemble-score-v1', 'source_run': str(args.run.resolve()),
            'source_audit': str(args.audit.resolve()), 'historical_test_extension': True,
            'trained_or_tuned_on_test': False, 'new_gpu_training': False,
            'members': summary['members'], 'conditions': summary['conditions'],
            'fixed_answer': 'seed-42 prediction retained for methods A and B',
            'fixed_answer_ensemble_score': 'one minus mean member probability for the seed-42 predicted class',
            'risk_coverage': {'accept_90': int(np.ceil(.90 * 10000)),
                              'tie_policy': 'ascending original-image SHA256 after error score'},
            'clean': {method: items['clean']['metrics'][method] for method in METHODS},
            'corruption_macro': aggregate_metrics(items, corruption_conditions),
            'paired_comparison': comparison,
            'bootstrap': {'repeats': args.bootstrap_repeats, 'seed': args.bootstrap_seed,
                          'strata': 'true class; same draws reused across all conditions'},
            'high_confidence_corruption_totals': high_totals,
            'corruption_answer_transfer': transfer,
        }
        risk_figure(items, args.output)
        severity_figure(items, args.output)
        write_csv(args.output / 'metrics.csv', [
            {'condition': condition, 'method': method, 'method_label': METHOD_LABELS[method],
             **items[condition]['metrics'][method]}
            for condition in summary['conditions'] for method in METHODS])
        (args.output / 'report.md').write_text(report(result), encoding='utf-8')
        trajectory.add('report_written')
        finalize(args.output, result, trajectory)
        print(json.dumps({'output': str(args.output), 'comparison': comparison,
                          'high_confidence_corruption_totals': high_totals}, indent=2), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
