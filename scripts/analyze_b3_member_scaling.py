"""Quantify member-count gains while retaining each member's fixed answer."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.evaluate_baselines import write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.rm_evaluation import weighted_metrics
from scripts.analyze_b3_fixed_answer import COVERAGES, answer_metrics, softmax, tie_keys
from scripts.report_b3_ensemble import verify_audited_run


MEMBER_SEEDS = (42, 43, 44)
GROUP_NAMES = ('single', 'pair-first', 'pair-second', 'triple')
PAIR_PARTNERS = {42: (43, 44), 43: (42, 44), 44: (42, 43)}
BOOTSTRAP_COMPARISONS = ('pair_minus_single', 'triple_minus_pair')


def condition_item(condition, run):
    with np.load(Path(run) / condition / 'records.npz', allow_pickle=False) as saved:
        ids = np.asarray(saved['original_image_id'], dtype=np.int64).copy()
        targets = np.asarray(saved['targets'], dtype=np.int64).copy()
        member_logits = np.asarray(saved['member_logits'], dtype=np.float64).copy()
        historical_mean = np.asarray(saved['mean_probabilities'], dtype=np.float64).copy()
        historical_predictions = np.asarray(saved['predicted_by_method']).copy()
    if member_logits.shape != (3, len(ids), 10) or len(np.unique(ids)) != len(ids):
        raise ValueError(f'{condition} must contain three logits rows for unique original IDs.')
    probabilities = softmax(member_logits)
    np.testing.assert_allclose(probabilities.mean(axis=0), historical_mean, rtol=0, atol=5e-16)
    predictions = probabilities.argmax(axis=2)
    if historical_predictions.shape != (len(ids), 5):
        raise ValueError(f'{condition} historical predictions must contain five methods per image.')
    np.testing.assert_array_equal(predictions[0], historical_predictions[:, 0])
    principal_positions = {seed: index for index, seed in enumerate(MEMBER_SEEDS)}
    items = {}
    for seed in MEMBER_SEEDS:
        principal = principal_positions[seed]
        prediction = predictions[principal]
        class_positions = np.arange(len(ids))
        principal_probability = probabilities[principal, class_positions, prediction]
        scores = {
            'single': 1. - principal_probability,
            'triple': 1. - probabilities[:, class_positions, prediction].mean(axis=0),
        }
        partners = PAIR_PARTNERS[seed]
        for pair_name, partner in zip(('pair-first', 'pair-second'), partners):
            partner_probability = probabilities[principal_positions[partner], class_positions, prediction]
            scores[pair_name] = 1. - (principal_probability + partner_probability) / 2.
        item = {
            'condition': condition, 'principal': seed, 'ids': ids, 'targets': targets,
            'prediction': prediction, 'errors': prediction != targets,
            'principal_probability': principal_probability, 'scores': scores,
            'partners': partners,
            'consensus_wrong': np.all(predictions == prediction[None, :], axis=0),
        }
        item['metrics'], item['accepted'] = evaluate_groups(ids, targets, prediction, scores)
        item['high_confidence'] = high_confidence_counts(item)
        items[seed] = item
    return items


def evaluate_groups(ids, targets, prediction, scores):
    metrics, accepted = {}, {}
    keys = tie_keys(ids)
    for name, score in scores.items():
        metrics[name], masks = answer_metrics(
            ids, targets, prediction, 1. - score, score, keys, COVERAGES)
        accepted[name] = masks[1]
    return metrics, accepted


def high_confidence_counts(item):
    selected = item['errors'] & (item['principal_probability'] >= .95)
    result = {}
    for name, accepted in item['accepted'].items():
        result[name] = {
            'rejected': int((selected & ~accepted).sum()),
            'released': int((selected & accepted).sum()),
        }
    for pair_name in ('pair-first', 'pair-second'):
        pair_accepted = item['accepted'][pair_name]
        triple_accepted = item['accepted']['triple']
        result[pair_name]['triple_new_intercepted'] = int(
            (selected & ~triple_accepted & pair_accepted).sum())
        result[pair_name]['triple_new_released'] = int(
            (selected & triple_accepted & ~pair_accepted).sum())
    for name, mask in (('consensus_wrong', item['consensus_wrong']),
                       ('dissenting_member', ~item['consensus_wrong'])):
        selected_group = selected & mask
        result[name] = {
            'errors': int(selected_group.sum()),
            **{group: {'rejected': int((selected_group & ~accepted).sum()),
                       'released': int((selected_group & accepted).sum())}
               for group, accepted in item['accepted'].items()},
        }
    return result


def validate_seed42_baseline(principal_items, source_metrics, condition):
    expected = source_metrics[condition]
    item = principal_items[42]
    checks = {}
    for group, method in (('single', 'single_msp'), ('triple', 'fixed_answer_ensemble')):
        computed = item['metrics'][group]
        historical = expected[method]
        differences = [abs(computed[field] - historical[source_field])
                       for field, source_field in (
                           ('accuracy', 'accuracy'), ('error_auroc', 'error_auroc'),
                           ('aurc', 'aurc'), ('risk_at_90', 'risk_at_90'))]
        maximum = max(differences)
        if maximum > 2e-12:
            raise ValueError(f'Seed-42 {condition} {group} differs from {method} by {maximum}.')
        checks[group] = maximum
    return {'maximum_absolute_difference': max(checks.values()), 'fields': checks}


def bootstrap_counts(targets, repeats, seed):
    classes = np.unique(targets)
    strata = [np.flatnonzero(targets == label) for label in classes]
    rng = np.random.default_rng(seed)
    for start in range(0, repeats, 50):
        size = min(50, repeats - start)
        sampled = np.concatenate([group[rng.integers(len(group), size=(size, len(group)))]
                                  for group in strata], axis=1)
        counts = np.bincount(
            (sampled + np.arange(size)[:, None] * len(targets)).ravel(),
            minlength=size * len(targets)).reshape(size, len(targets))
        if start + size in (500, 1000, 1500, repeats):
            print(json.dumps({'bootstrap_completed': start + size}), flush=True)
        yield start, size, counts


def paired_bootstrap(items, repeats, seed):
    first = items['clean'][42]
    targets = first['targets']
    corruption_count = sum(name != 'clean' for name in items)
    comparisons = {seed: {name: {condition: np.empty((repeats, len(items)))
                                 if condition == 'clean' else np.empty((repeats, corruption_count))
                                 for condition in ('clean', 'corruption')}
                         for name in BOOTSTRAP_COMPARISONS}
                   for seed in MEMBER_SEEDS}
    conditions = list(items)
    condition_indices = {name: index for index, name in enumerate(conditions)}
    corruption_mask = np.asarray([name != 'clean' for name in conditions])
    for start, size, counts in bootstrap_counts(targets, repeats, seed):
        for condition in conditions:
            condition_index = condition_indices[condition]
            for seed in MEMBER_SEEDS:
                item = items[condition][seed]
                correct = (~item['errors']).astype(np.int64)
                risks = {name: weighted_metrics(correct, item['scores'][name], counts)[:, 2]
                         for name in GROUP_NAMES}
                pair_mean = (risks['pair-first'] + risks['pair-second']) / 2.
                comparisons[seed]['pair_minus_single']['clean'][start:start + size, condition_index] = pair_mean - risks['single']
                comparisons[seed]['triple_minus_pair']['clean'][start:start + size, condition_index] = risks['triple'] - pair_mean
                if corruption_mask[condition_index]:
                    comparisons[seed]['pair_minus_single']['corruption'][start:start + size, condition_index - 1] = pair_mean - risks['single']
                    comparisons[seed]['triple_minus_pair']['corruption'][start:start + size, condition_index - 1] = risks['triple'] - pair_mean
    if not np.isfinite(list(comparisons.values())[0]['pair_minus_single']['clean']).all():
        raise FloatingPointError('Bootstrap risk difference is undefined.')
    for seed in MEMBER_SEEDS:
        for comparison in BOOTSTRAP_COMPARISONS:
            if not np.isfinite(comparisons[seed][comparison]['corruption']).all():
                raise FloatingPointError('Bootstrap risk difference is undefined.')
    return comparisons


def summarize_intervals(comparisons):
    result = {}
    for seed in MEMBER_SEEDS:
        result[str(seed)] = {}
        for name in BOOTSTRAP_COMPARISONS:
            domain_results = {}
            for domain in ('clean', 'corruption'):
                draws = comparisons[seed][name][domain]
                values = draws.mean(axis=1) if domain == 'corruption' else draws[:, 0]
                domain_results[domain] = {
                    'mean': float(values.mean()),
                    'ci95': np.quantile(values, (.025, .975)).tolist(),
                }
            result[str(seed)][name] = domain_results
    result['principal_mean'] = {}
    for name in BOOTSTRAP_COMPARISONS:
        result['principal_mean'][name] = {}
        for domain in ('clean', 'corruption'):
            draws = np.mean([comparisons[seed][name][domain] for seed in MEMBER_SEEDS], axis=0)
            values = draws.mean(axis=1) if domain == 'corruption' else draws[:, 0]
            result['principal_mean'][name][domain] = {
                'mean': float(values.mean()), 'ci95': np.quantile(values, (.025, .975)).tolist()}
    return result


def observation_deltas(items):
    def pair_metric(metrics, seed):
        return np.mean([metrics['pair-first']['risk_at_90'], metrics['pair-second']['risk_at_90']])

    result = {}
    for seed in MEMBER_SEEDS:
        result[str(seed)] = {}
        for name, lower, upper in (
                ('pair_minus_single', 'single', 'pair_mean'),
                ('triple_minus_pair', 'pair_mean', 'triple')):
            result[str(seed)][name] = {}
            for domain in ('clean', 'corruption'):
                conditions = ('clean',) if domain == 'clean' else \
                    [name for name in items if name != 'clean']
                lower_values, upper_values = [], []
                for condition in conditions:
                    metrics = items[condition][seed]['metrics']
                    lower_values.append(pair_metric(metrics, seed) if lower == 'pair_mean'
                                        else metrics[lower]['risk_at_90'])
                    upper_values.append(pair_metric(metrics, seed) if upper == 'pair_mean'
                                        else metrics[upper]['risk_at_90'])
                lower_value = np.mean(lower_values)
                upper_value = np.mean(upper_values)
                result[str(seed)][name][domain] = float(upper_value - lower_value)
    return result


def aggregate_metrics(items, corruption_conditions):
    result = {}
    for group in GROUP_NAMES:
        values = {}
        for field in ('accuracy', 'error_auroc', 'aurc', 'risk_at_90', 'ece_15_bins'):
            per_principal = []
            for seed in MEMBER_SEEDS:
                principal_values = [items[condition][seed]['metrics'][group][field]
                                    for condition in corruption_conditions]
                per_principal.append(float(np.mean(principal_values)))
            values[field] = float(np.mean(per_principal))
        result[group] = values
    return result


def high_confidence_summary(items, corruption_conditions):
    result = {}
    for seed in MEMBER_SEEDS:
        selected = sum(items[condition][seed]['high_confidence']['consensus_wrong']['errors']
                       + items[condition][seed]['high_confidence']['dissenting_member']['errors']
                       for condition in corruption_conditions)
        rejected = {}
        for group in GROUP_NAMES:
            rejected[group] = sum(items[condition][seed]['high_confidence'][group]['rejected']
                                  for condition in corruption_conditions)
        pairs = [rejected['pair-first'], rejected['pair-second']]
        triple = rejected['triple']
        result[str(seed)] = {
            'selected_errors': int(selected),
            'rejected': rejected,
            'pair_rejected_mean': float(np.mean(pairs)),
            'triple_new_intercepted_mean': float(np.mean([
                sum(items[condition][seed]['high_confidence'][pair_name]['triple_new_intercepted']
                    for condition in corruption_conditions)
                for pair_name in ('pair-first', 'pair-second')])),
            'triple_new_released_mean': float(np.mean([
                sum(items[condition][seed]['high_confidence'][pair_name]['triple_new_released']
                    for condition in corruption_conditions)
                for pair_name in ('pair-first', 'pair-second')])),
        }
    consensus = {}
    for name in ('consensus_wrong', 'dissenting_member'):
        errors = sum(items[condition][seed]['high_confidence'][name]['errors']
                     for condition in corruption_conditions for seed in MEMBER_SEEDS)
        rejected = sum(items[condition][seed]['high_confidence'][name]['triple']['rejected']
                       for condition in corruption_conditions for seed in MEMBER_SEEDS)
        consensus[name] = {'errors': int(errors), 'triple_rejected': int(rejected),
                           'rejection_rate': float(rejected / errors) if errors else None}
    result['consensus_split'] = consensus
    return result


def metrics_rows(items):
    rows = []
    for condition, principal_items in items.items():
        for seed, item in principal_items.items():
            for group in GROUP_NAMES:
                metrics = item['metrics'][group]
                high_confidence = item['high_confidence'][group]
                rows.append({
                    'condition': condition, 'principal_seed': seed, 'group': group,
                    'members': {'single': 1, 'triple': 3}.get(group, 2),
                    'accuracy': metrics['accuracy'], 'error_auroc': metrics['error_auroc'],
                    'aurc': metrics['aurc'], 'ece_15_bins': metrics['ece_15_bins'],
                    'risk_at_90': metrics['risk_at_90'],
                    'accepted_at_90': metrics['accepted_at_90'],
                    'accepted_errors_at_90': metrics['accepted_errors_at_90'],
                    'principal_high_confidence_errors': int(
                        (item['errors'] & (item['principal_probability'] >= .95)).sum()),
                    'high_confidence_errors_rejected': high_confidence['rejected'],
                    'high_confidence_errors_released': high_confidence['released'],
                })
    return rows


def high_confidence_figure(items, corruption_conditions, output):
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font_path)).get_name(),
                         'font.size': 11, 'axes.unicode_minus': False})
    member_counts = (1, 2, 3)
    colors = {42: '#687789', 43: '#0072b2', 44: '#009e73'}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), layout='constrained')
    for axis, consensus in zip(axes, ('consensus_wrong', 'dissenting_member')):
        width = .24
        for offset, seed in zip((-width, 0., width), MEMBER_SEEDS):
            rates = []
            for count in member_counts:
                numerator = denominator = 0
                for condition in corruption_conditions:
                    summary = items[condition][seed]['high_confidence'][consensus]
                    group = 'single' if count == 1 else 'triple' if count == 3 else None
                    denominator += summary['errors']
                    if count == 2:
                        numerator += np.mean([summary['pair-first']['rejected'],
                                              summary['pair-second']['rejected']])
                    else:
                        numerator += summary[group]['rejected']
                rates.append(100. * numerator / denominator)
            axis.bar(np.arange(3) + offset, rates, width=width, color=colors[seed],
                     label=f'seed {seed}')
        axis.set(title='三个模型一致选错' if consensus == 'consensus_wrong' else '至少一名成员分歧',
                 xticks=np.arange(3), xticklabels=('1', '2', '3'), xlabel='评分成员数',
                 ylabel='高置信错误拦截率 (%)')
        axis.set_ylim(0, 100)
        axis.grid(axis='y', alpha=.2)
    axes[0].legend(title='固定答案的主模型', fontsize=8)
    fig.savefig(output / 'high-confidence.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def report(result):
    lines = ['# B3 固定答案成员数扩展', '',
        '三个成员轮流提供分类答案；其他成员只给这个类别评分。风险分数为 1 − 参与成员对固定类别的概率均值。每个双成员结果先按两个搭档分别计算，再等权平均。CIFAR-10-C 是历史测试条件上的固定模型配对诊断。', '',
        '## 受扰宏平均 risk@90', '',
        '| 主模型 | 单成员 | 两成员均值 | 三成员 | 两成员 − 单成员 | 三成员 − 两成员均值 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for seed in MEMBER_SEEDS:
        metrics = result[str(seed)]['corruption_macro']
        pair = result['observed_deltas'][str(seed)]['pair_minus_single']['corruption']
        triple = result['observed_deltas'][str(seed)]['triple_minus_pair']['corruption']
        lines.append(f"| seed {seed} | {metrics['single']['risk_at_90']:.4%} | "
                     f"{metrics['pair_mean']['risk_at_90']:.4%} | {metrics['triple']['risk_at_90']:.4%} | "
                     f"{pair * 100:+.4f} pp | {triple * 100:+.4f} pp |")
    lines += ['', '## 主模型平均的配对区间', '',
        '| 比较 | 范围 | risk@90 差值 | 95% 区间 |', '| --- | --- | ---: | ---: |']
    labels = {'pair_minus_single': '两成员 − 单成员', 'triple_minus_pair': '三成员 − 两成员'}
    for name in BOOTSTRAP_COMPARISONS:
        for domain, label in (('clean', '干净'), ('corruption', '受扰宏平均')):
            interval = result['intervals']['principal_mean'][name][domain]
            lines.append(f"| {labels[name]} | {label} | {interval['mean'] * 100:+.4f} pp | "
                         f"[{interval['ci95'][0] * 100:+.4f}, {interval['ci95'][1] * 100:+.4f}] pp |")
    lines += ['', '## 主模型高置信错误', '',
        '固定主模型判错且其 MSP ≥ 0.95；计数覆盖 12 个受扰条件的预测事件，双成员列是两个搭档的平均。', '',
        '| 主模型 | 错误事件 | 单成员拦住 | 两成员拦住均值 | 三成员拦住 | 三成员净增均值 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for seed in MEMBER_SEEDS:
        high = result['high_confidence'][str(seed)]
        triple_gain = high['triple_new_intercepted_mean'] - high['triple_new_released_mean']
        lines.append(f"| seed {seed} | {high['selected_errors']} | {high['rejected']['single']} | "
                     f"{high['pair_rejected_mean']:.1f} | {high['rejected']['triple']} | {triple_gain:+.1f} |")
    consensus = result['high_confidence']['consensus_split']
    lines += ['', f"- 三个成员一致选错：{consensus['consensus_wrong']['errors']} 个事件，三成员拦住 "
                 f"{consensus['consensus_wrong']['triple_rejected']} 个（{consensus['consensus_wrong']['rejection_rate']:.2%}）。",
              f"- 至少一名成员分歧：{consensus['dissenting_member']['errors']} 个事件，三成员拦住 "
              f"{consensus['dissenting_member']['triple_rejected']} 个（{consensus['dissenting_member']['rejection_rate']:.2%}）。",
              '', '区间来自 2,000 次按真实类别分层的原图配对 bootstrap；同一次抽样复用于全部主模型、搭档和条件，只反映这三个固定模型的样本不确定性。',
              '![高置信错误拦截率](high-confidence.png)', '']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
        default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/evaluation-v3'))
    parser.add_argument('--audit', type=Path,
        default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/audit-verified-v2'))
    parser.add_argument('--fixed-answer-run', type=Path,
        default=Path('outputs/experiments/b3-ensemble/analysis/b3-fixed-answer-20261201-v5'))
    parser.add_argument('--output', type=Path,
        default=Path('outputs/experiments/b3-ensemble/analysis/b3-member-scaling-20261201-v1'))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261201)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        raise ValueError('Bootstrap repeats must be positive.')
    audit_summary, _ = verify_audited_run(args.run, args.audit)
    fixed_answer_summary = verify_run(args.fixed_answer_run)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    trajectory = Trajectory(args.output)
    trajectory.add('started', cache_only=True, principal_seeds=list(MEMBER_SEEDS))
    items = {}
    historical_matches = {}
    source_metrics = {
        condition: {
            source: json.loads((args.fixed_answer_run / f'{condition}-metrics.json').read_text(encoding='utf-8'))[source]
            for source in ('single_msp', 'fixed_answer_ensemble')}
        for condition in audit_summary['conditions']}
    for condition in audit_summary['conditions']:
        items[condition] = condition_item(condition, args.run)
        historical_matches[condition] = validate_seed42_baseline(
            items[condition], source_metrics, condition)
        principal_data = items[condition]
        np.savez_compressed(args.output / f'{condition}-decisions.npz',
            ids=principal_data[42]['ids'], targets=principal_data[42]['targets'],
            predictions=np.stack([principal_data[seed]['prediction'] for seed in MEMBER_SEEDS]),
            group_names=np.array([f'principal-{seed}:{group}'
                                  for seed in MEMBER_SEEDS for group in GROUP_NAMES]),
            scores=np.stack([principal_data[seed]['scores'][group]
                             for seed in MEMBER_SEEDS for group in GROUP_NAMES]),
            errors=np.stack([principal_data[seed]['errors'] for seed in MEMBER_SEEDS]))
        trajectory.add('condition_completed', condition=condition)
    corruption_conditions = [name for name in audit_summary['conditions'] if name != 'clean']
    comparisons = paired_bootstrap(items, args.bootstrap_repeats, args.bootstrap_seed)
    np.savez_compressed(args.output / 'bootstrap.npz',
        **{f'{seed}:{name}:{domain}': comparisons[seed][name][domain]
           for seed in MEMBER_SEEDS for name in BOOTSTRAP_COMPARISONS
           for domain in ('clean', 'corruption')},
        condition_names=np.array(audit_summary['conditions']), corruption_names=np.array(corruption_conditions),
        repeats=np.array(args.bootstrap_repeats), seed=np.array(args.bootstrap_seed))
    corruption_macros = {}
    for seed in MEMBER_SEEDS:
        corruption_macro = {group: {
            field: float(np.mean([items[condition][seed]['metrics'][group][field]
                                  for condition in corruption_conditions]))
            for field in ('accuracy', 'error_auroc', 'aurc', 'risk_at_90', 'ece_15_bins')}
            for group in GROUP_NAMES}
        pair_metrics = [items[condition][seed]['metrics'][group]
                        for condition in corruption_conditions
                        for group in ('pair-first', 'pair-second')]
        corruption_macro['pair_mean'] = {
            field: float(np.mean([row[field] for row in pair_metrics]))
            for field in ('accuracy', 'error_auroc', 'aurc', 'risk_at_90', 'ece_15_bins')}
        corruption_macros[str(seed)] = {'corruption_macro': corruption_macro}
    clean_macro = {group: {
        field: float(np.mean([items['clean'][seed]['metrics'][group][field] for seed in MEMBER_SEEDS]))
        for field in ('accuracy', 'error_auroc', 'aurc', 'risk_at_90', 'ece_15_bins')}
        for group in GROUP_NAMES}
    result = {
        'kind': 'b3-fixed-answer-member-scaling-v1', 'source_run': str(args.run.resolve()),
        'source_audit': str(args.audit.resolve()),
        'source_fixed_answer_run': str(args.fixed_answer_run.resolve()),
        'fixed_answer_source_manifest_sha256': fixed_answer_summary['manifest_sha256'],
        'historical_test_extension': True,
        'new_training_or_gpu_inference': False, 'members': audit_summary['members'],
        'conditions': audit_summary['conditions'], 'principal_seeds': list(MEMBER_SEEDS),
        'group_definition': {
            'fixed_answer': 'the selected principal member retains its argmax answer',
            'score': 'one minus the arithmetic mean of member probabilities for that answer',
            'pair_policy': 'evaluate each partner separately, then average metrics for reports'},
        'risk_coverage': {'accept_90': int(np.ceil(.90 * 10000)),
                          'tie_policy': 'ascending original-image SHA256 after error score'},
        'bootstrap': {'repeats': args.bootstrap_repeats, 'seed': args.bootstrap_seed,
                      'strata': 'true class; same draws reused across principals, partners and conditions'},
        'seed42_historical_match': historical_matches, 'clean_macro': clean_macro,
        **corruption_macros,
        'corruption_macro_principal_mean': aggregate_metrics(items, corruption_conditions),
        'observed_deltas': observation_deltas(items),
        'intervals': summarize_intervals(comparisons),
        'high_confidence': high_confidence_summary(items, corruption_conditions),
    }
    high_confidence_figure(items, corruption_conditions, args.output)
    write_csv(args.output / 'metrics.csv', metrics_rows(items))
    write_json(args.output / 'diagnostics.json', {
        condition: {str(seed): {'high_confidence': items[condition][seed]['high_confidence'],
                                'accepted_at_90': {group: int(items[condition][seed]['accepted'][group].sum())
                                                   for group in GROUP_NAMES}}
                    for seed in MEMBER_SEEDS}
        for condition in audit_summary['conditions']})
    (args.output / 'report.md').write_text(report(result), encoding='utf-8')
    trajectory.add('report_written')
    finalize(args.output, result, trajectory)
    print(json.dumps({'output': str(args.output),
                      'intervals': result['intervals']['principal_mean'],
                      'high_confidence': result['high_confidence']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
