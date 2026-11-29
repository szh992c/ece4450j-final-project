"""Export audited round17 evidence and produce a self-contained Chinese report."""

import argparse
import ast
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round17_execution import ROOT, DOCS, bounded, bindings, start, complete, completed
from src.sure_extensions import VARIANTS, LABELS


def audit_timing(directory, evaluation_root):
    summary = completed(directory)
    audit_directory = directory.parent.parent / 'audits/cost' / directory.name
    replay = completed(audit_directory)
    if (not replay['pass'] or not replay['timed_predictions_and_scores_bitwise_equal']
            or read_json(audit_directory / 'config.json')['cost_summary_sha256'] != digest(directory / 'summary.json')):
        raise ValueError('Timing report requires matching exact-shape replay of every stored request.')
    with (directory / 'requests.csv').open(encoding='utf-8', newline='') as handle:
        requests = list(csv.DictReader(handle))
    if len(requests) != summary['requests']:
        raise ValueError('Timing request count differs from its sealed summary.')
    expected_answers = {}
    if summary['phase'] == 'pilot':
        from src.round17_execution import load_npz
        for variant in summary['costs']:
            saved, _ = load_npz(evaluation_root / variant / f"seed-{summary['seed']}/decisions.npz")
            expected_answers[variant] = (saved, {int(original_id): index for index, original_id in enumerate(saved['ids'])})
    if expected_answers:
        for request in requests:
            saved, index_by_id = expected_answers[request['variant']]
            rows = np.array([index_by_id[int(original_id)] for original_id in ast.literal_eval(request['ids'])])
            view = ('clean', 'augmented').index(request['view'])
            predictions = np.asarray(ast.literal_eval(request['predictions']))
            np.testing.assert_array_equal(predictions, saved['predictions'][view, rows])
    for variant, costs in summary['costs'].items():
        for size, row in costs.items():
            values = np.array([float(request['milliseconds']) for request in requests
                               if request['variant'] == variant and request['batch_size'] == size])
            if len(values) != row['requests'] or (values <= 0.).any() or not np.isfinite(values).all():
                raise ValueError('Timing costs require all finite positive requests from this method and batch size.')
            np.testing.assert_array_equal([float(values.mean()), float(np.quantile(values, .95))], [row['mean_ms'], row['p95_ms']])
    return summary


def metric_rows(run_root, phase):
    rows = []
    if phase == 'pilot':
        domains = ['validation']
    else:
        from src.round16_evaluation import HISTORICAL, CORRUPTION_DOMAINS
        domains = ['selection', *HISTORICAL, *CORRUPTION_DOMAINS]
    for domain in domains:
        for seed in (142, 242):
            variants = list(VARIANTS) if phase == 'pilot' else ['history']
            for variant in variants:
                directory = run_root / phase / 'evaluation' / variant / f'seed-{seed}' if phase == 'pilot' else run_root / phase / 'evaluation' / domain / f'seed-{seed}'
                audit_name = variant if phase == 'pilot' or domain == 'selection' else domain
                audit_directory = run_root / phase / 'audits/evaluation' / audit_name / f'seed-{seed}'
                summary, audit = completed(directory), completed(audit_directory)
                if (not audit['pass'] or read_json(audit_directory / 'config.json')['evaluation_summary_sha256']
                        != digest(directory / 'summary.json')):
                    raise ValueError('Report requires the matching independent saved-logit audit.')
                methods = {variant: summary['metrics']} if phase == 'pilot' else summary['metrics']
                single_view = summary.get('official_corruption_single_view', False)
                for method, metrics in methods.items():
                    for view in (('clean',) if single_view else ('clean', 'augmented')):
                        point = metrics[view]
                        high = point['high_confidence']
                        rows.append({'phase': phase, 'domain': domain, 'seed': seed, 'variant': method,
                                     'method': LABELS.get(method, method), 'view': 'corrupted' if single_view else view,
                                     'samples': point['samples'], 'accuracy': point['accuracy'],
                                     'risk_at_80': point['risk_at_80'], 'risk_at_90': point['risk_at_90'],
                                     'risk_at_95': point['risk_at_95'], 'aurc': point['aurc'],
                                     'excess_aurc': point['excess_aurc'], 'M': '' if single_view else metrics['M'],
                                     'accepted_at_90': point['accepted_at_90'], 'accepted_errors_at_90': point['accepted_errors_at_90'],
                                     'high_confidence_predictions': high['predictions'], 'high_confidence_errors': high['errors'],
                                     'high_confidence_error_rate_all_samples': high['error_rate_all_samples']})
    return rows


def training_rows(run_root, phase):
    rows = []
    variants = list(VARIANTS) if phase == 'pilot' else ['ce', 'combined']
    for seed in (142, 242):
        for variant in variants:
            directory = run_root / phase / 'training' / variant / f'seed-{seed}'
            summary = completed(directory)
            audit_directory = run_root / phase / 'audits/training' / variant / f'seed-{seed}'
            audit = completed(audit_directory)
            if not audit['pass'] or read_json(audit_directory / 'config.json')['training_summary_sha256'] != digest(directory / 'summary.json'):
                raise ValueError('Training report requires the matching independent curve, labels and BN audit.')
            history = read_json(directory / 'history.json')
            np.testing.assert_allclose(summary['training_seconds'], sum(row['seconds'] for row in history), rtol=0., atol=1e-9)
            active = [row for row in history if row['train']['auxiliary_active']]
            sampled = sum(row['train']['samples'] for row in active)
            valid = sum(row['train']['ranking_valid_pairs'] for row in active)
            reversed_pairs = sum(row['train']['reversed_pairs'] for row in active)
            discordant = sum(row['train']['discordant_pairs'] for row in active)
            rows.append({'phase': phase, 'seed': seed, 'variant': variant, 'epochs': summary['epochs'],
                         'train_samples': summary['train_samples'], 'validation_samples': summary['validation_samples'],
                         'selected_epoch': summary['selected_epoch'], 'selected_model': summary['selected_model'],
                         'selected_validation_accuracy': summary['validation']['accuracy'],
                         'training_seconds': summary['training_seconds'], 'parameter_count': summary['parameter_count'],
                         'peak_cuda_allocated_bytes': summary['peak_cuda_allocated_bytes'],
                         'ranking_valid_pair_fraction_after_warmup': valid / sampled if sampled else 0.,
                         'same_image_discordant_pair_fraction_after_warmup': discordant / sampled if sampled else 0.,
                         'reversed_fraction_among_same_image_discordant': reversed_pairs / discordant if discordant else 0.,
                         'mean_pair_loss_after_warmup': float(np.mean([row['train']['pair'] for row in active])) if active else 0.,
                         'checkpoint_sha256': summary['checkpoint_sha256']})
    return rows


def interval_rows(directory):
    statistics = completed(directory)
    audit_directory = directory.parent.parent / 'audits/statistics' / statistics['domain']
    audit = completed(audit_directory)
    if not audit['pass'] or read_json(audit_directory / 'config.json')['statistics_summary_sha256'] != digest(directory / 'summary.json'):
        raise ValueError('Intervals require the matching independent literal-copy bootstrap audit.')
    with np.load(directory / 'bootstrap/draws.npz', allow_pickle=False) as archive:
        risk, accuracy = archive['risk'], archive['accuracy']
    methods = statistics['methods']
    rows = []
    for comparison, points in statistics['comparisons'].items():
        candidate, reference = comparison.split(' minus ', 1)
        candidate_index, reference_index = methods.index(candidate), methods.index(reference)
        for metric, point in points.items():
            index = {'clean': 0, 'augmented': 1, 'M': 2, 'corrupted': 0}[metric.removesuffix('_accuracy')]
            draws = accuracy if metric.endswith('_accuracy') else risk
            expected_interval = np.quantile(draws[:, candidate_index, index] - draws[:, reference_index, index], [.025, .975])
            np.testing.assert_array_equal(expected_interval, point['paired_group_bootstrap95'])
            np.testing.assert_array_equal([np.mean(point['per_seed']), np.std(point['per_seed'], ddof=1)],
                                          [point['mean'], point['sample_sd']])
            rows.append({'phase': statistics['phase'], 'domain': statistics['domain'], 'comparison': comparison,
                         'measure': metric, 'seed_142': point['per_seed'][0], 'seed_242': point['per_seed'][1],
                         'mean': point['mean'], 'sample_sd': point['sample_sd'],
                         'bootstrap95_low': point['paired_group_bootstrap95'][0],
                         'bootstrap95_high': point['paired_group_bootstrap95'][1], 'draws': statistics['draws']})
    return rows


def figures(run_root, output, points):
    variants = list(VARIANTS)
    labels = ['SURE', '+BN', '+CE', '+Pair', '+JSD', '+Fixed', '+Cross', '+Combined']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    metrics = [('M', 'Mean clean/paired risk@90 (%)'), ('risk_at_90', 'Paired risk@90 (%)'), ('accuracy', 'Clean accuracy (%)')]
    x = np.arange(len(variants))
    for axis, (metric, label) in zip(axes, metrics):
        for seed_index, seed in enumerate((142, 242)):
            values = [points[seed_index][variant]['M'] if metric == 'M' else
                      points[seed_index][variant]['augmented']['risk_at_90'] if metric == 'risk_at_90' else
                      points[seed_index][variant]['clean']['accuracy'] for variant in variants]
            axis.plot(x, 100. * np.array(values), marker='o', label=f'Seed {seed}', linewidth=1.4)
        axis.set_xticks(x, labels, rotation=35, ha='right')
        axis.set_ylabel(label)
        axis.grid(axis='y', alpha=.25)
    axes[0].legend(frameon=False)
    fig.savefig(output / 'pilot-ablation.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, seed in zip(axes, (142, 242)):
        for variant in ('sure', 'ce', 'combined'):
            history = read_json(run_root / 'pilot/training' / variant / f'seed-{seed}/history.json')
            axis.plot([row['epoch'] for row in history], [100. * row['validation']['accuracy'] for row in history], label=variant)
        axis.set_xlabel('Epoch')
        axis.set_ylabel('Clean Validation accuracy (%)')
        axis.set_title(f'Seed {seed}')
        axis.axvline(36.5, color='grey', linestyle='--', linewidth=.8)
        axis.grid(alpha=.2)
        axis.legend(frameon=False)
    fig.savefig(output / 'pilot-training-curves.png', dpi=170)
    plt.close(fig)


def report(run_root, output):
    run_root, output = Path(run_root), bounded(output)
    pilot = completed(run_root / 'pilot-gate')
    verification = completed(run_root / 'verification')
    if not verification['pass']:
        raise ValueError('Delivery requires the completed actual-weight and sampling verification.')
    full_completed = (run_root / 'full-gate/summary.json').exists()
    if pilot['gate']['proceed'] and not full_completed:
        raise ValueError('Passing pilot requires completed full two-seed evaluation before the final report.')
    config = {'kind': 'round17-audited-delivery-v1', 'pilot_gate_sha256': digest(run_root / 'pilot-gate/summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round17_execution.py', DOCS / 'plan.md']),
              'full_completed': full_completed, 'verification_sha256': digest(run_root / 'verification/summary.json')}
    if full_completed:
        config['full_gate_sha256'] = digest(run_root / 'full-gate/summary.json')
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    metrics = metric_rows(run_root, 'pilot')
    training = training_rows(run_root, 'pilot')
    intervals = interval_rows(run_root / 'pilot/statistics/validation')
    timing = []
    phases = ['pilot', 'full'] if full_completed else ['pilot']
    for phase in phases:
        for seed in (142, 242):
            summary = audit_timing(run_root / phase / 'cost' / f'seed-{seed}', run_root / phase / 'evaluation')
            for variant, costs in summary['costs'].items():
                for size, point in costs.items():
                    timing.append({'phase': phase, 'seed': seed, 'variant': variant, 'batch_size': int(size), **point})
    if full_completed:
        metrics.extend(metric_rows(run_root, 'full'))
        training.extend(training_rows(run_root, 'full'))
        from src.round16_evaluation import HISTORICAL, CORRUPTION_DOMAINS
        for domain in ('selection', *HISTORICAL, *CORRUPTION_DOMAINS):
            intervals.extend(interval_rows(run_root / 'full/statistics' / domain))
    write_csv(output / 'metrics.csv', metrics)
    write_csv(output / 'training.csv', training)
    write_csv(output / 'paired-intervals.csv', intervals)
    write_csv(output / 'cost.csv', timing)
    write_json(output / 'pilot-gate.json', pilot['gate'])
    if full_completed:
        write_json(output / 'full-gate.json', completed(run_root / 'full-gate')['gate'])
    figures(run_root, output, pilot['points'])
    budget = completed(run_root / 'budget')
    gate = pilot['gate']
    verdict = '预实验通过固定筛选，已完成完整两种子训练与历史比较。' if full_completed else '预实验未通过固定筛选，16 次消融已完成，本轮保留负结果。'
    lines = ['# 第十七轮 SURE 配对受扰与正确性排序', '', verdict, '',
             '## 预实验结果', '',
             f"Train 使用按类别抽取的 {budget['selected_train_samples']:,} 张完整近重复组图片，每次训练 60 轮。"
             '八组各使用 seed 142、242，全部 3,901 张 Validation 用于评价，checkpoint 按最早最高干净 accuracy 选择。', '',
             '| 方法 | 平均 M | 干净 accuracy | 受扰 accuracy | 干净 risk@90 | 受扰 risk@90 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for variant in VARIANTS:
        values = [np.mean([point[variant]['M'] for point in pilot['points']])]
        values += [np.mean([point[variant][view][metric] for point in pilot['points']])
                   for metric, view in (('accuracy', 'clean'), ('accuracy', 'augmented'), ('risk_at_90', 'clean'), ('risk_at_90', 'augmented'))]
        lines.append(f"| {LABELS[variant]} | " + ' | '.join(f'{100. * value:.4f}%' for value in values) + ' |')
    lines += ['', '| 方法 | 干净 / 受扰 AURC | 干净 / 受扰高置信错误数 |',
              '| --- | ---: | ---: |']
    for variant in VARIANTS:
        aurc = [np.mean([point[variant][view]['aurc'] for point in pilot['points']])
                for view in ('clean', 'augmented')]
        high_errors = [np.mean([point[variant][view]['high_confidence']['errors'] for point in pilot['points']])
                       for view in ('clean', 'augmented')]
        lines.append(f"| {LABELS[variant]} | " + ' / '.join(f'{value:.6f}' for value in aurc)
                     + ' | ' + ' / '.join(f'{value:.1f}' for value in high_errors) + ' |')
    lines += ['', 'AURC 使用比例单位。高置信错误按最大类别概率至少 0.99 计数，表中为两 seed 的平均张数。'
              'risk@80/95、离散 Excess-AURC 和各 seed 的高置信预测总数保存在全指标证据表中。']
    lines += ['', '| 固定门槛 | 实测平均差，pp | 通过 |', '| --- | ---: | --- |',
              f"| combined−SURE M ≤ −0.20 pp | {100. * gate['mean_M_delta']:+.4f} | {'是' if gate['risk_pass'] else '否'} |",
              f"| combined−SURE 干净 accuracy ≥ −0.30 pp | {100. * gate['mean_clean_accuracy_delta']:+.4f} | {'是' if gate['accuracy_pass'] else '否'} |",
              f"| combined−受扰 CE M ≤ −0.10 pp | {100. * gate['mean_ranking_increment_M_delta']:+.4f} | {'是' if gate['ranking_increment_pass'] else '否'} |", '',
              '门槛用于决定是否进入完整训练。逐种子值、全部视图指标、高置信错误和配对组区间见随附证据表。'
              'risk@90 每视图接受 3,511 张，分母按 ceil(0.9 × 3,901) 固定，错误由每个模型自己的最终答案产生。', '',
              '![八组预实验](pilot-ablation.png)', '', '![训练曲线](pilot-training-curves.png)', '',
              '## 排序增量与配对结构', '',
              '| Seed | combined−SURE M，pp | combined−受扰 CE M，pp | combined−SURE 干净 accuracy，pp |',
              '| --- | ---: | ---: | ---: |']
    for index, seed in enumerate((142, 242)):
        lines.append(f"| {seed} | {100. * gate['M_delta_per_seed'][index]:+.4f} | "
                     f"{100. * gate['ranking_increment_M_delta_per_seed'][index]:+.4f} | "
                     f"{100. * gate['clean_accuracy_delta_per_seed'][index]:+.4f} |")
    lines += ['', '| 参照 | combined−参照 M 平均，pp | 配对近重复组 bootstrap95，pp |',
              '| --- | ---: | --- |']
    pilot_statistics = completed(run_root / 'pilot/statistics/validation')
    for variant in VARIANTS:
        if variant == 'combined':
            continue
        row = pilot_statistics['comparisons']['combined minus ' + variant]['M']
        interval = ' 至 '.join(f'{100. * value:+.4f}' for value in row['paired_group_bootstrap95'])
        lines.append(f"| {LABELS[variant]} | {100. * row['mean']:+.4f} | {interval} |")
    lines += ['', '10,000 次 bootstrap 在每个类别内重抽整组近重复图片，两个模型 seed 固定，方法与视图共享抽样。'
              '每次重算整数接受预算，区间条件于这两个 seed、固定配置和历史 Validation。', '',
              '## 模块增量消融', '',
              '| 受控差值 | Seed 142 M 差，pp | Seed 242 M 差，pp | 平均 M 差，pp | 配对组 bootstrap95，pp | 干净 accuracy 平均差，pp |',
              '| --- | ---: | ---: | ---: | --- | ---: |']
    for comparison, label in (('bn minus sure', '受扰 BN−SURE'), ('ce minus sure', '受扰 CE−SURE'),
                              ('pair minus sure', '同图排序−SURE'), ('jsd minus ce', 'JSD−受扰 CE'),
                              ('fixed minus ce', '固定方向排序−受扰 CE'), ('cross minus ce', '跨图片排序−受扰 CE'),
                              ('combined minus ce', '正确性定向同图排序−受扰 CE')):
        difference = pilot_statistics['comparisons'][comparison]
        risk, accuracy = difference['M'], difference['clean_accuracy']
        interval = ' 至 '.join(f'{100. * value:+.4f}' for value in risk['paired_group_bootstrap95'])
        lines.append(f"| {label} | {100. * risk['per_seed'][0]:+.4f} | {100. * risk['per_seed'][1]:+.4f} | "
                     f"{100. * risk['mean']:+.4f} | {interval} | {100. * accuracy['mean']:+.4f} |")
    ce_difference = pilot_statistics['comparisons']['ce minus sure']
    ranking_difference = pilot_statistics['comparisons']['combined minus ce']
    lines += ['',
              f"受扰 CE 相对 SURE 的平均 M 变化为 {100. * ce_difference['M']['mean']:+.4f} pp，"
              f"干净 accuracy 变化为 {100. * ce_difference['clean_accuracy']['mean']:+.4f} pp。"
              f"在相同受扰 CE 上加入正确性定向同图排序，平均 M 进一步变化 "
              f"{100. * ranking_difference['M']['mean']:+.4f} pp，"
              f"干净 accuracy 变化为 {100. * ranking_difference['clean_accuracy']['mean']:+.4f} pp。"]
    if not full_completed:
        failed_criteria = [label for passed, label in ((gate['risk_pass'], '相对 SURE 的风险改善'),
                                                       (gate['accuracy_pass'], '干净准确率保持'),
                                                       (gate['ranking_increment_pass'], '排序相对受扰 CE 的增量'))
                           if not passed]
        lines += ['', '本轮完整训练筛选未通过的条件为' + '、'.join(failed_criteria) + '。'
                  '结果来自 12,000 张规模的两种子预实验，正式完整规模的收益仍待其他固定协议评价。']
    lines += ['',
              '受扰 BN 对照仅通过额外前向更新在线 BN，其可训练参数与 SURE 逐位一致。'
              '所有 SWA 状态经 Train-only 弱增强重算后逐位核对，具体结果保存在独立验证凭证。', '',
              '| Seed | 组合有效配对比例 | 有效同图配对中的反向正确性比例 | 组合平均排序损失 |',
              '| --- | ---: | ---: | ---: |']
    for row in training:
        if row['phase'] == 'pilot' and row['variant'] == 'combined':
            lines.append(f"| {row['seed']} | {100. * row['ranking_valid_pair_fraction_after_warmup']:.3f}% | "
                         f"{100. * row['reversed_fraction_among_same_image_discordant']:.3f}% | {row['mean_pair_loss_after_warmup']:.6f} |")
    if full_completed:
        full_gate = completed(run_root / 'full-gate')['gate']
        lines += ['', '## 完整两种子历史比较', '',
                  f"CINIC selection 主比较的 combined−原 SURE 平均 M 为 {100. * full_gate['mean_M_delta']:+.4f} pp，"
                  f"干净 accuracy 差为 {100. * full_gate['mean_clean_accuracy_delta']:+.4f} pp。"
                  f"combined−受扰 CE 平均 M 为 {100. * full_gate['mean_ranking_increment_M_delta']:+.4f} pp。", '',
                  '| 历史域 | combined−SURE risk@90 / M，pp | 配对组 bootstrap95，pp |', '| --- | ---: | --- |']
        from src.round16_evaluation import HISTORICAL, CORRUPTION_DOMAINS
        for domain in ('selection', *HISTORICAL, *CORRUPTION_DOMAINS):
            result = completed(run_root / 'full/statistics' / domain)
            measure = 'corrupted' if result['official_corruption_single_view'] else 'M'
            point = result['comparisons']['combined minus SURE'][measure]
            lines.append(f"| {domain} | {100. * point['mean']:+.4f} | "
                         + ' 至 '.join(f'{100. * value:+.4f}' for value in point['paired_group_bootstrap95']) + ' |')
        lines += ['', 'CIFAR-10、CINIC、STL 和固定扰动已经参与项目开发，本轮表格采用历史数据比较范围。'
                  'CIFAR-10-C 每个条件只计一个实际受扰视图。', '']
    total_training = sum(row['training_seconds'] for row in training)
    lines += ['', '## 训练和推理成本', '',
              f"纳入本轮正式曲线的训练耗时合计 {total_training / 3600.:.3f} GPU 小时。"
              f"矩阵开训前的 12,000 张规模估计为 {budget['estimated_matrix_hours_at_12000']:.3f} 小时。"
              '冒烟、校准、逐图评价、统计和推理测量分别保存。训练时间为每轮训练、SWA BN 与 Validation 的总和。', '',
              '| 方法 | 两 seed 平均训练，分钟 | Batch 1 平均 / P95，ms | Batch 128 平均 / P95，ms |',
              '| --- | ---: | ---: | ---: |']
    for variant in VARIANTS:
        minutes = np.mean([row['training_seconds'] for row in training if row['phase'] == 'pilot' and row['variant'] == variant]) / 60.
        durations = []
        for size in (1, 128):
            subset = [row for row in timing if row['phase'] == 'pilot' and row['variant'] == variant and row['batch_size'] == size]
            durations.append(f"{np.mean([row['mean_ms'] for row in subset]):.3f} / {np.mean([row['p95_ms'] for row in subset]):.3f}")
        lines.append(f"| {LABELS[variant]} | {minutes:.2f} | {' | '.join(durations)} |")
    plan_link = Path(os.path.relpath(DOCS / 'plan.md', output)).as_posix()
    research_link = Path(os.path.relpath(ROOT / 'docs/research/sure-extensions-and-prior-art.md', output)).as_posix()
    failures = [path.relative_to(run_root).as_posix() for path in run_root.rglob('failure-*.json')]
    command_failures = []
    for path in sorted((run_root / 'commands').glob('*-command.json')):
        receipt = read_json(path)
        if receipt.get('returncode') not in (None, 0):
            command_failures.append({'receipt': path.relative_to(run_root).as_posix(),
                                     'returncode': receipt['returncode']})
    lines += ['', '推理从已解码的 CPU 图像批次开始，到 CPU 分类答案和 MSP 风险分数结束。'
              '表中 P95 为两个 seed 各自 P95 的平均。延迟不参与本轮筛选。', '',
              '最初报告检查发现跨批大小的 MSP 分数差异，原失败凭证保留。'
              '新增核验按实际批大小和图片顺序重放全部计时请求，分类答案与风险分数逐位相同。'
              '256 张计时图片及其配对视图的接受集合和完整错误风险曲线也与原 batch 128 评价一致。'
              f"跨批次参考分数最大差异为 {max(completed(run_root / phase / 'audits/cost' / f'seed-{seed}')['maximum_reference_score_difference'] for phase in phases for seed in (142, 242)):.8g}，"
              '该差异作为实测数值记录。', '',
              '## 核验和方法来源', '',
              '真实三轮训练的连续／恢复权重、SGD momentum、SWA、scheduler、正确性历史和全部 RNG 逐位一致。'
              '各消融的初始化、Train ID、每轮随机状态和实际首批弱／受扰图片摘要一致。'
              '训练 ID、真标签、近重复组、实际损失、SAM 前向数、BN 更新和 SWA Train-only 重算通过独立审计。'
              '保存 logits 的最终答案、错误、接受集合、整条风险曲线和主要指标通过独立 NumPy 复算。', '',
              f"另外重载全部候选的实际在线、SWA 与最佳权重，核对 BN 状态，"
              f"{verification['actual_selected_weight_prediction_events_replayed']:,} 次真实输入预测与保存 logits 逐位一致。"
              f"{verification['historical_frozen_source_bindings_verified']} 份既有封存源码摘要通过复核。", '',
              'SURE 与采用的 RegMixup、CRL、SAM、SWA、JSD、跨视图排序具有原论文先例。'
              '本轮实验评价同图受扰监督及正确性定向排序的项目适配与增量消融。'
              '隔离代码审查工具启动时返回参数解析错误，实际采用本地代码审查与自动验证。'
              f'[固定协议]({plan_link}) · [文献与贡献归属]({research_link})', '',
              '[逐 seed 全指标](metrics.csv) · [训练与有效配对](training.csv) · '
              '[配对组区间](paired-intervals.csv) · [推理成本](cost.csv) · [预实验门槛](pilot-gate.json)', '',
              f"执行目录保留 {len(failures)} 份训练失败记录及 {len(command_failures)} 次非零退出命令凭证。"
              '历史模型、原始预测和失败产物保存在各自来源目录。', '']
    (output / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    summary = {'kind': config['kind'], 'complete': True, 'pilot_training_runs': 16,
               'full_training_runs': 4 if full_completed else 0, 'pilot_gate': pilot['gate'],
               'metric_rows': len(metrics), 'training_rows': len(training), 'interval_rows': len(intervals),
               'cost_rows': len(timing), 'training_seconds': total_training,
               'failure_records': failures, 'independent_report_values_verified': True,
               'failed_command_receipts': command_failures,
               'isolated_review_tool_failed': True, 'local_review_performed': True,
               'historical_data_only': True}
    return complete(output, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.output)
