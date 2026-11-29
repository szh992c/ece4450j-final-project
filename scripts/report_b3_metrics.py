"""Recompute B3 metrics from sealed round16 and round17 predictions and publish tables."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from scripts.audit_sure_round17 import independent_metrics, softmax_numpy
from src.b3_metrics import ECE_BINS, PROTOCOL, b3_answer_metrics
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import array_digest, read_json
from src.round15_execution import EVALUATION, verify_bindings
from src.round16_evaluation import CORRUPTION_DOMAINS, HISTORICAL, METHODS, VIEWS
from src.round17_execution import ROOT, bindings, bounded, complete, completed, load_npz, save_npz, start
from src.sure_extensions import LABELS, VARIANTS


PILOT_RUN = ROOT / 'outputs/experiments/round17/runs/experiment-20261129'
HISTORY_RUN = ROOT / 'outputs/experiments/round16/runs/comparison-20261126'
PILOT_SEEDS = (142, 242)
HISTORY_SEEDS = (142, 242, 342, 442, 542)
PLOT_NAMES = {
    'sure': 'SURE', 'bn': '受扰 BN', 'ce': '受扰 CE', 'pair': '同图正确性排序',
    'jsd': 'CE + JSD', 'fixed': 'CE + 固定方向排序', 'cross': 'CE + 跨图片排序',
    'combined': 'CE + 正确性定向同图排序',
    'MSP': 'ResNet-18 + MSP', 'C25-A': 'C25-A', 'Deep Ensemble': '三成员集成', 'SURE': 'SURE',
}
DOMAIN_NAMES = {'validation': 'Validation', 'cifar-clean': 'CIFAR-10',
                'cinic-valid': 'CINIC valid', 'stl': 'STL 九类'}
CORRUPTION_NAMES = {'gaussian_noise': '高斯噪声', 'motion_blur': '运动模糊',
                    'fog': '雾', 'jpeg_compression': 'JPEG 压缩'}
COLORS = ('#687789', '#b99554', '#0072b2', '#009e73', '#a65ba7', '#d55e00', '#8a6fba', '#cc4473')


def verified_evaluation(directory, audit_directory, inputs):
    summary = completed(directory)
    audit = completed(audit_directory)
    audit_config = read_json(audit_directory / 'config.json')
    if audit['pass'] is not True or audit_config['evaluation_summary_sha256'] != digest(directory / 'summary.json'):
        raise ValueError(f'B3 input evaluation and passing audit are detached: {directory}')
    for folder in (directory, audit_directory):
        for filename in ('summary.json', 'manifest.json', 'config.json'):
            path = folder / filename
            inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    for name, expected in read_json(directory / 'manifest.json').items():
        if Path(name).suffix == '.npz':
            inputs[(directory / name).relative_to(ROOT).as_posix()] = expected
    return summary


def audit_b3_metrics(ids, targets, probability, scores, saved, original):
    metrics, actual = b3_answer_metrics(ids, targets, probability, scores)
    independent, arrays = independent_metrics(ids, targets, probability=probability, scores=scores)
    for key in ('predictions', 'errors', 'ranked_accepted', 'risk_curves'):
        np.testing.assert_array_equal(actual[key], arrays[key])
        np.testing.assert_array_equal(saved[key], arrays[key])
    for key in ('class_probabilities', 'scores'):
        np.testing.assert_allclose(saved[key], arrays[key], rtol=0, atol=2e-15)
    for index, view in enumerate(VIEWS):
        row = metrics[view]
        reference = independent[view]
        for name in ('accuracy', 'total_errors', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95'):
            np.testing.assert_allclose(row[name], reference[name], rtol=0, atol=2e-15)
            np.testing.assert_allclose(row[name], original[view][name], rtol=0, atol=2e-15)
        for field, value in reference['high_confidence'].items():
            if row['high_confidence'][field] != value or original[view]['high_confidence'][field] != value:
                raise ValueError('High-confidence counts differ from own final answers.')
        confidence = probability[index].max(1)
        errors = arrays['errors'][index]
        bin_ids = np.minimum(np.floor(confidence * ECE_BINS).astype(int), ECE_BINS - 1)
        correct_counts = np.bincount(bin_ids, weights=(~errors).astype(int), minlength=ECE_BINS)
        confidence_sums = np.bincount(bin_ids, weights=confidence, minlength=ECE_BINS)
        ece = float(np.abs(correct_counts - confidence_sums).sum() / len(ids))
        np.testing.assert_allclose(row['ece_15_bins'], ece, rtol=0, atol=2e-14)
        positives = int(errors.sum())
        auc = None
        if 0 < positives < len(ids):
            ranks = rankdata(scores[index], method='average')
            auc = float((ranks[errors].sum() - positives * (positives + 1) / 2)
                        / (positives * (len(ids) - positives)))
        if auc is None:
            if row['error_auroc'] is not None or original[view]['error_auroc'] is not None:
                raise ValueError('Single-class error AUROC must be undefined.')
        else:
            np.testing.assert_allclose([row['error_auroc'], original[view]['error_auroc']], auc, rtol=0, atol=2e-15)
    return metrics, arrays['risk_curves']


def metric_rows(experiment, domain, seed, method, metrics, single_view=False):
    corruption, severity = domain.rsplit('-', 1) if single_view else ('', '')
    rows = []
    for view in (('clean',) if single_view else VIEWS):
        row = metrics[view]
        rows.append({'experiment': experiment, 'domain': domain, 'corruption': corruption,
                     'severity': int(severity) if single_view else '', 'seed': seed,
                     'method': method, 'method_name': LABELS.get(method, PLOT_NAMES.get(method, method)),
                     'view': 'corrupted' if single_view else view, 'samples': row['samples'],
                     'accuracy': row['accuracy'], 'ece_15_bins': row['ece_15_bins'],
                     'error_auroc': row['error_auroc'], 'total_errors': row['total_errors'],
                     'high_confidence_predictions': row['high_confidence']['predictions'],
                     'high_confidence_errors': row['high_confidence']['errors']})
    return rows


def aggregate_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['experiment'], row['domain'], row['method'], row['view']].append(row)
    results = []
    for values in grouped.values():
        sample_sizes = {row['samples'] for row in values}
        seeds = sorted(row['seed'] for row in values)
        if len(sample_sizes) != 1 or len(seeds) != len(set(seeds)):
            raise ValueError('B3 aggregation requires aligned sample counts and distinct seeds.')
        first = values[0]
        aucs = [row['error_auroc'] for row in values]
        results.append({name: first[name] for name in ('experiment', 'domain', 'corruption', 'severity',
                                                     'method', 'method_name', 'view')}
                       | {'seeds': ','.join(map(str, seeds)), 'seed_count': len(seeds),
                          'samples_per_seed': first['samples'], 'prediction_events': first['samples'] * len(seeds),
                          'accuracy_mean': float(np.mean([row['accuracy'] for row in values])),
                          'ece_15_bins_mean': float(np.mean([row['ece_15_bins'] for row in values])),
                          'error_auroc_mean': float(np.mean(aucs)) if all(value is not None for value in aucs) else None,
                          'total_errors': sum(row['total_errors'] for row in values),
                          'high_confidence_predictions': sum(row['high_confidence_predictions'] for row in values),
                          'high_confidence_errors': sum(row['high_confidence_errors'] for row in values)})
    return results


def collect_pilot(run, inputs):
    rows, curves, identity = [], {}, None
    for variant in VARIANTS:
        for seed in PILOT_SEEDS:
            relative = Path(variant) / f'seed-{seed}'
            directory = run / 'pilot/evaluation' / relative
            summary = verified_evaluation(directory, run / 'pilot/audits/evaluation' / relative, inputs)
            if summary['variant'] != variant or summary['seed'] != seed or summary['samples'] != 3901:
                raise ValueError('Pilot inputs differ from the completed eight-group, two-seed matrix.')
            raw, _ = load_npz(directory / 'logits.npz')
            saved, _ = load_npz(directory / 'decisions.npz')
            for name in ('ids', 'targets', 'groups'):
                np.testing.assert_array_equal(raw[name], saved[name])
            current_identity = {name: array_digest(raw[name]) for name in ('ids', 'targets', 'groups')}
            if identity is not None and current_identity != identity:
                raise ValueError('Pilot methods or seeds use different original images, labels or groups.')
            identity = current_identity
            probability = softmax(raw['logits'].astype(np.float64), axis=-1)
            np.testing.assert_allclose(probability, softmax_numpy(raw['logits']), rtol=0, atol=2e-15)
            point, risk = audit_b3_metrics(raw['ids'], raw['targets'], probability,
                                          1. - probability.max(-1), saved, summary['metrics'])
            rows.extend(metric_rows('round17', 'validation', seed, variant, point))
            for index, view in enumerate(VIEWS):
                curves['validation', variant, seed, view] = risk[index]
            print(f'B3 round17 {variant} seed {seed} verified', flush=True)
    return rows, curves


def raw_history(config, inputs):
    source = EVALUATION / config['domain'] / f"group-{config['group']}/records.npz"
    expected = config['old_records_sha256']
    if digest(source) != expected:
        raise ValueError('Historical member logits differ from the original round16 source binding.')
    inputs[source.relative_to(ROOT).as_posix()] = expected
    with np.load(source, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in ('ids', 'targets', 'groups', 'logits')}


def collect_history(run, inputs):
    rows, curves, domain_identities = [], {}, {}
    for domain in (*HISTORICAL, *CORRUPTION_DOMAINS):
        single_view = domain in CORRUPTION_DOMAINS
        for seed in HISTORY_SEEDS:
            group = (seed - 42) // 100
            directory = run / 'evaluation' / domain / f'group-{group}'
            summary = verified_evaluation(directory, run / 'audits' / domain / f'group-{group}', inputs)
            config = read_json(directory / 'config.json')
            if (summary['seed'] != seed or summary['domain'] != domain or tuple(summary['methods']) != METHODS
                    or summary['official_corruption_single_view'] != single_view):
                raise ValueError('Historical B3 inputs differ from the completed methods, seeds or views.')
            raw = raw_history({**config, 'domain': domain}, inputs)
            identity = {name: array_digest(raw[name]) for name in ('ids', 'targets', 'groups')}
            if any(identity[name] != config[f'{name}_sha256'] for name in identity):
                raise ValueError('Historical original IDs, labels or groups differ from the sealed evaluation.')
            if domain in domain_identities and identity != domain_identities[domain]:
                raise ValueError('Historical seeds use different original images, labels or groups.')
            domain_identities[domain] = identity
            members = softmax(raw['logits'].astype(np.float64), axis=-1)
            np.testing.assert_allclose(members, softmax_numpy(raw['logits']), rtol=0, atol=2e-15)
            sure, _ = load_npz(directory / 'sure-logits.npz')
            for name in ('ids', 'targets', 'groups'):
                np.testing.assert_array_equal(raw[name], sure[name])
            sure_probability = softmax(sure['logits'].astype(np.float64), axis=-1)
            np.testing.assert_allclose(sure_probability, softmax_numpy(sure['logits']), rtol=0, atol=2e-15)
            probabilities = {'MSP': members[0], 'C25-A': members[0],
                             'Deep Ensemble': members.mean(0), 'SURE': sure_probability}
            for method in METHODS:
                saved, _ = load_npz(directory / f'{method}-decisions.npz')
                for name in ('ids', 'targets', 'groups'):
                    np.testing.assert_array_equal(raw[name], saved[name])
                probability = probabilities[method]
                scores = saved['scores'] if method == 'C25-A' else 1. - probability.max(-1)
                point, risk = audit_b3_metrics(raw['ids'], raw['targets'], probability, scores,
                                              saved, summary['metrics'][method])
                if single_view:
                    for array in (probability, scores, saved['predictions'], saved['errors'], risk):
                        np.testing.assert_array_equal(array[0], array[1])
                rows.extend(metric_rows('round16', domain, seed, method, point, single_view))
                for index, view in enumerate(('corrupted',) if single_view else VIEWS):
                    curves[domain, method, seed, view] = risk[index]
            print(f'B3 round16 {domain} seed {seed} verified', flush=True)
    return rows, curves


def curve_archives(destination, curves, methods, seeds):
    domains = tuple(dict.fromkeys(key[0] for key in curves))
    for domain in domains:
        views = tuple(dict.fromkeys(key[3] for key in curves if key[0] == domain))
        risk = np.array([[[curves[domain, method, seed, view] for view in views]
                          for seed in seeds] for method in methods])
        n = risk.shape[-1]
        save_npz(destination / f'{domain}-risk-curves.npz',
                 {'coverage': np.arange(1, n + 1) / n, 'risk': risk,
                  'methods': np.array(methods), 'seeds': np.array(seeds), 'views': np.array(views)},
                 {'protocol': PROTOCOL, 'axis_order': ['method', 'seed', 'view', 'accepted_rank']})


def plot_risk(destination, curves, domains, methods, seeds, filename):
    fig, axes = plt.subplots(2, len(domains), figsize=(6.4 * len(domains), 8), squeeze=False, layout='constrained')
    for column, domain in enumerate(domains):
        for view_index, view in enumerate(VIEWS):
            axis = axes[view_index, column]
            for index, method in enumerate(methods):
                risk = np.stack([curves[domain, method, seed, view] for seed in seeds]).mean(0)
                n = len(risk)
                axis.plot(100. * np.arange(1, n + 1) / n, 100. * risk,
                          color=COLORS[index], linewidth=1.8, linestyle='--' if method == 'bn' else '-',
                          label=PLOT_NAMES[method])
            axis.set(xlim=(0, 100), ylim=(0, None), xlabel='覆盖率（%）', ylabel='接受预测的错误率（%）',
                     title=DOMAIN_NAMES[domain] + (' · 干净' if view == 'clean' else ' · 配对受扰'))
            axis.grid(axis='y', color='#e4e8ec', linewidth=.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2 if len(methods) > 4 else 4, frameon=False)
    fig.savefig(destination / filename, dpi=180)
    plt.close(fig)


def plot_severity(destination, means):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for axis, (corruption, title) in zip(axes.flat, CORRUPTION_NAMES.items()):
        for index, method in enumerate(METHODS):
            points = sorted((row for row in means if row['corruption'] == corruption and row['method'] == method),
                            key=lambda row: row['severity'])
            axis.plot([row['severity'] for row in points], [100. * row['accuracy_mean'] for row in points],
                      marker='o', color=COLORS[index], linestyle='--' if method == 'C25-A' else '-',
                      linewidth=1.8, label=PLOT_NAMES[method])
        axis.set(title=title, xlabel='CIFAR-10-C 干扰强度', ylabel='Accuracy（%）', xticks=[1, 3, 5], ylim=(0, 100))
        axis.grid(axis='y', color='#e4e8ec', linewidth=.6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=4, frameon=False)
    fig.savefig(destination / 'accuracy-by-severity.png', dpi=180)
    plt.close(fig)


def metric_table(rows):
    lines = ['| 方法 | Accuracy ↑ | ECE15 ↓ | Error AUROC ↑ | 高置信错误数 | 高置信预测数 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        auc = '未定义' if row['error_auroc_mean'] is None else f"{row['error_auroc_mean']:.4f}"
        lines.append(f"| {row['method_name']} | {100. * row['accuracy_mean']:.2f}% | "
                     f"{100. * row['ece_15_bins_mean']:.2f}% | {auc} | "
                     f"{row['high_confidence_errors']:,} | {row['high_confidence_predictions']:,} |")
    return lines


def write_report(destination, experiment, means):
    pilot = experiment == 'round17'
    seeds = PILOT_SEEDS if pilot else HISTORY_SEEDS
    lines = [f"# {'第十七轮两种子消融' if pilot else '第十六轮五种子历史比较'}的 B3 指标", '',
             '本页按 B3 推荐展示分类准确率、校准、错误检测 AUROC 和风险—覆盖率曲线，并增加高置信错误数。', '',
             '## 指标定义', '',
             '| 指标 | 展示的方面 | 方向 |', '| --- | --- | --- |',
             '| Accuracy | 模型自身最终分类答案的正确比例 | 越高越好 |',
             '| ECE15 | 最大类别概率与实际正确率的偏差，按 15 个等宽置信度箱加权 | 越低越好 |',
             '| Error-detection AUROC | 风险分数区分正确预测与错误预测的排序能力，错误为正类 | 越高越好 |',
             '| Risk–coverage curve | 从低风险到高风险逐步接受预测时，接受集合的错误比例 | 同一覆盖率越低越好 |',
             '| 高置信错误数 | 最大类别概率至少 0.99 且最终分类错误的预测事件数 | 结合高置信预测总数解读 |', '',
             f"Accuracy、ECE15 和 AUROC 为 {len(seeds)} 个种子的等权平均。"
             '高置信错误与高置信预测均为种子合计的整数事件数，同一原图可被不同种子各预测一次。'
             'ECE15 使用各方法的分类 MSP，置信度 1 计入最后一箱。'
             '曲线按各方法的风险分数排序，同分使用原图 ID 的固定 SHA256 排序。', '']
    if pilot:
        lines.extend(['Train 使用 12,000 张图片，训练 60 轮，Validation 为 3,901 张。'
                      'seed 142、242 每个视图合计 7,802 次预测。配对受扰来自固定模拟变换，采用历史开发数据范围。', ''])
    else:
        lines.extend(['seed 为 142、242、342、442、542，每个 SURE 模型训练 200 轮。'
                      'CIFAR-10、CINIC valid、STL 和 CIFAR-10-C 均按历史数据比较解释。'
                      'C25-A 的分类概率和答案来自主模型，其 AUROC 与曲线使用冻结的 C25-A 风险分数。', ''])
    domains = ('validation',) if pilot else HISTORICAL
    for domain in domains:
        for view in VIEWS:
            values = [row for row in means if row['domain'] == domain and row['view'] == view]
            lines.extend([f"## {DOMAIN_NAMES[domain]} {'干净' if view == 'clean' else '配对受扰'}", '',
                          f"每个种子 {values[0]['samples_per_seed']:,} 张原图，"
                          f"每种方法合计 {values[0]['prediction_events']:,} 次预测。", '', *metric_table(values), ''])
    lines.extend(['## Risk–coverage curve', '',
                  '每条曲线在同一接受数量下平均各种子的错误风险，绘制全部实际排名。'
                  '横轴覆盖率表示接受预测占全部样本的比例，纵轴表示接受集合中的错误比例。', '',
                  '![风险与覆盖率](risk-coverage.png)', ''])
    if not pilot:
        lines.extend(['## 按干扰强度的准确率', '',
                      '四类 CIFAR-10-C 干扰分别展示已评价的强度 1、3、5。每条件每种子 10,000 张图片，'
                      '同一官方受扰视图在原数组中的兼容副本只计一次。', '',
                      '![按干扰强度的准确率](accuracy-by-severity.png)', '',
                      '| 干扰 | 强度 | ResNet-18 + MSP | C25-A | 三成员集成 | SURE |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for corruption, title in CORRUPTION_NAMES.items():
            for severity in (1, 3, 5):
                points = [next(row for row in means if row['corruption'] == corruption
                               and row['severity'] == severity and row['method'] == method) for method in METHODS]
                lines.append(f'| {title} | {severity} | ' + ' | '.join(
                    f"{100. * row['accuracy_mean']:.2f}%" for row in points) + ' |')
        lines.extend(['', '各干扰强度的 ECE15、AUROC 和高置信错误同时保存在指标表中。', ''])
    plan_link = Path(os.path.relpath(ROOT / f'docs/experiments/{experiment}/plan.md', destination)).as_posix()
    probability_text = ('各候选分类概率从保存的 logits 重新计算。' if pilot else
                        '分类概率从保存的成员 logits 重新计算，集成先逐成员 softmax 再平均概率。')
    lines.extend(['## 来源与复算', '',
                  probability_text +
                  '最终答案、错误标签、三个接受集合和完整风险曲线与保存数组逐项核对。'
                  'ECE15 另用每箱正确次数及置信度总和复算，AUROC 另用含同分平均秩的秩和公式复算。', '',
                  '[逐 seed 指标](metrics-per-seed.csv) · [平均指标与整数事件数](metrics-mean.csv) · '
                  '[复算凭证](../summary.json) · [原始输入绑定](../input-bindings.json)', '',
                  '完整逐 seed 风险曲线数组保存于本地同一导出目录，轴顺序为方法、种子、视图和接受排名。', '',
                  f'[原固定协议]({plan_link})记录已执行的训练筛选及门槛。'])
    if pilot:
        history_link = Path(os.path.relpath(ROOT / 'docs/experiments/round16/b3/README.md', destination)).as_posix()
        lines.extend(['', f'[CIFAR-10-C 强度 1、3、5 的已有结果]({history_link}#按干扰强度的准确率)'
                      '来自第十六轮五种子历史比较。'])
    (destination / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def publish(output):
    summary = completed(output)
    inputs = read_json(output / 'input-bindings.json')
    verify_bindings(inputs)
    for experiment in ('round17', 'round16'):
        source = output / experiment
        destination = ROOT / 'docs/experiments' / experiment / 'b3'
        destination.mkdir(parents=True, exist_ok=True)
        names = ['metrics-per-seed.csv', 'metrics-mean.csv', 'risk-coverage.png']
        if experiment == 'round16':
            names.append('accuracy-by-severity.png')
        files = [(source / name, name) for name in names]
        files.extend([(output / 'summary.json', 'summary.json'), (output / 'input-bindings.json', 'input-bindings.json')])
        copies = {}
        for origin, name in files:
            target = destination / name
            payload = origin.read_bytes()
            if target.exists() and target.read_bytes() != payload:
                raise FileExistsError(f'Published B3 evidence has different bytes: {target}')
            if not target.exists():
                target.write_bytes(payload)
            copies[name] = {'source': origin.relative_to(ROOT).as_posix(),
                            'sha256': digest(origin), 'bytes': len(payload)}
        text = (source / 'README.md').read_text(encoding='utf-8')
        text = text.replace('(../summary.json)', '(summary.json)').replace('(../input-bindings.json)', '(input-bindings.json)')
        plan_link = Path(os.path.relpath(ROOT / f'docs/experiments/{experiment}/plan.md', source)).as_posix()
        text = text.replace(f'({plan_link})', '(../plan.md)')
        history_link = Path(os.path.relpath(ROOT / 'docs/experiments/round16/b3/README.md', source)).as_posix()
        text = text.replace(f'({history_link}#', '(../../round16/b3/README.md#')
        target = destination / 'README.md'
        if target.exists() and target.read_text(encoding='utf-8') != text:
            raise FileExistsError('Existing B3 report differs from the completed export.')
        if not target.exists():
            target.write_text(text, encoding='utf-8')
        binding = {'schema': 'b3-metrics-publication-v1', 'experiment': experiment,
                   'source_summary_sha256': digest(output / 'summary.json'),
                   'source_report_sha256': digest(source / 'README.md'), 'public_report_sha256': digest(target),
                   'copies': copies, 'own_answers_verified': summary['own_answers_verified'],
                   'input_bindings_verified': True}
        binding_path = destination / 'binding.json'
        if binding_path.exists() and read_json(binding_path) != binding:
            raise FileExistsError('Existing B3 publication binding differs from the completed export.')
        if not binding_path.exists():
            write_json(binding_path, binding)


def export(pilot_run, history_run, output):
    output = bounded(output)
    sources = [Path(__file__), ROOT / 'src/b3_metrics.py', ROOT / 'src/rm_evaluation.py',
               ROOT / 'src/round16_evaluation.py', ROOT / 'src/round17_execution.py',
               ROOT / 'scripts/audit_sure_round17.py', ROOT / 'src/evaluate_baselines.py',
               ROOT / 'src/cross_layer_reliability.py', ROOT / 'src/experiment_utils.py',
               ROOT / 'src/round15_execution.py', ROOT / 'src/cinic_confirmation.py',
               ROOT / 'src/round14_data.py', ROOT / 'src/sure_extensions.py']
    config = {'kind': 'b3-metrics-postprocessing-v1', 'protocol': PROTOCOL, 'source_sha256': bindings(sources),
              'pilot_run': pilot_run.relative_to(ROOT).as_posix(), 'history_run': history_run.relative_to(ROOT).as_posix(),
              'pilot_status_sha256': digest(pilot_run / 'status.json'),
              'history_status_sha256': digest(history_run / 'status.json')}
    if (output / 'summary.json').exists():
        verify_bindings(config['source_sha256'])
        verify_bindings(read_json(output / 'input-bindings.json'))
        return completed(output, config)
    for run in (pilot_run, history_run):
        if read_json(run / 'status.json')['state'] != 'complete':
            raise ValueError('B3 postprocessing requires completed original experiments.')
    trajectory = start(output, config)
    inputs = {path.relative_to(ROOT).as_posix(): digest(path)
              for run in (pilot_run, history_run) for path in (run / 'status.json',)}
    pilot_rows, pilot_curves = collect_pilot(pilot_run, inputs)
    history_rows, history_curves = collect_history(history_run, inputs)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'font.size': 10, 'axes.unicode_minus': False})
    for experiment, rows, curves, methods, seeds in (
            ('round17', pilot_rows, pilot_curves, tuple(VARIANTS), PILOT_SEEDS),
            ('round16', history_rows, history_curves, METHODS, HISTORY_SEEDS)):
        destination = output / experiment
        destination.mkdir()
        means = aggregate_rows(rows)
        write_csv(destination / 'metrics-per-seed.csv', rows)
        write_csv(destination / 'metrics-mean.csv', means)
        curve_archives(destination, curves, methods, seeds)
        plot_risk(destination, curves, ('validation',) if experiment == 'round17' else HISTORICAL,
                  methods, seeds, 'risk-coverage.png')
        if experiment == 'round16':
            plot_severity(destination, means)
        write_report(destination, experiment, means)
    write_json(output / 'input-bindings.json', inputs)
    verify_bindings(inputs)
    trajectory.add('metrics_recomputed', pilot_rows=len(pilot_rows), history_rows=len(history_rows))
    return complete(output, {'kind': config['kind'], 'pass': True, 'own_answers_verified': True,
                             'independent_ece_and_auroc_verified': True, 'full_risk_curves_verified': True,
                             'pilot_metric_rows': len(pilot_rows), 'history_metric_rows': len(history_rows),
                             'pilot_mean_rows': len(aggregate_rows(pilot_rows)),
                             'history_mean_rows': len(aggregate_rows(history_rows)),
                             'prediction_events': sum(row['samples'] for row in (*pilot_rows, *history_rows)),
                             'source_evaluations': 16 + 75, 'input_binding_files': len(inputs),
                             'pilot_seeds': list(PILOT_SEEDS), 'history_seeds': list(HISTORY_SEEDS),
                             'protocol': PROTOCOL, 'new_training_runs': 0, 'new_model_inference': False,
                             'scope': 'Historical validation and previously evaluated historical data.'}, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-run', type=Path, default=PILOT_RUN)
    parser.add_argument('--history-run', type=Path, default=HISTORY_RUN)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    summary = export(args.pilot_run.resolve(), args.history_run.resolve(), args.output)
    if args.publish:
        publish(bounded(args.output))
    print({key: summary[key] for key in ('pass', 'pilot_metric_rows', 'history_metric_rows', 'prediction_events')}, flush=True)
