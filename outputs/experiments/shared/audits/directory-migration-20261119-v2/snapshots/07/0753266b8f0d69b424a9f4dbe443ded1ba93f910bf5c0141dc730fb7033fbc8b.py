"""Build a Chinese report directly from verified frozen experiment artifacts."""

import argparse
from pathlib import Path

import numpy as np

from scripts import benchmark_reliability_cost as cost
from scripts.run_early_exit_round7 import ROOT, new_output
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import finalize, verify_run


def read_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def controlled_metrics(directory, name, view):
    saved = read_arrays(directory / name / f'{view}.npz')
    n = len(saved['targets'])
    k = int(np.ceil(.9*n))
    mask = saved['early'].copy()
    if mask.sum() > .9*n:
        return None
    remaining = np.flatnonzero(~mask)
    order = remaining[np.argsort(saved['final_score'][remaining], kind='stable')]
    mask[order[:k-int(mask.sum())]] = True
    correct = saved['prediction'] == saved['targets']
    return {'risk90': float((~correct & mask).sum()/k),
            'leaks_per1000': float((~correct & mask).sum()/n*1000),
            'automatic_accuracy': float((correct & mask).sum()/k),
            'takeovers_per1000': float((~mask).sum()/n*1000),
            'rejected_correct_per1000': float((correct & ~mask).sum()/n*1000),
            'rejected_errors_per1000': float((~correct & ~mask).sum()/n*1000)}


def pct(value):
    return '不可达' if value is None else f'{value*100:.3f}'


def run(args):
    runs = {name: getattr(args, name).resolve() for name in ('development', 'check', 'confirmation', 'history')}
    summaries = {name: verify_run(path) for name, path in runs.items()}
    output, trajectory = new_output('analysis')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    controlled = {}
    for phase in ('check', 'confirmation'):
        summary = summaries[phase]
        controlled[phase] = {name: {view: controlled_metrics(runs[phase], name, view)
            for view in ('clean', 'augmented')} for name in summary['metrics']}
    write_json(output / 'controlled90-metrics.json', controlled)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for ax, phase, label in zip(axes, ('check', 'confirmation'), ('Check（1,500 原图）', '新增确认（10,000 原图）')):
        summary = summaries[phase]
        baseline = summary['metrics']['A-LR-original']['risk90']
        intervals = summary['comparisons']['seed42']['intervals']
        fields = ('clean', 'augmented', 'M')
        values = np.array([summary['metrics']['seed42']['risk90'][f]-baseline[f] for f in fields])*100
        low = np.array([intervals[f][0] for f in fields])*100
        high = np.array([intervals[f][1] for f in fields])*100
        ax.errorbar(np.arange(3), values, yerr=np.stack((values-low, high-values)), fmt='o', capsize=5)
        ax.axhline(.1, color='#b7453d', linestyle='--', label='干净／M 上限 +0.10 pp')
        ax.axhline(0, color='#777777', linewidth=.8)
        ax.set_xticks(np.arange(3), ['干净', '受扰', '等权 M'])
        ax.set_title(label); ax.set_ylabel('相对原 A-LR 的风险差值（百分点）')
        ax.legend(fontsize=8)
    fig.savefig(output / 'risk-differences.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for ax, phase, label in zip(axes, ('check', 'confirmation'), ('Check', '新增确认')):
        timing = summaries[phase]['timing']
        methods = ['MSP', 'A-LR-original', 'seed42']
        x = np.arange(3)
        ax.bar(x-.18, [timing[m]['1']['mean_ms'] for m in methods], width=.36, label='平均')
        ax.bar(x+.18, [timing[m]['1']['p95_ms'] for m in methods], width=.36, label='P95')
        ax.set_xticks(x, ['MSP', '原 A-LR', 'SDN seed42']); ax.set_title(label)
        ax.set_ylabel('单图端到端延迟（ms）'); ax.legend()
    fig.savefig(output / 'latency.png', dpi=180); plt.close(fig)
    confirmation, check = summaries['confirmation'], summaries['check']
    development = summaries['development']
    protocol = cost.read_json(runs['development'] / 'frozen-protocol.json')
    lines = ['# 第七轮结果：单次推理的 SDN 提前退出与轻量 RM', '',
        '**实现与有界实验已完成，新增样本确认未通过，不升级正式 Demo。** '
        '冻结方案为 layer3 后的单出口，MSP≥0.975 提前接受，未退出使用原末层类别，末层以 Margin 拒答。', '',
        'Check 的三个 seed 均通过点估计门槛，但区间不足以支持非劣。'
        '10,000 张未用 CIFAR-10.2 train 原图确认中，主 seed 的 M 比原 A-LR 增加 '
        '**0.178 个百分点**，超过 0.10 个百分点上限；另外两个 seed 同样未通过。'
        '主 seed 平均延迟仍缩短约 **16.2%**，因此结论是实际加速存在，但同接管预算下的质量未确认满足要求。', '',
        '[批准计划](round7-low-cost-plan.md) · [方法适配与命令](round7-method-adaptation.md)', '',
        '## 1. 主验收与统计证据', '',
        '下表均按各域离线整体 90% 覆盖计算；提前接受答案不可撤回。风险单位为百分比，差值为百分点。', '',
        '| 数据 | 方法 | 干净 risk@90 | 受扰 risk@90 | M | 干净差值 | M 差值 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for phase, label in [('check', 'Check'), ('confirmation', '新增确认')]:
        summary = summaries[phase]
        baseline = summary['metrics']['A-LR-original']['risk90']
        for name in ('A-LR-original', 'seed42', 'seed20261122', 'seed20261123'):
            q = summary['metrics'][name]['risk90']
            lines.append(f"| {label} | {name} | {pct(q['clean'])} | {pct(q['augmented'])} | {pct(q['M'])} | "
                         f"{(q['clean']-baseline['clean'])*100:+.3f} | {(q['M']-baseline['M'])*100:+.3f} |")
    lines += ['', '| 数据 | seed42 干净差值配对 95% 区间 | seed42 M 差值配对 95% 区间 | 结论 |',
              '| --- | --- | --- | --- |']
    for phase, label in [('check', 'Check'), ('confirmation', '新增确认')]:
        ci = summaries[phase]['comparisons']['seed42']['intervals']
        interval = lambda key: f"[{ci[key][0]*100:+.3f}, {ci[key][1]*100:+.3f}] pp"
        lines.append(f"| {label} | {interval('clean')} | {interval('M')} | {summaries[phase]['conclusion']} |")
    lines += ['', '区间基于真实类别分层、原图配对的 2,000 次 bootstrap，seed=20261127；'
        '干净与受扰以及不同 seed 共享原图采样次数。区间条件于固定训练实例。'
        '正式支持非劣要求干净与 M 的区间上界≤+0.10 pp，本次均未满足。', '',
        '## 2. 同预算的工程计数', '',
        '以下是新增确认的离线 90% 覆盖结果，每千张输入计算漏错与接管；误拒构成由实际返回类别重新计算。', '',
        '| 视图 | 方法 | 漏错／千 | 自动答案准确率 % | 接管／千 | 拒绝正确／千 | 拒绝错误／千 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for view, label in [('clean', '干净'), ('augmented', '受扰')]:
        for name in ('MSP', 'Margin', 'A-LR-fit', 'A-LR-original', 'ConfidNet-Head', 'seed42'):
            m = controlled['confirmation'][name][view]
            lines.append(f"| {label} | {name} | {m['leaks_per1000']:.2f} | {m['automatic_accuracy']*100:.3f} | "
                f"{m['takeovers_per1000']:.2f} | {m['rejected_correct_per1000']:.2f} | {m['rejected_errors_per1000']:.2f} |")
    lines += ['', '## 3. 冻结阈值部署与高置信错误', '',
        '末层阈值仅在 Policy 干净实际存活集合上校准，随后冻结。'
        '以下计数使用固定阈值，不能与上表 90% 覆盖率／10% 接管预算混为一谈。', '',
        '| 视图 | 方法 | 覆盖 % | 漏错／千 | 自动答案准确率 % | 接管／千 | 拒绝正确数 | 拒绝错误数 | MSP≥.99 错误数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for view, label in [('clean', '干净'), ('augmented', '受扰')]:
        for name in ('MSP', 'Margin', 'A-LR-original', 'ConfidNet-Head', 'seed42'):
            m = confirmation['metrics'][name][view]
            lines.append(f"| {label} | {name} | {m['coverage']*100:.2f} | {m['leaked_errors_per_1000']:.2f} | "
                f"{m['automatic_accuracy']*100:.3f} | {m['takeovers_per_1000']:.2f} | {m['rejected_correct']} | "
                f"{m['rejected_errors']} | {m['high_confidence_errors']} |")
    lines += ['', '主 seed 固定阈值的受扰漏错较少，同时覆盖降至 56.97%，原 A-LR 为 60.96%。'
        '因此不能把较低漏错当作同接管预算的质量提升。高置信错误指实际输出 softmax 最大值≥.99 且类别错误，'
        '不表示已接受或可证明安全。', '', '## 4. 实际性能', '',
        '| 数据 | 方法 | batch1 平均 ms | P50 ms | P95 ms | batch128 图／秒 | batch128 平均 ms | batch1 峰值 MiB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for phase, label in [('check', 'Check'), ('confirmation', '新增确认')]:
        for name in ('MSP', 'Margin', 'A-LR-fit', 'A-LR-original', 'ConfidNet-Head', 'seed42'):
            if name not in summaries[phase]['timing']:
                continue
            m = summaries[phase]['timing'][name]
            lines.append(f"| {label} | {name} | {m['1']['mean_ms']:.3f} | {m['1']['p50_ms']:.3f} | {m['1']['p95_ms']:.3f} | "
                f"{m['128']['images_per_second']:.1f} | {m['128']['mean_ms']:.3f} | {m['1']['peak_allocated_mib']:.2f} |")
    lines += ['', '新增确认 seed42 相对原 A-LR：平均减少 16.20%，P95 增加 1.16%；'
        '平均延迟快于 MSP，但 P95 慢于 MSP。三个 seed 的平均时延条件均通过，但质量 M 均超限。batch128 吞吐提升约 5.75%，'
        '单独限定为该批量场景的辅助结果，不宣称同样达到单图 15% 改善。', '',
        '三轮交错测量；每轮 batch1 测 200／预热 30，batch128 测 20／预热 5。'
        '输入为驻留 CPU 图像，包含预处理、传输、出口、门控、存活压缩、末层评分及顺序恢复，GPU 同步。'
        '主干 float32／评分 float64，TF32 关闭；不计文件读取与人工接管。峰值显存包括测量时共同驻留的模型，'
        '不是精简部署的最低显存。不同轮次的时延只与同轮基线比较。', '',
        '![单图时延](../../outputs/'+output.name+'/latency.png)', '',
        '![配对风险差值](../../outputs/'+output.name+'/risk-differences.png)', '',
        '## 5. 有界选择与头诊断', '',
        '无标签成本可行性中，全部提前退出的 layer2／layer3 比原 A-LR 平均节省约 47%／32%，'
        '均进入训练。六个头按批准配方完成 25 轮，固定取最后一轮；三个 seed 不择优或集成。'
        '主干参数与 BN buffers 每轮逐张量核对，保持原状态。', '',
        'Fit 3,000／Policy 1,500／Check 1,500 按真实类别×原主干正确性分层，seed=20261126；'
        '受扰视图跟随原图，门控、scaler、完整 A-LR 与存活末层 LR 仅拟合 Fit 干净数据。'
        '既有 ConfidNet 未用于内部选模，仅在新确认与冻结后历史比较中报告。', '',
        '| 位置 | 门控 | 阈值 | Policy 平均退出 % | Policy 干净风险 % | Policy M % | 平均 ms | P95 ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for candidate in cost.read_json(runs['development'] / 'shortlist.json'):
        m = development['routing_timing'][candidate['name']]['1']
        q = candidate['actual_quality']
        lines.append(f"| {candidate['position']} | {candidate['family']} | {candidate['threshold']} | "
            f"{candidate['mean_exit_rate']*100:.2f} | {pct(q['clean'])} | {pct(q['M'])} | {m['mean_ms']:.3f} | {m['p95_ms']:.3f} |")
    lines += ['', '固定 layer3／MSP／0.975 后比较 Margin、存活 A-LR 和 A-LR+L1 分歧。'
        '最多六个新增存活 LR 的预算已用完；主 seed 的 Margin 满足约束且测得平均延迟最低，故选 Margin。'
        '跨层分歧只在已经到达末层时计算。条件执行与离线模拟的四个候选均无类别／退出差异，'
        '最大 logits 差异 1.907×10⁻⁶，接近阈值（≤10⁻⁶）样本为零。', '',
        '| 位置／seed | Policy干净两者都对 | 中间错末层对 | 中间对末层错 | 两者都错 |',
        '| --- | ---: | ---: | ---: | ---: |']
    diagnostic = cost.read_json(runs['development'] / 'head-diagnostics.json')['policy-clean']
    for name, d in diagnostic.items():
        lines.append(f"| {name} | {d['both_correct']} | {d['early_wrong_final_correct']} | "
                     f"{d['early_correct_final_wrong']} | {d['both_wrong']} |")
    lines += ['', '上述四类用于损害诊断，不把“与末层一致”作为质量保证。作者 SDN 的末端最大置信头规则'
        '另有诊断；项目采用未退出则原末层回退，明确属于单出口 ResNet-18 适配。', '',
        '## 6. 新确认来源与历史比较', '',
        '历史 JSON 配置／来源记录中未发现 CIFAR-10.2 train 使用记录；确认下载固定提交 '
        '`521467a52ad494b78ff9c70051099c0d9ba74d40`，Git blob '
        '`817ff5f62c570547b0bc84fbab178842eb999503`，SHA-256 '
        '`03804f609934c2fdf3adfb708a820e8372284ee5ccac1e4d8aed9f2c87cab099`。', '',
        '与原 CIFAR-10 全 60,000 张、CIFAR-10.1、CIFAR-10.2 test 和新文件内部按像素 SHA-256 精确去重，'
        '未发现精确重复，全部 10,000 张纳入一次性干净／受扰确认。扰动 seed=20261125，原图 ID 从300000起；'
        '不训练、不重新设阈值，不排除表现差的样本。精确去重不排除近重复；该数据仍属于已见 CIFAR-10.2 采集体系。', '',
        '冻结后另完成19个历史条件，包含 Validation、CIFAR-10.1／10.2 的干净／受扰、原干净测试及12个 CIFAR-10-C条件，'
        '共1,168,000条新预测，均不得解释为新的独立确认。C版只引用原第六轮历史结果，不重新执行多次变换。', '',
        '| 历史条件 | 原 A-LR risk@90 % | seed42 risk@90 % | 差值 pp |',
        '| --- | ---: | ---: | ---: |']
    for condition, methods in summaries['history']['metrics'].items():
        a, b = methods['A-LR-original']['risk_at_90'], methods['seed42']['risk_at_90']
        lines.append(f"| {condition} | {pct(a)} | {pct(b)} | {(b-a)*100:+.3f} |" if a is not None and b is not None else
                     f"| {condition} | {pct(a)} | {pct(b)} | 不可达 |")
    lines += ['', '## 7. 验证、产物与停止决定', '',
        '92项项目测试、pip check通过；作者头输出／损失／梯度／Adam一步、冻结状态、真实后缀跳过、'
        '全退出／无退出／部分退出／空批次及顺序恢复均通过。独立审计重新核对来源摘要、训练25轮和15轮衰减、'
        '28,380次正式原始计时、约140万条逐图预测，并逐次复算Check及新增确认全部三个seed的各2,000次配对bootstrap。', '',
        '审查修正了90%离散取整的不可达边界、基线多算未消费摘要的计时开销，以及确认审计从summary读取bootstrap比较的路径；'
        '这些为实现／审计修正，没有依据Check或确认结果改变候选、训练预算、门控阈值或末层方案。'
        '训练源码快照与原manifest保留；早期仅核对计数的确认审计另有完整bootstrap复核取代。', '',
        '模型、scaler、门控、冻结策略、逐图类别／接受／出口、诊断、原始计时和bootstrap均在以下独立目录：', '']
    for name, path in runs.items():
        lines.append(f'- [{name}](../../outputs/{path.name}/summary.json)')
    lines += ['', '**停止决定：本轮未确认同时满足质量和成本条件。保留原单次主干基线和正式 Demo；'
        '不增加出口／门控复杂度，不用已打开的确认样本继续调参。**', '']
    text = '\n'.join(lines)
    artifact_text = text.replace('](round7-low-cost-plan.md)',
        '](../../docs/experiments/round7-low-cost-plan.md)').replace('](round7-method-adaptation.md)',
        '](../../docs/experiments/round7-method-adaptation.md)')
    (output / 'report.md').write_text(artifact_text, encoding='utf-8')
    (ROOT / 'docs/experiments/round7-results.md').write_text(text, encoding='utf-8')
    finalize(output, {'phase': 'analysis', 'sources': {name: str(path) for name, path in runs.items()},
        'input_manifest_sha256': {name: file_sha256(path/'manifest.json') for name,path in runs.items()},
        'conclusion': '新增样本确认未通过，保留原方法', 'report': 'docs/experiments/round7-results.md'}, trajectory)
    print(str(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('development', 'check', 'confirmation', 'history'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
