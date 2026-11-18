"""Build the B3 ensemble report and scientific figures from audited frozen outputs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run
from src.final_data import CORRUPTIONS, SEVERITIES


def verify_audited_run(run, audit_path):
    """Require a successful audit of this exact evaluation, including its summary."""
    summary, audit = verify_run(run), verify_run(audit_path)
    binding = audit.get('audited_run', {})
    if (not audit.get('member_probability_and_label_checks')
            or binding.get('manifest_sha256') != file_sha256(run/'manifest.json')
            or binding.get('summary_sha256') != file_sha256(run/'summary.json')):
        raise ValueError('The successful audit must match this exact evaluation manifest and summary.')
    return summary, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/b3-ensemble-20261117-161741/evaluation-v3'))
    parser.add_argument('--audit', type=Path, default=Path('outputs/b3-ensemble-20261117-161741/audit-verified-v2'))
    parser.add_argument('--output', type=Path, default=Path('outputs/course-delivery-20261117/ensemble-figures-v2'))
    args = parser.parse_args()
    summary, audit = verify_audited_run(args.run, args.audit)
    args.output.mkdir(parents=True, exist_ok=False)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(), 'font.size': 12,
                         'axes.unicode_minus': False})
    methods = ('MSP', 'RM-Clean', 'RM-Augmented', 'Ensemble-MSP')
    colors = {'MSP': '#0072B2', 'RM-Clean': '#009E73', 'RM-Augmented': '#CC79A7', 'Ensemble-MSP': '#6F55A5'}
    per_condition = {n: json.loads((args.run/n/'metrics.json').read_text()) for n in summary['conditions']}
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout='constrained')
    for j, corruption in enumerate(CORRUPTIONS):
        for method in methods:
            for i, (field, label) in enumerate((('accuracy', 'Accuracy'), ('error_auroc', 'Error AUROC'), ('ece_15_bins', 'ECE15'))):
                axes[i, j].plot(SEVERITIES, [per_condition[f'{corruption}-{s}'][method][field] for s in SEVERITIES],
                                color=colors[method], marker='o', label=method)
                axes[i, j].set(xlabel='Severity', ylabel=label, xticks=SEVERITIES, ylim=(0, 1 if field != 'ece_15_bins' else .65))
                axes[i, j].grid(alpha=.2)
        axes[0, j].set_title(corruption.replace('_', ' '))
    axes[2, 0].legend(fontsize=9)
    fig.savefig(args.output/'severity.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout='constrained')
    for axis, condition in zip(axes, ('clean', 'gaussian_noise-3')):
        table = pd.read_csv(args.run/condition/'risk-coverage.csv')
        for method in methods:
            rows = table[table.method == method]
            axis.plot(rows.coverage, rows.risk, color=colors[method], label=method)
            point = per_condition[condition][method]
            axis.scatter(point['frozen_coverage'], point['frozen_risk'], color=colors[method], marker='s', s=35)
        axis.set(title=condition, xlabel='Coverage', ylabel='Risk', xlim=(0, 1), ylim=(0, .07 if condition == 'clean' else .7))
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    fig.savefig(args.output/'risk-coverage.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    cost = json.loads((args.run/'cost.json').read_text())
    fields = [('Accuracy', 'accuracy', True), ('Error AUROC', 'error_auroc', False),
              ('AURC', 'aurc', False), ('risk@90', 'risk_at_90pct_coverage', True),
              ('ECE15', 'ece_15_bins', True), ('冻结阈值覆盖', 'frozen_coverage', True),
              ('冻结阈值接受风险', 'frozen_risk', True)]
    def format_value(value, percent=False):
        return '-' if value is None else f'{value*100:.4f}%' if percent else f'{value:.6f}'
    lines = ['# B3 三成员 Deep Ensemble 结果', '',
        '2026-11-17。这是用户批准的B3直接方法对照。三个成员和验证规则在本次扩展测试前固定，但CIFAR-10／CIFAR-10-C测试此前已经使用，故本轮是历史固定测试扩展，不是新的独立确认；不据本轮测试调参。', '',
        '[执行方案](b3-ensemble-plan.md) · [课程材料](../course/README.md)', '',
        '## 训练、概率与标签', '',
        '三成员同为CIFAR适配ResNet-18，独立初始化seed42／43／44，全部沿用原seed42的40,000／6,000／4,000划分。每成员预算200轮，SGD0.1／momentum0.9／weight_decay0.0005、cosine200，按干净Validation最高准确率选轮，同分保留最早轮。新增成员使用分布匹配的GPU裁剪／翻转，随机数实现与原PIL路径不同；本轮不能把差异全部归因于随机初始化。', '',
        '| seed | 最佳轮 | Validation准确率 | 干净测试准确率 | 12条件准确率宏平均 |', '| --- | ---: | ---: | ---: | ---: |']
    for seed in (42, 43, 44):
        train = next((v for v in summary['training'] if v['seed'] == seed), None)
        epoch, val = (194, .955) if seed == 42 else (train['best_epoch'], train['validation']['accuracy'])
        lines.append(f"| {seed} | {epoch} | {format_value(val, True)} | {format_value(summary['member_accuracy']['clean'][str(seed)], True)} | {format_value(summary['member_accuracy_corruption_macro'][str(seed)], True)} |")
    lines += ['', 'Ensemble先逐成员softmax，再等权平均类别概率，取平均概率argmax确定类别，以1−最大平均概率为错误分数。新类别必须重新生成自己的错误标签；RM-Clean和RM-Augmented仍共享原seed42类别。概率平均的收益不能解释为在同一固定预测上单独改善错误检测。', '',
        '新增两成员累计训练记录用时为'+f"{cost['additional_training_seconds']:.2f}秒，约{cost['additional_training_seconds']/3600:.2f}小时；二者有并行运行，累计进程用时不等于日历耗时或精确GPU占用时长。每成员{cost['classifier_parameters_per_member'][0]:,}参数，三成员共{cost['ensemble_classifier_parameters']:,}，每输入三次主干前向。", '',
        '## 同条件质量', '', '四类干扰×severity1／3／5，共12条件；每条件10,000张。含干净共130,000条条件记录，但原图只有10,000张。AUROC越高越好，AURC／risk／ECE越低越好。']
    for title, group in (('干净测试', summary['clean']), ('12个受扰条件等权宏平均', summary['corruption_macro'])):
        lines += ['', f'### {title}', '', '| 方法 | '+' | '.join(label for label, _, _ in fields)+' |',
                  '| --- | '+' | '.join('---:' for _ in fields)+' |']
        for method in ('MSP', 'Margin', 'RM-Clean', 'RM-Augmented', 'Ensemble-MSP'):
            lines.append('| '+method+' | '+' | '.join(format_value(group[method][f], percent) for _, f, percent in fields)+' |')
    lines += ['', '冻结阈值在干净Validation按90%覆盖分位数选取，并非风险保证。上述宏平均冻结风险是逐条件接受内风险的等权平均，不是跨条件合并后的总体风险。risk@90在每个条件恰好接受9,000张，不能与冻结阈值风险混用。Margin不是概率，不报告ECE。分类NLL使用原分类器／ensemble的类别概率，RM的ECE使用其估计正确概率。', '',
        '## 配对区间', '', '2,000次真实类别内原图配对抽样，seed20261117，所有方法与条件共用抽样、每方法保留自己的正确性标签。仅反映固定已训练模型的图片抽样不确定性，不覆盖重训、种子组合或事后选择，不校正多重比较。', '',
        '| Ensemble减参照 | 指标 | 干净差值［95%区间］ | 受扰宏平均差值［95%区间］ |',
        '| --- | --- | ---: | ---: |']
    for reference in ('MSP', 'RM-Clean'):
        comparison = summary['comparisons'][f'Ensemble-MSP minus {reference}']
        for field in ('accuracy', 'error_auroc', 'risk_at_90pct_coverage'):
            percent = field in ('accuracy', 'risk_at_90pct_coverage')
            unit = ' pp' if percent else ''
            factor = 100 if percent else 1
            values = []
            for domain in ('clean', 'corruption_macro'):
                value = comparison[field][domain]
                values.append(f"{value['delta']*factor:+.6f}{unit} [{value['ci95'][0]*factor:+.6f}, {value['ci95'][1]*factor:+.6f}]")
            lines.append(f"| {reference} | {field} | {' | '.join(values)} |")
    lines += ['', 'Ensemble在本轮固定比较中提高分类准确率、AUROC并降低risk@90；它的受扰ECE仍高于两个监督RM，说明较好的分类／排序不等于最好的概率校准。三个单成员受扰宏平均准确率均低于ensemble，新增成员各自没有全面胜过seed42，不能用一个幸运单模型解释全部收益，也不能把一个组合推广成所有seed都有效。', '',
        '![逐severity质量](../../'+args.output.as_posix()+'/severity.png)', '',
        '图1. 全部12受扰条件；RM不改变原分类器准确率，因此Accuracy中三个单模型评分曲线重合。', '',
        '![Ensemble风险覆盖](../../'+args.output.as_posix()+'/risk-coverage.png)', '',
        '图2. Clean与Noise3的完整10,000点RC曲线，方点为Validation冻结阈值。', '',
        '## 同轮成本', '', 'RTX5070Ti Laptop；驻留已归一化CPU输入到CPU分数，包含传输／聚合、不含解码、排队或人工处理。预热10次、3块轮换顺序；batch1每方法120次，batch128每方法60次，共540次同步调用。RM计时只计算RM-Clean，未额外计算其他LR变体。没有成本置信区间，也不是多个硬件的结论。', '',
        '| 方法 | batch1平均ms | batch1 P95 ms | batch128图/秒 |', '| --- | ---: | ---: | ---: |']
    for method in ('MSP', 'RM-Clean', 'Ensemble-MSP'):
        small, large = cost['batch']['1'][method], cost['batch']['128'][method]
        lines.append(f"| {method} | {small['mean_ms']:.4f} | {small['p95_ms']:.4f} | {large['images_per_second']:.1f} |")
    lines += ['', '## 核验与实现修正', '',
        '首版评估在GPU上归一化，而原正式缓存用CPU；第二版虽统一CPU，却由NumPy默认保序复制产生channels-last输入。严格重推检查分别发现归一化浮点舍入和卷积布局造成的数值差异。最终评估统一连续NCHW、CPU float32的(x/255−0.5)/0.5后传GPU，重新冻结Validation阈值并完整回放固定比较。模型／权重／成员数／指标规则未因测试结果调整。前两版及失败审计保留，不能把失败检查描述为通过。', '',
        f"最终独立审计检查{audit['metrics_independently_checked']}个指标字段、全部保存的比较区间和{audit['all_timing_rows_recomputed']}行计时，抽取45组bootstrap按显式重采样复算，并重推理{audit['reinferred_predictions']}个成员预测；最大logit差{audit['maximum_reinference_logit_error']:.9g}。独立校验概率平均、每方法标签、Validation阈值、完整训练历史和最早最佳轮选择。", '',
        '审计保存被审计评估的manifest与summary摘要，报告入口要求两个摘要同时匹配，防止混用不同版本。来源：['+args.run.name+' summary](../../'+args.run.as_posix()+'/summary.json)、[独立审计](../../'+args.audit.as_posix()+'/audit.json)。自动测试和依赖检查记录见课程交付说明。', '',
        '## 复现', '', '以下完整图片评估／重推审计命令限定为原工作区：原协议与审计checkpoint保存绝对路径，尚无B3迁移入口。解压后可运行scripts.replay_b3_ensemble进行无图片缓存回放；新成员训练可独立执行。已有目录拒绝覆盖，重跑须使用新目录；原始数据不打包。', '',
        '```powershell',
        'python -m scripts.train_ensemble_member --seed 43 --output outputs/new-member-43',
        'python -m scripts.train_ensemble_member --seed 44 --output outputs/new-member-44',
        'python -m scripts.evaluate_b3_ensemble --member-43 outputs/new-member-43 --member-44 outputs/new-member-44 --output outputs/new-ensemble-evaluation',
        'python -m scripts.audit_b3_ensemble --run outputs/new-ensemble-evaluation --output outputs/new-ensemble-audit',
        '```', '',
        '训练恢复使用同目录的--resume，依赖保存的optimizer／scheduler／随机状态；每10轮保存恢复状态。此次两个成员均连续完成，未对断电／中途保存故障进行恢复演练。原主Demo保留RM-Clean；ensemble是质量与成本对照，未自动替换部署。', '']
    report = Path('docs/experiments/b3-ensemble-results.md')
    report.write_text('\n'.join(lines), encoding='utf-8')
    section = ['## 8. Ensemble固定历史对照', '',
        '三个成员的干净测试准确率为94.97%／94.81%／94.96%，受扰宏平均为72.3792%／71.4667%／72.1875%。Ensemble使用自己的分类答案和错误标签，以下结果同时包含分类改善与评分变化。[7]', '']
    for title, group in (('干净测试', summary['clean']), ('12个受扰条件等权宏平均', summary['corruption_macro'])):
        section += [f"表{7 if title == '干净测试' else 8}. Ensemble固定历史对照：{title}。", '', '| 方法 | Accuracy | Error AUROC | AURC | risk@90 | ECE15 |',
                    '| --- | ---: | ---: | ---: | ---: | ---: |']
        for method in ('MSP', 'RM-Clean', 'RM-Augmented', 'Ensemble-MSP'):
            row = group[method]
            section.append('| '+method+' | '+' | '.join(format_value(row[f], percent)
                for f, percent in (('accuracy', True), ('error_auroc', False), ('aurc', False),
                                    ('risk_at_90pct_coverage', True), ('ece_15_bins', True)))+' |')
        section.append('')
    section += ['相对原MSP，Ensemble干净Accuracy提高0.70 pp，95%区间[0.43,0.97] pp；受扰宏平均提高1.068333 pp，区间[0.909979,1.227500] pp。相对RM-Clean，Ensemble干净AUROC提高0.017159，区间[0.008767,0.025885]；受扰宏平均提高0.008624，区间[0.005835,0.011457]。risk@90分别下降0.477778 pp及0.972222 pp，配对区间[-0.700000,-0.288889]与[-1.130579,-0.824977] pp。仅解释本次固定模型的图片抽样，不覆盖重训或种子组合。', '',
        f"分类NLL由MSP的{summary['clean']['MSP']['classification_nll']:.6f}／{summary['corruption_macro']['MSP']['classification_nll']:.6f}（干净／受扰宏平均）降至Ensemble的{summary['clean']['Ensemble-MSP']['classification_nll']:.6f}／{summary['corruption_macro']['Ensemble-MSP']['classification_nll']:.6f}。这是类别概率NLL；RM保持原类别概率，其分类NLL与MSP相同。Ensemble受扰ECE为13.0374%，仍高于两个监督RM，不能从Accuracy或排序收益推断其校准最好。", '',
        'Ensemble冻结阈值在干净测试接受9,033张（90.33%），其中110个错误，接受内风险1.2178%；受扰覆盖宏平均64.0375%，接受内风险等权宏平均14.0351%。RM-Clean对应89.48%／1.5981%与63.8792%／14.9285%。这些覆盖率不同，固定阈值接受内风险不能替代同90%预算比较。', '',
        '| 方法 | batch1平均ms | batch1 P95 ms | batch128图/秒 |', '| --- | ---: | ---: | ---: |']
    for method in ('MSP', 'RM-Clean', 'Ensemble-MSP'):
        small, large = cost['batch']['1'][method], cost['batch']['128'][method]
        section.append(f"| {method} | {small['mean_ms']:.4f} | {small['p95_ms']:.4f} | {large['images_per_second']:.1f} |")
    section += ['', '同轮共540次同步调用，驻留已归一化CPU输入到CPU分数，含传输与聚合、不含解码或排队，无成本置信区间。Ensemble每输入三次前向，共33,521,886参数；新增两成员累计训练记录约2.50小时，有并行运行，不等于日历或精确GPU占用时间。', '',
        '![三模型逐severity质量](../../'+args.output.as_posix()+'/severity.png)', '',
        '图6. 全部12个受扰条件；Accuracy为原分类器或Ensemble自己的结果。', '',
        '![三模型风险覆盖](../../'+args.output.as_posix()+'/risk-coverage.png)', '',
        '图7. Clean与Noise3的完整RC曲线，方点为干净Validation冻结阈值。', '',
        '独立审计复算686个指标字段、保存的全部比较区间及540行计时，显式复算45组bootstrap，抽样重推1,152个成员预测，最大logit差为0。审计与当前评估manifest及summary摘要绑定。早期GPU归一化、channels-last布局造成的两版失败审计保留；统一原连续NCHW与CPU float32预处理后重新冻结Validation阈值并完整评估，模型与指标规则未改。', '',
        '[完整结果与来源](../experiments/b3-ensemble-results.md)。历史测试已用，此次扩展不构成新的独立确认。', '']
    course = Path('docs/course/final-report.md')
    source = course.read_text(encoding='utf-8')
    start, end = source.index('## 8. Ensemble固定历史对照'), source.index('## 9. 复现、局限与结论')
    course.write_text(source[:start]+'\n'.join(section)+'\n'+source[end:], encoding='utf-8')
    write_json(args.output/'sources.json', {'evaluation': str(args.run), 'audit': str(args.audit),
                                           'figures': ['severity.png', 'risk-coverage.png'], 'report': str(report)})
    print(json.dumps({'report': str(report), 'figures': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
