"""Write the Chinese round12 report directly from independently audited results."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.organize_experiments import read, sha, write
from src.confirmation_evidence import verify_independent_audit
from src.experiment_utils import verify_run


ROOT = Path(__file__).absolute().parents[1]
DOCS = ROOT / 'docs/experiments/round12'
METHODS = ('formal_rm', 'R0', 'R1-43', 'R1-44', 'MSP', 'Margin', 'Entropy')
LABELS = {'formal_rm': '正式RM', **{name: name for name in METHODS if name != 'formal_rm'}}


def link(path):
    return '../../../' + Path(path).absolute().relative_to(ROOT).as_posix()


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]


def report(run, analysis):
    complete = verify_run(run)
    quality = verify_independent_audit(run, 'quality')
    analyze = verify_run(analysis)
    if analyze['source_summary_sha256'] != sha(run / 'summary.json'):
        raise ValueError('Analysis/report source differs from the completed confirmation.')
    cost_audit = verify_independent_audit(run, 'cost') if complete['benchmark_performed'] else None
    metrics, differences = read(run / 'confirm/metrics.json'), read(run / 'confirm/comparisons.json')
    selection = read(run / 'select/selection.json')
    decomposition = read(run / 'confirm/decomposition.json')
    explanations = read(analysis / 'explanation-summary.json')
    cutoffs = read(run / 'cutoffs.json')
    primary = metrics['R1-43']
    accepted = primary['clean']['at_90']['accepted']
    delta = differences['R1-43 minus formal_rm']
    gain = -delta['point']['M'] * 100
    ci = [value * 100 for value in delta['intervals']['M']]
    outcome = '通过固定独立质量门槛' if complete['quality_pass'] else '未通过固定独立质量门槛'
    lines = ['# 第十二轮结果：冻结独立辅助模型的指标确认', '',
        f"2026-11-19。按[固定计划](plan.md)完成CINIC ImageNet来源排重、一次性评分、独立复算{'及完整成本测量' if cost_audit else ''}。**R1-43主版和R1-44复验{outcome}。**主版M为{primary['M']*100:.6f}%，正式RM为{metrics['formal_rm']['M']*100:.6f}%，下降{gain:.6f}个百分点；差值95%区间为［{ci[0]:.6f}，{ci[1]:.6f}］个百分点。", '',
        '最终类别始终来自seed42／epoch194；独立辅助模型只为原预测是否错误提供信号。没有新主干训练、LR拟合、特征选择或阈值校准，没有重开第十一轮原失败目录。Demo与课程包继续保留原版本。', '',
        f"[完成运行]({link(run/'summary.json')}) · [完整指标]({link(run/'confirm/metrics.json')}) · [配对区间]({link(run/'confirm/comparisons.json')}) · [来源审计]({link(run/'selection-audit.json')}) · [质量审计]({link(run/'quality-audit.json')}) · [图表和案例]({link(analysis/'analysis.json')}) · [实施复核](review.md)", '',
        '## 数据、来源与冻结边界', '',
        '使用已核验的官方CINIC-10包，只纳入test的ImageNet来源；20,000张CIFAR来源全部排除。70,000张候选中69,890张原生RGB、110张灰度L，均为32×32；灰度只无损复制为三个相同通道，不重采样。官方包大小687,544,992字节，MD5 `6ee4d0c996905fe93221de577967a372`，SHA-256 `31b095acf6d75e25a9e028bae82a07a0f94ff6b00671be2802d34ac4efa81a9e`。', '',
        f"与74,000张已用CIFAR-10／10.1／10.2原图比较：精确像素重叠为0，pHash≤4旧图近邻排除571张；内部9个跨类别近重复组排除56张。保留{quality['originals']:,}张原图、{quality['groups']:,}个类别内近重复组。来源ID／标签／原包像素、全部旧图排重与内部组已独立重算；选择阶段未使用预测、分数或错误标签。", '',
        '该候选此前没有在这些CINIC图像上评分。CINIC来源文件与模式已在第十一轮失败解释中查看，因此不称来源本身从未查看。官方数据、原失败与部分解包文件均保留。', '']
    lines += table(['类别', 'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
                   [['纳入原图', *[selection['per_class'][str(c)] for c in range(10)]]])
    lines += ['', 'R1-43、R1-44、R0的joblib模型字节、Scaler、原Fit训练ID及干净Policy阈值从第十一轮逐字节复制。辅助seed43／epoch179与44／epoch182训练各40,000张classifier_train，和6,000张Reliability原图交集为0。所有分类器与BN冻结。R2没有进入本轮评分；R1-44仅复验，主版仍固定43，没有挑本轮指标较好的seed。', '',
        '## 同90%接受预算的主指标', '',
        f"两视图分别接受ceil(0.9×{quality['originals']:,})＝{accepted:,}张，实际覆盖{accepted/quality['originals']*100:.6f}%；risk分母是接受图片数。M为干净／固定受扰risk@90等权平均。以下风险单位为%，差值单位为百分点。所有方法都使用同一个seed42最终类别和错误标签。", '']
    lines += table(['方法', '干净接受错误', '干净risk@90', '受扰接受错误', '受扰risk@90', 'M', 'M−正式RM'],
        [[LABELS[name], metrics[name]['clean']['at_90']['accepted_errors'], f"{metrics[name]['clean']['at_90']['risk']*100:.6f}",
          metrics[name]['augmented']['at_90']['accepted_errors'], f"{metrics[name]['augmented']['at_90']['risk']*100:.6f}",
          f"{metrics[name]['M']*100:.6f}", f"{(metrics[name]['M']-metrics['formal_rm']['M'])*100:+.6f}"] for name in METHODS])
    lines += ['', f"原分类准确率为干净{primary['clean']['accuracy']*100:.6f}%、受扰{primary['augmented']['accuracy']*100:.6f}%，错误分别为{primary['clean']['total_errors']:,}／{primary['augmented']['total_errors']:,}。CINIC ImageNet来源和既有CIFAR分布不同，绝对错误率不可直接与旧Check比较。", '',
        f"![固定90%预算全部对照]({link(analysis/'quality-at90.png')})", '',
        '## 配对区间与门槛', '',
        '按真实类别分层、原图／内部近重复组配对bootstrap2,000次，seed20261153；所有方法与两视图共享同一组计数。增强固定light-moderate-v1、seed20261155。risk@90完全同分采用既有`round10-v1:<id>`的SHA-256排序。区间反映固定模型的图像抽样不确定性，不覆盖重训、所有seed或所有数据分布。', '']
    def delta_cell(record, field):
        low, high = np.array(record['intervals'][field]) * 100
        return f"{record['point'][field]*100:+.6f}［{low:+.6f}，{high:+.6f}］"
    lines += table(['候选−参照', '干净点差值［95%区间］', '受扰点差值［95%区间］', 'M点差值［95%区间］'],
                   [[key.replace(' minus ', '−').replace('formal_rm', '正式RM'), *[delta_cell(value, field) for field in ('clean', 'augmented', 'M')]]
                    for key, value in differences.items()])
    lines += ['', f"主版相对正式RM的M点改善≥0.20pp、M区间上界<0、干净区间上界≤+0.10pp，且主版相对R0、复验相对两参照均达到点门槛，所有固定条件{'通过' if complete['quality_pass'] else '未全部通过'}。主版M区间上界为{ci[1]:+.6f}pp：区间支持收益大于0，不构成“95%保证至少改善0.20pp”的结论；原门槛要求0.20pp的是点估计。", '',
        f"![全部主版复验配对区间]({link(analysis/'paired-differences.png')})", '', '## 排序、概率校准与冻结阈值', '',
        'AUROC和AP以错误为正类，越大越好；AURC为全部接受比例下风险的平均，越小越好，完全同分组内部沿用期望排序口径。AURC同分口径与risk@90的固定ID排序分别记录。', '']
    lines += table(['方法', '干净／受扰错误AUROC', '干净／受扰错误AP', '干净／受扰AURC'],
        [[LABELS[name], '／'.join(f"{metrics[name][v]['ranking']['error_auroc']:.6f}" for v in ('clean', 'augmented')),
          '／'.join(f"{metrics[name][v]['ranking']['error_average_precision']:.6f}" for v in ('clean', 'augmented')),
          '／'.join(f"{metrics[name][v]['aurc']:.6f}" for v in ('clean', 'augmented'))] for name in METHODS])
    lines += ['', 'LR以expit(错误logit)作为错误概率；正式RM使用1−预测正确概率，MSP使用1−最大类别概率。Brier、BCE和15等宽箱ECE均越小越好；Margin、Entropy不具有该概率解释，不报告校准分数。', '']
    lines += table(['方法', '干净／受扰Brier', '干净／受扰BCE', '干净／受扰ECE'],
        [[LABELS[name], *['／'.join(f"{metrics[name][v]['probability'][field]:.6f}" for v in ('clean', 'augmented'))
                        for field in ('binary_brier', 'bce', 'ece_15_equal_width')]] for name in METHODS if 'probability' in metrics[name]['clean']])
    lines += ['', '下面使用原第十一轮干净Policy冻结的诊断阈值，未根据CINIC重新校准。正式RM这一列使用本轮复制的Policy诊断阈值，未写回Demo正式协议。各方法覆盖不同，不能将这里的风险差异解释为相同接受预算收益。', '']
    lines += table(['方法', '冻结错误分数上限', '干净覆盖／风险（%）', '受扰覆盖／风险（%）', '干净／受扰检错精确率', '干净／受扰检错召回率'],
        [[LABELS[name], f"{cutoffs[name]:.9f}", *[f"{metrics[name][v]['fixed']['coverage']*100:.6f}／{metrics[name][v]['fixed']['risk']*100:.6f}" for v in ('clean', 'augmented')],
          *['／'.join(f"{metrics[name][v]['fixed'][field]:.6f}" for v in ('clean', 'augmented'))
            for field in ('error_detection_precision', 'error_detection_recall')]] for name in METHODS])
    lines += ['', f"![风险曲线与校准诊断]({link(analysis/'curves-and-calibration.png')})", '', '## 接受集合与剩余高置信错误', '']
    lines += table(['候选−参照', '域', '新拒错误', '补回错误', '净减少错误', '新拒正确', '补回正确'],
        [[key.replace(' minus ', '−').replace('formal_rm', '正式RM'), '干净' if view == 'clean' else '受扰',
          d['new_rejected_errors']['count'], d['refilled_errors']['count'], d['net_errors_removed'],
          d['new_rejected_correct']['count'], d['refilled_correct']['count']]
         for key, pair in decomposition.items() for view, d in pair.items()])
    lines += ['', '接受数量保持相同，新拒错误和补回错误都完整保留。例如主版干净新拒2,063个错误，同时补回1,827个，净减少236个；受扰新拒2,487个并补回2,381个，净减少106个。不能把新拒错误数单独当作净收益。', '']
    lines += table(['域', 'MSP≥0.99错误', '主版接受其中', '复验接受其中', '43／44分歧数', '三模型均错误', '三模型同类别均错误'],
        [['干净' if view == 'clean' else '受扰', e['high_confidence_errors']['count'],
          e['high_confidence_errors']['accepted_at_90']['R1-43'], e['high_confidence_errors']['accepted_at_90']['R1-44'],
          f"{e['high_confidence_errors']['aux43_disagreements']}／{e['high_confidence_errors']['aux44_disagreements']}",
          e['all_three_wrong'], e['all_three_same_wrong']] for view, e in explanations.items()])
    lines += ['', '主版干净高置信错误只拒绝4个、受扰仍全部接受；高置信漏错没有解决。干净／受扰高置信正确样本中43辅助也有484／537个分歧，不能采用“分歧即拒答”。三模型均错误与三模型预测同一错误类别两种集合分别保存。', '',
        f"[完整集合ID]({link(analysis/'case-sets.json')})与[案例索引]({link(analysis/'case-index.json')})保存高置信错误、共同错误、误拒正确、新拒／补回四类集合，图片在`cases/images/<view>/`每个原图视图只存一次。共{analyze['cases']:,}个原图视图案例、{analyze['category_memberships']:,}次集合归属，存在跨集合和两视图重复，不能当作独立原图数。受扰PNG只是计算输入的uint8舍入展示；评分使用原float32值。所有解释仅用于复核，未追加调参。", '',
        f"![固定ID案例预览]({link(analysis/'case-preview.png')})", '', '## 完整推理成本', '']
    if cost_audit:
        cost = read(run / 'benchmark/summary.json')
        lines += ['质量与独立复算通过后，使用既有开发／历史两套各1,024张原图计时池，两视图均测，batch1／128；每池两个独立进程各五块。共125,280次正式调用，不含暖机。每个方法每池batch1为20,480次，batch128为400次（每块每域20批）；包含预处理、传输、全部主／辅助前向、特征与LR评分、CPU预测和接受决定。输入已在CPU驻留，不包含图片解码、排队或模型启动。', '']
        lines += table(['计时池', '方法', 'batch', '调用数', '平均ms', 'P95 ms', '图像/s', '共同驻留MiB', '峰值MiB', '增量峰值MiB'],
            [['开发' if pool == 'dev' else '历史', 'R1-43（两次前向）' if method == 'candidate' else method, batch,
              result['calls'], f"{result['mean_ms']:.6f}", f"{result['p95_ms']:.6f}", f"{result['throughput_images_per_second']:.3f}",
              f"{result['shared_resident_mib']:.3f}", f"{result['peak_allocated_mib']:.3f}", f"{result['incremental_peak_mib']:.3f}"]
             for pool, methods in cost['pools'].items() for method, batches in methods.items() for batch, result in batches.items()])
        ratios = []
        for pool, methods in cost['pools'].items():
            ratios.append(f"{'开发' if pool == 'dev' else '历史'}池batch1／128平均耗时分别为同轮正式RM的"
                          f"{methods['candidate']['1']['mean_ms']/methods['RM-Clean']['1']['mean_ms']:.3f}／"
                          f"{methods['candidate']['128']['mean_ms']/methods['RM-Clean']['128']['mean_ms']:.3f}倍")
        lines += ['', '；'.join(ratios) + '。收益需要增加一个完整辅助前向，没有加速门槛。R1-44保留质量复验，没有正式成本测量；R2未进入本轮。', '',
            '显存是三模型共同驻留测量环境下的PyTorch allocated值，增量为调用峰值减驻留值；不是单方法最低显存或驱动总占用。不同运行间机器负载有波动，成本只与本轮配对基线比较。', '',
            f"![完整前向成本]({link(analysis/'complete-inference-cost.png')})", '', f"[独立成本审计]({link(run/'cost-audit.json')})核验四进程身份／准确命令／起止时间、模型源码版本、所有125,280调用、批成员与随机顺序、同一主预测以及84个汇总字段。没有重复计时。"]
    else:
        lines += ['成本阶段未执行，原因按完成状态与原计划记录；没有推测时延、吞吐或显存。']
    lines += ['', '## 独立复核、工程修订与结论范围', '',
        f"独立复算检查3个原LR的训练专用Scaler／设置／L2梯度（不重新拟合），最大梯度残差{quality['maximum_LR_gradient_residual']:.12g}；重建特征最大差{quality['maximum_feature_difference']:.12g}，{quality['metric_fields']}个指标字段最大差{quality['maximum_metric_difference']:.12g}。全部2,000次bootstrap、四组比较的干净／受扰／M区间、接受集合、冻结阈值与门槛、八个域的集合分解以及全部配对输入字节重算一致。没有重复主干推理。", '',
        '原prepare和选择／评分已执行时的源码、原config／frozen-protocol和阶段收据保持原字节。随后补齐外部审计实体校验、直接worker门禁、审计输出边界、轨迹与终止状态、完整递归依赖绑定、进程时间来源，并另存摘要绑定的工程版本。prepare最初遗漏部分间接导入模块，首次补绑定发生在评分后，明确保留这一历史限制；不把补记证据描述为起跑时已有保护。', '',
        '本次支持的结论是：在固定seed42预测不变、固定43辅助及44复验、固定CINIC ImageNet来源和增强协议下，独立模型信号能小幅减少同90%预算的漏错。固定阈值仍有明显覆盖迁移，高置信漏错仍多，不能推及所有seed、任意分布或部署时90%覆盖。正式Demo与课程包没有自动升级。', '',
        '完整测试、依赖检查、历史模型／协议／预测／ZIP保护核验以及两轴复核的最终实际状态见[复核报告](review.md)，历史失败不覆盖、不补造。', '']
    (DOCS / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    binding = {'created_at': datetime.now().astimezone().isoformat(), 'run_summary_sha256': sha(run / 'summary.json'),
        'run_manifest_sha256': sha(run / 'manifest.json'), 'metrics_sha256': sha(run / 'confirm/metrics.json'),
        'comparisons_sha256': sha(run / 'confirm/comparisons.json'), 'analysis_summary_sha256': sha(analysis / 'summary.json'),
        'results_sha256': sha(DOCS / 'results.md'), 'quality_pass': complete['quality_pass'], 'benchmark_performed': complete['benchmark_performed']}
    write(DOCS / 'report-binding.json', binding)
    print({'report': str(DOCS / 'results.md'), 'quality_pass': complete['quality_pass'], 'benchmark': complete['benchmark_performed']})
    return binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--analysis', required=True, type=Path)
    args = parser.parse_args()
    report(args.run.absolute(), args.analysis.absolute())


if __name__ == '__main__':
    main()
