"""Write source-bound round13 tables and conclusions after all audits finish."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from src.conditional_auxiliary_evidence import ROOT, bounded_run, read, verify_stage, verify_audit
from src.evaluate_baselines import write_csv, write_json, file_sha256
from src.experiment_utils import verify_run


def number(value, digits=6):
    return format(value, f'.{digits}f')


def delta(value, digits=6):
    return format(value, f'+.{digits}f').replace('-', '−')


def interval(values):
    return '［' + '，'.join(delta(100 * value) for value in values) + '］'


def report(run, analysis):
    run = bounded_run(run)
    completed = verify_run(run)
    stages = {stage: verify_stage(run, stage) for stage in ('develop', 'confirm', 'benchmark')}
    audits = {stage: verify_audit(run, stage) for stage in stages}
    analysis = Path(analysis).absolute()
    if not analysis.resolve().is_relative_to((ROOT / 'outputs/experiments/round13/analysis').resolve()):
        raise ValueError('Report tables must remain in grouped round13 analysis.')
    if not (analysis / 'analysis.json').is_file():
        raise ValueError('Audited analysis must exist before reporting.')
    docs = ROOT / 'docs/experiments/round13'
    if (docs / 'results.md').exists():
        raise FileExistsError('A completed round13 report cannot be overwritten.')
    quality = {stage: read(run / stage / 'metrics.json') for stage in ('develop', 'confirm')}
    calls = {stage: read(run / stage / 'calls.json') for stage in quality}
    comparisons = read(run / 'confirm/comparisons.json')
    cost = stages['benchmark']
    records = []
    for stage, methods in quality.items():
        for name, point in methods.items():
            records.append({'stage': stage, 'method': name, 'M_percent': 100 * point['M'],
                **{view + '_risk_percent': 100 * point[view]['at_90']['risk'] for view in ('clean', 'augmented')},
                **{view + '_accepted_errors': point[view]['at_90']['accepted_errors'] for view in ('clean', 'augmented')},
                'accepted_per_view': point['clean']['at_90']['accepted'],
                **{view + '_call_percent': None if name not in calls[stage] else 100 * calls[stage][name][view]['rate']
                   for view in ('clean', 'augmented')},
                **{view + '_fixed_coverage_percent': 100 * point[view]['fixed']['coverage'] for view in ('clean', 'augmented')},
                **{view + '_fixed_risk_percent': 100 * point[view]['fixed']['risk'] for view in ('clean', 'augmented')}})
    write_csv(analysis / 'quality.csv', records)
    costs = [{'pool': pool, 'method': name, 'batch': int(batch), **record}
             for pool, methods in cost['pools'].items() for name, batches in methods.items()
             for batch, record in batches.items()]
    write_csv(analysis / 'cost.csv', costs)
    write_json(analysis / 'comparison-intervals.json', comparisons)
    binding = {'schema': 'round13-report-binding-v1',
        'generated_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'source_summary_sha256': file_sha256(run / 'summary.json'),
        'run': run.relative_to(ROOT).as_posix(),
        'stage_receipts_sha256': {stage: file_sha256(run / stage / 'stage-receipt.json') for stage in stages},
        'audit_pointers_sha256': {stage: file_sha256(run / (stage + '-audit.json')) for stage in stages},
        'stage_metrics_sha256': {stage: file_sha256(run / stage / 'metrics.json') for stage in quality},
        'analysis_files_sha256': {path.name: file_sha256(path) for path in analysis.iterdir() if path.is_file()},
        'new_classifier_training': False, 'new_LR_fits': 0}
    primary, replication = completed['selection']['primary'], completed['selection']['replication']
    p = quality['confirm'][primary]
    msp = quality['confirm']['MSP']
    improvement = 100 * (p['M'] - msp['M'])
    relative = 100 * (1 - p['M'] / msp['M'])
    saved = [100 * gate['mean_saving'] for gate in cost['gates'].values()]
    status = ('质量、复验和三池成本全部达到冻结门槛。' if cost['pass'] else
              '质量与复验达到冻结门槛，三池成本未全部达到目标，按固定预算结束。')
    rel = '../../../' + analysis.relative_to(ROOT).as_posix()
    lines = ['# 第十三轮：按需调用独立辅助模型', '',
        '2026-11-20批准并执行；结果按最终封存和独立审计解释。' + status, '',
        f'开发固定选择最低合格25%档位，主版为{primary}，44仅复验。valid/ImageNet排重后65,904张原图、65,201组，每域接受59,314张。主版M为{number(100*p["M"])}%，MSP为{number(100*msp["M"])}%，差{delta(improvement)}pp，95%差值区间{interval(comparisons[primary+" minus MSP"]["intervals"]["M"])}pp，相对降幅{number(relative)}%。', '',
        f'三池单图均值相对同轮完整R1的节省为{number(min(saved),3)}%–{number(max(saved),3)}%；该范围表示三个池的均值。各池95%区间、P95约束和MSP耗时比分列下表，不把范围当作区间。', '',
        '[固定计划](plan.md) · [复核与失败记录](review.md) · [实验索引](README.md)', '',
        '## 冻结方法与数据范围', '',
        '主分类器seed42／epoch194，辅助43／epoch179、44／epoch182及BN全部冻结。R0、两个R1与Scaler复用第十二轮原字节；新增训练和LR拟合均为0。最终类别及错误标签始终取seed42。R0 logit严格大于调用阈值才运行辅助，其余直接使用R0；辅助调用与最终接受是两个决定。排序使用错误logit，概率指标使用expit(logit)。', '',
        '本轮使用已经下载且核验大小、MD5和SHA-256的官方CINIC-10包中的train／valid ImageNet来源。这是此前使用过的数据体系中的未评分分区，不称全新数据集。每分区70,000个ImageNet来源、20,000个CIFAR来源；CIFAR全部排除。开发train对旧74,000张CIFAR及全部70,000张test候选排重，确认valid再排除全部70,000张train候选。精确像素和pHash≤4排除，跨类别近重复组排除，其余组为bootstrap单位。L灰度复制到三通道，官方压缩包保持原字节。', '',
        '| 分区 | 候选 | 排除 | 纳入原图 | 近重复组 | 原生L图 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for stage, label in (('develop', 'train开发'), ('confirm', 'valid确认')):
        s = audits[stage]['selection']
        lines.append(f'| {label} | 70,000 | {s["excluded"]:,} | {s["included"]:,} | {s["groups"]:,} | {s["native_modes"]["L"]} |')
    lines += ['', '配对视图使用light-moderate-v1、增强seed20261155；原图ID按冻结纳入文件名排序，开发从2,000,000、确认从3,000,000起。每域接受ceil(0.9N)，M为干净／受扰risk@90等权平均。同分按round10-v1原ID哈希；分组bootstrap两视图与所有方法共享计数。', '',
        '## 开发三档与固定选择', '',
        '| 方法 | 干净risk@90 % | 受扰risk@90 % | M % | 干净调用 % | 受扰调用 % |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, q in quality['develop'].items():
        routed = calls['develop'].get(name)
        rates = ['—','—'] if routed is None else [number(100*routed[v]['rate'],4) for v in ('clean','augmented')]
        lines.append(f'| {name} | {number(100*q["clean"]["at_90"]["risk"])} | {number(100*q["augmented"]["at_90"]["risk"])} | {number(100*q["M"])} | {rates[0]} | {rates[1]} |')
    lines += ['', '10%档两版均未通过干净风险容忍，43的M增加0.252829pp，也超过0.20pp。25%和40%档两版点门槛均通过，按冻结规则选择25%；没有根据valid或成本结果换档位。共同调用阈值为−0.13683955410712878，只在开发两视图的R0分位顺序统计上确定。开发干净／受扰调用18.790951%／24.999259%；每方法接受阈值只在开发干净域校准一次。', '',
        f'![开发质量与调用]({rel}/develop-quality-calls.png)', '',
        '## valid同90%接受预算', '',
        '| 方法 | 干净risk@90 % | 受扰risk@90 % | M % | 干净接受错误 | 受扰接受错误 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, q in quality['confirm'].items():
        lines.append(f'| {name} | {number(100*q["clean"]["at_90"]["risk"])} | {number(100*q["augmented"]["at_90"]["risk"])} | {number(100*q["M"])} | {q["clean"]["at_90"]["accepted_errors"]:,} | {q["augmented"]["at_90"]["accepted_errors"]:,} |')
    lines += ['', '每方法每域的分母均为59,314；主版相对MSP净少接受403个干净错误、307个受扰错误，已扣除补回错误。完整逐图新增拒错／补回错及正确集保留在decomposition.json，不能用新增拒错数量单独当收益。', '',
        '| 比较 | 干净Δ pp［95%CI］ | 受扰Δ pp［95%CI］ | MΔ pp［95%CI］ |',
        '| --- | --- | --- | --- |']
    for name, comparison in comparisons.items():
        columns = [delta(100*comparison['point'][view])+' '+interval(comparison['intervals'][view])
                   for view in ('clean','augmented','M')]
        lines.append('| '+name+' | '+' | '.join(columns)+' |')
    lines += ['', '主版对完整R1-43的M差为−0.028661pp，区间上界+0.021115pp≤+0.20pp；干净差区间上界+0.052274pp≤+0.10pp。对MSP的M差区间上界−0.519539pp<0。44点门槛通过，M对完整44增加0.033719pp，受扰增加0.077553pp；受扰差值区间［+0.010112，+0.150056］pp，完整报告，不将44改为主版。', '',
        '质量区间为类别分层、近重复组配对2,000次bootstrap，seed20261163；覆盖这些固定模型的图像抽样，不覆盖所有重新训练seed。', '',
        f'![确认质量与调用]({rel}/confirm-quality-calls.png)', '',
        '## 固定调用与固定接受阈值', '',
        '| 方法 | 干净调用 % | 受扰调用 % | 固定阈值干净覆盖 % | 固定阈值受扰覆盖 % | 固定阈值干净风险 % | 固定阈值受扰风险 % |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,q in quality['confirm'].items():
        c = calls['confirm'].get(name)
        values = ['—','—'] if c is None else [number(100*c[v]['rate']) for v in ('clean','augmented')]
        values += [number(100*q[v]['fixed'][field]) for field in ('coverage','risk') for v in ('clean','augmented')]
        lines.append('| '+name+' | '+' | '.join(values)+' |')
    lines += ['', 'valid的实际调用为12,738／16,674张，即19.328114%／25.300437%。25%档只约束开发调用率，分布变化后valid受扰可略超过25%；没有按valid重校准。主版固定接受覆盖89.729000%／86.248179%，与离线90%预算分别统计。', '',
        '## 同轮完整成本', '',
        '四路径MSP、R0、完整R1-43、条件C25-43，同机交错顺序。三个1,024原图池：原开发与历史池输入原字节保留，valid类别分层且近重复组隔离（抽样seed20261165）。每池两新进程各五块，batch1与128合计250,560正式调用。输入已驻留CPU；计时包含预处理、传输、实际前向、门控、评分及CPU预测／接受输出，不含解码、排队、启动。', '',
        '| 池 | 单图均值节省 % | 95%区间 % | P95增幅 % | P95增幅95%区间 % | 条件/MSP均值比 | 成本门槛 |',
        '| --- | ---: | --- | ---: | --- | ---: | --- |']
    for pool,gate in cost['gates'].items():
        lines.append(f'| {pool} | {number(100*gate["mean_saving"])} | {interval(gate["mean_saving_interval"])} | {delta(100*gate["p95_increase"])} | {interval(gate["p95_increase_interval"])} | {number(gate["conditional_over_MSP_mean"])} | '+('通过' if gate['pass'] else '未通过')+' |')
    lines += ['', '每池要求均值节省≥25%、节省区间下界>0、P95增幅点估计及区间上界≤+5%。10,000次块／类别分层原图配对bootstrap，seed20261164。三池均通过才总通过；不要求快于MSP。', '',
        '| 池 | 方法 | batch | 均值ms | P95 ms | 吞吐图/s | 实际辅助调用 % | 共同驻留MiB | 增量峰值MiB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in costs:
        lines.append(f'| {row["pool"]} | {row["method"]} | {row["batch"]} | {number(row["mean_ms"])} | {number(row["p95_ms"])} | {number(row["throughput_images_per_second"],3)} | {number(100*row["actual_auxiliary_call_fraction"],4)} | {number(row["shared_resident_mib"],3)} | {number(row["incremental_peak_mib"],3)} |')
    lines += ['', '共同驻留包含主模型和两个辅助模型，用于公平交错测量；这不是只部署主版辅助43所需的最低显存。峰值和增量字段完整保留；batch128收益以实测为准，不能由单图调用率推算。', '',
        f'![风险与同轮成本]({rel}/risk-cost.png)', '',
        '## 审计、失败与复现', '',
        '开发和确认分别重建全部70,000张官方来源像素、排除理由和组，核对原图及配对输入字节、三个原LR训练专用Scaler／L2梯度、全部路由／接受／阈值、质量指标和2,000次确认bootstrap。保存confirm审计最大指标差2.220446049250313e−16，最大LR梯度残差9.87475408297672e−7。成本独立公式重建全部250,560请求顺序／成员、三池10,000次bootstrap、门槛及汇总，并用冻结推理进行不计时决定重放核对；重放不进入计时样本。', '',
        '首次237测试在受管理Windows默认临时目录中有3项路径／目录链接失败；把TEMP和TMP限定到项目内后237项和pip check通过，无需改原测试。confirm数值复算完成后的硬链接指针发布曾WinError5，完整audit.json保留；独占同字节复制指针并按原verify_audit核验后恢复，没有重跑统计。后续工程修订保留原源码摘要／快照，修复直接子运行边界、终止恢复、Windows独占发布及成本审计门禁；本次六个正式worker执行原冻结计时源码，不改实现或重复计时追线。', '',
        '标准轴隔离代码复核完成并保留发现。隔离规格轴多次启动遇上下文传输错误／服务额度限制，没有形成报告；主线程另做静态规格核查并以实际重建／行为测试交叉验证，不能称两轴均独立通过。全部失败证据和审查范围见review.md。', '',
        '运行接续命令：', '', '```powershell',
        'python -X utf8 -B -m scripts.audit_conditional_auxiliary_round13 confirm --run outputs/experiments/round13/runs/conditional-auxiliary-20261120 --output outputs/experiments/round13/audits/<new-confirm-audit>',
        'python -X utf8 -B -m scripts.audit_conditional_auxiliary_round13 benchmark --run outputs/experiments/round13/runs/conditional-auxiliary-20261120 --output outputs/experiments/round13/audits/<new-cost-audit>',
        '```', '',
        '封存后的审计只写独立新目录，不向run加指针。已完成prepare／develop／confirm／benchmark不可重开或覆盖。新增评分候选、LR拟合、训练和复验44正式计时均未追加，Demo及旧课程包未升级。双语A课件8页主讲＋3隐藏备份同步本轮结果，旧成本保留第十二轮RM参照。', '',
        '数据表：[质量CSV]('+rel+'/quality.csv)、[成本CSV]('+rel+'/cost.csv)、[全部区间]('+rel+'/comparison-intervals.json)。', '',
        '原第十二轮test、当前train开发和valid确认的数据范围不同，不能把风险绝对值差异称为方法退化或跨轮增益。所有本轮比较在相同分区、预测、标签及接受预算内进行。']
    result_path = docs / 'results.md'
    result_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    binding['results_sha256'] = file_sha256(result_path)
    write_json(docs / 'report-binding.json', binding)
    print({'report': str(result_path), 'quality_rows': len(records), 'cost_rows': len(costs),
           'quality_pass': stages['confirm']['pass'], 'cost_pass': cost['pass']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.analysis)


if __name__ == '__main__':
    main()
