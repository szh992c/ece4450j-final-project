"""Publish a Chinese report from independently audited five-pipeline artifacts."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import verify_completed
from src.round14_reliability import METHODS


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/experiments/round14'
DOMAIN_NAMES = {'cinic-valid': 'CINIC 历史确认', 'stl': 'STL-10 九类'}


def number(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def interval(values):
    return f'[{100 * values[0]:+.4f}, {100 * values[1]:+.4f}]'


def bound_copy(source, destination, bindings):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    checksum = digest(source)
    if digest(destination) != checksum:
        raise ValueError('Public evidence copy differs from its verified original.')
    bindings[destination.relative_to(DOCS).as_posix()] = {
        'source': source.relative_to(ROOT).as_posix(), 'sha256': checksum, 'bytes': source.stat().st_size}


def report(sources, training, fitting, evaluation, analysis, benchmark, audits):
    inputs = {name: path for name, path in [('sources', sources), ('training', training), ('fitting', fitting),
                                           ('evaluation', evaluation), ('analysis', analysis), ('benchmark', benchmark)]}
    summaries = {name: verify_completed(path) for name, path in inputs.items()}
    required = {'sources': ('sources', 'source_summary_sha256'),
                'training': ('training', 'training_summary_sha256'),
                'fit': ('fitting', 'fitting_summary_sha256'),
                'evaluation': ('evaluation', 'evaluation_summary_sha256'),
                'statistics': ('analysis', 'analysis_summary_sha256'),
                'cost': ('benchmark', 'cost_summary_sha256')}
    audited = {}
    for name, (source, key) in required.items():
        path = audits / name
        summary = verify_completed(path)
        if summary.get('pass') is not True or summary[key] != digest(inputs[source] / 'summary.json'):
            raise ValueError(f'An independently bound {name} audit is required before reporting.')
        audited[name] = summary
    DOCS.mkdir(parents=True, exist_ok=True)
    bindings = {}
    evidence = DOCS / 'evidence'
    for name, path in inputs.items():
        bound_copy(path / 'summary.json', evidence / f'{name}-summary.json', bindings)
    for name in required:
        bound_copy(audits / name / 'summary.json', evidence / f'{name}-audit.json', bindings)
    for filename in ('all-quality.csv', 'classification-calibration.csv', 'seed-differences.csv',
                     'cinic-valid-statistics.json', 'stl-statistics.json'):
        bound_copy(analysis / filename, evidence / filename, bindings)
    bound_copy(benchmark / 'cost-summary.csv', evidence / 'cost-summary.csv', bindings)
    source, stats, cost = summaries['sources'], summaries['analysis'], summaries['benchmark']
    quality_pass = stats['average_gain_pass']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    figures = DOCS / 'assets'
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for axis, domain in zip(axes, DOMAIN_NAMES):
        item = stats['domains'][domain]['comparisons']['C25-A minus MSP']
        values = np.array(item['M']['per_seed']) * 100
        axis.axhline(0, color='#73808f', linewidth=1)
        axis.bar(np.arange(5), values, color=['#128b83' if x < 0 else '#c35b42' for x in values])
        axis.set_xticks(np.arange(5), ['142', '242', '342', '442', '542'])
        axis.set_title('CINIC-10' if domain == 'cinic-valid' else 'STL-10 (9 common classes)')
        axis.set_ylabel('C25-A minus MSP, M difference (pp)')
        axis.set_xlabel('Main training seed')
    fig.savefig(figures / 'seed-differences.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    shown = [name for name in METHODS if name != 'Entropy']
    for axis, domain in zip(axes, DOMAIN_NAMES):
        values = [stats['domains'][domain]['method_M'][name]['mean'] * 100 for name in shown]
        axis.barh(shown, values, color=['#128b83' if name == 'C25-A' else '#6588a4' for name in shown])
        axis.invert_yaxis()
        axis.set_title('CINIC-10' if domain == 'cinic-valid' else 'STL-10 (9 common classes)')
        axis.set_xlabel('Mean risk M (%) across five complete pipelines')
    fig.savefig(figures / 'method-quality.png', dpi=180)
    plt.close(fig)
    verdict = '达到预定平均收益标准' if quality_pass else '未达到预定平均收益标准，证据不足'
    lines = ['# 第十四轮：五组完整 pipeline 重复与外部确认', '',
             f'固定 C25-A 对 MSP 的平均收益判定：**{verdict}**。'
             '结论依据 CINIC 和 STL 各自的五组平均 M 差值、seed 层双侧 95% t 区间和层次配对 bootstrap 区间；B 为预定复验，完整列出。', '',
             f'本轮 {summaries["training"]["complete_members"]} 个 ResNet-18 各训练 200 epoch，共 3,000 epoch。'
             '主模型／辅助 A／辅助 B 的 seed 为 142/143/144、242/243/244、342/343/344、442/443/444、542/543/544。'
             '统一 GPU crop32 padding4／flip0.5、float32、SGD／Cosine200，干净 Validation accuracy 选择最早最佳 checkpoint。', '',
             '训练保持原cuDNN卷积TF32设置；正式拟合、评分、成本和权重重放统一关闭卷积及矩阵乘法TF32，使用float32且无autocast。'
             '该推理设置在确认域评分前固定，依据Fit／开发真实输入的跨批次数值诊断；首次冒烟失败与诊断证据保留。', '',
             '| 数据范围 | 原图数量 | 说明 |', '| --- | ---: | --- |',
             *[f'| {name} | {source["split_counts"][key]:,} | 五组共用，近重复整组隔离 |'
               for name, key in [('Train', 'train'), ('Validation', 'validation'), ('Fit', 'fit'), ('开发留出', 'holdout')]],
             f'| CINIC train 阈值开发 | {source["cinic_develop"]:,} | 两视图调用阈值，干净视图接受阈值 |',
             f'| CINIC 历史确认 | {source["cinic_confirm"]:,} | 从历史纳入清单保守排除跨来源连通组 |',
             f'| STL-10 test 九类 | {source["stl_included"]:,} | {source["stl_excluded"]} 张整组排除，保留十类输出 |', '',
             'STL 官方完整二进制包及 test_X／test_y 的 MD5 和 SHA-256 已核验；monkey 排除、car→automobile，RGB 整图 Pillow bilinear 缩至32×32。'
             'frog 预测计错，十类概率不重归一化。训练剔除触及旧外部来源或跨类别的组，精确像素／pHash64 距离≤4 的完整连通组先建立再排除。', '',
             '各共同类别的 STL 独立组数：' + '、'.join(f'{label}: {count}' for label, count in source['stl_independent_groups_per_class'].items()) + '；均≥400。', '',
             f'评分前封存十五个权重、二十套 Scaler／LR、五组调用／接受阈值和全部纳入清单。Fit 仅用{source["split_counts"]["fit"]:,}张原图；R0/R1 clean／augmented各权重0.5，RM-Clean仅用相同原图的clean。'
             '配对受扰 light-moderate-v1、seed20261155；C25调用是严格大于开发两视图75%顺序统计量的较高者，接受阈值只用开发clean。', '',
             '| 域／比较 | 五组 M 差均值 pp | SD pp | seed t95 pp | seed＋图片组 bootstrap95 pp | 判定 |',
             '| --- | ---: | ---: | --- | --- | --- |']
    for domain, domain_name in DOMAIN_NAMES.items():
        for comparison, item in stats['domains'][domain]['comparisons'].items():
            point = item['M']
            passed = item.get('average_gain_pass', item.get('quality_preservation_pass'))
            lines.append(f'| {domain_name}／{comparison} | {100*point["mean"]:+.4f} | {100*point["sd"]:.4f} | '
                         f'{interval(point["t95"])} | {interval(point["hierarchical95"])} | {"通过" if passed else "未通过"} |')
    lines += ['', 'M=(clean risk@90＋配对受扰 risk@90)/2；每域每seed接受ceil(0.9N)原图，同分使用round10-v1原图ID哈希，标签不参与排序。'
              't区间使用五组差值的样本标准差、df=4；10,000次层次bootstrap重抽seed和类别内近重复整组，方法、seed、两视图共享图片权重。'
              '训练随机性证据由t区间呈现，seed与图片抽样联合证据由bootstrap呈现。', '',
              '| 域 | main seed | clean差 pp | 受扰差 pp | M差 pp |', '| --- | ---: | ---: | ---: | ---: |']
    for domain, domain_name in DOMAIN_NAMES.items():
        item = stats['domains'][domain]['comparisons']['C25-A minus MSP']
        for seed in range(5):
            lines.append(f'| {domain_name} | {142+100*seed} | {100*item["clean"]["per_seed"][seed]:+.4f} | '
                         f'{100*item["augmented"]["per_seed"][seed]:+.4f} | {100*item["M"]["per_seed"][seed]:+.4f} |')
    lines += ['', '主版 M 差≥0的seed：' + '；'.join(
        f'{DOMAIN_NAMES[domain]}：{stats["domains"][domain]["comparisons"]["C25-A minus MSP"]["degraded_seeds"]}'
        for domain in DOMAIN_NAMES) + '。所有seed保留，未按成绩更换设置。', '',
        '![每组差值](assets/seed-differences.png)', '', '![全部主要方法](assets/method-quality.png)', '',
        '| 方法 | CINIC M均值 % | CINIC SD % | STL M均值 % | STL SD % |',
        '| --- | ---: | ---: | ---: | ---: |']
    for method in shown:
        a, b = [stats['domains'][domain]['method_M'][method] for domain in DOMAIN_NAMES]
        lines.append(f'| {method} | {100*a["mean"]:.4f} | {100*a["sd"]:.4f} | {100*b["mean"]:.4f} | {100*b["sd"]:.4f} |')
    entropy = [stats['domains'][domain]['method_M']['Entropy'] for domain in DOMAIN_NAMES]
    lines += ['', '| 附加对照 | CINIC M均值 % | CINIC SD % | STL M均值 % | STL SD % |',
              '| --- | ---: | ---: | ---: | ---: |',
              f'| Entropy | {100*entropy[0]["mean"]:.4f} | {100*entropy[0]["sd"]:.4f} | '
              f'{100*entropy[1]["mean"]:.4f} | {100*entropy[1]["sd"]:.4f} |', '',
              'MSP、Margin、DOCTOR-α和项目方法保持main分类答案；Deep Ensemble使用三成员softmax概率平均及自己的分类答案／错误标签。'
              'CIFAR-10、十二个CIFAR-10-C条件和两套确认域的全部AUROC、AURC、risk@90、accuracy、校准与固定阈值统计见[完整质量表](evidence/all-quality.csv)。'
              'CIFAR-10-C只报告官方单视图，不把共享缓存中的重复视图当作新增样本。', '',
              '质量保持要求C25对对应R1的M差区间上界≤+0.20pp、clean差上界≤+0.10pp，t与bootstrap均核对。'
              '分类概率统计accuracy／ECE15／NLL／multiclass Brier，识错概率单独统计Brier／ECE15／NLL。Margin／Entropy的校准列明确使用main MSP诊断概率，DOCTOR使用Gini诊断概率；不将排序分数宣称为拟合概率。', '',
              '[分类概率校准表](evidence/classification-calibration.csv)与[识错概率及排序指标表](evidence/all-quality.csv)分别保存。', '',
              '| 域／质量保持比较 | clean差均值 pp | clean t95 pp | clean bootstrap95 pp | 质量保持判定 |',
              '| --- | ---: | --- | --- | --- |']
    for domain, domain_name in DOMAIN_NAMES.items():
        for suffix in ('A', 'B'):
            item = stats['domains'][domain]['comparisons'][f'C25-{suffix} minus R1-{suffix}']
            point = item['clean']
            lines.append(f'| {domain_name}／C25-{suffix} − R1-{suffix} | {100*point["mean"]:+.4f} | '
                         f'{interval(point["t95"])} | {interval(point["hierarchical95"])} | '
                         f'{"通过" if item["quality_preservation_pass"] else "未通过"} |')
    lines += ['',
              '| 域／版本 | 单图均值节省 % | saving95 % | P95增幅95 % | 相对MSP均值 | 成本判定 |',
              '| --- | ---: | --- | --- | ---: | --- |']
    for domain, domain_name in DOMAIN_NAMES.items():
        for method in ('C25-A', 'C25-B'):
            gate = cost['comparisons'][domain][method]
            lines.append(f'| {domain_name}／{method} | {100*gate["mean_saving"]:.4f} | {interval(gate["saving95"])} | '
                         f'{interval(gate["p95_increase95"])} | {gate["relative_MSP_mean"]:.4f} | {"通过" if gate["pass"] else "未通过"} |')
    lines += ['', '每域固定类别分层、近重复组隔离的1,024原图池；五组各两个新进程，每进程五块交错测量。'
              f'合计{cost["processes"]}进程、{cost["blocks"]}块、{cost["single_requests"]:,}单图请求及{cost["batch128_requests"]:,}个batch128请求。'
              '计时从已解码CPU输入到CPU预测／接受输出，包含预处理、传输、真实辅助前向、Scaler／LR与门控，不含解码／排队／启动。'
              '所有方法共同驻留三个成员；这不等于单独部署C25-A的最低显存。P95门槛使用五组各自P95的均值之比，汇总池P95也保留。'
              '单图平均节省≥25%、节省区间下界>0、P95增幅区间上界≤5%；成本不因质量未通过而省略。'
              '[全部batch1／128耗时、P95、吞吐、调用率和显存](evidence/cost-summary.csv)。', '',
              '独立审计从原始logits／标签复算特征、Scaler边界、L2梯度、路由／接受集合和全部质量；重载权重做少量真实输入重放。'
              '统计审计重生全部seed／类别组权重并复算区间；成本审计重建全部请求顺序／batch成员、10,000次抽样和门槛，并重放真实决定。'
              '来源审计／训练恢复冒烟的早期失败，以及本次修订前测试错误均保留在history／audits；当前报告只绑定通过的审计。', '',
              '结论适用于本次固定分组划分、五组完整训练、所测条件与STL九个共同类别。大数组、权重、完整抽样与轨迹留本地，小型结果和审计摘要随代码发布。'
              '归档移动逐文件核验数量、大小和SHA-256，恢复映射与全部失败证据保留。', '',
              '[批准计划](plan.md) · [审计与复现](review.md) · [全部实验](../README.md)']
    result_path = DOCS / 'results.md'
    result_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    review = ['# 第十四轮复核与复现', '', '本报告仅在来源、训练、拟合、评分、统计与成本六份独立审计通过并绑定原摘要后生成。', '',
              '| 审计 | 绑定证据 |', '| --- | --- |',
              *[f'| {name} | [{name}-audit.json](evidence/{name}-audit.json) |' for name in required], '',
              '本轮复核采用主线程代码审查、核心回归、原始来源与产物重建、独立公式复算及真实输入重放。未完成隔离子agent代码评审；早期工具调用失败保留在本地history。', '',
              '技术故障恢复保留完整组／条件；未完成目录使用PowerShell原生命令归history，移动前检查解析绝对路径，移动后逐文件核对数量、大小和SHA-256。'
              '不根据成绩换seed、删除退化组、重校准确认域或更改判定门槛。', '',
              '完整接续入口：', '', '```powershell',
              'python -X utf8 -u -m scripts.continue_pipeline_round14 --sources outputs/experiments/round14/runs/sources-20261121 --training outputs/experiments/round14/runs/pipelines-20261121 --output outputs/experiments/round14/runs/continuation-20261121',
              '```', '', '完整权重／预测和抽样需要本地产物；公开表和摘要可直接核对。[结果](results.md) · [计划](plan.md)']
    review_path = DOCS / 'review.md'
    review_path.write_text('\n'.join(review) + '\n', encoding='utf-8')
    (DOCS / 'README.md').write_text('# 第十四轮实验索引\n\n[计划](plan.md) · [结果](results.md) · [复核／复现](review.md) · [全部实验](../README.md)\n\n五组完整pipeline与STL九类外部确认；来源、训练、拟合封存、全部评分、区间和成本证据分别保留。\n', encoding='utf-8')
    write_json(DOCS / 'report-binding.json', {
        'schema': 'round14-report-binding-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'inputs': {name: {'path': path.relative_to(ROOT).as_posix(), 'summary_sha256': digest(path / 'summary.json'),
                          'manifest_sha256': digest(path / 'manifest.json')} for name, path in inputs.items()},
        'copies': bindings, 'results_sha256': digest(result_path), 'review_sha256': digest(review_path),
        'figures': {p.relative_to(DOCS).as_posix(): digest(p) for p in figures.glob('*.png')},
        'average_gain_pass': quality_pass, 'primary_cost_pass': cost['primary_cost_pass']})
    print({'report': str(result_path), 'average_gain_pass': quality_pass, 'cost_pass': cost['primary_cost_pass']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis', 'benchmark', 'audits'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report(*[getattr(args, name).resolve() for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis', 'benchmark', 'audits')])
