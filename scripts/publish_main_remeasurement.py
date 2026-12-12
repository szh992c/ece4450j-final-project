"""Publish compact audited main-study replay evidence and a Chinese results note."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/experiments/round27/evidence'
NAMES={'r16_msp':'Plain MSP','r16_ensemble':'3-member ensemble','r16_sure':'SURE',
       'r16_sure_sirc_norm':'SURE + SIRC','sure_apr_msp':'Clean-APR + MSP',
       'sure_apr_sirc_norm':'Clean-APR + SIRC'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def publish(directory):
    summary=read(directory/'summary.json');audit=read(directory/'independent-audit.json')
    if not (audit['pass'] and not summary['outside_tolerance'] and audit['all_count_differences_explained_by_threshold_crossing']):
        raise ValueError('Investigate and explain every original/replay mismatch before publication.')
    for name,value in audit['artifact_sha256'].items():
        if digest(directory/name)!=value:raise ValueError(f'Independent audit binding changed: {name}')
    published={}
    for name in ('protocol.json','summary.json','metrics.csv','ece-bins.csv','per-seed.csv','original-differences.csv','gate-audit.json'):
        target=EVIDENCE/('main-remeasurement-'+name)
        shutil.copyfile(directory/name,target);published[target.name]=digest(target)
    audit['published_sha256']=published
    audit['runtime_directory']=directory.relative_to(ROOT).as_posix()
    (EVIDENCE/'main-remeasurement-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    protocol=read(directory/'protocol.json')
    lines=['# Round 27 主实验关键指标重测与 ECE 复核','',
        '本次重载原正式研究的 25 份冻结权重，对五种子、干净测试集及 24 个已使用官方受扰条件重放。'
        '独立复算 750 行方法指标、11,250 行 ECE 分箱记录，保存 625 份逐图 logits／特征范数文件。'
        '没有训练、重新选模、调整门控或重新计时；原验证条件已曝光，本次是结果复核，不是新的盲测。','',
        '## 数据、指标与实际设置','',
        '- 原正式训练：38,992 Train / 3,901 Clean Validation；种子 142、242、342、442、542；200 轮，SWA 后期选模，余下配方保持原记录。',
        '- 测试：10,000 张官方 CIFAR-10 原图，每类 1,000 张。历史 12 条件与原验证 12 条件分别为四种受扰类型 × 强度 1/3/5，每条件 10,000 张；这些视图重复使用同一批原图。',
        '- ECE15：取各模型自身分类概率的 MSP 和 Top-1 正确性，15 个 [0,1] 等宽箱，`min(floor(15 × MSP), 14)`，MSP=1 进入最后一箱；全体 10,000 个预测参与，空箱贡献为零。',
        '- 独立计算式：`ECE = Σ_b |correct_count_b − confidence_sum_b| / N`，等价于按箱样本数加权的准确率与置信度绝对差。先分别计算各种子／条件，再按条件、种子等权平均；不拼接预测后计算 ECE。',
        '- ensemble 先对三个成员各自 softmax 概率取均值，再取 MSP／分类；不平均 logits。SIRC 只改变风险排序，自身不是分类概率，不能将 `1 − SIRC risk` 当作 ECE 的置信度。',
        '- risk@80/90/95 分别接受 8,000／9,000／9,500 个最低风险预测，按原图 ID 的 `round10-v1` SHA-256 打破同分；错误为 AUROC 正类，AURC 为所有接受前缀风险的平均。',
        '- 重放：float32，CPU uint8 到 [-1,1] 归一化，CUDA batch 256，关闭 cuDNN／matmul TF32 与 autocast，固定 cuDNN 算法；SIRC 使用原 Clean Validation 门控，重算门控只用于核对，未重拟合。','',
        '## 主实验重测结果','',
        'ECE、Accuracy 和 risk@90 下表为百分比；AUROC／AURC 为 [0,1] 原单位。每个表格的结果先按条件和种子等权平均。','']
    scopes={'clean':'干净测试集','historical_12':'12 历史条件宏平均','confirmatory_replay_12':'12 原验证条件重放宏平均','gaussian_noise_3':'Gaussian Noise 3'}
    for scope,label in scopes.items():
        lines.extend([f'### {label}','',
            '| 方法 | Accuracy (%) | ECE15 (%) | AUROC | AURC | risk@90 (%) |',
            '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for method,name in NAMES.items():
            m=summary['aggregates'][scope][method]
            lines.append(f"| {name} | {100*m['accuracy']['mean']:.3f} | {100*m['ece_15_bins']['mean']:.3f} | "
                         f"{m['error_auroc']['mean']:.5f} | {m['aurc']['mean']:.5f} | {100*m['risk_at_90']['mean']:.3f} |")
        lines.append('')
    lines.extend(['### ECE 五种子波动','',
        '样本标准差使用 ddof=1，单位为 pp；每个种子先对该组条件等权平均，再计算五种子均值与 SD。SD 描述本次模型间波动，不是显著性检验或总体泛化保证。','',
        '| 方法 | Clean ECE均值 / SD | Historical ECE均值 / SD | 原验证重放 ECE均值 / SD |',
        '| --- | ---: | ---: | ---: |'])
    for method,name in NAMES.items():
        cells=[]
        for scope in ('clean','historical_12','confirmatory_replay_12'):
            e=summary['aggregates'][scope][method]['ece_15_bins'];cells.append(f"{100*e['mean']:.3f}% / {100*e['sample_sd']:.3f} pp")
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    with (directory/'metrics.csv').open(encoding='utf-8',newline='') as handle:detail=list(csv.DictReader(handle))
    per_condition={}
    for row in detail:per_condition.setdefault((row['domain'],row['method']),[]).append(float(row['ece_15_bins']))
    condition_differences=[]
    for domain in summary['domains']:
        apr=sum(per_condition[(domain,'sure_apr_msp')])/5
        sure=sum(per_condition[(domain,'r16_sure')])/5
        condition_differences.append((domain,apr-sure))
    lines.extend(['','### 逐条件 ECE 差值','',
        '以下先在每个条件内平均五种子，再计算 Clean-APR − SURE；负值表示 APR 的 ECE 较低。'
        '这是条件均值比较，未进行逐条件显著性检验。','',
        '| 条件 | APR − SURE ECE (pp) |','| --- | ---: |'])
    for domain,difference in condition_differences:lines.append(f'| {domain} | {100*difference:+.3f} |')
    lines.extend(['','## 原始记录与重放差异','',
        '原 ECE 报告值按展示精度保持一致。本次没有把微小非零差异改写成 0；以下为全部种子、条件、方法的逐行最大绝对差。',
        '', '| 指标 | 最大绝对差（原始 fraction 单位） |', '| --- | ---: |'])
    for key,value in summary['max_abs_diff_by_metric'].items():lines.append(f'| {key} | {value:.12g} |')
    lines.extend(['',f"原指标比较超出声明容差的项数：{len(summary['outside_tolerance'])}；整数错误／高置信计数差异：{len(summary['count_differences'])}。",'',
        '复核期间发现旧 SURE 基线普通前向 batch 128 与本次特征提取前向 batch 256 有约 1e-5 的 logits 数值差。'
        '使用旧普通前向路径重放种子 142 干净集时，SURE 保存的 logits 与普通 MSP 保存的概率都逐项一致；CPU 两种归一化写法也逐项一致。'
        '这说明前向路径／批次改变会影响浮点细节。不能因此把所有重放输出称为逐字节一致；完整比较保存在原始差值 CSV。',
        '', '## 能够支持的结论','',
        'Clean-APR 在本次固定主研究的干净、历史和原验证重放组中 ECE 都低于 SURE 与 ensemble。'
        '同一 checkpoint 加入 SIRC 后 Accuracy、ECE、NLL 与 Brier 完全相同，排序指标可变；因此校准改善归于分类模型／训练配方，不能归于 SIRC 重排序。'
        'ECE 的降低不意味着所有置信度箱、每个受扰条件或未来部署分布都得到改善，也不能据此宣布跨种子统计显著。',
        '', '## 证据和复现','',
        '[完整指标](evidence/main-remeasurement-metrics.csv) · [ECE 分箱](evidence/main-remeasurement-ece-bins.csv) · '
        '[逐种子汇总](evidence/main-remeasurement-per-seed.csv) · [汇总](evidence/main-remeasurement-summary.json) · '
        '[独立审计](evidence/main-remeasurement-audit.json) · [固定重放协议](evidence/main-remeasurement-protocol.json) · '
        '[原始差值](evidence/main-remeasurement-original-differences.csv)。',
        '', '```powershell',
        'python -B -m unittest tests.test_round27_remeasurement -v',
        'python -u -B -m scripts.remeasure_round27 --stage smoke --output outputs/experiments/round27/runs/main-remeasurement-smoke-new',
        'python -u -B -m scripts.remeasure_round27 --stage full --output outputs/experiments/round27/runs/main-remeasurement-new',
        'python -B -m scripts.audit_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new',
        'python -B -m scripts.publish_main_remeasurement --directory outputs/experiments/round27/runs/main-remeasurement-new',
        '```', '',
        '实际本地逐图产物在 `'+directory.relative_to(ROOT).as_posix()+'/predictions/`。原 Phase 2／原验证 evidence 保留，重放副本使用独立文件名。'
        '本次未更新训练时间或延迟，它们仍引用原统一计时合同与历史计时产物。',''])
    if audit['threshold_crossing_cases']:
        paragraph=['', '### 已追溯的高置信阈值计数差异', '',
            '以下图片的分类与正确性不变，MSP 在阈值附近发生微小浮点跨越。原计数和重放计数分别保留，未用重放覆盖旧记录。', '',
            '| 种子／条件／方法 | 计数项 | 原图ID | 原 MSP | 重放 MSP | 阈值 | 类别预测 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for case in audit['threshold_crossing_cases']:
            paragraph.append(f"| {case['seed']} / {case['domain']} / {case['method']} | {case['count']} | {case['image_id']} | "
                             f"{case['old_msp']:.12f} | {case['replay_msp']:.12f} | {case['threshold']:.2f} | {case['prediction']} |")
        marker=lines.index('## 能够支持的结论');lines[marker:marker]=paragraph+['']
    (EVIDENCE.parent/'main-remeasurement-results.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'published','files':len(published)+1,'metric_rows':750,'prediction_files':625}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();publish(args.directory.resolve())


if __name__=='__main__':main()
