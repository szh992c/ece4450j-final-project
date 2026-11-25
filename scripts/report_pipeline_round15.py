"""Deliver Chinese round15 results only from bound, independently audited artifacts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv,write_json
from src.round14_data import read_json
from src.round15_delivery import display,copy_evidence,complexity,inventory,register
from src.round15_execution import ROOT,BASE,DOCS,completed,now


DOMAINS={'selection':'CINIC 开发筛选','stl-new':'STL train 同来源新样本','cinic-valid':'CINIC 历史确认','stl':'STL test 历史确认'}


def number(value,scale=1,digits=4):
    return '—' if value is None else f'{scale*value:.{digits}f}'


def interval(values,scale=100):
    return f'[{scale*values[0]:+.4f}, {scale*values[1]:+.4f}]'


def require_audit(path):
    summary=completed(path)
    if summary.get('pass') is not True:
        raise ValueError('Results require a completed independent audit: '+str(path))
    return summary


def validate_audit_inputs(audits,paths,final=False):
    names=('training-screening','fit-screening','screening','replay-screening')+(
           ('training-final','fit-final','confirmation','statistics','cost','real-replay') if final else ())
    for name in names:
        config=read_json(audits/name/'config.json')
        for relative,expected in config.get('source_sha256',{}).items():
            if digest(ROOT/relative)!=expected:
                raise ValueError('Report audit implementation changed after its recorded verification: '+relative)
        if 'fitted_manifests' in config:
            for group,expected in config['fitted_manifests'].items():
                if digest(paths['fitting']/group/'manifest.json')!=expected:
                    raise ValueError('Independent fit audit is detached from the reported fitted group.')
        for field in ('domain_manifests','evaluation_manifests'):
            for relative,expected in config.get(field,{}).items():
                if digest(paths['evaluation']/relative/'manifest.json')!=expected:
                    raise ValueError('Independent evaluation audit is detached from reported prediction artifacts.')
        if 'analysis_manifest_sha256' in config and digest(paths['final']/'manifest.json')!=config['analysis_manifest_sha256']:
            raise ValueError('Independent statistics audit is detached from the reported analysis.')
        if 'cost_manifest_sha256' in config and digest(paths['cost']/'manifest.json')!=config['cost_manifest_sha256']:
            raise ValueError('Independent timing audit is detached from the reported costs.')


def flat_metrics(domain,group,name,point):
    rows=[]
    for view in ('clean','augmented'):
        p=point[view]
        row={'domain':domain,'group':group,'main_seed':100*group+42,'method':name,'method_name':display(name),
             'view':view,'samples':p['samples'],'M':point['M']}
        for key in ('accuracy','total_errors','risk_at_80','risk_at_90','risk_at_95','accepted_at_90','accepted_errors_at_90',
                    'aurc','error_auroc','error_ap'):
            row[key]=p[key]
        for section in ('classification','error_calibration','correction','gate','high_confidence_error','acceptance_migration','frozen'):
            row.update({section+'_'+k:v for k,v in p.get(section,{}).items()})
        for subset,values in p.get('complementarity',{}).items():
            row.update({'complementarity_'+subset+'_'+k:v for k,v in values.items()})
        rows.append(row)
    return rows


def figures(screening,points,training_rows):
    assets=DOCS/'assets'
    assets.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    names=list(screening['candidates'])
    fig,axis=plt.subplots(figsize=(10,6),constrained_layout=True)
    values=np.asarray([screening['candidates'][name]['mean_delta_M']*100 for name in names])
    axis.barh(names,values,color=['#177c76' if screening['candidates'][name]['eligible'] else '#6989a0' for name in names])
    axis.axvline(-.1,color='#b56a40',linestyle='--',label='Screening target: -0.10 pp')
    axis.axvline(0,color='#6e7480',linewidth=1)
    axis.invert_yaxis(); axis.set_xlabel('Candidate minus current: mean M difference (pp), seeds 142 / 242')
    axis.legend(loc='lower right');fig.savefig(assets/'screening-differences.png',dpi=160);plt.close(fig)
    shown=['MSP','Current',screening['selected']] if screening['selected'] else ['MSP','Current',min(names,key=lambda n:screening['candidates'][n]['mean_M'])]
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    for view,axis in zip(('clean','augmented'),axes):
        for name in shown:
            curves=[]
            for group in (1,2):
                folder=points[group-1]['folder']
                with np.load(folder/(name.replace('/','__')+'-risk-coverage.npz'),allow_pickle=False) as data:
                    curves.append(data['risk'][0 if view=='clean' else 1]);coverage=data['coverage']
            rows=np.flatnonzero(coverage>=.5)[::max(1,len(coverage)//600)]
            axis.plot(coverage[rows]*100,np.mean(curves,axis=0)[rows]*100,label=name,linewidth=1.5)
        axis.set_title(view);axis.set_xlabel('Retained images (%)');axis.set_ylabel('Accepted error risk (%)');axis.legend(fontsize=7)
    fig.savefig(assets/'screening-risk-coverage.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for row in training_rows:
        history=read_json(ROOT/row['history_path'])
        label=f"g{row['group']}/{row['role']}/{row['seed']}"
        axes[0].plot([r['epoch'] for r in history],[r['train']['loss'] for r in history],label=label,linewidth=.9)
        if history[0]['validation'] is not None:
            axes[1].plot([r['epoch'] for r in history],[r['validation']['accuracy']*100 for r in history],label=label)
    axes[0].set(xlabel='Epoch',ylabel='Training objective',title='All teachers and auxiliaries')
    axes[1].set(xlabel='Epoch',ylabel='Clean Validation accuracy (%)',title='Auxiliary checkpoint selection')
    for axis in axes:
        axis.legend(fontsize=6)
    fig.savefig(assets/'training-trajectories.png',dpi=160);plt.close(fig)


def report(base,suffix,terminal):
    if base!=BASE or terminal not in ('screening_stopped','source_stopped','completed'):
        raise ValueError('Report destination and terminal state must match the declared round15 experiment.')
    paths={name:base/f'{parent}/{name}-{suffix}' for name,parent in
           (('preparation','runs'),('training','runs'),('fitting','runs'),('evaluation','runs'),('selection','analysis'),
            ('new-source','runs'),('confirmation','runs'),('final','analysis'),('cost','runs'),('execution','runs'))}
    audits=base/f'audits/formal-{suffix}'
    selection=completed(paths['selection'])
    preparation=completed(paths['preparation'])
    screening_audit=require_audit(audits/'screening')
    require_audit(audits/'training-screening');require_audit(audits/'fit-screening');require_audit(audits/'replay-screening')
    if terminal=='screening_stopped' and selection['selected']:
        raise ValueError('A selected candidate cannot be reported as a failed screening.')
    source=completed(paths['new-source']) if terminal in ('source_stopped','completed') else None
    if terminal=='source_stopped' and source['source_gate_pass']:
        raise ValueError('Qualified new source cannot be reported as a failed source gate.')
    final=completed(paths['final']) if terminal=='completed' else None
    cost=completed(paths['cost']) if terminal=='completed' else None
    if terminal=='completed':
        for name in ('training-final','fit-final','confirmation','statistics','cost','real-replay'):
            require_audit(audits/name)
    validate_audit_inputs(audits,paths,terminal=='completed')
    DOCS.mkdir(parents=True,exist_ok=True)
    evidence={}
    for name in ('preparation','selection'):
        copy_evidence(paths[name]/'summary.json',DOCS/f'evidence/{name}-summary.json',evidence)
    for name in ('training-screening','fit-screening','screening','replay-screening'):
        copy_evidence(audits/name/'summary.json',DOCS/f'evidence/{name}-audit.json',evidence)
    if source:
        copy_evidence(paths['new-source']/'summary.json',DOCS/'evidence/new-source-summary.json',evidence)
        for name in ('official-binary-source.json','historical-usage.json','historical-usage-review.json','source-failure.json'):
            if (paths['new-source']/name).exists():
                copy_evidence(paths['new-source']/name,DOCS/f'evidence/{name}',evidence)
    if final:
        for name in ('final','cost'):
            copy_evidence(paths[name]/'summary.json',DOCS/f'evidence/{name}-summary.json',evidence)
        for name in ('training-final','fit-final','confirmation','statistics','cost','real-replay'):
            copy_evidence(audits/name/'summary.json',DOCS/f'evidence/{name}-audit.json',evidence)
    screening_points=[];metrics=[]
    for group in (1,2):
        folder=paths['evaluation']/'selection'/f'group-{group}'
        summary=completed(folder)
        screening_points.append({'folder':folder,'metrics':summary['metrics']})
        for name,point in summary['metrics'].items():
            metrics.extend(flat_metrics('selection',group,name,point))
    if final:
        for domain in final['domains']:
            for group in range(1,6):
                summary=completed(paths['evaluation']/domain/f'group-{group}')
                for name,point in summary['metrics'].items():
                    metrics.extend(flat_metrics(domain,group,name,point))
        for domain,groups in final['diagnostics'].items():
            for group,methods in enumerate(groups,1):
                for name,point in methods.items():
                    for row in flat_metrics(domain,group,name,point):
                        if row['view']=='clean':
                            row['view']='official' if domain!='cifar-clean' else 'clean'
                            metrics.append(row)
    write_csv(DOCS/'evidence/all-metrics.csv',metrics)
    training_rows=[]
    for path in sorted(paths['training'].glob('group-*/*/summary.json')):
        summary=completed(path.parent)
        if summary['kind']!='round15-trained-member-v1':
            continue
        history=read_json(path.parent/'history.json')
        training_rows.append({'group':summary['group'],'role':summary['role'],'seed':summary['seed'],
                              'architecture':summary['architecture'],'selected_epoch':summary['selected_epoch'],
                              'epochs':summary['epochs'],'train_samples':summary['train_samples'],
                              'validation_samples':summary['validation_samples'],'training_seconds':summary['training_seconds'],
                              'validation_accuracy':None if summary['validation'] is None else summary['validation']['accuracy'],
                              'last_training_accuracy':history[-1]['train']['accuracy'],
                              'last_validation_accuracy':None if history[-1]['validation'] is None else history[-1]['validation']['accuracy'],
                              'checkpoint_sha256':summary['checkpoint_sha256'],
                              'history_path':(path.parent/'history.json').relative_to(ROOT).as_posix()})
    write_csv(DOCS/'evidence/training-summary.csv',training_rows)
    if selection.get('tie_break_mean_ms'):
        copy_evidence(paths['selection']/'screening-timing.csv',DOCS/'evidence/screening-timing.csv',evidence)
        copy_evidence(paths['selection']/'screening-timing-pool.json',DOCS/'evidence/screening-timing-pool.json',evidence)
    architecture=complexity();write_json(DOCS/'evidence/model-complexity.json',architecture)
    figures(selection,screening_points,training_rows)
    names=list(selection['candidates'])
    lines=['# 第十五轮：辅助模型差异化、按需纠错与新样本确认','',
           ('**两组开发筛选没有候选达到预定门槛，本轮按计划结束，不进入新增确认或追加搜索。**' if terminal=='screening_stopped' else
            '**开发筛选已选定配方，但 STL train 来源门槛未通过；停止新增确认，不追加训练或降低门槛。**' if terminal=='source_stopped' else
            '**五组固定配方、新增同来源样本确认、完整历史诊断、统计与成本审计已完成。**'),'',
           f'生成时间：{now()}。所有数字来自实际 logits／最终答案和独立复算；两组筛选只报告点估计，不作显著性结论。','',
           f'复用第十四轮五个主 ResNet-18 与普通辅助 A/B；本轮实际新增 {len(training_rows)} 次训练、'
           f'{sum(r["epochs"] for r in training_rows):,} 个 epoch，其中教师 {sum(r["role"]=="teacher" for r in training_rows)} 次。'
           f'累计新增训练时间 {sum(r["training_seconds"] for r in training_rows)/3600:.3f} 小时，包含教师，按每个 epoch 实际耗时汇总。','',
           '| 数据角色 | 实际原图数 | 用途 |','| --- | ---: | --- |',
           '| Train | 38,992 | 教师两折训练、辅助训练与类别原型 |','| Validation | 3,901 | 辅助最早最佳 checkpoint |',
           '| Fit | 2,926 | 四维主模型与两种八维答案的识错 LR |','| CIFAR 开发留出 | 2,921 | 本轮不用于正式筛选 |',
           f'| CINIC 校准 | {preparation["development_counts"]["calibration"]:,} | 调用与干净接受阈值 |',
           f'| CINIC 筛选 | {preparation["development_counts"]["selection"]:,} | 主 seed 142／242 的 12 组合与消融 |','',
           'CINIC 按类别与近重复完整组对半划分，seed 20261182；Train 三折为 13,000／12,998／12,994，seed 20261181。'
           '教师只看另两折，固定使用 epoch 200。每类最高 ceil(20%) 难度图片原始权重 3，其余 1，类内归一化平均 1；'
           '难度为未见该图片教师的两视图真实类别概率不足均值。标签不变、不重复采样。','',
           '新辅助统一 200 epoch、batch 128、float32、SGD 0.1／0.9／0.0005、Cosine200；GPU crop32 padding4／flip0.5、mean=std=0.5。'
           '加权辅助使用对应原 A seed、初始化、训练顺序及增强随机状态。最早最佳由干净 Validation accuracy 选取。','',
           '风险调用使用第十四轮冻结阈值；原型探查要求主 MSP≥99% 且最大其他类余弦相似度超过预测类原型，校准最多5%探查、总预算最多25%。'
           '两视图顺序统计取较保守阈值，严格超过才调用；域外实际调用率照报。调用时可只更新错误风险，或对两个十类概率等权平均；'
           '最终错误标签始终跟随实际分类答案。','',
           'M=(干净 risk@90＋配对受扰 risk@90)/2，risk@90=接受错误数/ceil(0.9N)。筛选 N=33,710，每方法／seed／视图保留30,339张。'
           '同分使用固定原图ID哈希；接受阈值另从校准干净视图确定，固定阈值覆盖率与精确90%排序风险分别保存。','',
           '| 12组合 | 平均 M % | 新−现行 M pp | 干净风险差 pp | 干净准确率差 pp | 净纠错比例 pp | 筛选 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for name in names:
        p=selection['candidates'][name]
        lines.append(f'| {display(name)} | {number(p["mean_M"],100)} | {number(p["mean_delta_M"],100)} | '
                     f'{number(p["mean_delta_clean_risk"],100)} | {number(p["mean_delta_clean_accuracy"],100)} | '
                     f'{number(p["mean_net_correction_rate"],100)} | {"通过" if p["eligible"] else "未通过"} |')
    lines+=['','筛选门槛为 M 至少下降0.10pp、干净风险增加不超过0.10pp；改答案还须净纠错>0且干净准确率降幅≤0.10pp。'
            '最低 M 的合格配方入选；差≤0.05pp时用小型单图实测打破平局，小型计时不作为正式成本证据。',
            '',f'入选配方：{display(selection["selected"]) if selection["selected"] else "无"}。',
            '','![两组开发筛选差值](assets/screening-differences.png)','',
            '| 方法 | seed 142 干净风险 % | seed 142 受扰风险 % | seed 242 干净风险 % | seed 242 受扰风险 % | 两组平均 M % |',
            '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in screening_points[0]['metrics']:
        if name=='Entropy':
            continue
        if '/' in name and name not in names:
            continue
        values=[p['metrics'][name] for p in screening_points]
        lines.append(f'| {display(name)} | {number(values[0]["clean"]["risk_at_90"],100)} | {number(values[0]["augmented"]["risk_at_90"],100)} | '
                     f'{number(values[1]["clean"]["risk_at_90"],100)} | {number(values[1]["augmented"]["risk_at_90"],100)} | {number(np.mean([v["M"] for v in values]),100)} |')
    entropy=[p['metrics']['Entropy'] for p in screening_points]
    lines+=['','| 附加对照 | seed 142 M % | seed 242 M % | 两组平均 M % |','| --- | ---: | ---: | ---: |',
            f'| Entropy | {number(entropy[0]["M"],100)} | {number(entropy[1]["M"],100)} | {number(np.mean([v["M"] for v in entropy]),100)} |']
    lines+=['','![风险与覆盖率](assets/screening-risk-coverage.png)','',
            '完整逐seed／视图的接受错误整数、纠正／误改、共同错误与互补性、高置信错误固定分母、接受集合迁移、AUROC／AP／AURC、分类与识错校准，见[全部指标表](evidence/all-metrics.csv)。'
            '概率平均是分类概率平均；Margin／Entropy校准使用MSP诊断概率、DOCTOR使用Gini诊断概率，不将排序分数作为学习到的识错概率。','',
            '| 配额／探查消融 | 两组平均 M % | 平均调用率 % | 平均探查率 % |','| --- | ---: | ---: | ---: |']
    for name in screening_points[0]['metrics']:
        if '/' not in name or not any(value in name for value in ('offline-','random-probe')):
            continue
        p=[r['metrics'][name] for r in screening_points]
        lines.append(f'| {display(name)} | {number(np.mean([r["M"] for r in p]),100)} | '
                     f'{number(np.mean([r[v]["gate"]["call_rate"] for r in p for v in ("clean","augmented")]),100)} | '
                     f'{number(np.mean([r[v]["gate"]["probe_call_rate"] for r in p for v in ("clean","augmented")]),100)} |')
    lines+=['','| 12组合 | 两组两视图错→对合计 | 对→错合计 | 净纠错合计 | 高置信主错误最终仍接受合计 |',
            '| --- | ---: | ---: | ---: | ---: |']
    for name in names:
        rows=[p['metrics'][name][v] for p in screening_points for v in ('clean','augmented')]
        lines.append(f'| {display(name)} | {sum(r["correction"]["wrong_to_correct"] for r in rows):,} | '
                     f'{sum(r["correction"]["correct_to_wrong"] for r in rows):,} | {sum(r["correction"]["net_correction"] for r in rows):,} | '
                     f'{sum(r["high_confidence_error"]["accepted_wrong_at_90"] for r in rows):,} |')
    lines+=['','此表合计为2seed×2view的预测次数，分母134,840；不代表134,840个独立原图。'
            '每视图高置信主错误的固定分母、调用／纠正／拒绝与接受整数分别保存在完整指标表。']
    lines+=['','离线各方法精确 floor(25%N)=8,427 次调用；它比较信号价值，不作为实际加速证据。固定随机高置信探查对照保持相同上限与回填规则。','',
            '| 架构 | 参数量 | 32×32 单图 MACs | float32 模型状态 MiB |','| --- | ---: | ---: | ---: |']
    for r in architecture:
        lines.append(f'| {r["architecture"]} | {r["parameters"]:,} | {r["convolution_linear_MACs_per_image"]:,} | {r["float32_state_mib"]:.3f} |')
    lines+=['','MACs统计卷积与线性乘加，不含BatchNorm、激活、池化、原型与LR运算。训练／验证曲线与所选epoch见[训练明细](evidence/training-summary.csv)。'
            '训练accuracy来自每轮增强视图，Validation来自干净视图；二者差距不能单独解释为泛化误差。','',
            '![全部训练轨迹](assets/training-trajectories.png)','']
    if source:
        lines+=['STL train 来源核验：'+('通过' if source['source_gate_pass'] else '未通过')+'。最多4,500个共同九类候选，属于STL同来源的新样本；不能称为新数据域。','',
                '| 共同类别 | 保留独立组 | 来源门槛 |','| --- | ---: | --- |']
        for label,count in source.get('independent_groups_per_class',{}).items():
            lines.append(f'| {label} | {count:,} | {"通过" if count>=400 else "未通过"} |')
        lines+=['',f'实际纳入 {source.get("included",0):,} 张，排除 {source.get("excluded",0):,} 张；与旧291,200全部候选共同建立精确像素／pHash64距离≤4完整连通组后排除。',
                '',f'来源说明：{source.get("reason") or "官方MD5／SHA-256、历史使用及完整组独立复核通过。"}','']
    if final:
        verdict=final['verdict']
        lines+=['| 正式比较／域 | 平均 M 差 pp | 样本 SD pp | seed t95 pp | 层次 bootstrap95 pp | 后三组平均差 pp |',
                '| --- | ---: | ---: | --- | --- | ---: |']
        for domain,values in final['domains'].items():
            for name,row in values['comparisons'].items():
                if name.split(' minus ')[1] not in ('Current','MSP','Selected-always','Main-answer','Original-always'):
                    continue
                r=row['M']
                lines.append(f'| {DOMAINS[domain]}／{name} | {number(r["mean"],100)} | {number(r["sd"],100)} | '
                             f'{interval(r["t95"])} | {interval(r["hierarchical95"])} | {number(r["remaining_mean"],100)} |')
        lines+=['','每域五组区间为df=4双侧t95与10,000次seed＋类别内完整近重复组配对bootstrap；seed20261183。'
                '方法与两视图共享抽样权重；前两组参与开发筛选、后三组另列。区间条件于已选配方，不覆盖整个搜索过程。','',
                '| 新−现行／域 | main seed | 干净风险差 pp | 受扰风险差 pp | M差 pp |','| --- | ---: | ---: | ---: | ---: |']
        for domain,values in final['domains'].items():
            r=values['comparisons']['Selected minus Current']
            for i in range(5):
                lines.append(f'| {DOMAINS[domain]} | {142+100*i} | {number(r["clean"]["per_seed"][i],100)} | '
                             f'{number(r["augmented"]["per_seed"][i],100)} | {number(r["M"]["per_seed"][i],100)} |')
        lines+=['','M差≥0的seed：'+'；'.join(DOMAINS[d]+': '+str(v['comparisons']['Selected minus Current']['degraded_seeds'])
                for d,v in final['domains'].items())+'。','',
                '| 域／纠错与质量保持 | 平均差 pp | seed t95 pp | 层次 bootstrap95 pp |','| --- | ---: | --- | --- |']
        for domain,values in final['domains'].items():
            for label,reference,metric in (('净纠错比例','Main-answer','accuracy_mean'),('干净准确率','Main-answer','accuracy_clean'),
                                           ('相同辅助全调用干净风险','Selected-always','clean')):
                r=values['comparisons']['Selected minus '+reference][metric]
                lines.append(f'| {DOMAINS[domain]}／{label} | {number(r["mean"],100)} | {interval(r["t95"])} | {interval(r["hierarchical95"])} |')
        lines+=['',
                '| 判定 | 结果 |','| --- | --- |',
                f'| 主要质量收益 | {"通过" if verdict["primary_quality_pass"] else "未通过"} |',
                f'| 分类纠错 | {"不适用，保持主分类" if verdict["classification_correction_pass"] is None else "通过" if verdict["classification_correction_pass"] else "未通过"} |',
                f'| 相同辅助／输出全调用质量保持 | {"通过" if verdict["quality_preservation_pass"] else "未通过"} |',
                f'| 正式成本 | {"通过" if cost["cost_pass"] else "未通过"} |','',
                '| 域／batch | 入选 mean ms | 入选 P95 ms | 相对现行 mean 增幅95 % | 相对现行 P95 增幅95 % | 原全量平均节省 % | 节省95 % |',
                '| --- | ---: | ---: | --- | --- | ---: | --- |']
        for domain,values in cost['domains'].items():
            for batch in ('1','128'):
                p=values['methods']['Selected'][batch];r=values['comparisons'][batch]
                lines.append(f'| {DOMAINS[domain]}／{batch} | {p["mean_ms"]:.4f} | {p["mean_seed_p95_ms"]:.4f} | '
                             f'{interval(r["relative_current_mean_increase95"])} | {interval(r["relative_current_p95_increase95"])} | '
                             f'{number(r["relative_original_mean_saving"],100)} | {interval(r["relative_original_mean_saving95"])} |')
        cost_rows=[]
        for domain,values in cost['domains'].items():
            for method,batches in values['methods'].items():
                for batch,point in batches.items():
                    cost_rows.append({'domain':domain,'method':method,'batch':batch,**point})
        write_csv(DOCS/'evidence/all-costs.csv',cost_rows)
        lines+=['','成本使用CINIC／历史STL各1,024个类别分层、组隔离原图。五组各两个先后新进程，每进程五块；CPU已解码输入至CPU最终决定，包含真实条件辅助、概率平均与识错。'
                '未知慢请求保留；只有明确休眠／CUDA故障整块失效按原序重测。P95判据使用各seed内P95的均值之比，汇总池P95、吞吐、实际调用率和共享常驻／峰值显存见完整成本摘要。','',
                '**'+('质量、纠错、质量保持和成本联合达标，建议在本轮已测范围内替换现行方案。' if verdict['joint_quality_pass'] and cost['cost_pass'] else
                       '未达到联合替换标准，保留现行方案；实际收益、退化seed与未达标区间全部保留。')+'**','']
    else:
        lines+=['本轮没有执行新增确认、后三组补训、五组显著性推断或正式成本测量；没有数据支撑替换现行方案。'
                '以上开发结果只适用于固定划分、主seed142／242和CINIC筛选子集。','']
    lines+=['独立核验从原始logits／标签重建特征、阈值、实际门控与答案、接受集合、风险、校准和接受错误迁移恒等式。'
            f'开发审计核对 {screening_audit["score_fields"]:,} 个分数字段，最大公式分数差 {screening_audit["maximum_formula_score_delta"]:.3g}。'
            '教师和辅助恢复冒烟及原失败证据保留；权重、OOF预测／难度／清单、完整成绩、抽样与源码快照留本地。','',
            '[固定计划](plan.md) · [执行与恢复](execution.md) · [审计证据](review.md) · [全部实验](../README.md)','']
    (DOCS/'results.md').write_text('\n'.join(lines),encoding='utf-8')
    (DOCS/'README.md').write_text('# 第十五轮实验索引\n\n'+lines[2]+'\n\n[完整结果](results.md) · [固定计划](plan.md) · [执行与恢复](execution.md) · [审计与来源](review.md)\n\n'
        '本轮保留原辅助、全部候选与失败；开发筛选和新增确认的证据范围分别报告。完整数据、权重与统计数组在本地 `outputs/experiments/round15/`。\n',encoding='utf-8')
    (DOCS/'review.md').write_text('# 第十五轮独立复核\n\n报告只采用完成且绑定实际产物的独立审计。\n\n'+
        '\n'.join(f'- [{name}](evidence/{name}-audit.json)' for name in ('training-screening','fit-screening','screening','replay-screening'))+
        ('\n'+ '\n'.join(f'- [{name}](evidence/{name}-audit.json)' for name in ('training-final','fit-final','confirmation','statistics','cost','real-replay')) if final else '')+
        '\n\n开发报告与显著性结论分开；来源不合格时不进行新样本评分。少量真实输入重载重放、核心测试及源码摘要见本地audits／history。\n\n[全部结果](results.md) · [恢复映射](recovery-map.json)\n',encoding='utf-8')
    write_json(DOCS/'evidence-manifest.json',{'schema':'round15-small-evidence-bindings-v1','copied_files':evidence,
                                            'terminal':terminal,'selected':selection['selected'],'generated_at':now()})
    registry=register(base,suffix,terminal)
    execution=paths['execution'];execution.mkdir(exist_ok=True)
    write_json(execution/'status.json',{'status':terminal,'finished':now(),'report':'docs/experiments/round15/results.md'})
    local_inventory=inventory(base,base/f'analysis/archive-{suffix}')
    receipt={'kind':'round15-delivery-receipt-v1','terminal':terminal,'selected':selection['selected'],
             'registry':registry,'file_inventory_count':local_inventory['file_count'],'bytes':local_inventory['bytes'],
             'formal_training_count':len(training_rows),'epochs':sum(r['epochs'] for r in training_rows),
             'round14_originals_unchanged':read_json(execution/'round14-protected-sha256.json'),
             'report_sha256':digest(DOCS/'results.md'),'small_evidence_bytes_verified':True,'created_at':now()}
    write_json(base/f'audits/delivery-{suffix}/receipt.json',receipt)
    print({'terminal':terminal,'selected':selection['selected'],'training_count':len(training_rows),'registered':registry},flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=BASE)
    parser.add_argument('--suffix',default='20261124')
    parser.add_argument('--terminal',choices=('screening_stopped','source_stopped','completed'),required=True)
    args=parser.parse_args()
    report(args.base.resolve(),args.suffix,args.terminal)
