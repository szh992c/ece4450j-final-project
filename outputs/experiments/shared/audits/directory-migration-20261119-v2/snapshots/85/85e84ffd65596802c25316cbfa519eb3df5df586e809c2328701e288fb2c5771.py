"""Summarize every round-ten family and plot verified training/holdout evidence."""

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


VIEWS=('clean','augmented')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def summarize(run,output,audit):
    run,output,audit=Path(run).resolve(),Path(output).resolve(),Path(audit).resolve()
    summary=verify_run(run)
    checked=verify_run(audit)
    if (checked['source_manifest_sha256']!=file_sha256(run/'manifest.json') or
        checked['source_summary_sha256']!=file_sha256(run/'summary.json')):
        raise ValueError('Analysis requires an independently audited matching run.')
    output.mkdir(parents=True,exist_ok=False)
    trajectory=Trajectory(output)
    font=Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    rows=[]
    gap_rows=[]
    for folder in sorted((run/'fit').glob('fold-*')):
        fold=int(folder.name.split('-')[1])
        points=read_json(folder/'metrics.json')
        training=read_json(folder/'train-metrics.json')
        for family,metrics in points.items():
            for index,point in enumerate(metrics):
                rows.append({'fold':fold,'family':family,'seed':(42,142,242)[index],
                    'clean_risk90':point['clean']['at_90']['risk'],'augmented_risk90':point['augmented']['at_90']['risk'],
                    'M':point['M'],'clean_errors90':point['clean']['at_90']['accepted_errors'],
                    'augmented_errors90':point['augmented']['at_90']['accepted_errors']})
                if family in training:
                    gap_rows.append({'fold':fold,'family':family,'seed':(42,142,242)[index],
                        'train_M':training[family][index]['M'],'held_M':point['M'],
                        'gap_pp':100*(point['M']-training[family][index]['M'])})
    write_csv(output/'fold-summary.csv',rows)
    write_csv(output/'generalization-gaps.csv',gap_rows)
    names=['B0','B1','B2','B3']
    by_name={name:[r for r in rows if r['family']==name] for name in names}
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    x=np.arange(4)
    for index,(key,label,color) in enumerate((('clean_risk90','干净','#0072B2'),('augmented_risk90','固定受扰','#D99000'))):
        values=[np.mean([r[key] for r in by_name[name]])*100 if len({r['fold'] for r in by_name[name]})==5 else np.nan for name in names]
        axes[0].bar(x+(index-.5)*.34,values,width=.34,label=label,color=color)
    labels=[f'{name}\n{len({r["fold"] for r in by_name[name]})}/5折' for name in names]
    axes[0].set(xticks=x,xticklabels=labels,ylabel='保留90%后的错误率（%）',title='完整五折比较：缺失折不作汇总柱形')
    axes[0].text(2,.4,'仅3折\n不汇总比较',ha='center',va='bottom')
    axes[0].text(3,.4,'无合格\n外层结果',ha='center',va='bottom')
    axes[0].legend()
    for family,color in (('B0','#0072B2'),('B1','#009E73'),('B2','#CC79A7'),('B3','#6F55A5')):
        values=[r['gap_pp'] for r in gap_rows if r['family']==family]
        if values:axes[1].scatter([names.index(family)]*len(values),values,label=family,color=color,alpha=.7)
    axes[1].axhline(0,color='#999999',linewidth=.8)
    axes[1].set(xticks=x,xticklabels=labels,ylabel='留出M−训练M（百分点）',title='泛化差距：正值表示留出风险更高')
    fig.savefig(output/'quality-and-gaps.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(15,6.5),layout='constrained',sharey=True)
    selections=[]
    for fold in range(5):
        for index,family in enumerate(('B2','B3')):
            selection=read_json(run/'fit'/f'fold-{fold}'/f'{family}-selection.json')
            curve=selection['curves']
            epochs=[r['epoch'] for r in curve]
            train=[np.mean([r['seeds'][str(seed)]['train']['M'] for seed in (42,142,242)])*100 for r in curve]
            held=[r['mean']['M']*100 for r in curve]
            axis=axes[index,fold]
            axis.plot(epochs,train,label='训练',color='#0072B2')
            axis.plot(epochs,held,label='内层留出',color='#D99000')
            chosen=selection['selected']
            if chosen:axis.axvline(chosen['epoch'],color='#009E73',linewidth=.8)
            axis.set(title=f'{family} 折{fold}，'+('无合格轮' if chosen is None else f'选{chosen["epoch"]}轮'),xlabel='训练轮数')
            selections.append({'fold':fold,'family':family,'selected':chosen,'stop_epoch':selection['stopped_epoch'],
                               'stop_reason':selection['stop_reason']})
    axes[0,0].legend()
    axes[0,0].set_ylabel('M（%）')
    axes[1,0].set_ylabel('M（%）')
    fig.savefig(output/'inner-learning-curves.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    write_json(output/'selections.json',selections)
    result={'source':str(run),'audit':str(audit),'source_manifest_sha256':file_sha256(run/'manifest.json'),
        'source_summary_sha256':file_sha256(run/'summary.json'),'audit_summary_sha256':file_sha256(audit/'summary.json'),
        'stop_stage':summary['stop_stage'],'fit_family_means':{name:{
            'completed_folds':len({r['fold'] for r in values}),
            'clean_risk90':float(np.mean([r['clean_risk90'] for r in values])) if values else None,
            'augmented_risk90':float(np.mean([r['augmented_risk90'] for r in values])) if values else None,
            'M':float(np.mean([r['M'] for r in values])) if values else None,
            'not_complete_five_fold_estimate':len({r['fold'] for r in values})!=5}
            for name,values in by_name.items()}, 'figures':2,'new_inference':False}
    write_json(output/'analysis.json',result)
    finalize(output,{'kind':'cross-layer-round10-analysis-v1',**result},trajectory)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    summarize(args.run,args.output,args.audit)


if __name__=='__main__':main()
