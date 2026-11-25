"""Verified small evidence exports and append-only round15 repository registration."""

from pathlib import Path

import numpy as np
import torch

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round14_data import read_json
from .round15_execution import ROOT, BASE, DOCS, now, completed
from .round15_training import build


NAMES = {'original':'普通辅助 ResNet-18', 'light':'轻量辅助 ResNet-20', 'weighted':'困难样本加权 ResNet-18',
         'risk':'现行风险调用', 'probe':'高置信原型探查', 'main':'保持主分类', 'average':'按需概率平均',
         'all':'始终调用', 'offline-risk':'离线风险配额', 'offline-probe':'离线原型探查配额',
         'offline-random-probe':'离线随机探查配额', 'random-probe':'随机高置信探查',
         'Current':'现行按需辅助 A', 'Original-always':'原全量辅助 A', 'Original-B-always':'原全量辅助 B',
         'Current-B':'现行按需辅助 B', 'R0':'单模型识错', 'DOCTOR':'DOCTOR-α',
         'Deep Ensemble':'原三成员 Deep Ensemble', 'Selected':'入选方案', 'Selected-always':'入选辅助始终调用',
         'Main-answer':'主模型原答案'}


def display(name):
    return '／'.join(NAMES.get(part,part) for part in name.split('/'))


def copy_evidence(source,target,records):
    target.parent.mkdir(parents=True,exist_ok=True)
    checksum=digest(source)
    if target.exists() and digest(target)!=checksum:
        raise ValueError('A previously delivered evidence copy changed; archive the superseded report before regeneration.')
    if not target.exists():
        target.write_bytes(source.read_bytes())
    if target.stat().st_size!=source.stat().st_size or digest(target)!=checksum:
        raise ValueError('Small evidence export does not reproduce its audited original bytes.')
    records[target.relative_to(DOCS).as_posix()]={'source':source.relative_to(ROOT).as_posix(),
                                              'bytes':source.stat().st_size,'sha256':checksum}


def complexity():
    rows=[]
    threads=torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        for architecture in ('ResNet-18','CIFAR-ResNet-20'):
            model=build(architecture).eval()
            macs=[0]
            def count(module,inputs,output):
                if isinstance(module,torch.nn.Conv2d):
                    macs[0]+=output.numel()*(module.in_channels//module.groups)*np.prod(module.kernel_size)
                elif isinstance(module,torch.nn.Linear):
                    macs[0]+=output.numel()*module.in_features
            handles=[m.register_forward_hook(count) for m in model.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
            with torch.inference_mode():
                answer=model(torch.zeros(1,3,32,32))
            for handle in handles:
                handle.remove()
            if answer.shape!=(1,10):
                raise ValueError('Complexity measurement used a different image size or number of classes.')
            rows.append({'architecture':architecture,'parameters':sum(p.numel() for p in model.parameters()),
                         'convolution_linear_MACs_per_image':int(macs[0]),
                         'float32_state_mib':sum(t.numel()*t.element_size() for t in model.state_dict().values())/2**20,
                         'input_shape':[1,3,32,32], 'MAC_scope':'conv and linear multiply-adds; excludes BN, activation, pooling, LR and prototype reductions'})
    finally:
        torch.set_num_threads(threads)
    return rows


def inventory(base,output):
    """Record all durable local files, excluding only the inventory's own products."""
    output.mkdir(parents=True,exist_ok=True)
    previous=read_json(output/'inventory.json') if (output/'inventory.json').exists() else None
    previous_by_path={r['path']:r for r in previous['files']} if previous else {}
    items=[]
    for path in sorted(base.rglob('*')):
        if not path.is_file() or path.resolve().is_relative_to(output.resolve()) or '__pycache__' in path.parts:
            continue
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError('Round15 inventory cannot follow an external archive target.')
        stat=path.stat()
        relative=path.relative_to(ROOT).as_posix()
        old=previous_by_path.get(relative)
        checksum=old['sha256'] if old and old['bytes']==stat.st_size and old['mtime_ns']==stat.st_mtime_ns else digest(path)
        category=path.relative_to(base).parts[0]
        items.append({'path':relative,'bytes':stat.st_size,'sha256':checksum,'mtime_ns':stat.st_mtime_ns,'category':category})
    result={'schema':'round15-complete-local-file-inventory-v1','created_at':now(),'workspace':str(ROOT),
            'files':items,'file_count':len(items),'bytes':sum(r['bytes'] for r in items),
            'moves_performed':0,'deletions_performed':0,'history_retained':True}
    write_json(output/'inventory.json',result)
    return result


def register(base,suffix,terminal):
    registry_path=ROOT/'docs/experiments/runs.json'
    registry=read_json(registry_path)
    archive=base/f'audits/delivery-{suffix}'
    archive.mkdir(parents=True,exist_ok=True)
    before=archive/'registry-before.json'
    if not before.exists():
        before.write_bytes(registry_path.read_bytes())
    original=read_json(before)
    if registry['runs'][:len(original['runs'])]!=original['runs'] or registry.get('relocations')!=original.get('relocations'):
        raise ValueError('Prior experiment rows and recovery mappings must remain unchanged.')
    known={r.get('current_path',r['path']) for r in registry['runs']}
    additions=[]
    for summary_path in sorted(base.rglob('summary.json')):
        if any(part in ('source','binary','preflight-temp','__pycache__') for part in summary_path.relative_to(base).parts):
            continue
        directory=summary_path.parent
        if not (directory/'manifest.json').exists():
            continue
        summary=completed(directory)
        relative=directory.relative_to(ROOT).as_posix()
        if relative in known:
            continue
        category=directory.relative_to(base).parts[0]
        role=summary.get('kind','round15-stage')
        additions.append({'name':'round15-'+directory.relative_to(base).as_posix().replace('/','-'),
                          'path':relative,'phase':'第十五轮辅助差异化与按需纠错','role':role,
                          'usage':'历史保留' if category=='history' else '报告采用',
                          'completion':'已完成，来源门槛未通过' if summary.get('source_gate_pass') is False else
                                       '已完成，筛选门槛未通过' if summary.get('kind')=='round15-two-group-screening-v1' and not summary.get('selected') else '已完成',
                          'entry':summary_path.relative_to(ROOT).as_posix(),'report':'docs/experiments/round15/results.md',
                          'artifact_integrity':f"manifest SHA-256 {digest(directory/'manifest.json')}；逐项摘要核验通过",
                          'last_event':'completed','notes':f'实际终态：{terminal}；大型产物留本地。',
                          'experiment_id':'round15','logical_path':relative,'pre_migration_path':relative,
                          'current_path':relative,'current_entry':summary_path.relative_to(ROOT).as_posix(),
                          'current_report':'docs/experiments/round15/results.md','migration_status':'native'})
    registry['runs'].extend(additions)
    if additions:
        registry['updated_at']=now()
        write_json(registry_path,registry)
    if registry['runs'][:len(original['runs'])]!=original['runs']:
        raise ValueError('Registration altered a prior experiment row.')
    mapping={'schema':'round15-native-recovery-map-v1','created_at':now(),'workspace':str(ROOT),
             'moves':[], 'native_runs':[{'path':r['current_path'],'entry':r['current_entry'],'completion':r['completion']}
                                      for r in registry['runs'] if r.get('experiment_id')=='round15'],
             'resume_entry':'python -X utf8 -u -m scripts.run_pipeline_round15 all --suffix '+suffix,
             'completed_stages_are_verified_and_reused':True,'technical_failures_retained':True}
    write_json(DOCS/'recovery-map.json',mapping)
    return {'prior_rows_preserved':len(original['runs']),'added_rows':len(additions),
            'current_rows':len(registry['runs']),'prior_relocations_preserved':len(original.get('relocations',[]))}
