"""Independently audit saved main-study logits, bin counts and reported aggregates."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score


ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/experiments/round27/evidence'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as handle:return list(csv.DictReader(handle))


def run(directory):
    summary=read(directory/'summary.json');protocol=read(directory/'protocol.json')
    rows=csv_rows(directory/'metrics.csv');bins=csv_rows(directory/'ece-bins.csv')
    if len(rows)!=750 or len(bins)!=11250:raise ValueError('Audit requires all 750 metric and 11,250 bin rows.')
    assert digest(directory/'protocol.json')==summary['protocol_sha256']
    assert len(summary['prediction_sha256'])==625
    gate_checks=read(directory/'gate-audit.json')
    assert len(gate_checks)==10 and all(r['max_gate_abs_diff']<=1e-12 and r['gate_used']=='frozen' for r in gate_checks)
    for name,expected in summary['prediction_sha256'].items():assert digest(directory/name)==expected,name
    for name,item in protocol['checkpoint_sha256'].items():assert digest(ROOT/item['path'])==item['sha256'],name
    for name,expected in protocol['data_sha256'].items():assert digest(ROOT/name)==expected,name
    for name,expected in protocol['frozen_evidence_sha256'].items():assert digest(EVIDENCE/name)==expected,name
    measured={(int(r['seed']),r['domain'],r['method']):r for r in rows}
    measured_bins={(int(r['seed']),r['domain'],r['method'],int(r['bin'])):r for r in bins}
    assert len(measured)==750 and len(measured_bins)==11250
    originals={}
    for name in ('phase2-metrics.csv','phase2-blind-metrics.csv'):
        for r in csv_rows(EVIDENCE/name):originals[(int(r['seed']),r['domain'],r['method'])]=r
    original_differences=csv_rows(directory/'original-differences.csv')
    assert len(original_differences)==750*7
    for difference in original_differences:
        key=(int(difference['seed']),difference['domain'],difference['method']);metric=difference['metric']
        assert abs(float(measured[key][metric])-float(originals[key][metric])-float(difference['difference']))<1e-15
    actual_count_differences=[]
    for key,row in measured.items():
        for count in ('total_errors','hc95_errors','hc95_predictions','hc99_errors','hc99_predictions'):
            if int(row[count])!=int(originals[key][count]):
                actual_count_differences.append({'seed':key[0],'domain':key[1],'method':key[2],'count':count,
                    'original':int(originals[key][count]),'replay':int(row[count])})
    assert actual_count_differences==summary['count_differences']
    frozen=read(EVIDENCE/'phase2-summary.json')
    max_diff=0.;probability_invariance=0;independent_rows=0
    for seed in summary['seeds']:
        for domain in summary['domains']:
            loaded={}
            for role in ('main','aux_a','aux_b','sure','apr'):
                with np.load(directory/'predictions'/f'seed-{seed}'/f'{role}-{domain}.npz',allow_pickle=False) as z:
                    loaded[role]={'p':softmax(z['logits'].astype(np.float64),axis=1),'norms':z['norms']}
                    ids=z['ids'];targets=z['targets']
            methods={'r16_msp':(loaded['main']['p'],1-loaded['main']['p'].max(1)),
                     'r16_ensemble':(np.stack([loaded[r]['p'] for r in ('main','aux_a','aux_b')]).mean(0),None)}
            methods['r16_ensemble']=(methods['r16_ensemble'][0],1-methods['r16_ensemble'][0].max(1))
            for role,prefix,msp in (('sure','r16_sure','r16_sure'),('apr','sure_apr','sure_apr_msp')):
                p=loaded[role]['p'];confidence=p.max(1);gate=frozen['calibration'][f'{prefix}_seed_{seed}']['gates']['sirc_norm']
                risk=np.maximum(1-confidence,1e-12)*(1+np.exp(np.clip(-gate['a']*(loaded[role]['norms']-gate['b']),-30,30)))
                methods[msp]=(p,1-confidence);methods[f'{prefix}_sirc_norm']=(p,risk)
            keys=np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
            for method,(p,risk) in methods.items():
                row=measured[(seed,domain,method)];confidence=p.max(1);errors=p.argmax(1)!=targets
                # Evaluate the declared multiplication boundary directly, independently of bincount.
                assigned=np.array([min(int(float(c)*15),14) for c in confidence],dtype=np.int64)
                ece=0.
                for b in range(15):
                    mask=assigned==b;n=int(mask.sum());correct=int((~errors[mask]).sum());conf=float(confidence[mask].sum())
                    contribution=abs(correct-conf)/10000;ece+=contribution
                    record=measured_bins[(seed,domain,method,b)]
                    assert int(record['count'])==n and int(record['correct'])==correct
                    assert abs(float(record['confidence_sum'])-conf)<1e-9
                    assert abs(float(record['ece_contribution'])-contribution)<1e-12
                order=np.lexsort((keys,risk));cumulative=np.cumsum(errors[order],dtype=np.int64)
                expected={'accuracy':float((~errors).mean()),'ece_15_bins':ece,
                          'error_auroc':float(roc_auc_score(errors,risk)),
                          'aurc':float((cumulative/np.arange(1,10001)).mean()),
                          'nll':float(-np.log(np.clip(p[np.arange(10000),targets],1e-15,1)).mean()),
                          'class_brier':float(np.square(p-np.eye(10)[targets]).sum(1).mean())}
                for cov in (80,90,95):
                    keep=math.ceil(cov/100*10000)
                    expected[f'risk_at_{cov}']=int(cumulative[keep-1])/keep
                    assert int(row[f'accepted_at_{cov}'])==keep
                    assert int(row[f'accepted_errors_at_{cov}'])==int(cumulative[keep-1])
                for key,value in expected.items():
                    delta=abs(value-float(row[key]));max_diff=max(max_diff,delta)
                    assert delta<1e-12,(seed,domain,method,key,delta)
                independent_rows+=1
            for a,b in (('r16_sure','r16_sure_sirc_norm'),('sure_apr_msp','sure_apr_sirc_norm')):
                for key in ('accuracy','ece_15_bins','nll','class_brier'):
                    assert measured[(seed,domain,a)][key]==measured[(seed,domain,b)][key]
                probability_invariance+=1
    seed_rows=csv_rows(directory/'per-seed.csv')
    for scope,methods in summary['aggregates'].items():
        domain_filter=['cifar-clean'] if scope=='clean' else ['gaussian_noise-3'] if scope=='gaussian_noise_3' else [d for d in summary['domains'] if d!='cifar-clean' and ((d.split('-')[0] in ('shot_noise','defocus_blur','frost','elastic_transform'))==(scope=='confirmatory_replay_12'))]
        for method,metrics in methods.items():
            for metric,values in metrics.items():
                per_seed=[]
                for seed in summary['seeds']:
                    v=mean(float(r[metric]) for r in rows if int(r['seed'])==seed and r['method']==method and r['domain'] in domain_filter)
                    reported=next(r for r in seed_rows if r['scope']==scope and r['method']==method and int(r['seed'])==seed)
                    assert abs(v-float(reported[metric]))<1e-12;per_seed.append(v)
                assert abs(mean(per_seed)-values['mean'])<1e-12
                assert abs(stdev(per_seed)-values['sample_sd'])<1e-12
    threshold_cases=[]
    for difference in summary['count_differences']:
        seed=difference['seed'];domain=difference['domain'];method=difference['method'];count=difference['count']
        if domain not in ('cifar-clean',*tuple(f'{c}-{s}' for c in ('gaussian_noise','motion_blur','fog','jpeg_compression') for s in (1,3,5))):
            raise ValueError('A count difference without original per-image probabilities requires further review.')
        stem={'r16_msp':'MSP','r16_ensemble':'Deep Ensemble','r16_sure':'SURE'}.get(method)
        if stem is None:raise ValueError('A count difference for a method without original probability cache requires review.')
        old_path=ROOT/f'outputs/experiments/round16/runs/comparison-20261126/evaluation/{domain}/group-{(seed-42)//100}/{stem}-decisions.npz'
        with np.load(old_path,allow_pickle=False) as z:old=z['class_probabilities'][0];ids=z['ids'];targets=z['targets']
        roles=('main','aux_a','aux_b') if method=='r16_ensemble' else ('sure',) if method=='r16_sure' else ('main',)
        member=[]
        for role in roles:
            with np.load(directory/'predictions'/f'seed-{seed}'/f'{role}-{domain}.npz',allow_pickle=False) as z:member.append(softmax(z['logits'].astype(np.float64),axis=1))
        current=np.mean(member,axis=0)
        if count not in ('hc99_predictions','hc95_predictions','hc99_errors','hc95_errors'):
            raise ValueError('Classification count changes require further investigation.')
        threshold=int(count[2:4])/100
        old_mask=old.max(1)>=threshold;new_mask=current.max(1)>=threshold
        if count.endswith('errors'):
            old_mask &= old.argmax(1)!=targets;new_mask &= current.argmax(1)!=targets
        changed=np.flatnonzero(old_mask!=new_mask)
        assert len(changed)>0 and old_mask.sum()==difference['original'] and new_mask.sum()==difference['replay']
        assert np.array_equal(old.argmax(1),current.argmax(1))
        for index in changed:
            assert abs(old[index].max()-threshold)<1e-6 and abs(current[index].max()-threshold)<1e-6
            threshold_cases.append({**difference,'image_id':int(ids[index]),'target':int(targets[index]),
                'prediction':int(current[index].argmax()),'old_msp':float(old[index].max()),
                'replay_msp':float(current[index].max()),'threshold':threshold,
                'original_probability_file':old_path.relative_to(ROOT).as_posix(),
                'original_probability_sha256':digest(old_path),'classification_unchanged':True})
    audit={'kind':'round27-main-remeasurement-independent-artifact-audit-v1','pass':True,
           'prediction_files_verified':625,'checkpoint_files_verified':25,'data_files_verified':len(protocol['data_sha256']),
           'independent_metric_rows':independent_rows,'independent_ece_bin_rows':len(bins),
           'max_saved_metric_abs_diff':max_diff,'sirc_probability_invariance_pairs':probability_invariance,
           'frozen_gate_replay_checks':len(gate_checks),'max_gate_replay_abs_diff':max(r['max_gate_abs_diff'] for r in gate_checks),
           'original_replay_comparison':{'within_declared_tolerance':summary['pass'],
                'floating_metric_differences_independently_verified':len(original_differences),
                'floating_metrics_within_tolerance':not summary['outside_tolerance'],
                'all_original_counts_equal':not actual_count_differences,
                'max_abs_diff_by_metric':summary['max_abs_diff_by_metric'],'outside_tolerance':summary['outside_tolerance'],
                'count_differences':summary['count_differences']},
           'threshold_crossing_cases':threshold_cases,
           'all_count_differences_explained_by_threshold_crossing':bool(threshold_cases) if summary['count_differences'] else True,
           'artifact_sha256':{name:digest(directory/name) for name in ('protocol.json','summary.json','metrics.csv','ece-bins.csv','per-seed.csv','original-differences.csv','gate-audit.json')},
           'new_blind_evaluation':False,'training_rerun':False}
    (directory/'independent-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();run(args.directory.resolve())


if __name__=='__main__':main()
