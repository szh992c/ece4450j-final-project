"""Replay frozen main-study checkpoints and independently remeasure reliability metrics.

This is a post-hoc reproducibility audit of already exposed test conditions.
It does not train, select checkpoints, fit gates or create a new blind test.
"""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torchvision.datasets import CIFAR10

from scripts.audit_round27 import _forward_logits_and_pooled
from scripts.eval_blind_round27 import BLIND_DOMAINS, DEFAULT_BLIND_DIR, verify_and_load_blind_domains
from src.b3_metrics import b3_answer_metrics
from src.cinic_confirmation import digest
from src.models import build_classifier
from src.round14_data import array_digest, read_json, verify_split
from src.round14_execution import gpu_settings, inference_precision
from src.round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from src.round16_evaluation import CORRUPTION_DOMAINS, domain_rows
from src.round27_sirc_eval import ROUND16_TRAINING
from src.round27_training import build_variant_model
from src.sure_training import build_sure


SEEDS = (142, 242, 342, 442, 542)
METHODS = ('r16_msp', 'r16_ensemble', 'r16_sure', 'r16_sure_sirc_norm',
           'sure_apr_msp', 'sure_apr_sirc_norm')
METRICS = ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95')
EVIDENCE = ROOT / 'docs/experiments/round27/evidence'
DEFAULT_OUTPUT = ROOT / 'outputs/experiments/round27/runs/main-remeasurement-20261213'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def probabilities(logits):
    z = np.asarray(logits, np.float64)
    exp = np.exp(z-z.max(axis=-1, keepdims=True))
    return exp/exp.sum(axis=-1, keepdims=True)


def independent_metrics(ids, targets, probs, scores):
    """Independent count/bin accumulation; ECE is full-population top-label ECE15."""
    n = len(targets)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == targets
    errors = ~correct
    bins = np.minimum(np.floor(confidence*15).astype(np.int64), 14)
    counts = np.bincount(bins, minlength=15)
    correct_counts = np.bincount(bins, weights=correct.astype(np.int64), minlength=15)
    confidence_sums = np.bincount(bins, weights=confidence, minlength=15)
    ece = float(np.abs(correct_counts-confidence_sums).sum()/n)
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    order = np.lexsort((keys, scores))
    cumulative_errors = np.cumsum(errors[order], dtype=np.int64)
    result = {'samples': n, 'correct': int(correct.sum()), 'total_errors': int(errors.sum()),
              'accuracy': float(correct.mean()), 'ece_15_bins': ece,
              'error_auroc': float(roc_auc_score(errors, scores)),
              'aurc': float((cumulative_errors/np.arange(1,n+1)).mean()),
              'nll': float(-np.log(np.clip(probs[np.arange(n),targets],1e-15,1)).mean()),
              'class_brier': float((np.square(probs).sum(axis=1)-2*probs[np.arange(n),targets]+1).mean())}
    for coverage in (.8,.9,.95):
        suffix = int(round(100*coverage)); accepted = math.ceil(coverage*n)
        result[f'accepted_at_{suffix}'] = accepted
        result[f'accepted_errors_at_{suffix}'] = int(cumulative_errors[accepted-1])
        result[f'risk_at_{suffix}'] = int(cumulative_errors[accepted-1])/accepted
    for suffix in (95,99):
        high = confidence >= suffix/100
        result[f'hc{suffix}_errors'] = int((high & errors).sum())
        result[f'hc{suffix}_predictions'] = int(high.sum())
    bin_rows = [{'bin':b,'lower':b/15,'upper':(b+1)/15,'count':int(counts[b]),
                 'correct':int(correct_counts[b]),'confidence_sum':float(confidence_sums[b]),
                 'accuracy':float(correct_counts[b]/counts[b]) if counts[b] else None,
                 'mean_confidence':float(confidence_sums[b]/counts[b]) if counts[b] else None,
                 'ece_contribution':float(abs(correct_counts[b]-confidence_sums[b])/n)} for b in range(15)]
    # Cross-check against the established production metric path.
    production,_ = b3_answer_metrics(ids, targets, np.stack((probs,probs)), np.stack((scores,scores)))
    for metric in METRICS:
        if abs(result[metric]-production['clean'][metric]) > 1e-12:
            raise ValueError(f'Independent metric differs from production: {metric}')
    return result, bin_rows


def checkpoint_specs(seed):
    group = (seed-42)//100
    apr = next(p for p in (
        ROOT/f'outputs/experiments/round27/runs/phase1-20261205/sure_apr-seed-{seed}/best.pt',
        ROOT/f'outputs/experiments/round27/runs/phase2-20261206/sure_apr-seed-{seed}/best.pt') if p.exists())
    return [
        ('main', TRAINING/f'group-{group}/main-{seed}/best.pt', build_classifier, f'r16_main_seed_{seed}'),
        ('aux_a', TRAINING/f'group-{group}/aux-A-{seed+1}/best.pt', build_classifier, f'r16_aux_a_seed_{seed}'),
        ('aux_b', TRAINING/f'group-{group}/aux-B-{seed+2}/best.pt', build_classifier, f'r16_aux_b_seed_{seed}'),
        ('sure', ROUND16_TRAINING/f'seed-{seed}/best.pt', build_sure, f'r16_sure_seed_{seed}'),
        ('apr', apr, lambda:build_variant_model('sure_apr'), f'sure_apr_seed_{seed}')]


def prepare(output):
    hist = read_json(EVIDENCE/'phase2-summary.json'); blind = read_json(EVIDENCE/'phase2-blind-summary.json')
    for fname,key in (('phase2-metrics.csv','evaluation_audit'),('phase2-summary.json','evaluation_audit')):
        audit=read_json(EVIDENCE/'phase2-audit.json')[key]
        saved='eval_metrics_sha256' if fname.endswith('.csv') else 'eval_summary_sha256'
        assert digest(EVIDENCE/fname)==audit[saved]
    blind_audit=read_json(EVIDENCE/'phase2-blind-audit.json')
    assert blind_audit['pass']
    for name,key in (('phase2-blind-metrics.csv','eval_metrics_sha256'),('phase2-blind-summary.json','eval_summary_sha256')):
        assert digest(EVIDENCE/name)==blind_audit[key]
    assert tuple(hist['seeds'])==tuple(blind['seeds'])==SEEDS
    split=verify_split(read_json(SOURCES/'split-manifest.json'))
    assert len(split['train'])==38992 and len(split['validation'])==3901
    manifest=read_json(SOURCES/'manifest.json')
    source_hashes={}
    for name in ('cifar-origins.npz','cifar-pixels.npy','split-manifest.json'):
        assert digest(SOURCES/name)==manifest[name]
        source_hashes[(SOURCES/name).relative_to(ROOT).as_posix()]=manifest[name]
    clean,ids,targets,groups=domain_rows('cifar-clean')
    official=CIFAR10(ROOT/'data',train=False,download=False)
    assert np.array_equal(clean,official.data) and np.array_equal(targets,official.targets)
    assert len(ids)==10000 and len(np.unique(ids))==10000 and np.all(np.bincount(targets)==1000)
    domains={'cifar-clean':np.ascontiguousarray(clean.transpose(0,3,1,2))}
    historical_dir=ROOT/'data/cifar10-c'; metadata=read_json(historical_dir/'source.json')
    for name,item in metadata['extracted'].items():
        assert digest(historical_dir/name)==item['sha256']
        source_hashes[(historical_dir/name).relative_to(ROOT).as_posix()]=item['sha256']
    for dom in CORRUPTION_DOMAINS:
        pixels,di,dt,dg=domain_rows(dom)
        assert np.array_equal(di,ids) and np.array_equal(dt,targets) and np.array_equal(dg,groups)
        domains[dom]=np.ascontiguousarray(pixels.transpose(0,3,1,2))
    blind_domains,blind_hashes=verify_and_load_blind_domains(DEFAULT_BLIND_DIR,targets)
    assert blind_hashes==blind['blind_file_sha256']
    domains.update(blind_domains)
    for name,value in blind_hashes.items():
        source_hashes[(DEFAULT_BLIND_DIR/name).relative_to(ROOT).as_posix()]=value
    training=CIFAR10(ROOT/'data',train=True,download=False)
    val=np.ascontiguousarray(training.data[np.asarray(split['validation'])].transpose(0,3,1,2))
    checkpoints={}
    for s in SEEDS:
        for role,path,_,key in checkpoint_specs(s):
            actual=digest(path); assert actual==blind['checkpoint_sha256'][key]
            summary=read_json(path.parent/'summary.json'); assert summary['test_data_used'] is False
            if role in ('sure','apr'):
                prefix='r16_sure' if role=='sure' else 'sure_apr'
                assert actual==hist['calibration'][f'{prefix}_seed_{s}']['checkpoint_sha256']
                assert hist['calibration'][f'{prefix}_seed_{s}']['gates']['sirc_norm']==blind['calibration'][f'{prefix}_seed_{s}']['gates']['sirc_norm']
            checkpoints[key]={'path':path.relative_to(ROOT).as_posix(),'sha256':actual}
    frozen={p.name:digest(p) for p in (EVIDENCE/'phase2-metrics.csv',EVIDENCE/'phase2-summary.json',
            EVIDENCE/'phase2-blind-metrics.csv',EVIDENCE/'phase2-blind-summary.json')}
    protocol={'kind':'round27-frozen-main-remeasurement-v1','date':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'seeds':list(SEEDS),'domains':list(domains),'methods':list(METHODS),'samples_per_domain':10000,
        'training_samples':38992,'validation_samples':3901,'retraining':False,'new_blind_test':False,
        'gate_refitting':False,'checkpoint_reselection':False,'inference_precision':inference_precision(),
        'batch_size':256,'checkpoint_sha256':checkpoints,'data_sha256':source_hashes,'frozen_evidence_sha256':frozen,
        'aligned_ids_sha256':array_digest(ids),'targets_sha256':array_digest(targets),'groups_sha256':array_digest(groups),
        'ece_definition':'Full-population top-label ECE15: sum_b |correct_count_b - confidence_sum_b| / N; min(floor(MSP*15),14).',
        'aggregation':'Compute each seed/condition separately, then equal-weight condition and seed means. Do not pool predictions before computing ECE.',
        'risk_definition':'Ascending method risk, then round10-v1 ID SHA256; ceil(coverage*N) accepted.',
        'sirc_probability_invariant':'SIRC changes ranking scores only; ECE, accuracy, NLL and Brier use unchanged classifier probabilities.',
        'source_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in (Path(__file__).resolve(),ROOT/'scripts/audit_round27.py',ROOT/'src/b3_metrics.py',ROOT/'src/rm_evaluation.py')}}
    if (output/'protocol.json').exists():
        previous=read_json(output/'protocol.json')
        for key in ('checkpoint_sha256','data_sha256','frozen_evidence_sha256','source_sha256'):
            assert previous[key]==protocol[key],f'Resume binding differs: {key}'
    else:write_json(output/'protocol.json',protocol)
    return hist,domains,ids,targets,groups,val


def state_digest(model):
    value=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        value.update(key.encode()); value.update(tensor.cpu().numpy().tobytes())
    return value.hexdigest()


def replay(output,smoke=False):
    gpu_settings()
    hist,domains,ids,targets,groups,val=prepare(output)
    gate_checks=[]
    selected_seeds=SEEDS[:1] if smoke else SEEDS
    selected_domains=['cifar-clean','gaussian_noise-3','shot_noise-3'] if smoke else list(domains)
    with WakeGuard():
        for s in selected_seeds:
            for role,path,builder,key in checkpoint_specs(s):
                model=builder().to('cuda').eval().requires_grad_(False)
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state_dict'],strict=True)
                before=state_digest(model)
                if role in ('sure','apr'):
                    _,features=_forward_logits_and_pooled(model,val,256)
                    norms=np.linalg.norm(features.astype(np.float64),axis=1)
                    std=float(norms.std()); actual={'a':1/std,'b':float(norms.mean())-std}
                    gate=hist['calibration'][key]['gates']['sirc_norm']
                    delta=max(abs(actual[k]-gate[k]) for k in ('a','b'))
                    assert delta<=1e-12,(key,delta)
                    gate_checks.append({'checkpoint':key,'max_gate_abs_diff':delta,'gate_used':'frozen'})
                for dom in selected_domains:
                    cache=output/'predictions'/f'seed-{s}'/f'{role}-{dom}.npz'
                    if cache.exists():continue
                    started=time.perf_counter()
                    logits,features=_forward_logits_and_pooled(model,domains[dom],256)
                    norms=np.linalg.norm(features.astype(np.float64),axis=1)
                    if smoke and dom=='cifar-clean':
                        x=(torch.as_tensor(domains[dom][:256]).float()/255-.5)/.5
                        with torch.inference_mode():direct=model(x.to('cuda')).cpu().numpy()
                        assert np.array_equal(direct,logits[:256]),'Pooled extraction differs from model forward.'
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(cache,ids=ids,targets=targets,groups=groups,logits=logits,norms=norms,
                                        checkpoint_sha256=np.array(digest(path)))
                    print(json.dumps({'seed':s,'role':role,'domain':dom,'seconds':round(time.perf_counter()-started,3)}),flush=True)
                assert before==state_digest(model),f'Frozen state mutated: {key}'
                del model
                torch.cuda.empty_cache()
    write_json(output/('smoke-gate-audit.json' if smoke else 'gate-audit.json'),gate_checks)
    return summarize(output,selected_seeds,selected_domains,smoke)


def summarize(output,seeds=SEEDS,domains=None,smoke=False):
    if domains is None:domains=['cifar-clean',*CORRUPTION_DOMAINS,*BLIND_DOMAINS]
    protocol=read_json(output/'protocol.json'); frozen=read_json(EVIDENCE/'phase2-summary.json')
    lookup={}
    for fname in ('phase2-metrics.csv','phase2-blind-metrics.csv'):
        with (EVIDENCE/fname).open(encoding='utf-8',newline='') as handle:
            for row in csv.DictReader(handle):lookup[(int(row['seed']),row['domain'],row['method'])]=row
    rows=[]; bins=[]; prediction_hashes={}; differences=[]; count_differences=[]
    for seed in seeds:
        for domain in domains:
            raw={}
            for role in ('main','aux_a','aux_b','sure','apr'):
                path=output/'predictions'/f'seed-{seed}'/f'{role}-{domain}.npz'
                with np.load(path,allow_pickle=False) as z:
                    ids,targets,groups=z['ids'],z['targets'],z['groups']
                    assert (array_digest(ids),array_digest(targets),array_digest(groups))==(protocol['aligned_ids_sha256'],protocol['targets_sha256'],protocol['groups_sha256'])
                    key=f'r16_{role}_seed_{seed}' if role in ('main','aux_a','aux_b') else f'r16_sure_seed_{seed}' if role=='sure' else f'sure_apr_seed_{seed}'
                    assert str(z['checkpoint_sha256'])==protocol['checkpoint_sha256'][key]['sha256']
                    raw[role]={'probabilities':probabilities(z['logits']),'norms':z['norms']}
                prediction_hashes[path.relative_to(output).as_posix()]=digest(path)
            ensemble=np.mean([raw[r]['probabilities'] for r in ('main','aux_a','aux_b')],axis=0)
            candidates={'r16_msp':(raw['main']['probabilities'],None),'r16_ensemble':(ensemble,None)}
            for role,prefix,msp_name in (('sure','r16_sure','r16_sure'),('apr','sure_apr','sure_apr_msp')):
                p=raw[role]['probabilities']; msp=p.max(axis=1)
                gate=frozen['calibration'][f'{prefix}_seed_{seed}']['gates']['sirc_norm']
                score=np.maximum(1-msp,1e-12)*(1+np.exp(np.clip(-gate['a']*(raw[role]['norms']-gate['b']),-30,30)))
                candidates[msp_name]=(p,None); candidates[f'{prefix}_sirc_norm']=(p,score)
            for method in METHODS:
                p,score=candidates[method]
                if score is None:score=1-p.max(axis=1)
                metrics,bin_rows=independent_metrics(ids,targets,p,score)
                recorded=lookup[(seed,domain,method)]
                for k in METRICS:
                    delta=metrics[k]-float(recorded[k])
                    differences.append({'seed':seed,'domain':domain,'method':method,'metric':k,'difference':delta})
                for k in ('total_errors','hc95_errors','hc95_predictions','hc99_errors','hc99_predictions'):
                    if metrics[k]!=int(recorded[k]):
                        count_differences.append({'seed':seed,'domain':domain,'method':method,'count':k,
                                                  'original':int(recorded[k]),'replay':metrics[k]})
                rows.append({'seed':seed,'domain':domain,'method':method,**metrics})
                bins.extend({'seed':seed,'domain':domain,'method':method,**b} for b in bin_rows)
    label='smoke-' if smoke else ''
    for filename,values in ((label+'metrics.csv',rows),(label+'ece-bins.csv',bins),(label+'original-differences.csv',differences)):
        with (output/filename).open('w',encoding='utf-8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    aggregate={}; seed_summary=[]
    scope={'clean':['cifar-clean'],'historical_12':list(CORRUPTION_DOMAINS),'confirmatory_replay_12':list(BLIND_DOMAINS),
           'gaussian_noise_3':['gaussian_noise-3']}
    for scope_name,scope_domains in scope.items():
        if not all(d in domains for d in scope_domains):continue
        aggregate[scope_name]={}
        for method in METHODS:
            per_seed=[]
            for seed in seeds:
                subset=[r for r in rows if r['seed']==seed and r['method']==method and r['domain'] in scope_domains]
                values={k:float(np.mean([r[k] for r in subset])) for k in (*METRICS,'nll','class_brier')}
                seed_summary.append({'scope':scope_name,'seed':seed,'method':method,**values});per_seed.append(values)
            aggregate[scope_name][method]={k:{'mean':float(np.mean([r[k] for r in per_seed])),
                'sample_sd':float(np.std([r[k] for r in per_seed],ddof=1)) if len(seeds)>1 else None} for k in per_seed[0]}
    with (output/(label+'per-seed.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(seed_summary[0]));writer.writeheader();writer.writerows(seed_summary)
    max_diff=max(abs(r['difference']) for r in differences)
    tolerances={'accuracy':0.0,'ece_15_bins':1e-6,'error_auroc':1e-5,'aurc':1e-5,
                'risk_at_80':0.0,'risk_at_90':0.0,'risk_at_95':0.0}
    outside=[d for d in differences if abs(d['difference'])>tolerances[d['metric']]]
    summary={'kind':'round27-main-remeasurement-v1','pass':not outside and not count_differences,'smoke':smoke,'seeds':list(seeds),
        'domains':domains,'methods':list(METHODS),'metric_rows':len(rows),'ece_bin_rows':len(bins),
        'max_original_metric_abs_diff':max_diff,'aggregates':aggregate,'prediction_sha256':prediction_hashes,
        'retraining':False,'new_blind_test':False,'frozen_gate_used':True,'integer_counts_match_original':not count_differences,
        'comparison_tolerances':tolerances,'outside_tolerance':outside,'count_differences':count_differences,
        'max_abs_diff_by_metric':{k:max(abs(d['difference']) for d in differences if d['metric']==k) for k in METRICS},
        'protocol_sha256':digest(output/'protocol.json')}
    # Classifier metrics must be identical with and without SIRC.
    for scope_name,methods in aggregate.items():
        for a,b in (('r16_sure','r16_sure_sirc_norm'),('sure_apr_msp','sure_apr_sirc_norm')):
            for k in ('accuracy','ece_15_bins','nll','class_brier'):assert methods[a][k]==methods[b][k]
    write_json(output/(label+'summary.json'),summary)
    print(json.dumps({'status':'passed' if summary['pass'] else 'needs-review','smoke':smoke,
                      'metric_rows':len(rows),'max_original_metric_abs_diff':max_diff,
                      'max_abs_diff_by_metric':summary['max_abs_diff_by_metric'],
                      'outside_tolerance':outside,'count_differences':count_differences}),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--stage',choices=('smoke','full','report'),default='smoke')
    args=parser.parse_args(); output=args.output.resolve()
    if not output.is_relative_to(ROOT) or output==ROOT:raise ValueError('Output must be inside this repository.')
    if args.stage=='report':summarize(output)
    else:replay(output,smoke=args.stage=='smoke')


if __name__=='__main__':main()
