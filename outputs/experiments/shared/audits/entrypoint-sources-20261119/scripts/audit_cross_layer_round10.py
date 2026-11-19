"""Independently audit raw round-ten features, splits, models and finite gates."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.evaluate_baselines import file_sha256, write_json
from src.asset_paths import logical_path, resolve_asset
from src.experiment_utils import Trajectory, finalize, verify_run


VIEWS = ('clean', 'augmented')
SEEDS = (42, 142, 242)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def independent_features(raw):
    result = []
    for view in range(2):
        z = [raw[key][view].astype(np.float64) for key in ('layer2_logits','layer3_logits','final_logits')]
        prob, summaries = [], []
        for value in z:
            exponent = np.exp(value-value.max(axis=1,keepdims=True))
            p = exponent/exponent.sum(axis=1,keepdims=True)
            prob.append(p)
            safe_log = np.log(np.maximum(p,np.finfo(float).tiny))
            top = np.partition(value,-2,axis=1)[:,-2:]
            summaries.append(np.column_stack((p.max(1),-(p*safe_log).sum(1),top.max(1)-top.min(1))))
        norm = np.sqrt((raw['pooled'][view].astype(float)**2).sum(1))
        columns = [summaries[2],norm[:,None],summaries[0],summaries[1]]
        for a,b in ((0,1),(0,2),(1,2)):
            middle=(prob[a]+prob[b])/2
            difference=.5*(np.sum(prob[a]*np.log(np.maximum(prob[a],np.finfo(float).tiny)/middle),axis=1)+
                            np.sum(prob[b]*np.log(np.maximum(prob[b],np.finfo(float).tiny)/middle),axis=1))
            columns.extend((np.maximum(difference,0)[:,None],(z[a].argmax(1)==z[b].argmax(1))[:,None]))
        result.append(np.column_stack(columns))
    return np.stack(result)


def audit_baseline_scores(data,bundle,counter):
    """Bind all four baseline scores to raw logits and the frozen RM coefficients."""
    features=independent_features(data)[:,:,:4]
    model=bundle['models']['RM-Clean']
    if (tuple(bundle['feature_names'])!=('msp','entropy','logit_margin','feature_norm') or
            list(bundle['feature_indices']['RM-Clean'])!=[0,1,2,3] or
            not np.array_equal(model.classes_,[0,1])):
        raise ValueError('Frozen formal RM feature/class convention changed.')
    standardized=(features-bundle['scaler'].mean_)/bundle['scaler'].scale_
    logits=standardized@model.coef_[0]+model.intercept_[0]
    expected={'formal_rm':1-expit(logits),'MSP':1-features[:,:,0],
              'Margin':-features[:,:,2],'Entropy':features[:,:,1]}
    for name,value in expected.items():
        actual=np.asarray(data[name])
        if actual.shape!=value.shape or not np.isfinite(actual).all() or not np.isfinite(value).all():
            raise ValueError(f'Raw baseline score is nonfinite or misaligned: {name}')
        np.testing.assert_allclose(actual,value,rtol=0,atol=1e-12,
                                   err_msg=f'Raw baseline reconstruction failed: {name}')
        counter['baseline_score_values']=counter.get('baseline_score_values',0)+value.size
    # Exact production reload supplements the independent coefficient calculation.
    from src.reliability_features import make_reliability_features
    from src.reliability_model import predict_reliability
    reloaded=np.stack([1-predict_reliability(bundle,make_reliability_features(
        data['final_logits'][view],data['pooled'][view]))['RM-Clean'] for view in range(2)])
    np.testing.assert_array_equal(data['formal_rm'],reloaded)


def frozen_rm_bundle(run):
    root=Path(__file__).resolve().parents[1]
    protocol_path=root/'outputs/final-protocol-v1.json'
    config=read_json(run/'config.json')
    if file_sha256(protocol_path)!=config['input_sha256'][str(protocol_path)]:
        raise ValueError('Formal RM protocol differs from the frozen run input.')
    path=Path(read_json(protocol_path)['model_run'])/'models.joblib'
    if file_sha256(path)!=config['input_sha256'][str(path)]:
        raise ValueError('Formal RM bundle differs from the frozen run input.')
    return joblib.load(path)


def order_by_score(ids, scores):
    keys=[hashlib.sha256(('round10-v1:'+str(int(value))).encode()).hexdigest() for value in ids]
    return np.lexsort((np.array(keys),scores))


def independent_acceptance(ids,scores,counts=None):
    counts=np.ones(len(ids),dtype=np.int64) if counts is None else np.asarray(counts)
    budget=(9*int(counts.sum())+9)//10
    accepted=np.zeros(len(ids),dtype=np.int64)
    remaining=budget
    for row in order_by_score(ids,scores):
        take=min(int(counts[row]),remaining)
        accepted[row]=take
        remaining-=take
        if remaining==0:break
    return accepted


def independent_ranking(errors,score):
    y=np.asarray(errors,dtype=bool)
    e=int(y.sum())
    if e==0 or e==len(y):return {'error_average_precision':None,'error_auroc':None}
    values,inverse,counts=np.unique(score,return_inverse=True,return_counts=True)
    positive=np.bincount(inverse,weights=y,minlength=len(values))
    negative=counts-positive
    prior_negative=np.cumsum(negative)-negative
    auroc=float(np.dot(positive,prior_negative+.5*negative)/(e*(len(y)-e)))
    tp=np.cumsum(positive[::-1])
    observed=np.cumsum(counts[::-1])
    ap=float(np.sum(positive[::-1]/e*tp/observed))
    return {'error_average_precision':ap,'error_auroc':auroc}


def probability_fields(errors,p):
    errors=np.asarray(errors,dtype=bool)
    p=np.asarray(p)
    clipped=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    bins=np.minimum((p*15).astype(int),14)
    bin_counts=np.bincount(bins,minlength=15)
    ece=sum(abs(float(p[bins==b].mean())-float(errors[bins==b].mean()))*bin_counts[b]/len(p)
            for b in range(15) if bin_counts[b])
    return {'binary_brier':float(((p-errors)**2).mean()),
            'bce':float(-(errors*np.log(clipped)+(~errors)*np.log(1-clipped)).mean()),
            'ece_15_equal_width':float(ece), 'bucket_counts':bin_counts.tolist(),
            **independent_ranking(errors,p)}


def independent_counts(errors,accepted):
    e=np.asarray(errors,dtype=bool)
    a=np.asarray(accepted,dtype=bool)
    wrong_kept=int((e&a).sum())
    correct_kept=int((~e&a).sum())
    wrong_rejected=int((e&~a).sum())
    correct_rejected=int((~e&~a).sum())
    ratio=lambda x,y:None if not y else x/y
    return {'samples':len(e),'accepted':int(a.sum()),'accepted_errors':wrong_kept,
        'accepted_correct':correct_kept,'rejected_errors':wrong_rejected,'rejected_correct':correct_rejected,
        'coverage':ratio(int(a.sum()),len(e)),'risk':ratio(wrong_kept,int(a.sum())),
        'automatic_accuracy':ratio(correct_kept,int(a.sum())),
        'leaked_errors_per_1000':ratio(1000*wrong_kept,len(e)),
        'takeovers_per_1000':ratio(1000*int((~a).sum()),len(e)),
        'error_detection_precision':ratio(wrong_rejected,wrong_rejected+correct_rejected),
        'error_detection_recall':ratio(wrong_rejected,wrong_rejected+wrong_kept),
        'error_detection_f1':ratio(2*wrong_rejected,2*wrong_rejected+correct_rejected+wrong_kept),
        'rejected_correct_fraction':ratio(correct_rejected,wrong_rejected+correct_rejected),
        'correct_rejection_rate':ratio(correct_rejected,correct_rejected+correct_kept)}


def compare_fields(saved,expected,counter,path=''):
    for key,value in expected.items():
        actual=saved[key]
        counter['fields']+=1
        if isinstance(value,dict):
            compare_fields(actual,value,counter,path+'/'+key)
        elif value is None or isinstance(value,(list,bool,str)):
            if actual!=value:raise ValueError(f'Independent field mismatch: {path}/{key}')
        else:
            if (isinstance(actual,bool) or not isinstance(actual,(int,float,np.integer,np.floating)) or
                    not np.isfinite(actual) or not np.isfinite(value)):
                raise ValueError(f'Independent numeric field is nonfinite or has wrong type: {path}/{key}')
            difference=abs(float(actual)-float(value))
            counter['maximum_difference']=max(counter['maximum_difference'],difference)
            if difference>1e-11:raise ValueError(f'Independent numeric mismatch: {path}/{key}: {difference}')


def audit_pair(point,ids,errors,scores,counter,cutoff=None,probability=False):
    risks=[]
    for view_index,view in enumerate(VIEWS):
        kept=independent_acceptance(ids,scores[view_index]).astype(bool)
        stats=independent_counts(errors[view_index],kept)
        compare_fields(point[view]['at_90'],stats,counter,view+'/at90')
        compare_fields(point[view]['ranking'],independent_ranking(errors[view_index],scores[view_index]),counter,view+'/ranking')
        if probability:
            compare_fields(point[view]['probability'],probability_fields(errors[view_index],expit(scores[view_index])),counter,view+'/probability')
        if cutoff is not None:
            compare_fields(point[view]['fixed'],independent_counts(errors[view_index],scores[view_index]<=cutoff),counter,view+'/fixed')
        risks.append(stats['risk'])
    compare_fields(point,{'M':sum(risks)/2},counter,'M')


def independent_model_score(bundle,x):
    values=np.asarray(x)[:,:4 if bundle['family']=='B0' else 16]
    scaler=bundle['scaler']
    transformed=(values-scaler.mean_)/scaler.scale_
    if bundle['family'] in ('B0','B1'):
        return (transformed@bundle['model'].coef_[0]+bundle['model'].intercept_[0]).astype(np.float64)
    state={key:value.numpy() for key,value in bundle['state'].items()}
    hidden=np.maximum(transformed.astype(np.float32)@state['net.0.weight'].T+state['net.0.bias'],0)
    return (hidden@state['net.3.weight'].T+state['net.3.bias']).reshape(-1).astype(np.float64)


def audit_model(bundle,training_x,training_y,training_ids,counter):
    np.testing.assert_array_equal(bundle['train_ids'],training_ids)
    dimension=4 if bundle['family']=='B0' else 16
    rows=training_x[:,:,:dimension].reshape(-1,dimension)
    mean=rows.mean(0)
    variance=((rows-mean)**2).mean(0)
    np.testing.assert_allclose(bundle['scaler'].mean_,mean,rtol=0,atol=1e-12)
    np.testing.assert_allclose(bundle['scaler'].var_,variance,rtol=0,atol=1e-10)
    assert abs(float(bundle['scaler'].n_samples_seen_)-len(training_ids))<1e-12
    assert bundle['weight_sum']==len(training_ids)
    if bundle['family'] in ('B0','B1'):
        model=bundle['model']
        assert model.C==.1 and model.class_weight is None and model.solver=='lbfgs'
        assert model.max_iter==5000 and model.tol==1e-6 and model.n_iter_.max()<5000
        standardized=(rows-mean)/bundle['scaler'].scale_
        logit=standardized@model.coef_[0]+model.intercept_[0]
        gradient=standardized.T@(expit(logit)-training_y.reshape(-1))/(2*len(training_ids))
        gradient+=model.coef_[0]/(.1*len(training_ids))
        intercept_gradient=float((expit(logit)-training_y.reshape(-1)).mean())
        residual=float(max(np.abs(gradient).max(),abs(intercept_gradient)))
        if residual>2e-5:raise ValueError(f'Independent LR gradient is not converged: {residual}')
        counter['LR_fits']+=1
    else:
        assert 1<=bundle['epochs']<=100 and bundle['seed'] in SEEDS
        assert tuple(bundle['state']['net.0.weight'].shape)==(16,16)
        assert bundle['settings']['dropout']==.2 and bundle['settings']['weight_decay']==.01
        counter['MLP_models']+=1


def selection_from_curves(curves,baseline):
    selected=None
    best=np.inf
    no_gain=0
    for row in curves:
        seed_values=[row['seeds'][str(seed)]['held'] for seed in SEEDS]
        mean=sum(point['M'] for point in seed_values)/3
        clean=sum(point['clean']['at_90']['risk'] for point in seed_values)/3
        if mean<best-1e-14:best,no_gain=mean,0
        else:no_gain+=1
        eligible=clean-baseline['clean']['at_90']['risk']<=.001+1e-14
        if row['eligible']!=eligible:raise ValueError('Inner clean eligibility mismatch.')
        if eligible and (selected is None or mean<selected['M']-1e-14):
            selected={'epoch':row['epoch'],'M':mean,'clean_risk':clean}
        if no_gain>=10 and row is not curves[-1]:
            raise ValueError('Training continued after fixed patience was exhausted.')
    return selected,'patience' if no_gain>=10 else 'epoch_cap'


def audit_fit(run,counter):
    data=arrays(run/'fit/input.npz')
    np.testing.assert_allclose(data['x'],independent_features(data),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(data['errors'],data['final_logits'].argmax(2)!=data['targets'][None,:])
    audit_baseline_scores(data,frozen_rm_bundle(run),counter)
    lookup={int(value):row for row,value in enumerate(data['ids'])}
    folds=[]
    covered=[]
    epochs={'B2':[],'B3':[]}
    from src.cross_layer_reliability import predict_score
    strata=data['targets']*2+(1-data['errors'][0])
    expected_folds=list(StratifiedKFold(5,shuffle=True,random_state=20261140).split(data['ids'],strata))
    for folder in sorted((run/'fit').glob('fold-*')):
        fold_index=int(folder.name.split('-')[1])
        split=read_json(folder/'split.json')
        train=np.array([lookup[value] for value in split['train_ids']])
        held=np.array([lookup[value] for value in split['held_ids']])
        np.testing.assert_array_equal(train,expected_folds[fold_index][0])
        np.testing.assert_array_equal(held,expected_folds[fold_index][1])
        assert not np.intersect1d(train,held).size and len(train)==2400 and len(held)==600
        covered.extend(data['ids'][held].tolist())
        inner=read_json(folder/'inner-split.json')
        it=np.array([lookup[value] for value in inner['train_ids']])
        ih=np.array([lookup[value] for value in inner['held_ids']])
        expected_it,expected_ih=train_test_split(train,test_size=.2,stratify=strata[train],random_state=20261141+fold_index)
        np.testing.assert_array_equal(it,expected_it)
        np.testing.assert_array_equal(ih,expected_ih)
        assert not np.intersect1d(it,ih).size and set(np.r_[it,ih])==set(train)
        assert len(it)==1920 and len(ih)==480
        predictions=arrays(folder/'held-predictions.npz')
        metrics=read_json(folder/'metrics.json')
        train_metrics=read_json(folder/'train-metrics.json')
        baseline=joblib.load(folder/'inner-B0.joblib')
        audit_model(baseline,data['x'][:,it],data['errors'][:,it],data['ids'][it],counter)
        bscore=independent_model_score(baseline,data['x'][:,ih].reshape(-1,16)).reshape(2,-1)
        baseline_point={}
        for view_index,view in enumerate(VIEWS):
            counts=independent_counts(data['errors'][view_index,ih],independent_acceptance(data['ids'][ih],bscore[view_index]).astype(bool))
            baseline_point[view]={'at_90':counts}
        for family in ('B2','B3'):
            selection=read_json(folder/f'{family}-selection.json')
            captured=arrays(folder/f'{family}-inner-predictions.npz')
            assert len(selection['curves'])==captured['held_scores'].shape[0]
            for epoch_index,row in enumerate(selection['curves']):
                for seed_index,seed in enumerate(SEEDS):
                    audit_pair(row['seeds'][str(seed)]['train'],data['ids'][it],data['errors'][:,it],captured['train_scores'][epoch_index,seed_index],counter,probability=True)
                    audit_pair(row['seeds'][str(seed)]['held'],data['ids'][ih],data['errors'][:,ih],captured['held_scores'][epoch_index,seed_index],counter,probability=True)
            expected,reason=selection_from_curves(selection['curves'],baseline_point)
            assert selection['selected']==expected and selection['stop_reason']==reason
            assert selection['stopped_epoch']==len(selection['curves'])<=100
            if expected is not None:
                epochs[family].append(expected['epoch'])
                for index,seed in enumerate(SEEDS):
                    model=joblib.load(folder/f'inner-{family}-{seed}.joblib')
                    audit_model(model,data['x'][:,it],data['errors'][:,it],data['ids'][it],counter)
                    assert model['epochs']==expected['epoch']
                    np.testing.assert_allclose(predict_score(model,data['x'][:,ih].reshape(-1,16)).reshape(2,-1),
                        captured['held_scores'][expected['epoch']-1,index],rtol=0,atol=0)
        for family in ('B0','B1','B2','B3'):
            if family not in metrics:continue
            for seed_index,seed in enumerate(SEEDS if family in ('B2','B3') else (42,)):
                model=joblib.load(folder/f'{family}-{seed}.joblib')
                assert model['seed']==seed
                if family in ('B2','B3'):
                    assert model['epochs']==read_json(folder/f'{family}-selection.json')['selected']['epoch']
                audit_model(model,data['x'][:,train],data['errors'][:,train],data['ids'][train],counter)
                saved=predictions[f'{family}-{seed}']
                reloaded=predict_score(model,data['x'][:,held].reshape(-1,16)).reshape(2,-1)
                np.testing.assert_array_equal(saved,reloaded)
                independent=independent_model_score(model,data['x'][:,held].reshape(-1,16)).reshape(2,-1)
                np.testing.assert_allclose(saved,independent,rtol=0,atol=2e-6)
                audit_pair(metrics[family][seed_index],data['ids'][held],data['errors'][:,held],saved,counter,probability=True)
                train_score=predict_score(model,data['x'][:,train].reshape(-1,16)).reshape(2,-1)
                audit_pair(train_metrics[family][seed_index],data['ids'][train],data['errors'][:,train],train_score,counter,probability=True)
        for name in ('formal_rm','MSP','Margin','Entropy'):
            audit_pair(metrics[name][0],data['ids'][held],data['errors'][:,held],data[name][:,held],counter)
        folds.append(metrics)
    assert sorted(covered)==sorted(data['ids'].tolist())
    summary=read_json(run/'fit/summary.json')
    for family in ('B1','B2','B3'):
        if any(family not in fold for fold in folds):
            assert not summary['screens'][family]['pass']
            continue
        deltas=[]
        clean=[]
        improved=0
        for fold in folds:
            a=fold[family]
            b=fold['B0']
            am=sum(point['M'] for point in a)/len(a)
            bm=sum(point['M'] for point in b)/len(b)
            deltas.append(am-bm)
            clean.append(sum(point['clean']['at_90']['risk'] for point in a)/len(a)-b[0]['clean']['at_90']['risk'])
            fa=sum(Fraction(point[v]['at_90']['accepted_errors'],point[v]['at_90']['accepted']) for point in a for v in VIEWS)/len(a)
            fb=sum(Fraction(point[v]['at_90']['accepted_errors'],point[v]['at_90']['accepted']) for point in b for v in VIEWS)/len(b)
            improved+=fa<fb
        expected={'M_delta':float(np.mean(deltas)),'clean_delta':float(np.mean(clean)),
                  'improved_folds':int(improved),'pass':bool(np.mean(deltas)<=-.002+1e-14 and np.mean(clean)<=.001+1e-14 and improved>=4)}
        compare_fields(summary['screens'][family],expected,counter,'fit-screen/'+family)
    for family,values in epochs.items():
        assert summary['selected_epochs'][family]==(int(np.median(values)) if len(values)==5 else None)
    assert summary['continue_policy']==any(row['pass'] for row in summary['screens'].values())
    return {'screens':summary['screens'],'inner_epochs':epochs,'folds_independently_checked':len(folds),
            'raw_baseline_scores_verified':True}


def audit_policy_candidates(candidates,metrics,allowed,counter):
    if len(candidates)!=len(allowed) or {row['family'] for row in candidates}!=set(allowed):
        raise ValueError('Policy candidate families do not match the eligible Fit set.')
    formal=metrics['formal_rm']
    for row in candidates:
        candidate=metrics[row['family']]
        eligible=(candidate['M']-metrics['B0']['M']<=-.002+1e-14 and
                  candidate['clean']['risk']-metrics['B0']['clean']['risk']<=.001+1e-14 and
                  candidate['M']-formal['M']<=-.002+1e-14 and
                  candidate['clean']['risk']-formal['clean']['at_90']['risk']<=.001+1e-14)
        compare_fields(row,{'mean':candidate,'M_delta_B0':candidate['M']-metrics['B0']['M'],
                           'M_delta_formal':candidate['M']-formal['M'],'eligible':eligible},counter,'policy-candidate')
    eligible=[row for row in candidates if row['eligible']]
    selected=min(eligible,key=lambda row:(row['mean']['M'],row['family'])) if eligible else None
    linear=[row for row in eligible if row['family']=='B1']
    if selected and selected['family'] in ('B2','B3') and linear and linear[0]['mean']['M']-selected['mean']['M']<.002-1e-14:
        selected=linear[0]
    return selected


def audit_policy(run,counter):
    data=arrays(run/'policy/input.npz')
    fit=arrays(run/'fit/input.npz')
    assert not np.intersect1d(fit['ids'],data['ids']).size
    np.testing.assert_allclose(data['x'],independent_features(data),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(data['errors'],data['final_logits'].argmax(2)!=data['targets'][None,:])
    audit_baseline_scores(data,frozen_rm_bundle(run),counter)
    predictions=arrays(run/'policy/predictions.npz')
    for name in ('ids','targets','errors'):
        np.testing.assert_array_equal(predictions[name],data[name])
    cutoffs=read_json(run/'policy/cutoffs.json')
    metrics=read_json(run/'policy/metrics.json')
    fit_summary=read_json(run/'fit/summary.json')
    allowed={name for name,row in fit_summary['screens'].items() if row['pass']}
    expected_names={f'{family}-{seed}' for family in ('B0',*sorted(allowed))
                    for seed in (SEEDS if family in ('B2','B3') else (42,))}
    if set(predictions)!=expected_names|{'ids','targets','errors','formal_rm','MSP','Margin','Entropy'}:
        raise ValueError('Policy score coverage differs from the fixed family/seed/baseline set.')
    from src.cross_layer_reliability import predict_score
    for name,scores in predictions.items():
        if name in ('ids','targets','errors'):continue
        expected=float(np.partition(scores[0],(9*len(data['ids'])+9)//10-1)[(9*len(data['ids'])+9)//10-1])
        assert cutoffs[name]==expected
        if name.startswith('B'):
            model=joblib.load(run/'policy/models'/f'{name}.joblib')
            family=name.split('-')[0]
            if family!='B0' and family not in allowed:raise ValueError('Policy model was not Fit-screened.')
            if family in ('B2','B3') and model['epochs']!=fit_summary['selected_epochs'][family]:
                raise ValueError('Policy retraining changed the fixed Fit median epoch.')
            if model['seed']!=int(name.split('-')[1]):raise ValueError('Policy model seed/name mismatch.')
            audit_model(model,fit['x'],fit['errors'],fit['ids'],counter)
            np.testing.assert_array_equal(scores,predict_score(model,data['x'].reshape(-1,16)).reshape(2,-1))
        else:
            np.testing.assert_array_equal(scores,data[name])
        audit_pair(metrics[name],data['ids'],data['errors'],scores,counter,cutoff=cutoffs[name],probability=name.startswith('B'))
    for family in ('B0','B1','B2','B3'):
        names=[name for name in predictions if name.startswith(family+'-')]
        if names:
            expected={'M':sum(metrics[name]['M'] for name in names)/len(names),
                      **{view:{'risk':sum(metrics[name][view]['at_90']['risk'] for name in names)/len(names),
                               'accepted_errors':sum(metrics[name][view]['at_90']['accepted_errors'] for name in names)/len(names),
                               'accepted':metrics[names[0]][view]['at_90']['accepted']} for view in VIEWS}}
            compare_fields(metrics[family],expected,counter,'policy-mean')
    candidates=read_json(run/'policy/candidates.json')
    selected=audit_policy_candidates(candidates,metrics,allowed,counter)
    result=read_json(run/'policy/summary.json')
    assert result['selected']==selected and result['continue_check']==(selected is not None)
    return {'candidates':candidates,'selection_verified':True,'raw_baseline_scores_verified':True}


def audit_bootstrap(run,folder,counter):
    data=arrays(folder/'input.npz')
    np.testing.assert_allclose(data['x'],independent_features(data),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(data['errors'],data['final_logits'].argmax(2)!=data['targets'][None,:])
    audit_baseline_scores(data,frozen_rm_bundle(run),counter)
    fit=arrays(run/'fit/input.npz')
    policy=arrays(run/'policy/input.npz')
    if np.intersect1d(data['ids'],fit['ids']).size or np.intersect1d(data['ids'],policy['ids']).size:
        raise ValueError('Holdout/confirmation original IDs overlap fitting or selection.')
    if folder.name=='check':
        np.testing.assert_array_equal(data['ids'],arrays(run/'split-ids.npz')['check'])
    frozen=read_json(run/'frozen-protocol.json')
    expected_seeds=[42] if frozen['family']=='B1' else [42,142,242]
    if frozen['primary_seed']!=42 or frozen['model_seeds']!=expected_seeds:
        raise ValueError('Frozen seed coverage differs from the approved primary and replication seeds.')
    selected_policy=read_json(run/'policy/summary.json')
    if not selected_policy['continue_check'] or frozen['family']!=selected_policy['selected']['family']:
        raise ValueError('Holdout evaluation does not have a single eligible frozen Policy.')
    for path,expected in frozen['files_sha256'].items():
        candidate=Path(path)
        # Executed source can be audited from its original snapshot after delivery fixes.
        if file_sha256(candidate)!=expected:
            root=Path(__file__).resolve().parents[1]
            snapshot=run/'source'/candidate.relative_to(root) if candidate.is_relative_to(root) else None
            if candidate.suffix not in ('.py','.md') or snapshot is None or not snapshot.exists() or file_sha256(snapshot)!=expected:
                raise ValueError('Frozen holdout model/protocol digest does not match.')
    scores=arrays(folder/'predictions.npz')
    np.testing.assert_array_equal(scores['ids'],data['ids'])
    np.testing.assert_array_equal(scores['targets'],data['targets'])
    np.testing.assert_array_equal(scores['errors'],data['errors'])
    actual=arrays(folder/'bootstrap.npz')
    metrics=read_json(folder/'metrics.json')
    cutoffs=read_json(run/'policy/cutoffs.json')
    from src.cross_layer_reliability import predict_score
    for name in actual:
        if name.startswith('B'):
            model=joblib.load(run/'policy/models'/f'{name}.joblib')
            audit_model(model,fit['x'],fit['errors'],fit['ids'],counter)
            np.testing.assert_array_equal(scores[name],predict_score(model,data['x'].reshape(-1,16)).reshape(2,-1))
            np.testing.assert_allclose(scores[name],independent_model_score(model,data['x'].reshape(-1,16)).reshape(2,-1),rtol=0,atol=2e-6)
        elif name in ('formal_rm','MSP','Margin','Entropy'):
            np.testing.assert_array_equal(scores[name],data[name])
        audit_pair(metrics[name],data['ids'],data['errors'],scores[name],counter,cutoff=cutoffs[name],probability=name.startswith('B'))
    expected_names={f'{frozen["family"]}-{seed}' for seed in frozen['model_seeds']}|{'B0-42','formal_rm','MSP','Margin','Entropy'}
    if set(actual)!=expected_names:
        raise ValueError('Frozen evaluation is missing prescribed seed/baseline coverage.')
    groups=data.get('groups',data['ids'])
    unique,first,inverse=np.unique(groups,return_index=True,return_inverse=True)
    labels=data['targets'][first]
    assert np.array_equal(labels[inverse],data['targets'])
    strata=[np.flatnonzero(labels==c) for c in np.unique(labels)]
    rng=np.random.default_rng(20261143)
    order={name:[order_by_score(data['ids'],scores[name][view]) for view in range(2)] for name in actual}
    for draw in range(2000):
        group_counts=np.zeros(len(unique),np.int64)
        for rows in strata:group_counts[rows]=rng.multinomial(len(rows),np.full(len(rows),1/len(rows)))
        counts=group_counts[inverse]
        keep=(9*int(counts.sum())+9)//10
        for name in actual:
            risks=[]
            for view in range(2):
                sorted_counts=counts[order[name][view]]
                previous=np.r_[0,np.cumsum(sorted_counts)[:-1]]
                chosen=np.minimum(sorted_counts,np.maximum(keep-previous,0))
                risks.append(float(np.dot(chosen,data['errors'][view,order[name][view]])/keep))
            np.testing.assert_allclose(actual[name][draw],(*risks,sum(risks)/2),rtol=0,atol=1e-14)
        counter['bootstrap_draws']+=1
    comparisons=read_json(folder/'comparisons.json')
    for pair,item in comparisons.items():
        a,b=pair.split(' minus ')
        delta=actual[a]-actual[b]
        compare_fields(item['intervals'],{key:np.quantile(delta[:,index],[.025,.975]).tolist()
                                         for index,key in enumerate(('clean','augmented','M'))},counter,'bootstrap-interval')
        compare_fields(item['point'],{key:metrics[a][view]['at_90']['risk']-metrics[b][view]['at_90']['risk']
                       for key,view in zip(('clean','augmented'),VIEWS)}|{'M':metrics[a]['M']-metrics[b]['M']},counter,'bootstrap-point')
    primary=f'{frozen["family"]}-42'
    references=('formal_rm',) if folder.name=='confirmation' else ('B0-42','formal_rm')
    point_pass=all(metrics[primary]['M']-metrics[reference]['M']<=-.002+1e-14 and
                   metrics[primary]['clean']['at_90']['risk']-metrics[reference]['clean']['at_90']['risk']<=.001+1e-14
                   for reference in references)
    interval=comparisons[f'{primary} minus formal_rm']['intervals']
    second=True if frozen['family']=='B1' else any(
        metrics[f'{frozen["family"]}-{seed}']['M']-metrics['formal_rm']['M']<=-.002+1e-14 and
        metrics[f'{frozen["family"]}-{seed}']['clean']['at_90']['risk']-metrics['formal_rm']['clean']['at_90']['risk']<=.001+1e-14
        for seed in frozen['model_seeds'] if seed!=42)
    passed=point_pass if folder.name=='check' else bool(point_pass and interval['M'][1]<0 and interval['clean'][1]<=.001+1e-14 and second)
    saved_summary=read_json(folder/'summary.json')
    compare_fields(saved_summary,{'point_pass':point_pass,'pass':passed,'second_seed_point_pass':second,
                   'supports_M_improvement':interval['M'][1]<0,'originals':len(data['ids'])},counter,'holdout-gate')
    decomposition=read_json(folder/'decomposition.json')
    for name,views in decomposition.items():
        for view_index,view in enumerate(VIEWS):
            baseline=independent_acceptance(data['ids'],scores['formal_rm'][view_index]).astype(bool)
            candidate=independent_acceptance(data['ids'],scores[name][view_index]).astype(bool)
            wrong=data['errors'][view_index].astype(bool)
            reject,refill=baseline&~candidate,~baseline&candidate
            expected={'new_rejected_errors':int((reject&wrong).sum()),'new_rejected_correct':int((reject&~wrong).sum()),
                      'refilled_errors':int((refill&wrong).sum()),'refilled_correct':int((refill&~wrong).sum()),
                      'net_errors_removed':int((reject&wrong).sum()-(refill&wrong).sum())}
            compare_fields(views[view],expected,counter,'decomposition')
    external_provenance=None
    if folder.name=='confirmation':
        external_provenance=audit_confirmation_selection(run,folder,counter)
    return {'all_draws_independently_recomputed':True,'draws':2000,'raw_features_labels_models_verified':True,
            'raw_baseline_scores_verified':True,
            'gate_recomputed':True,'pass':passed,'external_provenance':external_provenance}


def audit_confirmation_selection(run,folder,counter,augmentation_seed=20261145):
    """Recheck every pre-evaluation origin/pixel filter, independent of saved scores."""
    from PIL import Image
    import tarfile
    from src.cinic_confirmation import (ARCHIVE_BYTES,ARCHIVE_MD5,ARCHIVE_URL,CLASSES,IMAGENET_NAME,HammingIndex,
                                        digest,phash,pixel_hash,test_member)
    from scripts.confirm_cross_layer_round10 import old_images
    root=Path(__file__).resolve().parents[1]
    selection=read_json(folder/'selection.json')
    archive=root/'data/cinic10/CINIC-10.tar.gz'
    assert archive.stat().st_size==ARCHIVE_BYTES and digest(archive,'md5')==ARCHIVE_MD5
    assert selection['archive_url']==ARCHIVE_URL and selection['archive_sha256']==digest(archive)
    included=read_json(folder/'included.json')
    excluded=read_json(folder/'excluded.json')
    entries=sorted(included+excluded,key=lambda row:row['relative'])
    assert len(entries)==70000 and len({r['source_id'] for r in entries})==70000
    archived={}
    cifar_count=0
    with tarfile.open(archive,'r:gz') as source:
        for member in source:
            if not member.isfile():
                if member.issym() or member.islnk():raise ValueError('Archive link in confirmation source.')
                continue
            origin=test_member(member)
            if origin is None:continue
            if origin['source']=='cifar':
                cifar_count+=1
                continue
            with source.extractfile(member) as handle, Image.open(handle) as image:
                if image.mode!='RGB' or image.size!=(32,32):raise ValueError('Official source image has unexpected pixels.')
                archived[origin['name'][:-4]]={'label':origin['label'],
                    'relative':CLASSES[origin['label']]+'/'+origin['name'],
                    'pixel_sha256':pixel_hash(np.asarray(image,dtype=np.uint8))}
    if len(archived)!=70000 or cifar_count!=20000:
        raise ValueError('Official archive origin cardinality does not match the selected source.')
    for record in entries:
        origin=archived[record['source_id']]
        if any(record[key]!=origin[key] for key in ('relative','label','pixel_sha256')):
            raise ValueError('Extracted image/label/source mapping differs from verified archive member.')
    old_exact=set()
    old_index=HammingIndex()
    for rgb in old_images(root):
        old_exact.add(pixel_hash(rgb))
        old_index.add(phash(rgb))
    internal=HammingIndex()
    preselected=[]
    parents=[]
    edges=[]
    expected_old_excluded={}
    for record in entries:
        path=Path(record['path']).resolve()
        if not path.is_relative_to((folder/'images').resolve()):raise ValueError('CINIC image escaped its extraction root.')
        assert path.parent.name==CLASSES[record['label']] and IMAGENET_NAME.fullmatch(path.name)
        assert path.stem==record['source_id']
        with Image.open(path) as image:
            assert image.mode=='RGB' and image.size==(32,32)
            rgb=np.asarray(image,dtype=np.uint8)
        exact,perceptual=pixel_hash(rgb),phash(rgb)
        assert record['pixel_sha256']==exact and record['phash64']==f'{perceptual:016x}'
        old_reason='exact_old_pixels' if exact in old_exact else 'phash_old_neighbor' if old_index.neighbors(perceptual) else None
        if old_reason:
            expected_old_excluded[record['source_id']]=old_reason
            continue
        neighbors=internal.neighbors(perceptual)
        current=internal.add(perceptual)
        parents.append(current)
        edges.extend((current,neighbor) for neighbor in neighbors)
        preselected.append(record)
    def find(value):
        while parents[value]!=value:
            parents[value]=parents[parents[value]]
            value=parents[value]
        return value
    for a,b in edges:
        fa,fb=find(a),find(b)
        parents[max(fa,fb)]=min(fa,fb)
    classes={}
    for index,record in enumerate(preselected):classes.setdefault(find(index),set()).add(record['label'])
    conflicts={group for group,labels in classes.items() if len(labels)>1}
    expected_included={}
    for index,record in enumerate(preselected):
        group=find(index)
        if group in conflicts:expected_old_excluded[record['source_id']]='near_duplicate_group_crosses_classes'
        else:expected_included[record['source_id']]=group
    assert set(expected_included)=={r['source_id'] for r in included}
    assert expected_old_excluded=={r['source_id']:r['reason'] for r in excluded}
    assert all(r['group_id']==expected_included[r['source_id']] for r in included)
    data=arrays(folder/'input.npz')
    np.testing.assert_array_equal(data['targets'],[r['label'] for r in included])
    np.testing.assert_array_equal(data['groups'],[r['group_id'] for r in included])
    np.testing.assert_array_equal(data['ids'],np.arange(1_000_000,1_000_000+len(included)))
    assert not selection['model_scores_used_for_selection'] and selection['augmentation_seed']==augmentation_seed
    assert selection['old_pixels_checked']==len(old_index.hashes)
    assert selection['cifar_origins_removed']==cifar_count
    return {'official_archive_and_all_origin_pixels_verified':True,'old_originals':len(old_index.hashes),
            'included':len(included),'excluded':len(excluded),'groups':len(set(expected_included.values()))}


def audit(run,output):
    run,output=Path(run).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    trajectory=Trajectory(output)
    summary=verify_run(run)
    config=read_json(run/'config.json')
    revisions=[]
    root=Path(__file__).resolve().parents[1]
    for name,expected in config['input_sha256'].items():
        path=Path(name)
        current=file_sha256(path)
        if current!=expected:
            snapshot=run/'source'/logical_path(path) if path.is_relative_to(root) else None
            if path.suffix not in ('.py','.md') or snapshot is None or not snapshot.exists() or file_sha256(snapshot)!=expected:
                raise ValueError(f'Frozen data/model or executed source snapshot changed: {name}')
            revisions.append({'path':name,'executed_sha256':expected,'current_sha256':current,
                              'executed_snapshot':str(snapshot),'later_revision_not_used_in_this_run':True})
    counter={'fields':0,'maximum_difference':0.,'LR_fits':0,'MLP_models':0,'bootstrap_draws':0}
    results={'fit':audit_fit(run,counter)}
    fit_pass=any(row['pass'] for row in results['fit']['screens'].values())
    if (run/'policy').exists():
        if not fit_pass:raise ValueError('Policy was opened after a failed Fit gate.')
        results['policy']=audit_policy(run,counter)
    policy_pass=bool(results.get('policy',{}).get('candidates') and
                     any(row['eligible'] for row in results['policy']['candidates']))
    if (run/'check').exists():
        if not policy_pass:raise ValueError('Check was opened after a failed Policy gate.')
        results['check']=audit_bootstrap(run,run/'check',counter)
    if (run/'confirmation').exists():
        if not results.get('check',{}).get('pass',False):raise ValueError('Independent confirmation was opened after Check failed.')
        results['confirmation']=audit_bootstrap(run,run/'confirmation',counter)
    if (run/'timing').exists() and not results.get('confirmation',{}).get('pass',False):
        raise ValueError('Timing was executed before independent quality was confirmed.')
    events=[json.loads(line) for line in (run/'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [e['sequence'] for e in events]==list(range(1,len(events)+1))
    assert all(b['elapsed_seconds']>=a['elapsed_seconds'] for a,b in zip(events,events[1:]))
    splits=arrays(run/'split-ids.npz')
    assert len(np.unique(np.concatenate(list(splits.values()))))==6000
    gate_to_folder={'fit_quality_screen_failed':'policy','policy_quality_screen_failed':'check','check_quality_screen_failed':'confirmation'}
    if summary['stop_stage'] in gate_to_folder:
        assert not (run/gate_to_folder[summary['stop_stage']]).exists()
    if not (run/'confirmation').exists():
        assert not summary['independent_confirmation_performed']
    if not fit_pass:
        expected_stop='fit_quality_screen_failed'
    elif not policy_pass:
        expected_stop='policy_quality_screen_failed'
    elif not results.get('check',{}).get('pass',False):
        expected_stop='check_quality_screen_failed'
    elif not results.get('confirmation',{}).get('pass',False):
        expected_stop='independent_confirmation_not_passed'
    else:
        expected_stop='quality_confirmed_cost_reported'
    if summary['stop_stage']!=expected_stop:
        raise ValueError('Top-level completion status conflicts with independently recomputed gate chain.')
    result={'status':'passed','source':str(run),'source_manifest_sha256':file_sha256(run/'manifest.json'),
            'source_summary_sha256':file_sha256(run/'summary.json'),'results':results,**counter,
            'classifier_inference_repeated':False,'models_reloaded':True,
            'training_repeated':False,'all_source_hashes_verified':True,
            'current_source_revisions':revisions,'executed_source_snapshots_verified':True,
            'original_binding_gaps':{key:description for key,description in
                {'src/models.py':'not separately snapshotted by executed prepare',
                 'timing_pools':'not bound by executed prepare; timing not performed'}.items()
                if (str((root/key).resolve()) not in config['input_sha256'] if key=='src/models.py' else
                    not all(str((root/'outputs/early-exit-round8-20261116-111742-084042'/f'{pool}-inputs.npz').resolve())
                            in config['input_sha256'] for pool in ('dev','historical')))},
            'trajectory_sequence_verified':True,'stop_gates_verified':True}
    write_json(output/'audit.json',result)
    finalize(output,{'kind':'cross-layer-round10-audit-v1','status':'passed',**result},trajectory)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(1):
        torch.set_num_threads(1)
        audit(args.run,args.output)


if __name__=='__main__':main()
