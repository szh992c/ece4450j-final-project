"""Independently reconstruct paired request order, timing draws and deployed decisions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.benchmark_pipeline_round15 import load_calls
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import gpu_settings
from src.round14_pipeline import source_rows, paired_images
from src.round15_execution import ROOT, SOURCES, bindings, start, complete, completed, load_npz


METHODS = ('MSP', 'Current', 'Original-always', 'Selected', 'Selected-always')


def independent_quantile(sorted_values, weights, q=.95):
    cumulative = np.cumsum(weights, dtype=np.int64)
    location = q * (int(cumulative[-1])-1)
    lo, hi = int(np.floor(location)), int(np.ceil(location))
    a, b = np.searchsorted(cumulative, [lo,hi], side='right')
    return float(sorted_values[a]+(sorted_values[b]-sorted_values[a])*(location-lo))


def replay_draws(single, batched, targets, directory):
    with np.load(directory/'cost-draws.npz',allow_pickle=False) as data:
        means, p95 = data['mean'].copy(), data['p95'].copy()
    seeds = np.load(directory/'seed-counts.npy',mmap_mode='r')
    blocks = np.load(directory/'block-counts.npy',mmap_mode='r')
    images = np.load(directory/'id-counts.npy',mmap_mode='r')
    batches = np.load(directory/'batch-counts.npy',mmap_mode='r')
    rng = np.random.default_rng(20261185)
    strata = [np.flatnonzero(targets==label) for label in np.unique(targets)]
    flat, orders, ordered = {}, {}, {}
    for batch,values in enumerate((single,batched)):
        for seed in range(5):
            flat[batch,seed] = values[seed].reshape(5,-1)
            orders[batch,seed] = np.argsort(flat[batch,seed],axis=1,kind='stable')
            ordered[batch,seed] = np.take_along_axis(flat[batch,seed],orders[batch,seed],1)
    rebuilt_mean,rebuilt_p95 = np.zeros_like(means),np.zeros_like(p95)
    for draw in range(10000):
        np.testing.assert_array_equal(seeds[draw],rng.multinomial(5,np.full(5,.2)))
        image_count = np.zeros(len(targets),np.int64)
        for rows in strata:
            image_count[rows] = rng.multinomial(len(rows),np.full(len(rows),1/len(rows)))
        np.testing.assert_array_equal(images[draw],image_count)
        batch_count = rng.multinomial(batched.shape[-1],np.full(batched.shape[-1],1/batched.shape[-1]))
        np.testing.assert_array_equal(batches[draw],batch_count)
        for seed in range(5):
            block_count = rng.multinomial(10,np.full(10,.1))
            np.testing.assert_array_equal(blocks[draw,seed],block_count)
            if not seeds[draw,seed]:
                continue
            for batch,unit_count in ((0,image_count),(1,batch_count)):
                weights = np.repeat(block_count[:,None],2,axis=1)[:,:,None]*unit_count[None,None,:]
                weights = weights.reshape(-1)
                for method in range(5):
                    duration = np.sum(flat[batch,seed][method].astype(np.longdouble)*weights,dtype=np.longdouble)/weights.sum()
                    tail = independent_quantile(ordered[batch,seed][method],weights[orders[batch,seed][method]])
                    seed_weight = int(seeds[draw,seed])/5
                    rebuilt_mean[batch,draw,method] += float(duration)*seed_weight
                    rebuilt_p95[batch,draw,method] += tail*seed_weight
        if (draw+1)%1000==0:
            print({'cost_audit_draws':draw+1,'domain':directory.name},flush=True)
    np.testing.assert_allclose(rebuilt_mean,means,rtol=3e-13,atol=1e-10)
    np.testing.assert_allclose(rebuilt_p95,p95,rtol=3e-13,atol=1e-10)
    return rebuilt_mean,rebuilt_p95


def verify_comparisons(summary,means,tails):
    for batch,key in enumerate(('1','128')):
        row,point = summary['comparisons'][key],summary['methods']
        checks = {
            'relative_current_mean_increase95':means[batch,:,3]/means[batch,:,1]-1,
            'relative_current_p95_increase95':tails[batch,:,3]/tails[batch,:,1]-1,
            'relative_original_mean_saving95':1-means[batch,:,3]/means[batch,:,2],
            'relative_original_p95_increase95':tails[batch,:,3]/tails[batch,:,2]-1,
            'relative_MSP_mean95':means[batch,:,3]/means[batch,:,0]}
        for name,draws in checks.items():
            np.testing.assert_allclose(np.quantile(draws,[.025,.975]),row[name],rtol=1e-11,atol=1e-11)
        expected = {
            'relative_current_mean_increase':point['Selected'][key]['mean_ms']/point['Current'][key]['mean_ms']-1,
            'relative_current_p95_increase':point['Selected'][key]['mean_seed_p95_ms']/point['Current'][key]['mean_seed_p95_ms']-1,
            'relative_original_mean_saving':1-point['Selected'][key]['mean_ms']/point['Original-always'][key]['mean_ms'],
            'relative_original_p95_increase':point['Selected'][key]['mean_seed_p95_ms']/point['Original-always'][key]['mean_seed_p95_ms']-1,
            'relative_MSP_mean':point['Selected'][key]['mean_ms']/point['MSP'][key]['mean_ms']}
        for name,value in expected.items():
            np.testing.assert_allclose(value,row[name],rtol=1e-11,atol=1e-11)
        passed = bool(row['relative_current_mean_increase95'][1]<=.05 and row['relative_current_p95_increase95'][1]<=.05
                      and expected['relative_original_mean_saving']>=.25 and row['relative_original_mean_saving95'][0]>0
                      and row['relative_original_p95_increase95'][1]<=.05)
        if passed != row['cost_pass']:
            raise ValueError('Cost verdict differs from the independently reconstructed bounds.')


def audit(cost,training,fitting,output):
    formal = completed(cost)
    config = {'kind':'round15-independent-cost-audit-v1','cost_manifest_sha256':digest(cost/'manifest.json'),
              'source_sha256':bindings([Path(__file__),ROOT/'scripts/audit_pipeline_round15.py',
                                       ROOT/'scripts/benchmark_pipeline_round15.py',ROOT/'src/round15_runtime.py'])}
    if (output/'summary.json').exists():
        return completed(output,config)
    trajectory = start(output,config)
    gpu_settings()
    audited_requests,pids,replay_checks = 0,[],[]
    for domain in ('cinic-valid','stl'):
        pool,_ = load_npz(cost/f'{domain}-pool.npz')
        if len(pool['ids'])!=1024 or len(np.unique(pool['groups']))!=1024:
            raise ValueError('Cost originals must be a fixed 1,024 independent-group pool.')
        source_pixels,source_ids,source_targets,source_groups = source_rows(SOURCES,domain)
        selected = pool['source_rows']
        np.testing.assert_array_equal(pool['ids'],source_ids[selected])
        np.testing.assert_array_equal(pool['targets'],source_targets[selected])
        np.testing.assert_array_equal(pool['groups'],source_groups[selected])
        np.testing.assert_array_equal(pool['images'],paired_images(source_pixels[selected],pool['ids']))
        del source_pixels
        all_single,all_batch,rows_all = [],[],[]
        for group in range(1,6):
            single_blocks,batch_blocks,replay_rows = [],[],None
            for process in (0,1):
                worker_folder=cost/domain/f'group-{group}/process-{process}'
                worker=completed(worker_folder)
                if len(worker['valid_blocks'])!=5:
                    raise ValueError('Cost workers must be fresh sequential processes with exactly five valid blocks each.')
                pids.append({'domain':domain,'group':group,'process':process,'pid':worker['pid']})
                for block_index,name in enumerate(worker['valid_blocks']):
                    block=cost/name
                    row_summary=completed(block)
                    if row_summary['valid'] is not True or row_summary['block']!=process*5+block_index:
                        raise ValueError('Cost aggregation substituted or reordered a measurement block.')
                    for failure in sorted(block.parent.glob('attempt-*')):
                        if failure==block:
                            continue
                        if (failure/'summary.json').exists():
                            if not completed(failure).get('explicit_sleep_invalidated'):
                                raise ValueError('Cost block excluded without explicit sleep evidence.')
                        elif not (failure/'failure.json').exists() or not read_json(failure/'failure.json').get('clear_cuda_fault'):
                            raise ValueError('Cost block excluded without explicit CUDA evidence.')
                    event=read_json(block/'system-events.json')
                    if event['explicit_sleep_events']:
                        raise ValueError('A sleep-invalidated timing block entered formal statistics.')
                    with (block/'raw.csv').open(encoding='utf-8',newline='') as handle:
                        rows=list(csv.DictReader(handle))
                    arrays,_=load_npz(block/'paired.npz')
                    rebuilt_single=np.empty((5,2,1024)); rebuilt_batch=np.empty((5,2,8))
                    rng=np.random.default_rng(20261186+group*100+row_summary['block'])
                    expected=[]
                    for case in rng.permutation(2048):
                        view,image=divmod(int(case),1024)
                        expected.extend((1,view,image,int(m),order) for order,m in enumerate(rng.permutation(5)))
                    memberships=[]
                    for view in range(2):
                        permutation=rng.permutation(1024)
                        for request in range(8):
                            image_rows=permutation[request*128:(request+1)*128]
                            memberships.append({'view':view,'request':request,'rows':image_rows.tolist(),'ids':pool['ids'][image_rows].tolist()})
                            expected.extend((128,view,request,int(m),order) for order,m in enumerate(rng.permutation(5)))
                    if memberships!=read_json(block/'batch-membership.json') or len(rows)!=len(expected):
                        raise ValueError('Batch membership or complete interleaved request count changed.')
                    for r,(batch,view,request,method,order) in zip(rows,expected):
                        if (int(r['batch']),int(r['view']),int(r['request']),r['method'],int(r['order']))!=(batch,view,request,METHODS[method],order):
                            raise ValueError('Formal timing requests do not reproduce the predetermined interleaving.')
                        duration=float(r['milliseconds'])
                        if not np.isfinite(duration) or duration<=0:
                            raise ValueError('A nonfinite or nonpositive request duration entered statistics.')
                        (rebuilt_single if batch==1 else rebuilt_batch)[method,view,request]=duration
                    np.testing.assert_array_equal(rebuilt_single,arrays['single'])
                    np.testing.assert_array_equal(rebuilt_batch,arrays['batch'])
                    single_blocks.append(rebuilt_single); batch_blocks.append(rebuilt_batch); rows_all.extend(rows)
                    if replay_rows is None:
                        replay_rows=rows,read_json(block/'batch-decisions.json'),memberships
                    audited_requests+=len(rows)
            all_single.append(np.stack(single_blocks,1)); all_batch.append(np.stack(batch_blocks,1))
            calls,models=load_calls(training,fitting,group,formal['recipe'])
            rows,batch_decisions,memberships=replay_rows
            for method in METHODS:
                method_rows=[r for r in rows if r['method']==method and int(r['batch'])==1]
                selected_rows=[]
                for view in range(2):
                    for flag in (0,1):
                        subset=[r for r in method_rows if int(r['view'])==view and int(r['called'])==flag]
                        if subset:
                            selected_rows.append(subset[0])
                for row in selected_rows:
                    view,index=int(row['view']),int(row['request'])
                    actual=calls[method](torch.from_numpy(pool['images'][view,index:index+1]))
                    for key,field in (('predictions','prediction'),('accepted','accepted'),('called','called')):
                        if int(actual[key][0])!=int(row[field]):
                            raise ValueError('Reloaded single-image timed decision differs from its saved actual call/output.')
                    replay_checks.append({'domain':domain,'group':group,'method':method,'view':view,'request':index,'batch':1})
                saved=next(r for r in batch_decisions if r['method']==method and r['view']==0 and r['request']==0)
                batch_rows=next(r['rows'] for r in memberships if r['view']==0 and r['request']==0)
                actual=calls[method](torch.from_numpy(pool['images'][0,batch_rows]))
                for key in ('predictions','accepted','called'):
                    np.testing.assert_array_equal(actual[key],saved[key])
                replay_checks.append({'domain':domain,'group':group,'method':method,'view':0,'request':0,'batch':128})
            del calls,models
            torch.cuda.empty_cache()
            print({'cost_audit_group':group,'domain':domain},flush=True)
        single,batched=np.stack(all_single),np.stack(all_batch)
        domain_summary=formal['domains'][domain]
        for method in METHODS:
            for batch in (1,128):
                rows=[r for r in rows_all if r['method']==method and int(r['batch'])==batch]
                values=np.asarray([float(r['milliseconds']) for r in rows])
                point=domain_summary['methods'][method][str(batch)]
                mean=float(np.mean(values,dtype=np.longdouble))
                np.testing.assert_allclose(mean,point['mean_ms'],rtol=3e-13,atol=1e-10)
                np.testing.assert_allclose(np.quantile(values,.95),point['pooled_p95_ms'],rtol=0,atol=1e-10)
                seed_tail=np.mean([np.quantile([float(r['milliseconds']) for r in rows if int(r['group'])==s],.95) for s in range(1,6)])
                np.testing.assert_allclose(seed_tail,point['mean_seed_p95_ms'],rtol=0,atol=1e-10)
                np.testing.assert_allclose(batch*1000/mean,point['throughput_images_s'],rtol=3e-13,atol=1e-10)
                np.testing.assert_allclose(sum(int(r['called']) for r in rows)/(len(rows)*batch),point['call_rate'],rtol=0,atol=1e-15)
                if point['requests']!=len(rows):
                    raise ValueError('Reported cost denominator differs from the complete raw requests.')
        means,tails=replay_draws(single,batched,pool['targets'],cost/f'{domain}-statistics')
        verify_comparisons(domain_summary,means,tails)
        trajectory.add('cost_domain_verified',domain=domain,requests=len(rows_all))
    if formal['cost_pass']!=all(formal['domains'][d]['comparisons']['1']['cost_pass'] for d in ('cinic-valid','stl')):
        raise ValueError('Combined cost verdict differs from the two single-image domain verdicts.')
    write_json(output/'real-weight-replay.json',replay_checks)
    return complete(output,{'kind':config['kind'],'pass':True,'cost_manifest_sha256':config['cost_manifest_sha256'],
                    'raw_requests_reconstructed':audited_requests,'fresh_workers':pids,
                    'all_10000_paired_draws_regenerated':True,'batch128_unit':'whole request',
                    'real_weight_replay_requests':len(replay_checks),'unknown_slow_requests_retained':True},trajectory)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cost','training','fitting','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        audit(args.cost.resolve(),args.training.resolve(),args.fitting.resolve(),args.output.resolve())
