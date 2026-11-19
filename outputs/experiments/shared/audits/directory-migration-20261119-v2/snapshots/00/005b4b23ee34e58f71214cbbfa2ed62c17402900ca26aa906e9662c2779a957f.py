"""Conditional cost report using round-eight paired workload and equal outputs."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import torch

from src.early_exit_timing import timing_intervals
from src.evaluate_baselines import file_sha256, write_csv, write_json


METHODS = ('RM-Clean', 'candidate')


def worker(output, dataset, start_block):
    from scripts.run_cross_layer_round10 import (ROOT, ROUND8, arrays, context, frozen_models,
                                                read_json, verify_frozen)
    if not (output/'confirmation/summary.json').exists() or not read_json(output/'confirmation/summary.json')['pass']:
        raise ValueError('Timing workers require independently confirmed quality before input access.')
    frozen, models = frozen_models(output)
    candidate = f'{frozen["family"]}-42'
    runtime, state, _ = context()
    runtime.scorer = models[candidate]
    cutoffs = read_json(output/'policy/cutoffs.json')
    runtime.cutoffs = {'RM-Clean':cutoffs['formal_rm'], 'candidate':cutoffs[candidate]}
    heads = {name:{key:value.cpu().clone() for key,value in head.state_dict().items()}
             for name,head in runtime.heads.items()}
    source = ROUND8/f'{dataset}-inputs.npz'
    frozen_source = read_json(output/'config.json')['input_sha256'].get(str(source.resolve()))
    if frozen_source is None or frozen_source != file_sha256(source):
        raise ValueError('Timing pool is not bound to the frozen run inputs.')
    data=arrays(source)
    folder=output/'timing'/f'{dataset}-blocks{start_block}-{start_block+4}'
    folder.mkdir(parents=True,exist_ok=False)
    ids,targets=data['ids'][:1024],data['targets'][:1024]
    images=[torch.from_numpy(data[v][:1024]) for v in ('clean','augmented')]
    timing=np.zeros((2,5,2,len(ids)))
    rows,batches=[],[]
    for local in range(5):
        block=start_block+local
        rng=np.random.default_rng(20261132+block)
        for method in METHODS:
            for i in range(50):runtime.infer(images[i%2][i%len(ids):i%len(ids)+1],method)
            for i in range(10):runtime.infer(images[i%2][:128],method)
        for case in rng.permutation(2*len(ids)):
            view,row=divmod(int(case),len(ids))
            predictions=[]
            for order,index in enumerate(rng.permutation(2)):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                begin=time.perf_counter_ns()
                result=runtime.infer(images[view][row:row+1],METHODS[index])
                torch.cuda.synchronize()
                ms=(time.perf_counter_ns()-begin)/1e6
                timing[index,local,view,row]=ms
                predictions.append(result['prediction'])
                rows.append({'method':METHODS[index],'block':block,'batch':1,'view':view,
                    'original_image_id':int(ids[row]),'order':order,'milliseconds':ms,
                    'prediction':int(result['prediction'][0]),'accepted':bool(result['accepted'][0]),
                    'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
            np.testing.assert_array_equal(*predictions)
        for view in range(2):
            membership=rng.permutation(len(ids))
            for iteration in range(20):
                chosen=membership[np.arange(iteration*128,(iteration+1)*128)%len(ids)]
                batches.append({'block':block,'view':view,'iteration':iteration,'ids':ids[chosen].tolist()})
                predictions=[]
                for order,index in enumerate(rng.permutation(2)):
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    begin=time.perf_counter_ns()
                    result=runtime.infer(images[view][chosen],METHODS[index])
                    torch.cuda.synchronize()
                    ms=(time.perf_counter_ns()-begin)/1e6
                    predictions.append(result['prediction'])
                    rows.append({'method':METHODS[index],'block':block,'batch':128,'view':view,
                        'original_image_id':None,'order':order,'milliseconds':ms,
                        'prediction':None,'accepted':int(result['accepted'].sum()),
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
                np.testing.assert_array_equal(*predictions)
        print(json.dumps({'cost_pool':dataset,'completed_block':block}),flush=True)
    verify_frozen(runtime,state,heads)
    write_csv(folder/'timing-raw.csv',rows)
    write_json(folder/'batch-membership.json',batches)
    np.savez_compressed(folder/'paired-timing.npz',values=timing,ids=ids,targets=targets,methods=np.array(METHODS))
    write_json(folder/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(),'source_sha256':file_sha256(source),
        'input_boundary':'resident CPU uint8/float32 to CPU prediction/acceptance; includes preprocessing, transfers, two side heads and scoring',
        'decoder_and_queue_included':False,'fixed_quality_passed_before_timing':True})


def benchmark(output):
    from scripts.run_cross_layer_round10 import ROOT, read_json
    if not read_json(output/'confirmation/summary.json')['pass']:
        raise ValueError('Cost reporting requires independently confirmed quality.')
    results={}
    for dataset in ('dev','historical'):
        for start in (0,5):
            command=[sys.executable,'-m','scripts.benchmark_cross_layer_round10','--output',str(output),
                     '--dataset',dataset,'--start-block',str(start)]
            log=output/f'timing-{dataset}-blocks{start}.log'
            with log.open('w',encoding='utf-8') as handle:
                subprocess.run(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        parts=[]
        batch_values={name:[] for name in METHODS}
        from csv import DictReader
        for start in (0,5):
            folder=output/'timing'/f'{dataset}-blocks{start}-{start+4}'
            with np.load(folder/'paired-timing.npz',allow_pickle=False) as data:
                parts.append(data['values'].copy())
                if start==0:
                    targets=data['targets'].copy()
                    ids=data['ids'].copy()
                    methods=data['methods'].copy()
                else:
                    np.testing.assert_array_equal(data['targets'],targets)
                    np.testing.assert_array_equal(data['ids'],ids)
                    np.testing.assert_array_equal(data['methods'],methods)
            with (folder/'timing-raw.csv').open(encoding='utf-8',newline='') as handle:
                for row in DictReader(handle):
                    if row['batch']=='128':batch_values[row['method']].append(float(row['milliseconds']))
        values=np.concatenate(parts,axis=1)
        means,tails=timing_intervals(values,targets,draws=10000,seed=20261146)
        np.savez_compressed(output/'timing'/f'{dataset}-bootstrap.npz',means=means,p95=tails)
        results[dataset]={name:{'mean_ms':float(values[j].mean()),'p50_ms':float(np.median(values[j])),
            'p95_ms':float(np.quantile(values[j],.95)), 'batch128_ips':float(128000/np.mean(batch_values[name])),
            'mean_interval':np.quantile(means[:,j],[.025,.975]).tolist(),
            'p95_interval':np.quantile(tails[:,j],[.025,.975]).tolist()} for j,name in enumerate(METHODS)}
        results[dataset]['candidate_mean_increase_interval']=np.quantile(means[:,1]/means[:,0]-1,[.025,.975]).tolist()
    write_json(output/'timing/summary.json',results)
    return {'measured':True,'pools':['dev','historical'],'performance_gate':None,
            'report_only':True,'paired_calls':2*10*(2048+40)*2}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',choices=('dev','historical'),required=True)
    parser.add_argument('--start-block',type=int,choices=(0,5),required=True)
    args=parser.parse_args()
    worker(args.output,args.dataset,args.start_block)


if __name__=='__main__':main()
