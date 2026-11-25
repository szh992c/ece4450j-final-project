"""Read-only compatibility entry for completed round14, using its original source set."""

import argparse
from pathlib import Path

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT,verify_completed,verify_sources


def verify(output):
    if output.parent!=ROOT/'outputs/experiments/round14/runs':
        raise ValueError('Completed round14 verification requires its original direct run directory.')
    summary=verify_completed(output)
    config=read_json(output/'config.json')
    if summary.get('kind')!='round14-complete-audited-pipelines-v1' or summary['complete_members']!=15:
        raise ValueError('This compatibility entry only verifies fully completed round14 experiments.')
    if read_json(output/'status.json')['status']!='complete' or summary['source_sha256']!=config['source_sha256']:
        raise ValueError('Original round14 completion status or source configuration changed.')
    verify_sources(config['source_sha256'])
    paths={name:ROOT/relative for name,relative in config['paths'].items()}
    sources=ROOT/config['sources'];training=ROOT/config['training']
    if digest(sources/'summary.json')!=config['sources_summary_sha256'] or digest(sources/'split-manifest.json')!=config['split_sha256']:
        raise ValueError('The original round14 source inclusion or grouped split changed.')
    for path in (sources,training,paths['fitting'],paths['evaluation'],paths['analysis'],paths['benchmark']):
        verify_completed(path)
    if verify_completed(training)['complete_members']!=15:
        raise ValueError('Original round14 trained member count changed.')
    return {'pass':True,'original_sources':len(config['source_sha256']),'members':15,
            'manifest_sha256':digest(output/'manifest.json'),'new_training':False,'new_scoring':False,'new_timing':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/experiments/round14/runs/continuation-20261121')
    args=parser.parse_args()
    print(verify(args.output.resolve()),flush=True)
