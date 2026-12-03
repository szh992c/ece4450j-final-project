"""Round 26 tunable asymmetric ranking training and recovery verification."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import src.round17_execution as execution
from src.round17_training import train
from src.round19_training import same_nested


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'outputs/experiments/round26'
NEW_VARIANTS = (
    'pair_alpha025', 'pair_bidir_downweight', 'crl_oneway', 'crl_alpha025',
    'crl_bidir_downweight',
)
SEEDS = (142, 242)
REFERENCE_RUN = ROOT / 'outputs/experiments/round22/runs/pilot-20261202-v2/training'


def source_digest():
    names = (
        'scripts/rounds/round26/run_sure_round26.py', 'src/sure_round22.py',
        'src/sure_round26.py', 'src/sure_extensions.py', 'src/round17_training.py',
        'src/round17_execution.py',
    )
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def train_one(path, seed, variant, phase, stop=None):
    if (path / 'summary.json').is_file():
        from src.experiment_utils import verify_run
        return verify_run(path)
    resume = path.exists() and (path / 'resume.pt').exists()
    args = SimpleNamespace(output=path, seed=seed, variant=variant, phase=phase,
                           samples=12000, resume=resume, stop_after_epoch=stop,
                           round22_diagnostics=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / (path.name + '.console.log')).open('a', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log):
            return train(args)


def preflight(root):
    receipt = root / 'preflight' / 'verification.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        if saved['source_sha256'] != source_digest():
            raise ValueError('Round 26 preflight source changed; use a fresh run directory.')
        return
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_sure_round26')
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError('Round 26 gradient checks failed.')
    paths = root / 'preflight'
    continuous = paths / 'pair-alpha025-continuous'
    resumed = paths / 'pair-alpha025-resumed'
    crl = paths / 'crl-alpha025-continuous'
    train_one(continuous, 142, 'pair_alpha025', 'smoke')
    train_one(resumed, 142, 'pair_alpha025', 'smoke', stop=2)
    train_one(resumed, 142, 'pair_alpha025', 'smoke')
    train_one(crl, 142, 'crl_alpha025', 'smoke')
    a = torch.load(continuous / 'resume.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed / 'resume.pt', map_location='cpu', weights_only=False)
    for key in ('model', 'sgd', 'cosine', 'swa', 'swa_scheduler', 'streams', 'correctness',
                'cpu_rng', 'cuda_rng', 'python_rng', 'numpy_rng', 'epoch', 'best', 'config'):
        same_nested(a[key], b[key])
    for path, variant in ((continuous, 'pair_alpha025'), (crl, 'crl_alpha025')):
        history = [json.loads((path / 'history.json').read_text(encoding='utf-8'))]
        if not history or not history[0]:
            raise RuntimeError(f'Preflight history is empty for {variant}')
    receipt.write_text(json.dumps({
        'source_sha256': source_digest(), 'recovery_exact': True, 'real_cifar': True,
        'smoke_epochs': 3, 'routes_checked': ('pair_alpha025', 'crl_alpha025'),
    }, indent=2), encoding='utf-8')
    print('Real-image round 26 preflight, exact recovery and route checks passed.', flush=True)


def train_matrix(root):
    for variant in NEW_VARIANTS:
        for seed in SEEDS:
            print(f'Training round26 {variant} seed {seed}', flush=True)
            train_one(root / 'training' / variant / f'seed-{seed}', seed, variant, 'pilot')
            print(f'Completed round26 {variant} seed {seed}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='pilot-alpha025-v1')
    parser.add_argument('--mode', choices=('preflight', 'train'), default='preflight')
    args = parser.parse_args()
    if not args.run_name.startswith('pilot-') or not args.run_name.replace('-', '').isalnum():
        parser.error('run-name must be an alphanumeric pilot- name')
    execution.BASE = BASE
    root = BASE / 'runs' / args.run_name
    preflight(root)
    if args.mode == 'train':
        train_matrix(root)


if __name__ == '__main__':
    main()
