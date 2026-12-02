"""Controlled round22 training and recovery verification using round17 machinery."""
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

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/experiments/round22'
VARIANTS = ('sure', 'pair', 'pair_asymmetric')
SEEDS = (142, 242)


def source_digest():
    result = {}
    for name in ('scripts/run_sure_round22.py', 'src/sure_round22.py', 'src/sure_extensions.py',
                 'src/round17_training.py', 'src/round17_execution.py'):
        result[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return result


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
            raise ValueError('Preflight source changed; use a fresh run directory.')
        return
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_sure_round22')
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError('Gradient checks failed.')
    paths = root / 'preflight'
    continuous, resumed = paths / 'continuous', paths / 'resumed'
    train_one(continuous, 142, 'pair_asymmetric', 'smoke')
    train_one(resumed, 142, 'pair_asymmetric', 'smoke', stop=2)
    train_one(resumed, 142, 'pair_asymmetric', 'smoke')
    a = torch.load(continuous / 'resume.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed / 'resume.pt', map_location='cpu', weights_only=False)
    for key in ('model', 'sgd', 'cosine', 'swa', 'swa_scheduler', 'streams', 'correctness',
                'cpu_rng', 'cuda_rng', 'python_rng', 'numpy_rng', 'epoch', 'best', 'config'):
        same_nested(a[key], b[key])
    receipt.write_text(json.dumps({'source_sha256': source_digest(), 'recovery_exact': True,
                                  'real_cifar': True, 'smoke_epochs': 3}, indent=2), encoding='utf-8')
    print('Real-image preflight and exact recovery passed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='pilot-20261202')
    parser.add_argument('--mode', choices=('preflight', 'train'), default='preflight')
    args = parser.parse_args()
    if not args.run_name.startswith('pilot-') or not args.run_name.replace('-', '').isalnum():
        parser.error('run-name must be an alphanumeric pilot- name')
    execution.BASE = BASE
    root = BASE / 'runs' / args.run_name
    preflight(root)
    if args.mode == 'train':
        for variant in VARIANTS:
            for seed in SEEDS:
                print(f'Training {variant} seed {seed}', flush=True)
                train_one(root / 'training' / variant / f'seed-{seed}', seed, variant, 'pilot')
                print(f'Completed {variant} seed {seed}', flush=True)


if __name__ == '__main__':
    main()
