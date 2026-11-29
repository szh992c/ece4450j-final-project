"""Run or resume the fixed round19 SURE pilot on one GPU."""

import argparse
import re

from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round15_execution import WakeGuard
from src.round17_training import training_data
from src.round19_training import BASE, check_baseline, smoke_matrix, train
from src.sure_round19 import SEEDS, VARIANTS


def run(root, mode):
    with WakeGuard():
        if mode != 'evaluate':
            if not (root / 'smoke/verification.json').exists():
                smoke_matrix(root / 'smoke')
            data_info = training_data('pilot', 12000)
            baseline_path = root / 'baseline.json'
            baseline = {str(seed): check_baseline(seed, data_info) for seed in SEEDS}
            if baseline_path.exists():
                if read_json(baseline_path) != baseline:
                    raise ValueError('Round17 baseline receipt no longer matches.')
            else:
                write_json(baseline_path, baseline)
            print('Verified both round17 baselines and the real-image training smoke.', flush=True)
            if mode == 'preflight':
                return
            for variant in VARIANTS[1:]:
                for seed in SEEDS:
                    train(root / f'training/{variant}/seed-{seed}', variant, seed, data_info)
        if mode != 'train':
            from src.round19_evaluation import evaluate
            evaluate(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='pilot-20261129')
    parser.add_argument('--mode', choices=('all', 'preflight', 'train', 'evaluate'), default='all')
    args = parser.parse_args()
    if not re.fullmatch(r'pilot-[a-zA-Z0-9-]+', args.run_name):
        parser.error('Use a single run directory name beginning with pilot-.')
    root = BASE / 'runs' / args.run_name
    if root.resolve() != root or BASE.resolve() != BASE:
        raise ValueError('Round19 outputs must use the native experiment directory.')
    run(root, args.mode)


if __name__ == '__main__':
    main()
