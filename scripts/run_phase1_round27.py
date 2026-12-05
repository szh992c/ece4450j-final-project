"""Run Round 27 Phase 1 sequentially: 2-seed (142, 242) 200-epoch training + full CIFAR-10/10-C evaluation."""

import argparse
import json
from pathlib import Path

from scripts.eval_round27 import evaluate_round27
from src.round27_training import train_round27


PHASE1_JOBS = (
    ('sure_apr_fast', 142),
    ('sure_apr_fast', 242),
    ('sure_apr', 142),
    ('sure_apr', 242),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('outputs/experiments/round27/runs/phase1-20261205'))
    parser.add_argument('--eval-output', type=Path, default=Path('outputs/experiments/round27/runs/phase1-eval-20261205'))
    args = parser.parse_args()

    args.runs.mkdir(parents=True, exist_ok=True)
    for variant, seed in PHASE1_JOBS:
        out_dir = args.runs / f'{variant}-seed-{seed}'
        if (out_dir / 'summary.json').exists():
            print(json.dumps({'event': 'skip_completed', 'variant': variant, 'seed': seed}), flush=True)
            continue
        resume = (out_dir / 'resume.pt').exists()
        train_round27(variant=variant, seed=seed, output=out_dir, smoke=False, resume=resume)

    summary = evaluate_round27(
        runs_dir=args.runs,
        output_dir=args.eval_output,
        variants=('sure_apr', 'sure_apr_fast'),
        seeds=(142, 242),
        bootstrap_repeats=2000,
        bootstrap_seed=20261205,
    )
    print(json.dumps({
        'event': 'phase1_complete',
        'training_seconds': summary['training_seconds'],
        'summary_table': summary['summary_table'],
        'bootstrap_12_corrupted': summary['bootstrap_12_corrupted'],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
