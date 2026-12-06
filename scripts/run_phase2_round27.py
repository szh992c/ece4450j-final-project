"""Run Round 27 Phase 2: 5-seed alignment for sure_apr, full evaluation, GPU timing, and independent audit."""

import argparse
import json
from pathlib import Path

from scripts.audit_round27 import run_audit
from scripts.eval_round27 import evaluate_round27
from src.round27_timing import run_timing_benchmark
from src.round27_training import ALLOWED_SEEDS, train_round27


PHASE2_TRAIN_SEEDS = (342, 442, 542)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1-runs', type=Path, default=Path('outputs/experiments/round27/runs/phase1-20261205'))
    parser.add_argument('--phase2-runs', type=Path, default=Path('outputs/experiments/round27/runs/phase2-20261206'))
    parser.add_argument('--eval-output', type=Path, default=Path('outputs/experiments/round27/runs/phase2-eval-20261206'))
    parser.add_argument('--timing-output', type=Path, default=Path('outputs/experiments/round27/runs/phase2-timing-20261206'))
    parser.add_argument('--audit-output', type=Path, default=Path('outputs/experiments/round27/runs/phase2-audit-20261206.json'))
    parser.add_argument('--timing-originals', type=int, default=200)
    parser.add_argument('--timing-repeats', type=int, default=3)
    args = parser.parse_args()

    args.phase2_runs.mkdir(parents=True, exist_ok=True)
    for seed in PHASE2_TRAIN_SEEDS:
        out_dir = args.phase2_runs / f'sure_apr-seed-{seed}'
        if (out_dir / 'summary.json').exists():
            print(json.dumps({'event': 'skip_completed', 'variant': 'sure_apr', 'seed': seed}), flush=True)
            continue
        resume = (out_dir / 'resume.pt').exists()
        train_round27(variant='sure_apr', seed=seed, output=out_dir, smoke=False, resume=resume)

    runs_dirs = (args.phase1_runs, args.phase2_runs)

    if (args.eval_output / 'summary.json').exists():
        print(json.dumps({'event': 'skip_completed_eval', 'dir': str(args.eval_output)}), flush=True)
    else:
        evaluate_round27(
            runs_dir=runs_dirs,
            output_dir=args.eval_output,
            variants=('sure_apr',),
            seeds=ALLOWED_SEEDS,
            bootstrap_repeats=2000,
            bootstrap_seed=20261205,
            include_r16_sirc=True,
        )

    if (args.timing_output / 'timing-summary.json').exists():
        print(json.dumps({'event': 'skip_completed_timing', 'dir': str(args.timing_output)}), flush=True)
    else:
        run_timing_benchmark(
            runs_dirs=runs_dirs,
            output_dir=args.timing_output,
            seeds=ALLOWED_SEEDS,
            num_originals=args.timing_originals,
            repeats=args.timing_repeats,
            warmup_batches=50,
        )

    audit_report = run_audit(
        runs_dirs=runs_dirs,
        eval_dir=args.eval_output,
        timing_dir=args.timing_output,
        output_path=args.audit_output,
    )
    print(json.dumps({'event': 'phase2_complete', 'audit_pass': audit_report['pass']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
