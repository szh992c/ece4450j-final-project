"""CLI entry point for Round 27 Phase 2 unified CPU-to-CPU GPU inference timing."""

import argparse
import json
from pathlib import Path

from src.round27_timing import run_timing_benchmark
from src.round27_training import ALLOWED_SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', choices=ALLOWED_SEEDS, default=list(ALLOWED_SEEDS))
    parser.add_argument('--originals', type=int, default=200)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=50)
    args = parser.parse_args()
    summary = run_timing_benchmark(
        runs_dirs=args.runs,
        output_dir=args.output,
        seeds=tuple(args.seeds),
        num_originals=args.originals,
        repeats=args.repeats,
        warmup_batches=args.warmup,
    )
    print(json.dumps(summary['method_means'], indent=2))


if __name__ == '__main__':
    main()
