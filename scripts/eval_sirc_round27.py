"""CLI entry point for Round 27 Phase 0: zero-training SIRC evaluation on Round 16 SURE weights."""

import argparse
import json
from pathlib import Path

from src.round27_sirc_eval import SEEDS, run_sirc_phase0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261205)
    args = parser.parse_args()
    summary = run_sirc_phase0(
        args.output,
        seeds=tuple(args.seeds),
        bootstrap_repeats=args.bootstrap_repeats,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(json.dumps({
        'summary_table': summary['summary_table'],
        'bootstrap_12_corrupted': summary['bootstrap_12_corrupted'],
        'gate_verdicts': summary['gate_verdicts'],
        'max_logit_drift_vs_round16': summary['max_logit_drift_vs_round16'],
    }, indent=2))


if __name__ == '__main__':
    main()
