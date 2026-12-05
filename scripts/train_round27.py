"""CLI entry point for Round 27 training (sure_apr / sure_apr_fast)."""

import argparse
import json
from pathlib import Path

from src.round27_training import ALLOWED_SEEDS, VARIANTS, train_round27


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--seed', type=int, choices=ALLOWED_SEEDS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    args = parser.parse_args()
    summary = train_round27(
        variant=args.variant,
        seed=args.seed,
        output=args.output,
        smoke=args.smoke,
        resume=args.resume,
        stop_after_epoch=args.stop_after_epoch,
    )
    print(json.dumps({
        'variant': args.variant,
        'seed': args.seed,
        'selected_epoch': summary.get('selected_epoch'),
        'validation': summary.get('validation'),
        'training_seconds': summary.get('training_seconds'),
    }, indent=2))


if __name__ == '__main__':
    main()
