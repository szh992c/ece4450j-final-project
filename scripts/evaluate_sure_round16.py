"""Recompute baseline references or compare one SURE seed on a frozen domain."""

import argparse
from pathlib import Path

from src.round16_evaluation import baseline_comparison, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--domain', default='selection')
    p.add_argument('--group', type=int, choices=range(1, 6), default=1)
    p.add_argument('--training', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.baseline:
        baseline_comparison(args.output)
    elif args.training is None:
        p.error('--training is required for SURE evaluation')
    else:
        evaluate(args.domain, args.group, args.training, args.output)


if __name__ == '__main__':
    main()
