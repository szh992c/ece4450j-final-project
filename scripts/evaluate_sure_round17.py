"""Evaluate selected round17 pilot or full models using their own final answers."""

import argparse
from pathlib import Path

from src.round17_evaluation import evaluate_pilot, evaluate_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--domain', default='validation')
    parser.add_argument('--seed', type=int, choices=(142, 242))
    args = parser.parse_args()
    if args.domain == 'validation':
        evaluate_pilot(args.training, args.output)
    else:
        if args.seed is None:
            parser.error('Historical evaluation requires --seed.')
        evaluate_history(args.domain, args.seed, args.training, args.output)


if __name__ == '__main__':
    main()
