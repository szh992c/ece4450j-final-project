"""Evaluate the frozen Round 26 matrix and render its paired report."""

import argparse

from src.sure_round26_evaluation import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='outputs/experiments/round26/runs/pilot-alpha025-v1')
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-timing', action='store_true')
    args = parser.parse_args()
    run(args.run, args.output, args.skip_timing)


if __name__ == '__main__':
    main()
