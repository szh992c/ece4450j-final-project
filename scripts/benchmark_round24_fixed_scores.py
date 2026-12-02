"""Measure paired GPU cost for Round 24 fixed-answer SURE scorers."""

import argparse
from pathlib import Path

from src.round24_cost import finalize_recover, preflight, rebuild_report, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('all', 'preflight', 'benchmark', 'report', 'recover'), default='all')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == 'preflight':
        preflight(output)
    elif args.mode == 'benchmark':
        run_benchmark(output)
    elif args.mode == 'report':
        rebuild_report(output)
    elif args.mode == 'recover':
        finalize_recover(output)
    else:
        run_benchmark(output)


if __name__ == '__main__':
    main()
