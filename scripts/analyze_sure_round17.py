"""Compute paired near-duplicate-group intervals conditional on two fixed seeds."""

import argparse
from pathlib import Path

from src.round17_statistics import analyze


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--phase', choices=('pilot', 'full'), required=True)
    parser.add_argument('--domain', default='validation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.evaluation, args.output, args.phase, args.domain)
