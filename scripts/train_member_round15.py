"""Train one approved round15 teacher or auxiliary; never overwrite a completed run."""

import argparse
from pathlib import Path

from src.round15_training import train


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', type=int, required=True, choices=range(1, 6))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--role', required=True, choices=('teacher', 'weighted', 'light'))
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    train(parser.parse_args())
