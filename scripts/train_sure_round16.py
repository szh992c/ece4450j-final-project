"""Train one fixed-recipe SURE member; smoke also exercises SWA and recovery."""

import argparse
from pathlib import Path

from src.round16_training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(142, 242, 342, 442, 542), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
