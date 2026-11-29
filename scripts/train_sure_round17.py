"""Train a declared round17 ablation with same-setting epoch-boundary recovery."""

import argparse
from pathlib import Path

from src.round17_training import train
from src.sure_extensions import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(142, 242), required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--phase', choices=('smoke', 'calibration', 'pilot', 'full'), required=True)
    parser.add_argument('--samples', type=int, choices=(8000, 12000), default=12000)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
