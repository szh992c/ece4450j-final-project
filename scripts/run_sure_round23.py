"""Run the frozen round23 new-corruption generalization check."""

import argparse
from pathlib import Path

from src.sure_round23 import continue_run, run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('all', 'continue'), default='all')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--skip-timing', action='store_true')
    args = parser.parse_args()
    if args.mode == 'continue':
        if args.source is None:
            raise ValueError('Continue mode requires --source.')
        continue_run(args.source.resolve(), args.output.resolve(), args.skip_timing)
        return
    run(args.output.resolve(), args.skip_timing)


if __name__ == '__main__':
    main()
