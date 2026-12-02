"""Run or resume the fixed Round25 looped-CNN experiment."""

import argparse
import re

from src.round25_pipeline import BASE, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='pilot-20261205')
    parser.add_argument('--mode', choices=('all', 'preflight', 'train', 'fit-head',
                                            'evaluate', 'benchmark', 'report'), default='all')
    args = parser.parse_args()
    if not re.fullmatch(r'pilot-[a-zA-Z0-9-]+', args.run_name):
        parser.error('Use a single run directory name beginning with pilot-.')
    run(BASE / 'runs' / args.run_name, args.mode)


if __name__ == '__main__':
    main()
