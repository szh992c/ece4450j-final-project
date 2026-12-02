"""Run the round22 training, evaluation and reporting stages in sequence."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='pilot-20261202-v2')
    parser.add_argument('--mode', choices=('all', 'preflight', 'train', 'evaluate', 'report'), default='all')
    parser.add_argument('--evaluation-name', default='evaluation')
    parser.add_argument('--report-name', default='report')
    args = parser.parse_args()
    for value in (args.run_name, args.evaluation_name, args.report_name):
        if not value.replace('-', '').isalnum():
            parser.error('Use simple alphanumeric names with optional hyphens.')
    if not args.run_name.startswith('pilot-'):
        parser.error('Run name must begin with pilot-.')
    root = Path('outputs/experiments/round22/runs') / args.run_name
    evaluation, report = root/args.evaluation_name, root/args.report_name
    def call(*command):
        subprocess.run([sys.executable, '-m', *map(str, command)], check=True)
    if args.mode in ('all', 'preflight', 'train'):
        call('scripts.run_sure_round22', '--run-name', args.run_name, '--mode',
             'preflight' if args.mode == 'preflight' else 'train')
    if args.mode in ('all', 'evaluate'):
        call('scripts.evaluate_sure_round22', '--run', root, '--output', evaluation)
    if args.mode in ('all', 'report'):
        call('scripts.report_sure_round22', '--run', root, '--evaluation', evaluation, '--output', report)


if __name__ == '__main__': main()
