"""Finish gated training, statistics, timing and reporting for a completed pilot."""

import argparse
from pathlib import Path

from scripts.run_sure_round17 import child, full
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round16_evaluation import HISTORICAL, CORRUPTION_DOMAINS
from src.round17_execution import BASE, bounded, completed, now, WakeGuard


def finish(run_root):
    run_root = bounded(run_root)
    status_path = run_root / 'status.json'
    pilot = completed(run_root / 'pilot-gate')
    logs = run_root / 'commands'
    phase = 'post-pilot'

    def status(state, **details):
        write_json(status_path, {'state': state, 'phase': phase, 'updated': now(), 'pilot_gate': pilot['gate'], **details})

    with WakeGuard():
        try:
            status('running')
            full_result = None
            if pilot['gate']['proceed']:
                phase = 'full'
                status('running')
                full_result = full(run_root)
            phase = 'actual weights and sampling verification'
            status('running')
            child('verify_sure_round17', ['--run', run_root], run_root / 'verification', logs, 'actual-weights-verification')
            phase = 'paired group statistics'
            status('running')
            child('analyze_sure_round17', ['--evaluation', run_root / 'pilot/evaluation', '--phase', 'pilot'],
                  run_root / 'pilot/statistics/validation', logs, 'pilot-statistics-validation')
            child('audit_sure_round17', ['--statistics', run_root / 'pilot/statistics/validation'],
                  run_root / 'pilot/audits/statistics/validation', logs, 'pilot-statistics-audit-validation')
            if full_result is not None:
                for domain in ('selection', *HISTORICAL, *CORRUPTION_DOMAINS):
                    child('analyze_sure_round17', ['--evaluation', run_root / 'full/evaluation', '--phase', 'full', '--domain', domain],
                          run_root / 'full/statistics' / domain, logs, f'full-statistics-{domain}')
                    child('audit_sure_round17', ['--statistics', run_root / 'full/statistics' / domain],
                          run_root / 'full/audits/statistics' / domain, logs, f'full-statistics-audit-{domain}')
            phase = 'inference cost'
            status('running')
            for training_phase in (('pilot', 'full') if full_result is not None else ('pilot',)):
                for seed in (142, 242):
                    child('benchmark_sure_round17', ['--training', run_root / training_phase / 'training',
                                                     '--phase', training_phase, '--seed', seed],
                          run_root / training_phase / 'cost' / f'seed-{seed}', logs, f'{training_phase}-cost-{seed}')
                    child('audit_sure_round17_cost', ['--run', run_root, '--phase', training_phase, '--seed', seed],
                          run_root / training_phase / 'audits/cost' / f'seed-{seed}', logs,
                          f'{training_phase}-cost-audit-{seed}')
            phase = 'report'
            status('running')
            result = child('report_sure_round17', ['--run', run_root], run_root / 'delivery', logs, 'report')
            phase = 'complete'
            status('complete', delivery_summary_sha256=digest(run_root / 'delivery/summary.json'),
                   report_sha256=digest(run_root / 'delivery/results.md'),
                   full_gate=full_result['gate'] if full_result is not None else None,
                   training_runs=result['pilot_training_runs'] + result['full_training_runs'])
        except Exception as error:
            status('failed', error=type(error).__name__, message=str(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=BASE / 'runs/experiment-20261129')
    args = parser.parse_args()
    finish(args.run)
