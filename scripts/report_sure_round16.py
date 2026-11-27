"""Export small round16 evidence tables and check them against predictions and raw timing."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv
from src.round14_data import read_json
from src.round16_evaluation import CORRUPTION_DOMAINS, HISTORICAL, METHODS
from src.round16_execution import DOCS, completed


def export(run, destination):
    status = read_json(run / 'status.json')
    if status['state'] != 'complete' or digest(run / 'results.md') != status['report_sha256']:
        raise ValueError('Report export requires the complete, matching round16 result.')
    gate = completed(run / 'screening')
    domains = ('selection', *HISTORICAL, *CORRUPTION_DOMAINS) if gate['expand'] else ('selection',)
    metrics, intervals, timing = [], [], []
    for domain in domains:
        views = ('clean',) if domain in CORRUPTION_DOMAINS else ('clean', 'augmented')
        for group in range(1, 3 if domain == 'selection' else 6):
            evaluation = run / 'evaluation' / domain / f'group-{group}'
            receipt = completed(run / 'audits' / domain / f'group-{group}')
            audit_config = read_json(run / 'audits' / domain / f'group-{group}/config.json')
            if not receipt['pass'] or digest(evaluation / 'summary.json') != audit_config['evaluation_summary_sha256']:
                raise ValueError(f'Audit mismatch: {domain}, group {group}')
            result = read_json(evaluation / 'summary.json')
            for method in METHODS:
                for view in views:
                    row = result['metrics'][method][view]
                    checked = receipt['points'][method][view]
                    fields = ('accuracy', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95')
                    assert all(checked[key] == row[key] for key in fields)
                    high = row['high_confidence']
                    assert checked['high_confidence_errors'] == high['errors']
                    metrics.append({'domain': domain, 'seed': result['seed'], 'method': method,
                                    'view': 'corrupted' if len(views) == 1 else view,
                                    'samples': row['samples'], **{key: row[key] for key in fields},
                                    'M': result['metrics'][method]['M'] if len(views) == 2 else '',
                                    'accepted_at_90': row['accepted_at_90'],
                                    'accepted_errors_at_90': row['accepted_errors_at_90'],
                                    'high_confidence_predictions': high['predictions'],
                                    'high_confidence_errors': high['errors'],
                                    'high_confidence_accepted_errors_at_90': high['accepted_errors_at_90']})
        if domain == 'selection':
            continue
        directory = run / 'statistics' / domain
        stats = completed(directory)
        with np.load(directory / 'bootstrap/draws.npz', allow_pickle=False) as archive:
            risk, accuracy = archive['risk'], archive['accuracy']
        for reference in METHODS[:3]:
            for key, row in stats['comparisons']['SURE minus ' + reference].items():
                view_index = {'clean': 0, 'augmented': 1, 'M': 2, 'corrupted': 0}[key.removesuffix('_accuracy')]
                draws = accuracy if key.endswith('_accuracy') else risk
                delta = draws[:, METHODS.index('SURE'), view_index] - draws[:, METHODS.index(reference), view_index]
                assert len(delta) == stats['draws'] == 10000
                np.testing.assert_array_equal(np.quantile(delta, [.025, .975]), row['paired_group_bootstrap95'])
                intervals.append({'domain': domain, 'reference': reference, 'measure': key,
                                  **dict(zip(('seed_142', 'seed_242', 'seed_342', 'seed_442', 'seed_542'), row['per_seed'])),
                                  'mean': row['mean'], 'last_three_mean': row['remaining_mean'],
                                  't95_low': row['t95'][0], 't95_high': row['t95'][1],
                                  'bootstrap95_low': row['paired_group_bootstrap95'][0],
                                  'bootstrap95_high': row['paired_group_bootstrap95'][1]})
    for group in range(1, 6 if gate['expand'] else 3):
        directory = run / 'cost' / f'group-{group}'
        result = completed(directory)
        with (directory / 'requests.csv').open(encoding='utf-8', newline='') as f:
            requests = list(csv.DictReader(f))
        assert len(requests) == result['requests']
        for method in METHODS:
            for size in (1, 128):
                row = result['costs'][method][str(size)]
                values = [float(r['milliseconds']) for r in requests if r['method'] == method and int(r['batch_size']) == size]
                assert len(values) == row['requests']
                np.testing.assert_array_equal([np.mean(values), np.quantile(values, .95)], [row['mean_ms'], row['p95_ms']])
                timing.append({'seed': result['seed'], 'method': method, 'batch_size': size, **row})
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'metrics.csv', metrics)
    if intervals:
        write_csv(destination / 'paired-intervals.csv', intervals)
    write_csv(destination / 'cost.csv', timing)
    print(f'Exported {len(metrics)} metric rows, {len(intervals)} interval rows, {len(timing)} cost rows.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=DOCS / 'evidence')
    args = parser.parse_args()
    export(args.run, args.output)
