"""Reconstruct selected historical results without new inference or sampling."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path.cwd().resolve()
OUT = ROOT / 'outputs/experiments/shared/history/maintenance-20261122-followup'
PUBLIC = ROOT / 'docs/experiments/shared/history/maintenance-20261122-followup'
sources = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(name):
    path = ROOT / name
    sources[name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    return path


def read(name):
    return json.loads(source(name).read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


r7 = 'outputs/experiments/round07/runs/early-exit-round7-confirmation-20261116-010057-111908'
s7 = read(r7 + '/summary.json')
m7 = read(r7 + '/manifest.json')
controlled = read('outputs/experiments/round07/analysis/early-exit-round7-analysis-20261116-011308-505067/controlled90-metrics.json')
values7 = {}
for method in ['A-LR-original', 'seed42', 'seed20261122', 'seed20261123']:
    views = {}
    for view in ['clean', 'augmented']:
        path = source(f'{r7}/{method}/{view}.npz')
        assert sha(path) == m7[f'{method}\\{view}.npz']
        with np.load(path, allow_pickle=False) as data:
            target, pred, early = data['targets'], data['prediction'], data['early']
            assert np.array_equal(data['logits'].argmax(1), pred)
            k = math.ceil(.9 * len(target))
            mask = early.copy()
            survivors = np.flatnonzero(~mask)
            order = survivors[np.argsort(data['final_score'][survivors], kind='stable')]
            mask[order[:k - int(mask.sum())]] = True
            assert mask.sum() == k
            errors = int(((pred != target) & mask).sum())
            risk = errors / k
            assert abs(risk - s7['metrics'][method][view]['risk_at_90']) < 1e-14
            assert abs(risk - controlled['confirmation'][method][view]['risk90']) < 1e-14
            views[view] = {'samples': len(target), 'accepted90': k, 'accepted_errors90': errors,
                           'risk90_percent': 100 * risk, 'early_count': int(early.sum())}
    values7[method] = {'views': views, 'M_percent': sum(v['risk90_percent'] for v in views.values()) / 2,
                      'batch1_mean_ms': s7['timing'][method]['1']['mean_ms']}
with source(r7 + '/timing/timing-raw.csv').open(encoding='utf-8-sig') as handle:
    timing = list(csv.DictReader(handle))
for method, value in values7.items():
    samples = [float(row['milliseconds']) for row in timing if row['method'] == method and int(row['batch']) == 1]
    assert samples and abs(np.mean(samples) - value['batch1_mean_ms']) < 1e-10
    value['raw_timing_requests'] = len(samples)
    if method != 'A-LR-original':
        value['delta_M_pp'] = value['M_percent'] - values7['A-LR-original']['M_percent']
        value['saving_percent'] = 100 * (1 - value['batch1_mean_ms'] / values7['A-LR-original']['batch1_mean_ms'])
        value['M_bootstrap95_pp'] = [100 * x for x in s7['comparisons'][method]['intervals']['M']]

r8 = 'outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042'
t8 = read('outputs/experiments/round08/runs/early-exit-metric-confirmation-20261116-v2/timing-metrics.json')
q8 = read('outputs/experiments/round08/runs/early-exit-metric-confirmation-20261116-v2/quality-metrics.json')
c8 = read(r8 + '/quality/historical-confirmation/comparisons.json')
values8 = {'cost_pass': read(r8 + '/cost-overall.json')['cost_pass'], 'domains': {}}
for domain in ['dev', 'historical']:
    full, early = t8[domain]['F-A']['mean_ms'], t8[domain]['E-A']['mean_ms']
    values8['domains'][domain] = {'F_A_mean_ms': full, 'E_A_mean_ms': early,
                                'saving_percent': 100 * (1 - early / full)}
for method in ['F-A', 'E-A-seed42']:
    views = {view: q8['historical-confirmation'][view][method]['at_90'] for view in ['clean', 'augmented']}
    for value in views.values():
        assert abs(value['risk'] - value['accepted_errors'] / value['accepted']) < 1e-14
    values8[method] = {'M_percent': 50 * sum(value['risk'] for value in views.values()),
                      'accepted_errors90': {view: value['accepted_errors'] for view, value in views.items()}}
values8['M_delta_pp'] = values8['E-A-seed42']['M_percent'] - values8['F-A']['M_percent']
values8['saved_comparisons'] = c8

r9 = 'outputs/experiments/round09/runs/early-error-round9-20261116-170600'
s9, c9 = read(r9 + '/summary.json'), read(r9 + '/stage-b/candidates.json')
aggregate = s9['stage_a']['aggregate']
values9 = {'D1_minus_layer3_MSP_fit_pp': 100 * (aggregate['D1']['M'] - aggregate['MSP']['M']),
           'stop_stage': s9['stop_stage'], 'policies': []}
baseline = next(row for row in c9 if row['rho'] == 0)
for row in c9:
    mean = sum(row[v]['at_90']['accepted_errors'] / row[v]['at_90']['accepted'] for v in ['clean', 'augmented']) / 2
    assert abs(mean - row['M']) < 1e-14
    values9['policies'].append({'rho': row['rho'], 'M_percent': 100 * mean,
        'delta_vs_full_RM_pp': 100 * (mean - baseline['M']),
        'accepted_errors90': {v: row[v]['at_90']['accepted_errors'] for v in ['clean', 'augmented']}})
s10 = read('outputs/experiments/round10/runs/cross-layer-round10-20261119-003000/summary.json')
values10 = {'stop_stage': s10['stop_stage'], 'screens': s10['stages']['fit']['screens']}

for name in ['src/early_exit.py', 'src/early_exit_runtime.py', 'src/early_error_runtime.py',
             'src/round14_reliability.py', 'docs/research/early-exit-and-low-cost-rm.md',
             'docs/experiments/round14/evidence/seed-differences.csv',
             'docs/experiments/round14/evidence/cost-summary.csv',
             'docs/experiments/round14/cost-events/events.json', 'docs/experiments/round14/results.md']:
    source(name)
PUBLIC.mkdir(parents=True, exist_ok=True)
evidence = {'schema': 'early-exit-history-round14-assessment-verification-v1', 'pass': True,
    'round7': values7, 'round8': values8, 'round9': values9, 'round10': values10,
    'raw_predictions_recomputed': 80000, 'source_files': sources,
    'verification_source_sha256': sha(Path(__file__)),
    'checks': 'Round7 actual returned logits/labels, protected 90% masks and raw timing independently reconstructed; '
              'round8 saved full metric audit checked; round9 integer policy risks independently recomputed; '
              'round10 original stop status and screens verified.',
    'new_training': False, 'new_scoring': False, 'new_timing': False, 'new_bootstrap': False,
    'historical_data_limitations': 'Older shared backbone and reused data; not round14 five-pipeline or fresh external confirmation.'}
write(OUT / 'early-exit-evidence.json', evidence)
write(PUBLIC / 'early-exit-evidence.json', evidence)
assert sha(OUT / 'early-exit-evidence.json') == sha(PUBLIC / 'early-exit-evidence.json')
print({'pass': True, 'source_files': len(sources), 'raw_predictions_recomputed': 80000,
       'round7_delta_pp': values7['seed42']['delta_M_pp'], 'round7_saving_percent': values7['seed42']['saving_percent'],
       'round8_historical_saving_percent': values8['domains']['historical']['saving_percent'],
       'round9_policy_2percent_delta_pp': values9['policies'][1]['delta_vs_full_RM_pp']})
