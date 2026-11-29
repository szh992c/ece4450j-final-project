"""Execute smoke, calibrated eight-way pilots and the gated two-seed full phase."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round16_evaluation import HISTORICAL, CORRUPTION_DOMAINS
from src.round17_evaluation import gate
from src.round17_execution import ROOT, BASE, DOCS, bindings, bounded, start, complete, completed, now, WakeGuard
from src.sure_extensions import VARIANTS, LABELS


def run_stage(module, arguments, logs, stage):
    logs.mkdir(parents=True, exist_ok=True)
    attempt = len(list(logs.glob(f'{stage}-*-command.json'))) + 1
    stem = logs / f'{stage}-{attempt:03d}'
    record = {'command': [sys.executable, '-B', '-u', '-m', module, *map(str, arguments)], 'started': now()}
    receipt = stem.with_name(stem.name + '-command.json')
    write_json(receipt, record)
    print(json.dumps({'event': 'stage_started', 'stage': stage, 'attempt': attempt, 'timestamp': now()}), flush=True)
    with stem.with_name(stem.name + '-stdout.txt').open('w', encoding='utf-8') as stdout, \
            stem.with_name(stem.name + '-stderr.txt').open('w', encoding='utf-8') as stderr:
        result = subprocess.run(record['command'], cwd=ROOT, stdout=stdout, stderr=stderr,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record.update(finished=now(), returncode=result.returncode)
    write_json(receipt, record)
    if result.returncode:
        raise RuntimeError(f'{stage} failed with exit {result.returncode}. Evidence saved at {receipt}.')
    print(json.dumps({'event': 'stage_completed', 'stage': stage, 'attempt': attempt, 'timestamp': now()}), flush=True)


def child(module, arguments, output, logs, stage, incomplete_ok=False):
    output = bounded(output)
    if (output / 'summary.json').exists():
        return completed(output)
    arguments = list(arguments)
    if (output / 'resume.pt').exists() and module == 'train_sure_round17':
        arguments.append('--resume')
    elif output.exists():
        preserved = bounded(logs.parent / 'interrupted' / f'{stage}-{now().replace(":", "").replace(".", "-")}')
        preserved.parent.mkdir(parents=True, exist_ok=True)
        output.rename(preserved)
    run_stage(f'scripts.{module}', [*arguments, '--output', output], logs, stage)
    return read_json(output / 'config.json') if incomplete_ok else completed(output)


def smoke(run_root):
    logs = run_root / 'commands'
    directory = run_root / 'smoke'
    base_arguments = ['--phase', 'smoke', '--variant', 'combined', '--seed', 142]
    continuous, resumed = directory / 'continuous', directory / 'resumed'
    child('train_sure_round17', base_arguments, continuous, logs, 'smoke-continuous')
    if not (resumed / 'resume.pt').exists():
        child('train_sure_round17', [*base_arguments, '--stop-after-epoch', 2], resumed, logs,
              'smoke-boundary', incomplete_ok=True)
    child('train_sure_round17', base_arguments, resumed, logs, 'smoke-resumed')
    for name, training in (('continuous', continuous), ('resumed', resumed)):
        child('audit_sure_round17', ['--training', training], directory / f'audit-{name}', logs, f'smoke-audit-{name}')
    return child('audit_sure_round17', ['--continuous', continuous, '--resumed', resumed], directory / 'recovery-audit',
                 logs, 'smoke-recovery-audit')


def calibrate(run_root):
    directory = run_root / 'calibration'
    logs = run_root / 'commands'
    results = {}
    output = run_root / 'budget'
    if (output / 'summary.json').exists():
        return completed(output)
    for variant in ('sure', 'combined'):
        child('train_sure_round17', ['--phase', 'calibration', '--variant', variant, '--seed', 142, '--samples', 12000],
              directory / variant, logs, f'calibration-{variant}')
        child('audit_sure_round17', ['--training', directory / variant], directory / f'audit-{variant}',
              logs, f'calibration-audit-{variant}')
        history = read_json(directory / variant / 'history.json')
        training = float(np.median([row['training_seconds'] for row in history]))
        validation = float(np.median([row['validation_seconds'] for row in history]))
        bn = float(np.median([row['swa_bn_seconds'] for row in history if row['swa_bn'] is not None]))
        results[variant] = {'median_training_seconds_per_epoch': training,
                            'median_validation_seconds_per_epoch': validation,
                            'median_swa_bn_seconds_per_epoch': bn,
                            'estimated_60_epoch_seconds': 60 * (training + validation) + 24 * bn,
                            'actual_summary_sha256': digest(directory / variant / 'summary.json')}
    estimated = 2 * (results['sure']['estimated_60_epoch_seconds'] + 7 * results['combined']['estimated_60_epoch_seconds'])
    config = {'kind': 'round17-pre-matrix-budget-v1', 'source_sha256': bindings([Path(__file__), DOCS / 'plan.md']),
              'calibrations': {variant: digest(directory / variant / 'summary.json') for variant in results}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    samples = 8000 if estimated > 12 * 3600 else 12000
    summary = {'kind': config['kind'], 'measured_calibration': results,
               'estimated_matrix_hours_at_12000': estimated / 3600, 'selected_train_samples': samples,
               'seeds': [142, 242], 'variants': list(VARIANTS), 'epochs': 60,
               'budget_ceiling_hours': 12, 'budget_is_estimate': True,
               'all_extension_variants_costed_as_combined': True, 'configuration_fixed_before_matrix': True}
    write_json(output / 'budget.json', summary)
    return complete(output, summary, trajectory)


def matrix_gate(run_root, phase):
    output = run_root / f'{phase}-gate'
    evaluation_root = run_root / phase / 'evaluation'
    rows, points, bindings_by_seed = [], [], {}
    for seed in (142, 242):
        point = {}
        names = list(VARIANTS) if phase == 'pilot' else ['history']
        for variant in names:
            directory = evaluation_root / variant / f'seed-{seed}' if phase == 'pilot' else evaluation_root / 'selection' / f'seed-{seed}'
            summary = completed(directory)
            audit = completed(run_root / phase / 'audits' / 'evaluation' / variant / f'seed-{seed}')
            if not audit['pass']:
                raise ValueError('The engineering gate requires successful independent answer audits.')
            if phase == 'pilot':
                point[variant] = summary['metrics']
                assert audit['points'][variant]['M'] == point[variant]['M']
                bindings_by_seed[f'{variant}/{seed}'] = digest(directory / 'summary.json')
            else:
                point = summary['metrics']
                bindings_by_seed[str(seed)] = digest(directory / 'summary.json')
        points.append(point)
        for variant, metrics in point.items():
            for view in ('clean', 'augmented'):
                row = metrics[view]
                rows.append({'seed': seed, 'variant': variant, 'method': LABELS.get(variant, variant), 'view': view,
                             'samples': row['samples'], 'accuracy': row['accuracy'],
                             'risk_at_80': row['risk_at_80'], 'risk_at_90': row['risk_at_90'], 'risk_at_95': row['risk_at_95'],
                             'aurc': row['aurc'], 'excess_aurc': row['excess_aurc'], 'M': metrics['M'],
                             'high_confidence_predictions': row['high_confidence']['predictions'],
                             'high_confidence_errors': row['high_confidence']['errors']})
    config = {'kind': f'round17-{phase}-gate-v1', 'evaluation_summaries': bindings_by_seed,
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round17_evaluation.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    result = gate(points, phase)
    write_csv(output / 'metrics.csv', rows)
    write_json(output / 'gate.json', result)
    write_json(output / 'points.json', points)
    return complete(output, {'kind': config['kind'], 'gate': result, 'points': points,
                             'independent_answer_audits_passed': True}, trajectory)


def pilots(run_root, samples):
    logs = run_root / 'commands'
    for seed in (142, 242):
        for variant in VARIANTS:
            training = run_root / 'pilot' / 'training' / variant / f'seed-{seed}'
            child('train_sure_round17', ['--phase', 'pilot', '--variant', variant, '--seed', seed, '--samples', samples],
                  training, logs, f'pilot-train-{variant}-{seed}')
            child('audit_sure_round17', ['--training', training],
                  run_root / 'pilot/audits/training' / variant / f'seed-{seed}', logs, f'pilot-training-audit-{variant}-{seed}')
            evaluation = run_root / 'pilot/evaluation' / variant / f'seed-{seed}'
            child('evaluate_sure_round17', ['--training', training], evaluation, logs, f'pilot-evaluate-{variant}-{seed}')
            child('audit_sure_round17', ['--evaluation', evaluation],
                  run_root / 'pilot/audits/evaluation' / variant / f'seed-{seed}', logs, f'pilot-evaluation-audit-{variant}-{seed}')
    # All random stream states and the first actual batch must match between variants.
    for seed in (142, 242):
        reference = read_json(run_root / 'pilot/training/sure' / f'seed-{seed}/history.json')
        reference_config = read_json(run_root / 'pilot/training/sure' / f'seed-{seed}/config.json')
        for variant in VARIANTS:
            directory = run_root / 'pilot/training' / variant / f'seed-{seed}'
            history = read_json(directory / 'history.json')
            config = read_json(directory / 'config.json')
            assert config['initial_state_sha256'] == reference_config['initial_state_sha256']
            assert config['train_ids_sha256'] == reference_config['train_ids_sha256']
            for row, original in zip(history, reference):
                for key in ('rng_before', 'rng_after', 'first_batch_sha256'):
                    if row['train'][key] != original['train'][key]:
                        raise ValueError(f'Pilot ablation random sampling diverged for {variant}, seed {seed}, epoch {row["epoch"]}.')
                assert row['rng_after_epoch'] == original['rng_after_epoch']
    return matrix_gate(run_root, 'pilot')


def require_full_gate(run_root):
    screening = completed(Path(run_root) / 'pilot-gate')
    result = screening['gate']
    passed = (result['mean_M_delta'] <= -.002 and result['mean_clean_accuracy_delta'] >= -.003
              and result['mean_ranking_increment_M_delta'] <= -.001)
    if not screening['independent_answer_audits_passed'] or not result['proceed'] or not passed:
        raise ValueError('Full training requires all three measured, independently audited pilot conditions.')
    return screening


def full(run_root):
    require_full_gate(run_root)
    logs = run_root / 'commands'
    for seed in (142, 242):
        for variant in ('ce', 'combined'):
            directory = run_root / 'full/training' / variant / f'seed-{seed}'
            child('train_sure_round17', ['--phase', 'full', '--variant', variant, '--seed', seed],
                  directory, logs, f'full-train-{variant}-{seed}')
            child('audit_sure_round17', ['--training', directory],
                  run_root / 'full/audits/training' / variant / f'seed-{seed}', logs, f'full-training-audit-{variant}-{seed}')
    for domain in ('selection', *HISTORICAL, *CORRUPTION_DOMAINS):
        for seed in (142, 242):
            evaluation = run_root / 'full/evaluation' / domain / f'seed-{seed}'
            child('evaluate_sure_round17', ['--training', run_root / 'full/training', '--domain', domain, '--seed', seed],
                  evaluation, logs, f'full-evaluate-{domain}-{seed}')
            audit_name = 'history' if domain == 'selection' else domain
            child('audit_sure_round17', ['--evaluation', evaluation],
                  run_root / 'full/audits/evaluation' / audit_name / f'seed-{seed}', logs, f'full-evaluation-audit-{domain}-{seed}')
    return matrix_gate(run_root, 'full')


def run(run_root, stop_after):
    run_root = bounded(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    phase = 'smoke'

    def status(state, **details):
        write_json(run_root / 'status.json', {'state': state, 'phase': phase, 'updated': now(), **details})

    with WakeGuard():
        try:
            status('running')
            smoke(run_root)
            if stop_after == 'smoke':
                status('verification_complete')
                return
            phase = 'calibration'
            status('running')
            budget = calibrate(run_root)
            if stop_after == 'calibration':
                status('calibration_complete', train_samples=budget['selected_train_samples'])
                return
            phase = 'pilot'
            status('running', train_samples=budget['selected_train_samples'])
            result = pilots(run_root, budget['selected_train_samples'])
            status('pilot_complete', pilot_gate=result['gate'])
            if stop_after == 'pilot':
                return
            if result['gate']['proceed']:
                phase = 'full'
                status('running', pilot_gate=result['gate'])
                full_result = full(run_root)
                status('full_evaluation_complete', pilot_gate=result['gate'], full_gate=full_result['gate'])
            else:
                status('pilot_gate_failed', pilot_gate=result['gate'])
        except Exception as error:
            status('failed', error=type(error).__name__, message=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'runs/experiment-20261129')
    parser.add_argument('--stop-after', choices=('smoke', 'calibration', 'pilot', 'full'), default='full')
    args = parser.parse_args()
    run(args.output, args.stop_after)


if __name__ == '__main__':
    main()
