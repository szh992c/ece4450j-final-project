"""Attach to declared training and finish every audited round14 stage in order."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import verify_run
from src.round14_data import read_json
from src.round14_execution import (ROOT, archive_incomplete, execution_sources, finish_stage,
                                   start_stage, verify_completed, verify_sources)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def training_processes(training):
    """A failed process query must never become permission to start a duplicate."""
    shell = shutil.which('pwsh') or shutil.which('powershell')
    if shell is None:
        raise RuntimeError('Native PowerShell is required to attach to existing Windows training.')
    query = ("$ErrorActionPreference = 'Stop'\nGet-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw)\\.exe$' } | "
             "Select-Object ProcessId,CommandLine | ConvertTo-Json -Depth 3 -Compress")
    result = subprocess.run([shell, '-NoProfile', '-Command', query], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', timeout=30,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode or result.stderr.strip():
        raise RuntimeError('Read-only Python process query failed: ' + result.stderr.strip())
    rows = json.loads(result.stdout) if result.stdout.strip() else []
    rows = rows if isinstance(rows, list) else [rows]
    matches = []
    # Parse the --output token with Windows command-line quoting. Both the
    # scheduler's relative path and the member's absolute path are supported.
    import re
    for row in rows:
        command = row.get('CommandLine') or ''
        if not any(module in command for module in ('scripts.train_pipeline_round14',
                                                    'scripts.train_pipeline_member_round14')):
            continue
        token = re.search(r'--output\s+(?:"([^"]+)"|(\S+))', command)
        if token is None:
            raise ValueError('A training process has no inspectable output directory.')
        path = Path(token.group(1) or token.group(2))
        target = (path if path.is_absolute() else ROOT / path).resolve()
        if target == training or target.is_relative_to(training):
            matches.append({'pid': row['ProcessId'], 'output': str(target)})
    return matches


def layout(output):
    suffix = output.name.removeprefix('continuation-')
    base = ROOT / 'outputs/experiments/round14'
    return {'fitting': base / 'runs' / f'fitting-{suffix}',
            'evaluation': base / 'runs' / f'evaluation-{suffix}',
            'analysis': base / 'analysis' / f'final-{suffix}',
            'benchmark': base / 'runs' / f'cost-{suffix}',
            'audits': base / 'audits' / f'formal-{suffix}',
            'smoke': base / 'history' / f'pipeline-smoke-{suffix}',
            'delivery': base / 'audits' / f'delivery-{suffix}'}


def run_command(output, name, arguments, trajectory):
    logs = output / 'commands'
    logs.mkdir(exist_ok=True)
    attempt = 0
    while (logs / f'{name}-attempt-{attempt}.json').exists() or (logs / f'{name}-attempt-{attempt}.log').exists():
        attempt += 1
    log = logs / f'{name}-attempt-{attempt}.log'
    command = [sys.executable, '-X', 'utf8', '-u', '-m', *arguments]
    started = now()
    write_json(output / 'status.json', {'stage': name, 'status': 'running', 'started_at': started,
                                      'log': log.relative_to(ROOT).as_posix()})
    trajectory.add('command_started', name=name, attempt=attempt, argv=command)
    print({'stage': name, 'event': 'started', 'log': str(log)}, flush=True)
    environment = os.environ.copy()
    temporary = ROOT / 'tmp/round14-verification'
    temporary.mkdir(parents=True, exist_ok=True)
    environment.update(TEMP=str(temporary), TMP=str(temporary))
    with log.open('x', encoding='utf-8') as handle, subprocess.Popen(command, cwd=ROOT, stdout=handle, env=environment,
            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        code = process.wait()
    receipt = {'name': name, 'attempt': attempt, 'argv': command, 'pid': process.pid, 'exit_code': code,
               'started_at': started, 'ended_at': now(), 'log_sha256': digest(log)}
    write_json(log.with_suffix('.json'), receipt)
    if code:
        trajectory.add('technical_failure', **receipt)
        write_json(output / 'status.json', {'stage': name, 'status': 'technical_failure', 'receipt': receipt,
                                          'recovery': 'diagnose first; retain completed results and resume same settings'})
        raise RuntimeError(f'{name} failed with exit code {code}; complete attempt evidence is retained.')
    trajectory.add('command_completed', name=name, attempt=attempt, log_sha256=receipt['log_sha256'])
    return receipt


def completed_or_audit(output, name, arguments, destination, trajectory, binding=None):
    if (destination / 'summary.json').exists():
        summary = verify_completed(destination)
    else:
        if destination.exists():
            receipt = archive_incomplete(destination, '同设置重做未完成独立核验；原失败证据保留')
            trajectory.add('audit_incomplete_archived', **receipt)
        run_command(output, name, arguments, trajectory)
        summary = verify_completed(destination)
    if binding is not None:
        key, path = binding
        if summary.get('pass') is not True or summary.get(key) != digest(path / 'summary.json'):
            raise ValueError(f'{name} did not pass or is detached from its declared input summary.')
    elif summary.get('pass') is not True:
        raise ValueError(f'{name} must pass before continuing.')
    return summary


def continue_run(sources, training, output, poll_seconds=30):
    if output.parent != ROOT / 'outputs/experiments/round14/runs':
        raise ValueError('Continuation needs a direct round14/runs directory.')
    from src.round14_execution import bounded_round_directory
    sources, training, output = [bounded_round_directory(path) for path in (sources, training, output)]
    run_root = ROOT / 'outputs/experiments/round14/runs'
    if sources.parent != run_root or training.parent != run_root or not training.is_dir():
        raise ValueError('Attach to the prepared sources and existing fixed training inside round14/runs.')
    source = verify_run(sources)
    if source['stl_source_gate_pass'] is not True or source['stl_scoring_allowed'] is not True:
        raise ValueError('External source gate must pass before continuing this fixed protocol.')
    paths = layout(output)
    config = {'kind': 'round14-complete-continuation-v1', 'source_sha256': execution_sources(),
              'sources': sources.relative_to(ROOT).as_posix(), 'training': training.relative_to(ROOT).as_posix(),
              'sources_summary_sha256': digest(sources / 'summary.json'),
              'split_sha256': digest(sources / 'split-manifest.json'),
              'paths': {name: path.relative_to(ROOT).as_posix() for name, path in paths.items()},
              'poll_seconds': poll_seconds, 'selection_by_quality': False}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    if output.exists() and read_json(output / 'config.json') != config:
        raise ValueError('Existing continuation source/configuration changed; diagnose and preserve its original binding first.')
    lock = output.parent / ('.' + output.name + '.lock')
    try:
        with lock.open('x', encoding='utf-8') as handle:
            json.dump({'pid': os.getpid(), 'created_at': now(), 'output': str(output)}, handle)
    except FileExistsError:
        previous = read_json(lock)
        shell = shutil.which('pwsh') or shutil.which('powershell')
        check = subprocess.run([shell, '-NoProfile', '-Command',
                                f"Get-Process -Id {int(previous['pid'])} -ErrorAction SilentlyContinue | Select-Object Id | ConvertTo-Json -Compress"],
                               capture_output=True, text=True, timeout=30,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if check.returncode != 0 or check.stderr.strip() or check.stdout.strip():
            raise RuntimeError('An existing continuation lock is active or cannot be safely checked.')
        stale = ROOT / 'outputs/experiments/round14/history/continuation-locks'
        stale.mkdir(parents=True, exist_ok=True)
        snapshot = stale / f'{output.name}-pid-{previous["pid"]}-{time.time_ns()}.json'
        snapshot.write_bytes(lock.read_bytes())
        lock.unlink()
        with lock.open('x', encoding='utf-8') as handle:
            json.dump({'pid': os.getpid(), 'created_at': now(), 'output': str(output)}, handle)
    import atexit
    def release_lock():
        if lock.exists() and read_json(lock).get('pid') == os.getpid():
            lock.unlink()
    atexit.register(release_lock)
    trajectory = start_stage(output, config)
    trajectory.add('continuation_attached', training=str(training))
    last_state = None
    while not (training / 'summary.json').exists():
        active = training_processes(training)
        completed = len(list(training.glob('group-*/*/summary.json')))
        state = (tuple(item['pid'] for item in active), completed)
        if active:
            if state != last_state:
                record = {'stage': 'training', 'status': 'waiting_for_existing_training',
                          'complete_members': completed, 'total_members': 15, 'active': active, 'checked_at': now()}
                write_json(output / 'status.json', record)
                trajectory.add('training_progress', **record)
                print(record, flush=True)
                last_state = state
            time.sleep(poll_seconds)
            continue
        # A partial, stopped driver is recoverable with the same seeds/settings;
        # a currently active driver/member is always allowed to finish first.
        verify_sources(config['source_sha256'])
        run_command(output, 'training-recovery', ['scripts.train_pipeline_round14', '--sources', str(sources),
                                                 '--output', str(training)], trajectory)
    training_summary = verify_run(training)
    if training_summary['complete_members'] != 15 or training_summary['total_epochs'] != 3000:
        raise ValueError('The fixed fifteen-member training scope is incomplete.')
    run_command(output, 'final-source-snapshot', ['scripts.verify_pipeline_round14', '--snapshot-only'], trajectory)
    run_command(output, 'final-tests', ['unittest', 'discover', '-s', 'tests', '-v'], trajectory)
    run_command(output, 'final-dependencies', ['pip', 'check'], trajectory)
    paths['audits'].mkdir(parents=True, exist_ok=True)
    completed_or_audit(output, 'sources-audit', ['scripts.audit_pipeline_round14', 'sources', '--sources', str(sources),
                      '--output', str(paths['audits'] / 'sources')], paths['audits'] / 'sources', trajectory,
                      ('source_summary_sha256', sources))
    completed_or_audit(output, 'training-audit', ['scripts.audit_pipeline_training_round14', '--sources', str(sources),
                      '--training', str(training), '--output', str(paths['audits'] / 'training')],
                      paths['audits'] / 'training', trajectory, ('training_summary_sha256', training))
    completed_or_audit(output, 'pipeline-smoke', ['scripts.smoke_pipeline_round14', '--sources', str(sources),
                      '--training', str(training), '--output', str(paths['smoke'])], paths['smoke'], trajectory,
                      ('training_summary_sha256', training))
    run_command(output, 'fit', ['scripts.run_pipeline_round14', 'fit', '--sources', str(sources), '--training', str(training),
                              '--output', str(paths['fitting'])], trajectory)
    completed_or_audit(output, 'fit-audit', ['scripts.audit_pipeline_round14', 'fit', '--sources', str(sources),
                      '--training', str(training), '--fitting', str(paths['fitting']), '--output', str(paths['audits'] / 'fit')],
                      paths['audits'] / 'fit', trajectory, ('fitting_summary_sha256', paths['fitting']))
    run_command(output, 'evaluate', ['scripts.run_pipeline_round14', 'evaluate', '--sources', str(sources),
                                   '--training', str(training), '--fitting', str(paths['fitting']),
                                   '--output', str(paths['evaluation'])], trajectory)
    completed_or_audit(output, 'evaluation-audit', ['scripts.audit_pipeline_round14', 'evaluation',
                      '--evaluation', str(paths['evaluation']), '--fitting', str(paths['fitting']),
                      '--output', str(paths['audits'] / 'evaluation')], paths['audits'] / 'evaluation', trajectory,
                      ('evaluation_summary_sha256', paths['evaluation']))
    run_command(output, 'statistics', ['scripts.analyze_pipeline_round14', '--evaluation', str(paths['evaluation']),
                                     '--output', str(paths['analysis'])], trajectory)
    completed_or_audit(output, 'statistics-audit', ['scripts.audit_pipeline_round14', 'statistics',
                      '--evaluation', str(paths['evaluation']), '--analysis', str(paths['analysis']),
                      '--output', str(paths['audits'] / 'statistics')], paths['audits'] / 'statistics', trajectory,
                      ('analysis_summary_sha256', paths['analysis']))
    # All quality outcomes, including negative findings, proceed to complete cost.
    run_command(output, 'cost', ['scripts.benchmark_pipeline_round14', 'run', '--sources', str(sources),
                               '--training', str(training), '--fitting', str(paths['fitting']),
                               '--output', str(paths['benchmark'])], trajectory)
    completed_or_audit(output, 'cost-audit', ['scripts.audit_pipeline_cost_round14', '--sources', str(sources),
                      '--training', str(training), '--fitting', str(paths['fitting']), '--benchmark', str(paths['benchmark']),
                      '--output', str(paths['audits'] / 'cost')], paths['audits'] / 'cost', trajectory,
                      ('cost_summary_sha256', paths['benchmark']))
    common = [token for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis', 'benchmark', 'audits')
              for token in ('--' + name, str({'sources': sources, 'training': training, **paths}[name]))]
    finalization = ROOT / 'outputs/experiments/round14/audits' / ('finalization-' + output.name.removeprefix('continuation-'))
    if not (finalization / 'summary.json').exists():
        run_command(output, 'report', ['scripts.report_pipeline_round14', *common], trajectory)
    run_command(output, 'archive-register', ['scripts.finalize_pipeline_round14', *common, '--continuation', str(output)], trajectory)
    if paths['delivery'].exists() and not (paths['delivery'] / 'summary.json').exists():
        receipt = archive_incomplete(paths['delivery'], '同设置恢复未完成交付核验；原始失败证据保留')
        trajectory.add('delivery_incomplete_archived', **receipt)
    run_command(output, 'delivery', ['scripts.verify_pipeline_round14', *common, '--continuation', str(output),
                                   '--output', str(paths['delivery'])], trajectory)
    delivery = verify_completed(paths['delivery'])
    if delivery.get('pass') is not True:
        raise ValueError('Delivery must pass independently before completion.')
    write_json(output / 'status.json', {'stage': 'complete', 'status': 'complete', 'completed_at': now(),
                                      'report': 'docs/experiments/round14/results.md'})
    result = {'kind': 'round14-complete-audited-pipelines-v1', 'complete_members': 15,
              'average_gain_pass': read_json(paths['analysis'] / 'summary.json')['average_gain_pass'],
              'primary_cost_pass': read_json(paths['benchmark'] / 'summary.json')['primary_cost_pass'],
              'delivery_summary_sha256': digest(paths['delivery'] / 'summary.json'),
              'all_declared_results_retained': True, 'source_sha256': config['source_sha256'],
              'stages': {name: {'path': path.relative_to(ROOT).as_posix(), 'summary_sha256': digest(path / 'summary.json')}
                         for name, path in paths.items() if name != 'audits'},
              'report_binding_sha256': digest(ROOT / 'docs/experiments/round14/report-binding.json')}
    finish_stage(output, result, trajectory)
    release_lock()
    print({'event': 'round14_complete', 'average_gain_pass': result['average_gain_pass'],
           'primary_cost_pass': result['primary_cost_pass']}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=30, choices=range(5, 61))
    args = parser.parse_args()
    continue_run(args.sources.resolve(), args.training.resolve(), args.output.resolve(), args.poll_seconds)
