"""Verify finished round15 reports and refresh the local inventory by hashing every file."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round15_execution import ROOT, BASE, DOCS, completed, now, verify_bindings


def active_workers():
    shell = shutil.which('pwsh') or shutil.which('powershell')
    command = [shell, '-NoProfile', '-Command',
               "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process "
               "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
               'Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress']
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding='utf-8', errors='replace',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('Cannot verify that formal round15 writers have exited: ' + result.stderr)
    rows = json.loads(result.stdout) if result.stdout.strip() else []
    if isinstance(rows, dict):
        rows = [rows]
    modules = ('run_pipeline_round15', 'train_pipeline_round15', 'train_member_round15',
               'fit_pipeline_round15', 'evaluate_pipeline_round15', 'select_pipeline_round15',
               'prepare_sources_round15', 'analyze_pipeline_round15', 'benchmark_pipeline_round15',
               'audit_pipeline_round15', 'audit_cost_round15', 'report_pipeline_round15')
    return [row for row in rows if any('scripts.' + name in (row.get('CommandLine') or '') for name in modules)]


def metric_rows(evaluation, terminal):
    domains = ['selection']
    if terminal == 'completed':
        from src.final_data import CORRUPTIONS, SEVERITIES
        domains += ['stl-new', 'cinic-valid', 'stl', 'cifar-clean',
                    *[f'{kind}-{level}' for kind in CORRUPTIONS for level in SEVERITIES]]
    expected = {}
    for domain in domains:
        groups = (1, 2) if domain == 'selection' else range(1, 6)
        for group in groups:
            folder = evaluation / domain / f'group-{group}'
            summary = completed(folder)
            one_view = domain == 'cifar-clean' or summary['official_corruption_single_view']
            for method, points in summary['metrics'].items():
                views = ('clean',) if one_view else ('clean', 'augmented')
                with np.load(folder / (method.replace('/', '__') + '-decisions.npz'), allow_pickle=False) as saved:
                    for view in views:
                        index = int(view == 'augmented')
                        point = points[view]
                        errors = saved['predictions'][index] != saved['targets']
                        mask = saved['ranked_accepted'][index]
                        n = len(saved['targets'])
                        keep = int(np.ceil(.9 * n))
                        if int(mask.sum()) != keep or int((errors & mask).sum()) != point['accepted_errors_at_90']:
                            raise ValueError('Final report acceptance integers differ from saved actual answers.')
                        if point['risk_at_90'] != int((errors & mask).sum()) / keep:
                            raise ValueError('Final risk denominator differs from ceil(0.9N).')
                        if not np.array_equal(errors, saved['errors'][index]):
                            raise ValueError('Final error labels differ from the actual class output.')
                        public_view = 'official' if summary['official_corruption_single_view'] else view
                        key = (domain, group, method, public_view)
                        expected[key] = {'samples': n, 'main_seed': 100 * group + 42, 'M': points['M'],
                                         **{name: point[name] for name in
                                            ('accuracy', 'total_errors', 'risk_at_80', 'risk_at_90', 'risk_at_95',
                                             'accepted_at_90', 'accepted_errors_at_90', 'aurc', 'error_auroc', 'error_ap')}}
                        for section in ('classification', 'error_calibration', 'correction', 'gate',
                                        'high_confidence_error', 'acceptance_migration', 'frozen'):
                            expected[key].update({section + '_' + name: value
                                                  for name, value in point.get(section, {}).items()})
                        for subset, values in point.get('complementarity', {}).items():
                            expected[key].update({'complementarity_' + subset + '_' + name: value
                                                  for name, value in values.items()})
    return expected


def verify_metrics(evaluation, terminal):
    expected = metric_rows(evaluation, terminal)
    with (DOCS / 'evidence/all-metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    keys = [(r['domain'], int(r['group']), r['method'], r['view']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError('Public metrics omit or duplicate a declared method, group or official view.')
    fields = 0
    for key, row in zip(keys, rows):
        for field, value in expected[key].items():
            text = row[field]
            if value is None:
                if text:
                    raise ValueError('Undefined diagnostic denominator presented as a measured value.')
            elif isinstance(value, bool):
                if text != str(value):
                    raise ValueError('Public audit flag differs from the actual metric.')
            else:
                np.testing.assert_allclose(float(text), value, rtol=0, atol=1e-12)
            fields += 1
    return {'rows': len(rows), 'fields_verified': fields, 'actual_answer_acceptance_integers_verified': True}


def refreshed_inventory(output):
    entries = []
    for path in sorted(BASE.rglob('*')):
        if not path.is_file() or path.resolve().is_relative_to(output) or '__pycache__' in path.parts:
            continue
        if not path.resolve().is_relative_to(BASE.resolve()):
            raise ValueError('Final inventory target is outside the round15 workspace.')
        before = path.stat()
        checksum = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Artifact changed during final uncached hashing: ' + str(path))
        entries.append({'path': path.relative_to(ROOT).as_posix(), 'bytes': after.st_size,
                        'sha256': checksum, 'mtime_ns': after.st_mtime_ns,
                        'category': path.relative_to(BASE).parts[0]})
    inventory = {'schema': 'round15-complete-local-file-inventory-v1', 'created_at': now(),
                 'workspace': str(ROOT), 'files': entries, 'file_count': len(entries),
                 'bytes': sum(row['bytes'] for row in entries), 'all_files_rehashed': True,
                 'no_size_or_mtime_digest_cache': True, 'history_retained': True,
                 'excluded_inventory_products': output.relative_to(ROOT).as_posix()}
    write_json(output / 'inventory.json', inventory)
    for entry in read_json(output / 'inventory.json')['files']:
        path = ROOT / entry['path']
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('Second full file-hash pass failed: ' + entry['path'])
    return inventory


def verify(suffix, output, test_evidence):
    output = output.resolve()
    if output != BASE / f'analysis/archive-{suffix}' or not output.exists():
        raise ValueError('Final verification must use the report-created inventory directory.')
    workers = active_workers()
    if workers:
        raise RuntimeError('Formal round15 writers are still running; final verification is premature: ' + str(workers))
    execution = BASE / f'runs/execution-{suffix}'
    if (execution / 'process-lock.json').exists():
        raise ValueError('The formal continuation has not released its process lock.')
    terminal = read_json(execution / 'status.json')['status']
    if terminal not in ('screening_stopped', 'source_stopped', 'completed'):
        raise ValueError('Round15 has no audited protocol terminal state.')
    verify_bindings(read_json(execution / 'implementation-source-sha256.json'))
    verify_bindings(read_json(execution / 'round14-protected-sha256.json'))
    from scripts.verify_completed_round14 import verify as verify_old
    old = verify_old(ROOT / 'outputs/experiments/round14/runs/continuation-20261121')
    completed_directories = 0
    for path in sorted(BASE.rglob('summary.json')):
        if (path.parent / 'manifest.json').exists():
            completed(path.parent)
            completed_directories += 1
    selection = completed(BASE / f'analysis/selection-{suffix}')
    if bool(selection['selected']) != (terminal != 'screening_stopped'):
        raise ValueError('Final report state disagrees with the fixed screening decision.')
    manifest = read_json(DOCS / 'evidence-manifest.json')
    if manifest['terminal'] != terminal or manifest['selected'] != selection['selected']:
        raise ValueError('Public evidence state differs from the frozen selection.')
    copies = manifest['copied_files']
    for relative, record in copies.items():
        original, public = ROOT / record['source'], DOCS / relative
        if original.stat().st_size != public.stat().st_size or public.stat().st_size != record['bytes']:
            raise ValueError('Delivered evidence copy size differs from its original.')
        if digest(original) != record['sha256'] or digest(public) != record['sha256']:
            raise ValueError('Delivered evidence copy differs from its audited original.')
    delivery = read_json(BASE / f'audits/delivery-{suffix}/receipt.json')
    if digest(DOCS / 'results.md') != delivery['report_sha256']:
        raise ValueError('Delivered report changed after its recorded receipt.')
    metrics = verify_metrics(BASE / f'runs/evaluation-{suffix}', terminal)
    before = read_json(BASE / f'audits/delivery-{suffix}/registry-before.json')
    registry = read_json(ROOT / 'docs/experiments/runs.json')
    if registry['runs'][:len(before['runs'])] != before['runs'] or registry['relocations'] != before['relocations']:
        raise ValueError('Round15 registration changed a prior experiment or recovery mapping.')
    for row in registry['runs']:
        if not (ROOT / row['current_path']).exists() or not (ROOT / row['current_entry']).exists():
            raise ValueError('Registered experiment has no current path or completion entry: ' + row['name'])
    evidence = read_json(test_evidence)
    command = read_json(ROOT / evidence['command_record'])
    if evidence['pass'] is not True or command['returncode'] != 0:
        raise ValueError('Final implementation lacks successful current-source verification.')
    verify_bindings(read_json(ROOT / evidence['source_manifest']))
    for field in ('command_record', 'stdout', 'stderr', 'source_manifest'):
        if digest(ROOT / evidence[field]) != evidence[field + '_sha256']:
            raise ValueError('Final test evidence checksum changed: ' + field)
    test_text = (ROOT / evidence['stderr']).read_text(encoding='utf-8')
    if not re.search(r'^Ran ' + str(evidence['test_count']) + r' tests in ', test_text, re.M) or not re.search(r'^OK\s*$', test_text, re.M):
        raise ValueError('Final complete test log does not confirm the claimed test count.')
    inventory = refreshed_inventory(output)
    result = {'schema': 'round15-final-delivery-verification-v1', 'pass': True, 'verified_at': now(),
              'terminal': terminal, 'selected': selection['selected'], 'formal_writers_exited': True,
              'report_sha256': digest(DOCS / 'results.md'), 'metrics': metrics,
              'completed_manifests_verified': completed_directories, 'small_evidence_copies_verified': len(copies),
              'prior_registry_rows_preserved': len(before['runs']), 'registry_rows_verified': len(registry['runs']),
              'prior_relocations_preserved': len(before['relocations']), 'original_round14': old,
              'full_tests': evidence['test_count'], 'test_evidence_sha256': digest(test_evidence),
              'file_count': inventory['file_count'], 'bytes': inventory['bytes'],
              'two_uncached_SHA256_passes': True, 'inventory_sha256': digest(output / 'inventory.json'),
              'source_script_sha256': digest(Path(__file__)), 'new_training': False,
              'new_scoring': False, 'new_timing': False, 'new_bootstrap': False}
    write_json(output / 'delivery-verification.json', result)
    print({key: result[key] for key in ('pass', 'terminal', 'selected', 'file_count', 'bytes')}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suffix', default='20261124')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--test-evidence', type=Path, required=True)
    args = parser.parse_args()
    verify(args.suffix, args.output, args.test_evidence)
