"""Verify retained round14 and repository archives, navigation and recovery entry points."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.finalize_pipeline_round14 import movement_map
from scripts.verify_conditional_auxiliary_round13 import verified_navigation
from src.round14_execution import ROOT, verify_sources, verify_completed


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
output = args.output.resolve()
allowed = ROOT / 'outputs/experiments/round14/audits'
if output.parent != allowed or output.exists():
    raise ValueError('Final archive verification requires a new direct round14/audits directory.')
output.mkdir()
base = ROOT / 'outputs/experiments/round14'
docs = ROOT / 'docs/experiments/round14'
continuation = base / 'runs/continuation-20261121'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


try:
    complete = verify_completed(continuation)
    assert complete['kind'] == 'round14-complete-audited-pipelines-v1'
    assert complete['complete_members'] == 15
    assert read(continuation / 'status.json')['status'] == 'complete'
    verify_sources(complete['source_sha256'])
    finalization = base / 'audits/finalization-20261121'
    formal_archive = verify_completed(finalization)
    support_audit = base / 'audits/support-archive-20261121'
    support = verify_completed(support_audit)
    assert formal_archive['pass'] is True and support['pass'] is True
    assert formal_archive['movement_receipts'] == movement_map()
    formal_map = read(docs / 'recovery-map.json')
    support_map = read(docs / 'recovery-map-support.json')
    assert formal_map['mappings'] == formal_archive['movement_receipts']
    assert support_map['original_formal_map_sha256'] == digest(docs / 'recovery-map.json')
    assert support_map['mappings'] == support['mappings']
    assert not read(support_audit / 'summary.json')['files_deleted']
    moved_files = 0
    for item in support['mappings']:
        source, destination = ROOT / item['source'], ROOT / item['destination']
        assert source.resolve().is_relative_to(ROOT) and destination.resolve().is_relative_to(base / 'history')
        assert not source.exists()
        receipt_path = ROOT / item['receipt']
        assert digest(receipt_path) == item['receipt_sha256']
        receipt = read(receipt_path)
        assert receipt['Status'] == 'verified'
        files = [path for path in destination.rglob('*') if path.is_file()]
        assert len(files) == item['files'] == receipt['FileCount']
        assert sum(path.stat().st_size for path in files) == item['bytes'] == receipt['Bytes']
        for entry in receipt['Files']:
            path = destination / entry['Relative']
            assert path.stat().st_size == entry['Bytes'] and digest(path) == entry['SHA256']
        moved_files += len(files)
    maintenance = read(docs / 'recovery-map-maintenance.json')
    assert maintenance['formal_recovery_map_sha256'] == digest(docs / 'recovery-map.json')
    assert maintenance['support_recovery_map_sha256'] == digest(docs / 'recovery-map-support.json')
    assert digest(ROOT / maintenance['source_script']) == maintenance['source_script_sha256']
    temporary_files, temporary_sources, maintenance_moves = 0, 0, []
    for batch in maintenance['batches']:
        receipt_path = ROOT / batch['receipt']
        assert digest(receipt_path) == batch['receipt_sha256']
        receipt = read(receipt_path)
        assert receipt['Status'] == 'verified' and receipt['DeletedFiles'] == 0
        assert receipt['FileCount'] == batch['files']
        assert receipt['Bytes'] == batch['bytes']
        assert sum(move['FileCount'] for move in receipt['Moves']) == receipt['FileCount']
        assert sum(move['Bytes'] for move in receipt['Moves']) == receipt['Bytes']
        for move in receipt['Moves']:
            maintenance_moves.append(move)
            source, destination = ROOT / move['Source'], ROOT / move['Destination']
            assert source.resolve().is_relative_to(ROOT / 'tmp') and not source.exists()
            assert destination.resolve().is_relative_to(ROOT / 'outputs/experiments')
            assert 'history' in destination.relative_to(ROOT / 'outputs/experiments').parts
            assert move['Status'] == 'verified'
            files = list(destination.rglob('*')) if move['Kind'] == 'directory' else [destination]
            files = [path for path in files if path.is_file()]
            assert len(files) == move['FileCount'] == len(move['Files'])
            assert sum(path.stat().st_size for path in files) == move['Bytes']
            for entry in move['Files']:
                retained = destination / entry['Relative'] if move['Kind'] == 'directory' else destination
                assert retained.resolve().is_relative_to(destination.resolve())
                assert retained.stat().st_size == entry['Bytes'] and digest(retained) == entry['SHA256']
            temporary_files += len(files)
            temporary_sources += 1
    leakage_docs = ROOT / 'docs/experiments/shared/data-leakage-20261121'
    leakage_manifest = read(leakage_docs / 'evidence-manifest.json')
    for name, point in leakage_manifest['copied_files'].items():
        original, public = ROOT / point['source'], leakage_docs / name
        if not original.exists():
            for move in maintenance_moves:
                source = move['Source'].rstrip('/')
                if point['source'] == source or point['source'].startswith(source + '/'):
                    original = ROOT / (move['Destination'] + point['source'][len(source):])
                    break
        assert original.stat().st_size == public.stat().st_size == point['bytes']
        assert digest(original) == digest(public) == point['sha256']
    before = read(finalization / 'registry-before.json')
    registry = read(ROOT / 'docs/experiments/runs.json')
    assert registry['runs'][:len(before['runs'])] == before['runs']
    assert registry['relocations'] == before['relocations']
    assert len(before['runs']) == 161 and len(before['relocations']) == 279
    rows = registry['runs'][len(before['runs']):]
    round14_rows = [row for row in rows if row['experiment_id'] == 'round14']
    assert all(row['experiment_id'] == 'round14' or row['current_path'].startswith(
        'outputs/experiments/' + row['experiment_id'] + '/') for row in rows)
    for row in registry['runs']:
        assert (ROOT / row['current_path']).exists(), row['name']
        assert (ROOT / row['current_entry']).exists(), row['name']
    by_path = {row['current_path']: row for row in round14_rows}
    for path in (continuation, base / 'audits/delivery-20261121', support_audit):
        row = by_path[path.relative_to(ROOT).as_posix()]
        assert row['current_entry'].endswith('/summary.json'), row
    for item in support['mappings']:
        assert item['destination'] in by_path
    assert not verified_navigation(output)
    cli = {}
    commands = {
        'continue-completed': ['-m', 'scripts.verify_completed_round14',
            '--output', 'outputs/experiments/round14/runs/continuation-20261121'],
        'cost-observations-help': ['-m', 'scripts.inspect_round14_cost_evidence', '--help'],
        'slow-requests-help': ['-m', 'scripts.inspect_round14_slow_requests', '--help'],
        'precision-auditor-help': ['-m', 'scripts.audit_round14_cost_precision', '--help'],
        'precision-publisher-help': ['-m', 'scripts.publish_round14_precision_evidence', '--help'],
        'publisher-help': ['-m', 'scripts.publish_round14_evidence', '--help'],
        'support-archive-help': ['-m', 'scripts.archive_round14_support', '--help'],
        'formal-auditor-help': ['-m', 'scripts.verify_pipeline_round14', '--help'],
        'repository-verifier-help': ['-m', 'scripts.verify_round14_repository', '--help'],
        'publication-verifier-help': ['-m', 'scripts.verify_round14_publication', '--help'],
    }
    preserved = {name: digest(continuation / name) for name in ('summary.json', 'manifest.json', 'status.json')}
    for name, arguments in commands.items():
        command = [sys.executable, '-X', 'utf8', *arguments]
        log = output / (name + '.txt')
        with log.open('x', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            raise RuntimeError('Reproduction entry failed: ' + name)
        cli[name] = {'argv': command, 'exit_code': result.returncode, 'log_sha256': digest(log)}
    assert preserved == {name: digest(continuation / name) for name in preserved}
    report = {
        'schema': 'round14-final-archive-navigation-reproduction-verification-v1', 'pass': True,
        'formal_sources_verified': len(complete['source_sha256']),
        'continuation_summary_sha256': digest(continuation / 'summary.json'),
        'formal_archive_summary_sha256': digest(finalization / 'summary.json'),
        'support_archive_summary_sha256': digest(support_audit / 'summary.json'),
        'formal_movement_receipts_verified': len(formal_archive['movement_receipts']),
        'support_files_rehashed': moved_files, 'support_directories_verified': len(support['mappings']),
        'temporary_files_rehashed': temporary_files, 'temporary_sources_verified': temporary_sources,
        'maintenance_recovery_map_sha256': digest(docs / 'recovery-map-maintenance.json'),
        'leakage_evidence_copies_verified': len(leakage_manifest['copied_files']),
        'prior_registry_rows_preserved': len(before['runs']),
        'prior_relocations_preserved': len(before['relocations']),
        'current_registry_rows_verified': len(registry['runs']),
        'project_links_verified': read(output / 'links.json')['accessible'],
        'completed_reproduction_preserved_bytes': preserved, 'cli_checks': cli,
        'source_script_sha256': digest(Path(__file__)),
        'new_training': False, 'new_scoring': False, 'new_timing': False, 'new_bootstrap': False,
    }
    with (output / 'summary.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({key: report[key] for key in ('pass', 'formal_sources_verified', 'support_files_rehashed',
          'current_registry_rows_verified', 'project_links_verified')}, flush=True)
except Exception as error:
    with (output / 'failure.json').open('x', encoding='utf-8') as handle:
        json.dump({'type': type(error).__name__, 'message': str(error),
                   'source_script_sha256': digest(Path(__file__))}, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    raise
