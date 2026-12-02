"""List experiments, check registered artifacts, and append verified native stages."""

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path

from scripts.organize_experiments import bounded, read, sha, write


ROOT = Path(__file__).absolute().parents[1]
EXCLUDED = {'source', 'snapshots', '__pycache__', 'binary', 'preflight-temp'}


def experiments(root, registry=None):
    """Use existing document groups and registry IDs as the experiment catalog."""
    if registry is None:
        registry = read(root / 'docs/experiments/runs.json')
    ids = {row['experiment_id'] for row in registry['runs']}
    for directory in (root / 'docs/experiments').iterdir():
        if directory.is_dir() and (directory / 'README.md').is_file():
            ids.add(directory.name)
    return sorted(ids)


def experiment_base(root, experiment_id, registry=None):
    if experiment_id not in experiments(root, registry):
        raise ValueError(f'Unknown experiment: {experiment_id}')
    return bounded(root, f'outputs/experiments/{experiment_id}')


def list_experiments(root):
    registry = read(root / 'docs/experiments/runs.json')
    counts = Counter(row['experiment_id'] for row in registry['runs'])
    return [{'experiment': name, 'registered_stages': counts[name],
             'local_outputs': bounded(root, f'outputs/experiments/{name}').is_dir(),
             'documentation': f'docs/experiments/{name}/README.md'}
            for name in experiments(root, registry)]


def check_registry(root, experiment_id=None, verify_artifacts=False, *, metadata_only=False):
    """Check local artifacts or just the registry and reports available in Git."""
    if verify_artifacts and metadata_only:
        raise ValueError('Metadata-only checks cannot verify local artifacts.')
    registry = read(root / 'docs/experiments/runs.json')
    rows = registry['runs']
    if experiment_id is not None:
        experiment_base(root, experiment_id, registry)
        rows = [row for row in rows if row['experiment_id'] == experiment_id]
    if metadata_only:
        root = Path(root).absolute()
        reports = set()
        without_report = 0
        for row in rows:
            directory = bounded(root, row['current_path'])
            entry = bounded(root, row['current_entry'])
            if not directory.is_relative_to(root / 'outputs') or not entry.is_relative_to(directory):
                raise ValueError(f'Invalid output path in registry: {row["name"]}')
            if row['current_report'] is None:
                without_report += 1
                continue
            report = bounded(root, row['current_report'])
            if not report.is_relative_to(root / 'docs') or not report.is_file():
                raise FileNotFoundError(f'Registered report is missing: {row["current_report"]}')
            reports.add(report)
        return {'registered_rows_checked': len(rows), 'reports_checked': len(reports),
                'rows_without_report': without_report, 'historical_relocations': len(registry['relocations']),
                'local_artifacts_checked': False}
    verified = 0
    for row in rows:
        directory = bounded(root, row['current_path'])
        entry = bounded(root, row['current_entry'])
        if not directory.exists() or not entry.exists():
            raise FileNotFoundError(f'Registered artifact is missing: {row["name"]}')
        has_receipt = (directory / 'manifest.json').is_file() and (directory / 'summary.json').is_file()
        if verify_artifacts and (has_receipt or 'artifact_summary_sha256' in row):
            from src.experiment_utils import verify_run

            verify_run(directory)
            if 'artifact_summary_sha256' in row:
                if sha(entry) != row['artifact_summary_sha256']:
                    raise ValueError(f'Registered summary changed: {row["name"]}')
                if sha(directory / 'manifest.json') != row['artifact_manifest_sha256']:
                    raise ValueError(f'Registered manifest changed: {row["name"]}')
            verified += 1
    return {'registered_entries_checked': len(rows), 'manifests_verified': verified,
            'historical_relocations': len(registry['relocations'])}


def native_rows(root, experiment_id, report):
    """Read actual receipts, preserving unsuccessful gates as historical evidence."""
    from src.experiment_utils import verify_run

    base = experiment_base(root, experiment_id)
    report_path = bounded(root, report)
    if not report_path.is_file() or not report_path.is_relative_to(root / 'docs'):
        raise FileNotFoundError(f'Experiment documentation is missing: {report}')
    report = report_path.relative_to(root).as_posix()
    rows = []
    for summary_path in sorted(base.rglob('summary.json')):
        parts = summary_path.relative_to(base).parts
        if EXCLUDED.intersection(parts) or not (summary_path.parent / 'manifest.json').is_file():
            continue
        directory = bounded(root, summary_path.parent)
        if directory.resolve() != directory:
            raise ValueError(f'Native registration cannot traverse a compatibility link: {directory}')
        summary = verify_run(directory)
        path = directory.relative_to(root).as_posix()
        entry = summary_path.relative_to(root).as_posix()
        failed_gate = summary.get('pass') is False or summary.get('source_gate_pass') is False
        usage = '历史保留' if parts[0] == 'history' or failed_gate else '验证保留'
        rows.append({'name': experiment_id + '-' + directory.relative_to(base).as_posix().replace('/', '-'),
                     'path': path, 'phase': experiment_id, 'role': summary.get('kind', 'stage'),
                     'usage': usage, 'completion': '已完成，核验或来源门槛未通过' if failed_gate else '已完成',
                     'entry': entry, 'report': report,
                     'artifact_integrity': '原始 manifest 与全部所列文件逐项 SHA-256 核验通过',
                     'artifact_summary_sha256': sha(summary_path),
                     'artifact_manifest_sha256': sha(directory / 'manifest.json'),
                     'last_event': 'completed', 'notes': '完成收据已核验；模型和完整预测留本地。',
                     'experiment_id': experiment_id, 'logical_path': path, 'current_path': path,
                     'current_entry': entry, 'current_report': report, 'migration_status': 'native'})
    return rows


def register(root, experiment_id, report, output):
    """Append after verification, with an exclusive lock and atomic registry write."""
    root = Path(root).absolute()
    base = experiment_base(root, experiment_id)
    output = bounded(root, output)
    if output.parent != base / 'audits' or output.exists():
        raise ValueError('Registration receipt requires a new direct experiment/audits directory.')
    candidates = native_rows(root, experiment_id, report)
    if not candidates:
        raise ValueError('No completed manifest-backed stages were found.')
    registry_path = root / 'docs/experiments/runs.json'
    lock = registry_path.with_suffix('.json.lock')
    with lock.open('x', encoding='utf-8'):
        pass
    try:
        registry = read(registry_path)
        known = {row['current_path']: row for row in registry['runs']}
        for row in candidates:
            previous = known.get(row['current_path'])
            if previous and 'artifact_summary_sha256' in previous:
                for field in ('artifact_summary_sha256', 'artifact_manifest_sha256'):
                    if previous[field] != row[field]:
                        raise ValueError(f'Registered evidence changed: {row["name"]}')
        additions = [row for row in candidates if row['current_path'] not in known]
        output.mkdir(parents=True)
        (output / 'registry-before.json').write_bytes(registry_path.read_bytes())
        receipt = {'schema': 'native-experiment-registration-v1',
                   'status': 'prepared',
                   'created_at': datetime.now().astimezone().isoformat(),
                   'experiment': experiment_id, 'verified_stages': len(candidates),
                   'prior_rows_preserved': len(registry['runs']), 'added_rows': len(additions),
                   'current_rows': len(registry['runs']) + len(additions),
                   'historical_relocations_preserved': len(registry['relocations']),
                   'registry_before_sha256': sha(output / 'registry-before.json'),
                   'registered_paths': [row['current_path'] for row in additions]}
        write(output / 'registration.json', receipt)
        if additions:
            registry['runs'].extend(additions)
            registry['updated_at'] = receipt['created_at']
            temporary = output / 'registry-after.json'
            # Match the existing registry serialization to keep historical diffs small.
            temporary.write_text(json.dumps(registry, indent=2, allow_nan=False) + '\n',
                                 encoding='utf-8', newline='\n')
            os.replace(temporary, registry_path)
        receipt['status'] = 'complete'
        receipt['registry_after_sha256'] = sha(registry_path)
        write(output / 'registration.json', receipt)
        return receipt
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='List experiment documentation and local availability.')
    check = commands.add_parser('check', help='Check registered local entries.')
    check.add_argument('--experiment')
    scope = check.add_mutually_exclusive_group()
    scope.add_argument('--verify-artifacts', action='store_true')
    scope.add_argument('--metadata-only', action='store_true', help='Check registry paths and reports without local outputs.')
    append = commands.add_parser('register', help='Append verified native stages without changing prior rows.')
    append.add_argument('--experiment', required=True)
    append.add_argument('--report', required=True)
    append.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'list':
        result = list_experiments(ROOT)
    elif args.command == 'check':
        result = check_registry(ROOT, args.experiment, args.verify_artifacts, metadata_only=args.metadata_only)
    else:
        result = register(ROOT, args.experiment, args.report, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
