"""Append an engineering version while preserving every original freeze hash."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil

from scripts.run_independent_confirmation_round12 import RunTrajectory, read
from src.asset_paths import logical_path
from src.confirmation_evidence import (project_dependencies, source_bindings, REVISION_EVENT, trajectory_events)
from src.evaluate_baselines import file_sha256, write_json


ROOT = Path(__file__).absolute().parents[1]
BEFORE = ROOT / 'outputs/experiments/round12/history/engineering-review-20261119/sources-before.json'


def record(run, label):
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        raise FileExistsError('A finished run cannot register execution revisions.')
    if not label or any(ch not in 'abcdefghijklmnopqrstuvwxyz0123456789-_' for ch in label):
        raise ValueError('Use a simple, unique source revision label.')
    config = read(run / 'config.json')
    original = config['input_sha256']
    previous = {name: {'current_sha256': checksum, 'snapshot': logical_path(run / 'source' / name)}
                for name, checksum in original.items() if Path(name).suffix == '.py'}
    for event in trajectory_events(run):
        if event['event'] == REVISION_EVENT:
            for name, row in read(ROOT / event['revision_path'])['files'].items():
                previous[name] = row
    before = read(BEFORE)['files']
    paths = [ROOT / 'scripts' / name for name in ('run_independent_confirmation_round12.py',
             'audit_independent_confirmation_round12.py', 'benchmark_independent_confirmation_round12.py')]
    dependencies = project_dependencies(paths)
    folder = run / 'source-revisions' / label
    folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for source in dependencies:
        name, checksum = logical_path(source), file_sha256(source)
        old = previous.get(name)
        if old and old['current_sha256'] == checksum:
            continue
        prior_checksum = old['current_sha256'] if old else before.get(name, {}).get('sha256')
        prior_snapshot = old['snapshot'] if old else before.get(name, {}).get('snapshot')
        if prior_checksum is not None and file_sha256(ROOT / prior_snapshot) != prior_checksum:
            raise ValueError('The preserved prior execution source snapshot changed.')
        snapshot = folder / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot)
        if file_sha256(snapshot) != checksum:
            raise ValueError('Source snapshot changed during copying.')
        files[name] = {'previous_sha256': prior_checksum, 'previous_snapshot': prior_snapshot,
            'current_sha256': checksum, 'snapshot': logical_path(snapshot), 'original_prepared_sha256': original.get(name),
            'preparation_binding_missing': name not in original,
            'purpose': 'audit evidence validation, complete dependency binding, sealed status and timing provenance'}
    revision = {'schema': 'round12-execution-source-revision-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'original_config_sha256': file_sha256(run / 'config.json'),
        'original_protocol_sha256': file_sha256(run / 'frozen-protocol.json'),
        'scientific_assets_changed': False, 'applies_to': ['audit', 'benchmark', 'finish'],
        'selection_and_scoring_repeated': False, 'original_scoring_source_retained': True,
        'historical_limitation': 'prepare omitted some transitively imported modules; their first binding is explicitly retrospective',
        'files': files, 'execution_dependencies': [logical_path(p) for p in dependencies]}
    path = folder / 'revision.json'
    write_json(path, revision)
    RunTrajectory(run).add(REVISION_EVENT, revision_path=logical_path(path), revision_sha256=file_sha256(path),
                           revised_sources=len(files), scientific_assets_changed=False)
    source_bindings(run)
    print({'source_revision': label, 'files': len(files), 'dependencies': len(dependencies), 'scientific_assets_changed': False})
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    record(args.run.absolute(), args.label)


if __name__ == '__main__':
    main()
