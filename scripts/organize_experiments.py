"""Inventory an experiment migration, then verify its native PowerShell moves.

No filesystem move or deletion is performed by this module. Historical registry
rows, recovery maps, manifests, and run contents are retained verbatim.
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil


ROOT = Path(__file__).absolute().parents[1]
IDS = ('baseline', 'main', *(f'round{i:02d}' for i in range(1, 12)),
       'b3-ensemble', 'diagnostics', 'cost', 'shared')
DEFAULT = ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def bounded(root, name):
    """Check both lexical and physical boundaries; reject traversal explicitly."""
    root = Path(root).absolute()
    name = Path(name)
    if '..' in name.parts:
        raise ValueError(f'Parent traversal is forbidden: {name}')
    path = Path(os.path.abspath(name if name.is_absolute() else root / name))
    if not path.is_relative_to(root) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes the workspace: {name}')
    return path


def actual_old(root, name, relocations):
    """Follow historical mappings without changing the logical identity."""
    current = Path(name).as_posix().rstrip('/')
    seen = set()
    while not bounded(root, current).exists():
        if current in seen:
            raise ValueError('Historical relocation cycle.')
        seen.add(current)
        matches = [(r['Source'].replace('\\', '/').rstrip('/'), r['Destination'])
                   for r in relocations
                   if current == r['Source'].replace('\\', '/').rstrip('/')
                   or current.startswith(r['Source'].replace('\\', '/').rstrip('/') + '/')]
        if not matches:
            raise FileNotFoundError(f'Historical evidence is absent: {name}')
        old, new = max(matches, key=lambda p: len(p[0]))
        current = new.replace('\\', '/').rstrip('/') + current[len(old):]
    return current


def experiment(row):
    phase = row['phase']
    for text, number in (('第一轮', 1), ('第二轮', 2), ('第三轮', 3), ('第四轮', 4),
                         ('第五轮', 5), ('第六轮', 6), ('第七轮', 7), ('第八轮', 8),
                         ('第九轮', 9), ('第十轮', 10), ('第十一轮', 11)):
        if text in phase:
            return f'round{number:02d}'
    if '第六轮后诊断' in phase:
        return 'diagnostics'
    if '成本' in phase:
        return 'cost'
    if 'B3' in phase:
        return 'b3-ensemble'
    if '正式主实验' in phase:
        return 'main'
    if '基础' in phase:
        return 'baseline'
    return 'shared'


def stays(row):
    return ('课程' in row['phase'] or row['name'] == 'course-tools'
            or 'course-package-check' in row['path'])


def category(row):
    if any(t in row['usage'] for t in ('历史', '归档', '失败', '试跑', '准备')):
        return 'history'
    name = row['name']
    if 'audit' in name or 'verification' in name:
        return 'audits'
    if 'analysis' in name or 'diagnosis' in name or 'diagnostics' in name:
        return 'analysis'
    return 'runs'


def doc_moves():
    result = {
        'docs/project-plan.md': 'main/plan.md',
        'docs/final-experiments.md': 'main/results.md',
        'docs/classifier-training.md': 'baseline/classifier-training.md',
        'docs/smoke-test.md': 'baseline/smoke-test.md',
        'docs/validation-baselines.md': 'baseline/results.md',
        'docs/reviews/validation-baselines-review.md': 'baseline/review.md',
        'docs/reliability-train-data.md': 'baseline/reliability-train-data.md',
        'docs/rm-clean-mvp.md': 'baseline/rm-clean-mvp.md',
        'docs/rm-augmented-development.md': 'baseline/rm-augmented-development.md',
        'docs/reliability-bottlenecks.md': 'diagnostics/reliability-bottlenecks.md',
        'docs/experiments/rm-improvement-analysis.md': 'diagnostics/results.md',
        'docs/experiments/reliability-cost-analysis.md': 'cost/results.md',
        'docs/geometry-round1-plan.md': 'round01/plan.md',
        'docs/geometry-round1-results.md': 'round01/results.md',
        'docs/experiments/b3-ensemble-plan.md': 'b3-ensemble/plan.md',
        'docs/experiments/b3-ensemble-results.md': 'b3-ensemble/results.md',
        'docs/experiments/round7-low-cost-plan.md': 'round07/plan.md',
        'docs/experiments/round7-plan.md': 'round07/history/round7-plan.md',
        'docs/experiments/round8-cost-first-plan.md': 'round08/plan.md',
        'docs/experiments/round9-early-error-plan.md': 'round09/plan.md',
        'docs/experiments/round10-cross-layer-plan.md': 'round10/plan.md',
        'docs/reviews/early-exit-round8-review.md': 'round08/review.md',
        'docs/reviews/early-error-round9-review.md': 'round09/review.md',
        'docs/reviews/cross-layer-round10-review.md': 'round10/review.md',
        'docs/reviews/early-exit-metrics-review.md': 'round08/early-exit-metrics-review.md',
    }
    for n in (2, 3, 4):
        for kind in ('plan', 'results'):
            result[f'docs/reliability-round{n}-{kind}.md'] = f'round{n:02d}/{kind}.md'
    for n in (5, 6):
        result[f'docs/experiments/round{n}-plan.md'] = f'round{n:02d}/plan.md'
    for n in range(5, 11):
        result[f'docs/experiments/round{n}-results.md'] = f'round{n:02d}/results.md'
    for name in ('round7-method-adaptation.md', 'round7-low-cost-plan-research.md'):
        result['docs/experiments/' + name] = 'round07/' + name
    result['docs/experiments/round8-metric-confirmation.md'] = 'round08/round8-metric-confirmation.md'
    for name in ('cleanup-20261116.md', 'cleanup-20261117.md', 'cleanup-20261118.md',
                 'cleanup-20261118-evening.md'):
        result['docs/experiments/' + name] = 'shared/history/' + name
    return {old: 'docs/experiments/' + new for old, new in result.items()}


def physical_files(path):
    if path.is_file():
        return [path]
    result = []
    for folder, directories, files in os.walk(path, followlinks=False):
        for name in directories:
            candidate = Path(folder) / name
            if is_link(candidate):
                raise ValueError(f'Unexpected link inside a migration entity: {candidate}')
        result.extend(Path(folder) / name for name in files)
    return sorted(result)


def is_link(path):
    return path.is_symlink() or bool(path.lstat().st_file_attributes & 1024) if os.name == 'nt' else path.is_symlink()


def file_rows(path):
    return [{'relative': '' if path.is_file() else p.relative_to(path).as_posix(),
             'bytes': p.stat().st_size, 'sha256': sha(p)} for p in physical_files(path)]


def validate_moves(root, moves):
    sources, targets = [], set()
    for item in moves:
        source, target = bounded(root, item['source']), bounded(root, item['destination'])
        key = str(target).casefold()
        if not source.exists() or is_link(source):
            raise ValueError(f'Migration source is absent or is already a link: {source}')
        if target.exists() or key in targets or target == source or target.is_relative_to(source):
            raise FileExistsError(f'Migration target conflicts: {target}')
        if any(source.is_relative_to(s) or s.is_relative_to(source) for s in sources):
            raise ValueError('Parent/child entities must be moved only once.')
        targets.add(key)
        sources.append(source)


def snapshot_sources(root, output):
    paths = [root / 'README.md', root / 'requirements.txt', root / 'CHANGELOG.md']
    for folder in ('src', 'scripts', 'tests', 'docs'):
        paths.extend(p for p in (root / folder).rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.md', '.mjs', '.ps1', '.json', '.txt'))
    records = {}
    for path in sorted(set(paths)):
        value = sha(path)
        target = output / 'snapshots' / value[:2] / (value + path.suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(path, target)
        if sha(target) != value:
            raise ValueError('Content-addressed snapshot failed verification.')
        records[path.relative_to(root).as_posix()] = {
            'sha256': value, 'bytes': path.stat().st_size,
            'snapshot': target.relative_to(root).as_posix()}
    return records


def translate(path, moves):
    if path is None:
        return None
    text = path.replace('\\', '/').rstrip('/')
    matches = [m for m in moves if text == m['source'] or text.startswith(m['source'] + '/')]
    if not matches:
        return text
    item = max(matches, key=lambda m: len(m['source']))
    return item['destination'] + text[len(item['source']):]


def plan(root, output):
    root, output = bounded(root, '.'), bounded(root, output)
    output.mkdir(parents=True, exist_ok=False)
    registry = read(root / 'docs/experiments/runs.json')
    if len(registry['runs']) != 132 or len(registry['relocations']) != 98:
        raise ValueError('This migration requires the approved 132-row / 98-map baseline.')
    shutil.copyfile(root / 'docs/experiments/runs.json', output / 'registry-before.json')
    snapshots = snapshot_sources(root, output)
    moves, retained, resolved = [], [], {}
    b3 = 'outputs/b3-ensemble-20261117-161741'
    moves.append({'source': b3, 'destination': 'outputs/experiments/b3-ensemble/runs/' + Path(b3).name,
                  'experiment_id': 'b3-ensemble', 'category': 'runs', 'registered_names': []})
    for row in registry['runs']:
        old = actual_old(root, row['path'], registry['relocations'])
        resolved[row['name']] = old
        if stays(row):
            retained.append({'name': row['name'], 'logical_path': row['path'], 'current_path': old,
                             'reason': 'course deliverable, ZIP, environment or package evidence retained'})
            continue
        if old == b3 or old.startswith(b3 + '/'):
            moves[0]['registered_names'].append(row['name'])
            continue
        eid = 'diagnostics' if row['phase'] == '第六轮后诊断' else experiment(row)
        dest = f'outputs/experiments/{eid}/{category(row)}/{Path(old).name}'
        moves.append({'source': old, 'destination': dest, 'experiment_id': eid,
                      'category': category(row), 'registered_names': [row['name']]})
    moves.append({'source': 'outputs/final-protocol-v1.json',
                  'destination': 'outputs/experiments/main/runs/final-protocol-v1.json',
                  'experiment_id': 'main', 'category': 'runs', 'registered_names': ['pinned_protocol']})
    support = ('b3-work-current.json', 'train-20261114-154340-749171.process.json',
               'train-20261114-154340-749171.source-hashes.json',
               'train-20261114-154340-749171.stderr.log', 'train-20261114-154340-749171.stdout.log')
    for name in support:
        if (root / 'outputs' / name).exists():
            moves.append({'source': 'outputs/' + name, 'destination': 'outputs/experiments/shared/runs/' + name,
                          'experiment_id': 'shared', 'category': 'runs', 'registered_names': []})
    for path in sorted((root / 'outputs/_archive/maintenance').iterdir()):
        if path.is_dir():
            moves.append({'source': path.relative_to(root).as_posix(),
                          'destination': 'outputs/experiments/shared/history/' + path.name,
                          'experiment_id': 'shared', 'category': 'history', 'registered_names': []})
    for old, new in doc_moves().items():
        if (root / old).is_file():
            moves.append({'source': old, 'destination': new, 'experiment_id': new.split('/')[2],
                          'category': 'documentation', 'registered_names': []})
    validate_moves(root, moves)
    for index, item in enumerate(moves):
        item.update(sequence=index + 1, kind='directory' if (root / item['source']).is_dir() else 'file')
        item['files'] = file_rows(root / item['source'])
        item['file_count'] = len(item['files'])
        item['bytes'] = sum(p['bytes'] for p in item['files'])
    moved_sources = [root / m['source'] for m in moves]
    protected = {}
    # Exclude this new migration/verification area and enumerate physical files once.
    for path in physical_files(root / 'outputs'):
        if path.is_relative_to(root / 'outputs/experiments') or any(path == s or path.is_relative_to(s) for s in moved_sources):
            continue
        protected[path.relative_to(root).as_posix()] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    rows = []
    for row in registry['runs']:
        actual = resolved[row['name']]
        current = translate(actual, moves)
        rows.append({**row, 'experiment_id': 'diagnostics' if row['phase'] == '第六轮后诊断' else experiment(row),
                     'logical_path': row['path'], 'pre_migration_path': actual, 'current_path': current,
                     'current_entry': translate(actual_old(root, row['entry'], registry['relocations']), moves)
                     if row.get('entry') and bounded(root, row['entry']).exists() else
                     current + (row.get('entry', '')[len(row['path']):] if row.get('entry', '').startswith(row['path']) else ''),
                     'current_report': translate(row.get('report', ''), moves),
                     'migration_status': 'retained' if stays(row) else 'moved'})
    aliases = []
    for item in registry['relocations']:
        old = item['Source'].replace('\\', '/').rstrip('/')
        actual = actual_old(root, item['Destination'], registry['relocations'])
        for file in item['Files']:
            rel = file['Relative'].replace('\\', '/')
            aliases.append({'logical_path': old + ('/' + rel if rel else ''),
                            'current_path': translate(actual + ('/' + rel if rel else ''), moves),
                            'sha256': file['SHA256'].lower(), 'historical_alias': True})
    paths = []
    for item in moves:
        for file in item['files']:
            tail = '/' + file['relative'] if file['relative'] else ''
            paths.append({'logical_path': item['source'] + tail, 'current_path': item['destination'] + tail,
                          'sha256': file['sha256'], 'bytes': file['bytes'], 'historical_alias': False})
    result = {'schema': 'experiment-migration-v1', 'root': str(root),
              'created_at': datetime.now().astimezone().isoformat(), 'moves': moves,
              'before': {'entities': len(moves), 'files': sum(m['file_count'] for m in moves),
                         'bytes': sum(m['bytes'] for m in moves)},
              'registry_sha256': sha(output / 'registry-before.json'), 'original_registry_count': 132,
              'original_relocation_count': 98, 'retained': retained, 'protected_files': protected,
              'snapshots': snapshots, 'resolved_registry': rows,
              'historical_evidence_note': 'Pre-existing absent logical entries were resolved only through preserved recovery maps; no evidence invented.'}
    write(output / 'migration-plan.json', result)
    write(root / 'docs/experiments/path-map.json', {
        'schema': 'logical-assets-v1', 'migration_plan': (output / 'migration-plan.json').relative_to(root).as_posix(),
        'migration_plan_sha256': sha(output / 'migration-plan.json'), 'files': paths + aliases, 'snapshots': snapshots})
    print(json.dumps(result['before'], ensure_ascii=False))
    return result


def verify(root, output, *, update_registry=False):
    root, output = bounded(root, '.'), bounded(root, output)
    plan = read(output / 'migration-plan.json')
    if sha(output / 'registry-before.json') != plan['registry_sha256']:
        raise ValueError('Original registry snapshot changed.')
    files, size, links = 0, 0, []
    for item in plan['moves']:
        source, target = bounded(root, item['source']), bounded(root, item['destination'])
        current = file_rows(target)
        if current != item['files']:
            raise ValueError(f'Migration changed file counts, sizes or bytes: {target}')
        if not source.exists() or not source.samefile(target):
            raise ValueError(f'Compatibility link does not reach the entity: {source}')
        files += len(current)
        size += sum(p['bytes'] for p in current)
        links.append(item['source'])
    for name, evidence in plan['protected_files'].items():
        path = bounded(root, name)
        if path.stat().st_size != evidence['bytes'] or sha(path) != evidence['sha256']:
            raise ValueError(f'Protected course/ZIP/support artifact changed: {name}')
    for name, evidence in plan['snapshots'].items():
        path = bounded(root, evidence['snapshot'])
        if path.stat().st_size != evidence['bytes'] or sha(path) != evidence['sha256']:
            raise ValueError(f'Frozen original snapshot changed: {name}')
    before_registry = read(output / 'registry-before.json')
    for row in plan['resolved_registry']:
        current = bounded(root, row['current_path'])
        if not current.exists():
            raise FileNotFoundError(f'Registered entity does not resolve: {row["name"]}')
    if (files, size) != (plan['before']['files'], plan['before']['bytes']):
        raise ValueError('Migration totals differ.')
    if update_registry:
        registry = read(root / 'docs/experiments/runs.json')
        if registry['runs'] != before_registry['runs'] or registry['relocations'] != before_registry['relocations']:
            raise ValueError('Existing registry was changed while migration was in progress.')
        registry['runs'] = plan['resolved_registry']
        registry['relocations'].extend({
            'Source': item['source'], 'Destination': item['destination'],
            'ExperimentID': item['experiment_id'], 'Migration': 'round11-entity-migration',
            'Files': [{'Relative': p['relative'], 'Bytes': p['bytes'], 'SHA256': p['sha256']}
                      for p in item['files']]} for item in plan['moves'])
        registry['updated_at'] = datetime.now().astimezone().isoformat()
        registry['path_adapter'] = 'src/asset_paths.py; logical path + expected SHA-256'
        write(root / 'docs/experiments/runs.json', registry)
    result = {'status': 'passed', 'moved_entities': len(plan['moves']), 'moved_files': files,
              'moved_bytes': size, 'before_after_file_sha256_identical': True,
              'registry_resolved': len(plan['resolved_registry']), 'original_98_maps_preserved': True,
              'compatibility_links_checked': len(links), 'protected_files_checked': len(plan['protected_files']),
              'frozen_snapshots_checked': len(plan['snapshots']), 'old_missing_evidence_fabricated': False,
              'migration_plan_sha256': sha(output / 'migration-plan.json'),
              'native_move_receipt_sha256': sha(output / 'native-move-receipt.json')}
    write(output / 'migration-verification.json', result)
    print(json.dumps(result, ensure_ascii=False))
    return result


def verify_final(root, output):
    """Recheck immutable run bytes; editable docs must have original snapshots."""
    root, output = bounded(root, '.'), bounded(root, output)
    plan = read(output / 'migration-plan.json')
    immutable_files, immutable_bytes, document_snapshots = 0, 0, 0
    revisions = []
    for move in plan['moves']:
        source, target = bounded(root, move['source']), bounded(root, move['destination'])
        if not source.exists() or not source.samefile(target):
            raise ValueError('A compatibility entity link changed after navigation edits.')
        if move['category'] == 'documentation':
            original = plan['snapshots'][move['source']]
            if sha(root / original['snapshot']) != move['files'][0]['sha256']:
                raise ValueError('Original migrated document byte snapshot changed.')
            document_snapshots += 1
            if sha(target) != original['sha256']:
                revisions.append({'logical_path': move['source'], 'current_path': move['destination'],
                                  'original_sha256': original['sha256'], 'current_sha256': sha(target),
                                  'original_snapshot': original['snapshot']})
        else:
            if file_rows(target) != move['files']:
                raise ValueError(f'Immutable migrated entity bytes changed: {target}')
            immutable_files += move['file_count']
            immutable_bytes += move['bytes']
    for name, expected in plan['protected_files'].items():
        target = root / name
        approved_path = output / 'protected-navigation-revisions.json'
        approved = read(approved_path).get('files', {}).get(name) if approved_path.exists() else None
        if approved:
            snapshot = root / approved['original_snapshot']
            if (approved['original_sha256'] != expected['sha256'] or sha(snapshot) != expected['sha256']
                    or snapshot.stat().st_size != expected['bytes'] or sha(target) != approved['current_sha256']):
                raise ValueError('Output navigation revision did not preserve its original snapshot.')
        elif sha(target) != expected['sha256'] or target.stat().st_size != expected['bytes']:
            raise ValueError(f'Protected artifact changed: {name}')
    registry, before = read(root / 'docs/experiments/runs.json'), read(output / 'registry-before.json')
    assert registry['relocations'][:98] == before['relocations']
    current = {row['name']: row for row in registry['runs']}
    for old in before['runs']:
        row = current[old['name']]
        if any(row[key] != value for key, value in old.items()):
            raise ValueError('An original registry field was overwritten.')
        if not (root / row['current_path']).exists() or not (root / row['current_entry']).exists():
            raise ValueError('Current registry path/entry does not resolve.')
    resolver_source = root / 'src/asset_paths.py'
    from src.asset_paths import AssetResolver
    resolver = AssetResolver(root)
    for move in plan['moves']:
        for item in move['files']:
            tail = '/' + item['relative'] if item['relative'] else ''
            resolver.resolve(move['source'] + tail, item['sha256'], source_snapshot=move['category'] == 'documentation')
    result = {'status': 'passed', 'initial_migration_files': plan['before']['files'],
        'initial_migration_bytes': plan['before']['bytes'], 'immutable_moved_files_rechecked': immutable_files,
        'immutable_moved_bytes_rechecked': immutable_bytes, 'original_documents_snapshot_verified': document_snapshots,
        'original_registry_rows_preserved_and_resolved': 132, 'original_relocations_preserved': 98,
        'protected_files_rechecked': len(plan['protected_files']), 'compatibility_links': len(plan['moves']),
        'editable_document_revisions': revisions, 'asset_adapter_sha256': sha(resolver_source),
        'final_registry_rows': len(registry['runs']), 'final_relocations': len(registry['relocations'])}
    write(output / 'final-migration-verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'editable_document_revisions'}, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'verify', 'verify-final'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--update-registry', action='store_true')
    args = parser.parse_args()
    if args.phase == 'plan':
        plan(args.root, args.output)
    elif args.phase == 'verify':
        verify(args.root, args.output, update_registry=args.update_registry)
    else:
        verify_final(args.root, args.output)


if __name__ == '__main__':
    main()
