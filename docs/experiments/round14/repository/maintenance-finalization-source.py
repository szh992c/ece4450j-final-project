"""Bind the actual repository verification and retain the first path-resolution failure."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil


root = Path.cwd()
audit = root / 'outputs/experiments/round14/audits/repository-maintenance-20261122'
public = root / 'docs/experiments/round14/repository'
verification = root / 'outputs/experiments/round14/audits/repository-verification-20261122'
failed = root / 'outputs/experiments/round14/history/repository-verification-failed-20261122'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    with path.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


if (audit / 'final-summary.json').exists():
    raise FileExistsError('Inspect an existing final maintenance receipt before changing it.')
passed = read(verification / 'summary.json')
assert passed['pass'] is True and passed['formal_sources_verified'] == 122
assert passed['support_files_rehashed'] == 144 and passed['temporary_files_rehashed'] == 61
assert passed['source_script_sha256'] == sha(root / 'scripts/verify_round14_repository.py')
failure = read(failed / 'failure.json')
assert sha(audit / 'first-verifier-source.py') == failure['source_script_sha256']
move = read(audit / 'failure-recovery-move.json')
assert move['Status'] == 'verified' and move['FileCount'] == 1
for entry in move['Files']:
    retained = failed / entry['Relative']
    assert retained.stat().st_size == entry['Bytes'] and sha(retained) == entry['SHA256']
copies = read(audit / 'public-copies.json')
for source, name in [(failed / 'failure.json', 'first-verification-failure.json'),
                     (audit / 'first-verifier-source.py', 'first-verifier-source.py'),
                     (audit / 'failure-recovery-move.json', 'failure-recovery-move.json'),
                     (verification / 'summary.json', 'initial-archive-navigation-verification.json'),
                     (verification / 'links.json', 'initial-project-links.json'),
                     (Path(__file__), 'maintenance-finalization-source.py'),
                     (audit / 'record-maintenance.py', 'maintenance-record-source.py')]:
    shutil.copyfile(source, public / name)
    assert sha(source) == sha(public / name)
    copies[name] = {'source': source.relative_to(root).as_posix(), 'sha256': sha(source),
                    'bytes': source.stat().st_size}
registry_path, inventory_path = root / 'docs/experiments/runs.json', root / 'docs/experiments/inventory.md'
registry = read(registry_path)
before = read(root / 'outputs/experiments/round14/audits/finalization-20261121/registry-before.json')
assert registry['runs'][:161] == before['runs'] and registry['relocations'] == before['relocations']
for row in registry['runs'][161:]:
    if row['current_path'] == verification.relative_to(root).as_posix():
        row['entry'] = row['current_entry'] = (verification / 'summary.json').relative_to(root).as_posix()
        row['completion'] = '已完成；归档／链接／完成态接续及9个CLI帮助通过'
    if row['current_path'] == 'outputs/experiments/round14/runs/continuation-20261121':
        row['completion'] = '已完成；十五成员及全部六阶段核验／报告／归档'
new_row = {'name': 'round14:repository-verification-failed-20261122',
    'path': failed.relative_to(root).as_posix(), 'phase': '第十四轮发布前仓库整理',
    'role': '首次仓库核验遗漏维护映射解析的失败；修复前字节保留', 'usage': '历史保留',
    'completion': '失败保留；修正后同来源完整核验通过',
    'entry': (failed / 'failure.json').relative_to(root).as_posix(),
    'report': 'docs/experiments/round14/repository/README.md', 'experiment_id': 'round14',
    'current_path': failed.relative_to(root).as_posix(),
    'current_entry': (failed / 'failure.json').relative_to(root).as_posix(),
    'current_report': 'docs/experiments/round14/repository/README.md',
    'migration_status': 'round14-maintenance-native-archive',
    'artifact_integrity': '原失败源码按摘要恢复；PowerShell移动与原失败逐字节绑定'}
assert not any(row['name'] == new_row['name'] for row in registry['runs'])
registry['runs'].append(new_row)
registry['updated_at'] = datetime.now(timezone(timedelta(hours=8))).isoformat()
registry['repository_maintenance'].update({'failure_evidence_files_moved': 1,
    'verification': (verification / 'summary.json').relative_to(root).as_posix(),
    'verified_project_links_at_initial_check': passed['project_links_verified']})
write(registry_path, registry)
text = inventory_path.read_text(encoding='utf-8')
start = text.index('<!-- round14-inventory -->')
stop = text.index('<!-- /round14-inventory -->', start) + len('<!-- /round14-inventory -->')
lines = ['<!-- round14-inventory -->',
    f'第十四轮及其维护新增{len(registry["runs"])-161}项登记；共{len(registry["runs"])}项。'
    '原161项字段及279条历史恢复映射逐项保留。', '',
    '| 运行／证据 | 状态 | 当前入口 |', '| --- | --- | --- |']
for row in registry['runs'][161:]:
    lines.append(f'| {row["role"]} | {row["completion"]} | [{row["name"]}](../../{row["current_entry"]}) |')
lines.append('<!-- /round14-inventory -->')
inventory_path.write_text(text[:start] + '\n'.join(lines) + text[stop:], encoding='utf-8')
for row in registry['runs']:
    assert (root / row['current_path']).exists() and (root / row['current_entry']).exists()
assert registry['runs'][:161] == before['runs'] and registry['relocations'] == before['relocations']
summary = {'schema': 'round14-repository-maintenance-final-record-v1', 'pass': True,
    'support_files_moved': 144, 'temporary_files_moved': 61, 'failure_files_moved': 1,
    'total_files_moved': 206, 'files_deleted': 0, 'registry_rows_verified': len(registry['runs']),
    'historical_registry_rows_preserved': 161, 'historical_relocations_preserved': 279,
    'initial_repository_verification_sha256': sha(verification / 'summary.json'),
    'initial_project_links_verified': passed['project_links_verified'],
    'failure_recovery_move_sha256': sha(audit / 'failure-recovery-move.json'),
    'original_failed_verifier_sha256': failure['source_script_sha256'],
    'corrected_verifier_sha256': sha(root / 'scripts/verify_round14_repository.py'),
    'source_script_sha256': sha(Path(__file__)), 'new_training': False, 'new_scoring': False,
    'new_timing': False, 'new_bootstrap': False}
write(audit / 'final-summary.json', summary)
shutil.copyfile(audit / 'final-summary.json', public / 'final-maintenance-audit.json')
copies['final-maintenance-audit.json'] = {'source': (audit / 'final-summary.json').relative_to(root).as_posix(),
    'sha256': sha(audit / 'final-summary.json'), 'bytes': (audit / 'final-summary.json').stat().st_size}
sources = {name: sha(root / name) for name in ('scripts/archive_repository_materials.ps1',
    'scripts/verify_round14_repository.py', 'scripts/verify_round14_publication.py')}
documents = {name: sha(root / name) for name in ('docs/experiments/round14/repository/README.md',
    'docs/experiments/round14/recovery-map-maintenance.json', 'docs/guides/maintenance.md')}
write(public / 'publication-binding.json', {'schema': 'round14-repository-maintenance-publication-v1',
    'copies': copies, 'sources': sources, 'documents': documents,
    'formal_report_bytes_preserved': {name: sha(root / 'docs/experiments/round14' / name)
                                    for name in ('results.md', 'review.md')}})
print({'repository_finalization': 'passed', 'registry_rows': len(registry['runs']),
       'files_moved': 206, 'public_copies': len(copies)}, flush=True)
