"""Record verified native moves and append maintenance entities without changing historical records."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil


root = Path.cwd()
docs = root / 'docs/experiments/round14'
audit = root / 'outputs/experiments/round14/audits/repository-maintenance-20261122'
public = docs / 'repository'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    with path.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


if (audit / 'summary.json').exists():
    raise FileExistsError('Inspect an existing maintenance receipt instead of overwriting it.')
batches = []
for name, experiment in [('repository-move-smoke-20261122', 'round14'),
                         ('repository-temporary-materials-20261122', 'round14'),
                         ('repository-temporary-materials-20261122', 'shared')]:
    receipt_path = root / f'outputs/experiments/{experiment}/history/{name}/movement-receipt.json'
    receipt = read(receipt_path)
    assert receipt['Status'] == 'verified' and receipt['DeletedFiles'] == 0
    assert receipt['FileCount'] == sum(move['FileCount'] for move in receipt['Moves'])
    assert receipt['Bytes'] == sum(move['Bytes'] for move in receipt['Moves'])
    for move in receipt['Moves']:
        source, target = root / move['Source'], root / move['Destination']
        assert source.resolve().is_relative_to(root / 'tmp') and not source.exists()
        assert target.resolve().is_relative_to(root / 'outputs/experiments')
        files = list(target.rglob('*')) if move['Kind'] == 'directory' else [target]
        files = [path for path in files if path.is_file()]
        assert len(files) == move['FileCount'] == len(move['Files'])
        assert sum(path.stat().st_size for path in files) == move['Bytes']
        for item in move['Files']:
            retained = target / item['Relative'] if move['Kind'] == 'directory' else target
            assert retained.stat().st_size == item['Bytes'] and sha(retained) == item['SHA256']
    batches.append({'experiment': experiment, 'directory': receipt_path.parent.relative_to(root).as_posix(),
                    'receipt': receipt_path.relative_to(root).as_posix(), 'receipt_sha256': sha(receipt_path),
                    'sources': len(receipt['Moves']), 'files': receipt['FileCount'], 'bytes': receipt['Bytes'],
                    'reason': receipt['Reason']})
mapping = {'schema': 'round14-repository-maintenance-recovery-v1', 'batches': batches,
           'formal_recovery_map_sha256': sha(docs / 'recovery-map.json'),
           'support_recovery_map_sha256': sha(docs / 'recovery-map-support.json'),
           'source_script': 'scripts/archive_repository_materials.ps1',
           'source_script_sha256': sha(root / 'scripts/archive_repository_materials.ps1'),
           'files_deleted': 0}
write(docs / 'recovery-map-maintenance.json', mapping)
copies = {}
for index, batch in enumerate(batches, 1):
    name = f'movement-receipt-{index:02d}.json'
    original, target = root / batch['receipt'], public / name
    shutil.copyfile(original, target)
    assert sha(target) == batch['receipt_sha256']
    copies[name] = {'source': batch['receipt'], 'sha256': sha(target), 'bytes': target.stat().st_size}

registry_path, inventory_path = root / 'docs/experiments/runs.json', root / 'docs/experiments/inventory.md'
registry = read(registry_path)
before = read(root / 'outputs/experiments/round14/audits/finalization-20261121/registry-before.json')
assert len(before['runs']) == 161 and len(before['relocations']) == 279
assert registry['runs'][:161] == before['runs'] and registry['relocations'] == before['relocations']
known = {row['name'] for row in registry['runs']}


def append(path, entry, role, completion):
    relative = path.relative_to(root).as_posix()
    name = 'round14:' + relative.split('/experiments/', 1)[1]
    assert name not in known
    row = {'name': name, 'path': relative, 'phase': '第十四轮发布前仓库整理', 'role': role,
           'usage': '历史保留' if 'history' in path.parts else '复现来源', 'completion': completion,
           'entry': entry.relative_to(root).as_posix(), 'report': 'docs/experiments/round14/repository/README.md',
           'experiment_id': 'round14', 'current_path': relative,
           'current_entry': entry.relative_to(root).as_posix(),
           'current_report': 'docs/experiments/round14/repository/README.md',
           'migration_status': 'round14-maintenance-native-archive',
           'artifact_integrity': '原有记录不改；维护恢复映射与逐文件PowerShell移动凭证绑定'}
    registry['runs'].append(row)
    known.add(name)


for batch in batches:
    path = root / batch['directory']
    append(path, root / batch['receipt'], '发布前临时材料／模拟核验原字节归档', '移动与逐文件核验已完成')
append(audit, audit / 'summary.json', '仓库整理原始移动凭证与历史登记保护', '已完成')
verification = root / 'outputs/experiments/round14/audits/repository-verification-20261122'
append(verification, verification, '归档／登记／链接与完成态复现核验', '核验排定；完成状态以实际入口为准')
registry['updated_at'] = datetime.now(timezone(timedelta(hours=8))).isoformat()
registry['repository_maintenance'] = {'receipt': (audit / 'summary.json').relative_to(root).as_posix(),
    'recovery_map': 'docs/experiments/round14/recovery-map-maintenance.json',
    'temporary_files_moved': sum(batch['files'] for batch in batches), 'files_deleted': 0,
    'historical_registry_rows_preserved': 161, 'historical_relocations_preserved': 279}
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
summary = {'schema': 'round14-repository-maintenance-native-move-verification-v1', 'pass': True,
           'temporary_sources_moved': sum(batch['sources'] for batch in batches),
           'temporary_files_moved': sum(batch['files'] for batch in batches),
           'temporary_bytes_moved': sum(batch['bytes'] for batch in batches),
           'files_deleted': 0, 'batches': batches, 'registry_rows': len(registry['runs']),
           'historical_registry_rows_preserved': 161, 'historical_relocations_preserved': 279,
           'formal_reports_preserved': {name: sha(docs / name) for name in ('results.md', 'review.md')},
           'maintenance_recovery_map_sha256': sha(docs / 'recovery-map-maintenance.json'),
           'source_script_sha256': sha(Path(__file__))}
write(audit / 'summary.json', summary)
shutil.copyfile(audit / 'summary.json', public / 'maintenance-audit.json')
copies['maintenance-audit.json'] = {'source': (audit / 'summary.json').relative_to(root).as_posix(),
    'sha256': sha(audit / 'summary.json'), 'bytes': (audit / 'summary.json').stat().st_size}
write(audit / 'public-copies.json', copies)
print({'maintenance_moves': 'verified', 'temporary_files': summary['temporary_files_moved'],
       'registry_rows': summary['registry_rows'], 'deleted_files': 0}, flush=True)
