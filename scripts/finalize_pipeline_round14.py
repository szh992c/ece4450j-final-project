"""Archive nonformal evidence with native moves and append round14 navigation."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import ROOT, execution_sources, finish_stage, start_stage, verify_completed


ROUND = ROOT / 'outputs/experiments/round14'
DOCS = ROOT / 'docs/experiments/round14'
MARKER = '<!-- round14-current -->'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def move_history(source, reason):
    source = source.resolve()
    if (not source.is_relative_to(ROUND) or source.is_relative_to(ROUND / 'history')
            or source.name.startswith(('sources-20261121', 'pipelines-', 'fitting-', 'evaluation-', 'cost-', 'continuation-'))):
        raise ValueError('Only explicitly named nonformal/replaced evidence can move to history.')
    if (source / 'summary.json').exists():
        summary = verify_completed(source)
        if summary.get('kind', '').startswith(('round14-trained-member', 'round14-fifteen-backbones')):
            raise ValueError('Formal trained members must stay in runs.')
    shell = shutil.which('pwsh') or shutil.which('powershell')
    command = [shell, '-NoProfile', '-File', str(ROOT / 'scripts/archive_pipeline_round14.ps1'),
               '-SourcePath', str(source), '-WorkspacePath', str(ROOT), '-Reason', reason, '-AllowCompleted']
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('Native history move failed: ' + result.stdout + result.stderr)
    return json.loads(result.stdout)


def movement_map():
    mappings = []
    receipts = ROUND / 'history/movement-receipts'
    if receipts.exists():
        for path in sorted(receipts.glob('*.json')):
            receipt = json.loads(path.read_text(encoding='utf-8-sig'))
            if receipt['Status'] != 'verified':
                raise ValueError('A history movement receipt is not fully verified.')
            source, destination = Path(receipt['Source']).resolve(), Path(receipt['Destination']).resolve()
            if not source.is_relative_to(ROUND) or not destination.is_relative_to(ROUND / 'history'):
                raise ValueError('A recorded history move escapes round14.')
            entries = receipt['Files']
            entries = entries if isinstance(entries, list) else [entries]
            entries = [entry for entry in entries if entry is not None]
            files = [path for path in destination.rglob('*') if path.is_file()]
            if len(files) != receipt['FileCount'] or len(entries) != len(files):
                raise ValueError('Moved history file cardinality differs from its receipt.')
            for entry in entries:
                target = destination / entry['Relative']
                if target.stat().st_size != entry['Bytes'] or digest(target) != entry['SHA256']:
                    raise ValueError('History evidence changed after its byte-verified move.')
            mappings.append({'source': source.relative_to(ROOT).as_posix(),
                             'destination': destination.relative_to(ROOT).as_posix(),
                             'reason': receipt['Reason'], 'files': len(files), 'bytes': receipt['Bytes'],
                             'receipt': path.relative_to(ROOT).as_posix(), 'receipt_sha256': digest(path)})
    return mappings


def managed_paragraph(path, paragraph):
    text = path.read_text(encoding='utf-8')
    block = MARKER + '\n' + paragraph + '\n<!-- /round14-current -->'
    if MARKER in text:
        start = text.index(MARKER)
        stop = text.index('<!-- /round14-current -->', start) + len('<!-- /round14-current -->')
        text = text[:start] + block + text[stop:]
    else:
        first, rest = text.split('\n', 1)
        text = first + '\n\n' + block + '\n' + rest
    path.write_text(text, encoding='utf-8')


def register(sources, training, fitting, evaluation, analysis, benchmark, audits, continuation, finalization):
    registry_path = ROOT / 'docs/experiments/runs.json'
    before = read_json(finalization / 'registry-before.json')
    registry = read_json(registry_path)
    count = len(before['runs'])
    if (registry['runs'][:count] != before['runs'] or registry['relocations'] != before['relocations']
            or any(row.get('experiment_id') != 'round14' for row in registry['runs'][count:])):
        raise ValueError('Historical registry fields/mappings or unrelated additions changed during round14.')
    entities = [(path, role) for path, role in [(sources, '完整来源与固定分组划分'), (training, '十五个正式主干'),
                (fitting, '五组LR／Scaler／阈值预评分封存'), (evaluation, '十五条件统一评分'),
                (analysis, 'seed与图片组层次统计'), (benchmark, '五组双进程成本'),
                (continuation, '接续命令／轨迹与恢复'), (finalization, '非正式证据归档与登记核验')]]
    entities.extend((path.parent, '独立' + path.parent.name + '核验') for path in sorted(audits.glob('*/summary.json')))
    delivery = ROUND / 'audits' / ('delivery-' + continuation.name.removeprefix('continuation-'))
    if (delivery / 'summary.json').exists():
        entities.append((delivery, '最终报告／原始统计／归档与复现交付核验'))
    entities.extend((path.parent, '正式主干／角色／seed') for path in sorted(training.glob('group-*/*/summary.json')))
    entities.extend((path, '历史／非正式验证；完整保留') for path in sorted((ROUND / 'history').iterdir()) if path.is_dir())
    names = {row['name']: index for index, row in enumerate(registry['runs'])}
    for path, role in entities:
        relative = path.relative_to(ROOT).as_posix()
        entry = next((path / name for name in ('summary.json', 'config.json', 'recovery-verification.json', 'failure.json')
                      if (path / name).exists()), path)
        completed = (path / 'summary.json').exists()
        row = {'name': 'round14:' + relative.split('/round14/', 1)[1], 'path': relative,
               'phase': '第十四轮五组完整pipeline及STL确认', 'role': role,
               'usage': '历史保留' if path.is_relative_to(ROUND / 'history') else '复现来源',
               'completion': '已完成' if completed else '命令／恢复证据保留，完成状态见实际入口',
               'entry': entry.relative_to(ROOT).as_posix(), 'report': 'docs/experiments/round14/results.md',
               'experiment_id': 'round14', 'current_path': relative,
               'current_entry': entry.relative_to(ROOT).as_posix(), 'current_report': 'docs/experiments/round14/results.md',
               'migration_status': 'round14-native-grouped',
               'artifact_integrity': '完成入口按manifest核验；移动入口另由recovery-map及逐文件凭证绑定'}
        if path.is_relative_to(continuation):
            row['completion'] = '接续各阶段；实际最终状态见summary或status'
        if row['name'] in names:
            registry['runs'][names[row['name']]] = row
        else:
            names[row['name']] = len(registry['runs'])
            registry['runs'].append(row)
    registry['updated_at'] = now()
    write_json(registry_path, registry)
    inventory = ['<!-- round14-inventory -->',
                 f'第十四轮新增{len(registry["runs"]) - count}项登记；共{len(registry["runs"])}项。'
                 f'原{count}项字段及{len(before["relocations"])}条历史恢复映射逐项保留。', '',
                 '| 运行／证据 | 状态 | 当前入口 |', '| --- | --- | --- |']
    for row in registry['runs'][count:]:
        target = Path(os.path.relpath(ROOT / row['current_entry'], ROOT / 'docs/experiments')).as_posix()
        inventory.append(f'| {row["role"]} | {row["completion"]} | [{row["name"]}]({target}) |')
    inventory.append('<!-- /round14-inventory -->')
    path = ROOT / 'docs/experiments/inventory.md'
    text = path.read_text(encoding='utf-8')
    if '<!-- round14-inventory -->' in text:
        start = text.index('<!-- round14-inventory -->')
        stop = text.index('<!-- /round14-inventory -->', start) + len('<!-- /round14-inventory -->')
        text = text[:start] + '\n'.join(inventory) + text[stop:]
    else:
        first, rest = text.split('\n', 1)
        text = first + '\n\n' + '\n'.join(inventory) + '\n' + rest
    path.write_text(text, encoding='utf-8')
    return {'prior_rows_preserved': count, 'prior_relocations_preserved': len(before['relocations']),
            'round14_rows': len(registry['runs']) - count, 'total_rows': len(registry['runs'])}


def finalize_round(sources, training, fitting, evaluation, analysis, benchmark, audits, continuation, register_only=False):
    suffix = continuation.name.removeprefix('continuation-')
    output = ROUND / 'audits' / f'finalization-{suffix}'
    inputs = {'sources': sources, 'training': training, 'fitting': fitting, 'evaluation': evaluation,
              'analysis': analysis, 'benchmark': benchmark}
    summaries = {name: verify_completed(path) for name, path in inputs.items()}
    report_binding = read_json(DOCS / 'report-binding.json')
    for name, path in inputs.items():
        if report_binding['inputs'][name]['summary_sha256'] != digest(path / 'summary.json'):
            raise ValueError('Archive requires the independently reviewed report bound to these inputs.')
    if (report_binding['results_sha256'] != digest(DOCS / 'results.md')
            or report_binding['review_sha256'] != digest(DOCS / 'review.md')):
        raise ValueError('Report content changed before final archive review.')
    for name, field in [('sources', 'source_summary_sha256'), ('training', 'training_summary_sha256'),
                        ('fit', 'fitting_summary_sha256'), ('evaluation', 'evaluation_summary_sha256'),
                        ('statistics', 'analysis_summary_sha256'), ('cost', 'cost_summary_sha256')]:
        point = verify_completed(audits / name)
        source_name = {'fit': 'fitting', 'statistics': 'analysis', 'cost': 'benchmark'}.get(name, name)
        if point.get('pass') is not True or point[field] != digest(inputs[source_name] / 'summary.json'):
            raise ValueError('Archive requires all six passing, bound independent audits.')
    config = {'kind': 'round14-finalization-execution-v1', 'source_sha256': execution_sources(),
              'inputs': {name: digest(path / 'summary.json') for name, path in inputs.items()}}
    if (output / 'summary.json').exists():
        verify_completed(output, config)
        if register_only:
            return register(*inputs.values(), audits, continuation, output)
        return read_json(output / 'summary.json')
    if register_only:
        raise ValueError('Initial byte-verified finalization must precede registration refresh.')
    trajectory = start_stage(output, config)
    baseline = output / 'registry-before.json'
    if not baseline.exists():
        baseline.write_bytes((ROOT / 'docs/experiments/runs.json').read_bytes())
    for path in [*(ROUND / 'runs').glob('smoke-*'), ROUND / 'audits/sources-independent-20261121',
                 ROUND / 'audits/sources-independent-20261121-v2', ROUND / 'audits/sources-independent-20261121-v3',
                 ROUND / 'audits/spec-review-20261121',
                 ROUND / 'audits/standards-review-20261121', ROUND / 'audits/pipeline-preflight-20261121']:
        if path.exists():
            receipt = move_history(path, '最终六阶段审计已完成；早期试跑、失败或被替代验证按原字节归history')
            trajectory.add('nonformal_evidence_archived', **receipt)
    mappings = movement_map()
    write_json(DOCS / 'recovery-map.json', {'schema': 'round14-recovery-map-v1', 'created_at': now(),
                                         'workspace': str(ROOT), 'mappings': mappings,
                                         'historical_registry_relocations_modified': False})
    lines = ['# 第十四轮归档与恢复', '',
             '正式十五个训练、五组拟合／阈值、全部评分、统计抽样和成本原始请求均保留。'
             '试跑、失败、被替代审计归入history；每次移动先检查工作区内绝对路径，再以PowerShell原生命令移动，逐文件核对数量、大小和SHA-256。'
             '本轮未删除数据、权重或失败证据。', '',
             '| 原位置 | 保留位置 | 文件数 | 字节 | 移动凭证 |', '| --- | --- | ---: | ---: | --- |']
    for item in mappings:
        target = Path(os.path.relpath(ROOT / item['destination'], DOCS)).as_posix()
        receipt = Path(os.path.relpath(ROOT / item['receipt'], DOCS)).as_posix()
        lines.append(f'| {item["source"]} | [history]({target}) | {item["files"]} | {item["bytes"]} | [凭证]({receipt}) |')
    lines += ['', '[机器可读恢复映射](recovery-map.json) · [结果](results.md) · [复核](review.md)']
    (DOCS / 'archives.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    verdict = '达到预定平均收益标准' if summaries['analysis']['average_gain_pass'] else '未达到预定平均收益标准，证据不足'
    paragraph = f'第十四轮已完成十五个主干与五组完整pipeline，C25-A相对MSP：**{verdict}**。'
    paragraph += 'CINIC历史确认与STL九类分别按五seed t区间和10,000次层次配对bootstrap判定，全部seed及成本结果保留。'
    for path, prefix in [(ROOT / 'README.md', 'docs/experiments/round14/'),
                         (ROOT / 'docs/project-status.md', 'experiments/round14/'),
                         (ROOT / 'docs/experiments/README.md', 'round14/')]:
        managed_paragraph(path, paragraph + f' [结果]({prefix}results.md) · [复核]({prefix}review.md) · [归档]({prefix}archives.md)')
    managed_paragraph(ROOT / 'scripts/README.md',
                      '第十四轮：[接续入口](continue_pipeline_round14.py)等待十五个模型完成，依次独立核验来源／训练、真实输入冒烟、'
                      '拟合封存／审计、统一评分／审计、统计／审计、真实成本／审计和报告／归档／交付核验。'
                      '[固定计划与结果](../docs/experiments/round14/README.md)。')
    text = (DOCS / 'README.md').read_text(encoding='utf-8')
    if '[归档／恢复]' not in text:
        (DOCS / 'README.md').write_text(text + '\n[归档／恢复](archives.md) · [恢复映射](recovery-map.json)\n', encoding='utf-8')
    registration = register(*inputs.values(), audits, continuation, output)
    result = {'kind': 'round14-byte-verified-finalization-v1', 'pass': True, 'movement_receipts': mappings,
              'registry': registration, 'registry_before_sha256': digest(baseline),
              'recovery_map_sha256': digest(DOCS / 'recovery-map.json'),
              'formal_results_unchanged': {name: digest(path / 'summary.json') for name, path in inputs.items()},
              'files_deleted': 0}
    finish_stage(output, result, trajectory)
    print({'finalization': 'passed', **registration, 'moves': len(mappings)}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis', 'benchmark', 'audits', 'continuation'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--register-only', action='store_true')
    args = parser.parse_args()
    finalize_round(*[getattr(args, name).resolve() for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis',
                                                              'benchmark', 'audits', 'continuation')], args.register_only)
