"""Archive closed early support evidence after the final round14 report audit."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from scripts.finalize_pipeline_round14 import movement_map
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import ROOT, execution_sources, finish_stage, start_stage, verify_completed


RECEIPT_MOVE = r"""param([string]$SourcePath, [string]$DestinationPath, [string]$WorkspacePath)
$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path -LiteralPath $WorkspacePath).Path.TrimEnd('\', '/')
$historyRoot = (Resolve-Path -LiteralPath (Join-Path $workspaceRoot 'outputs\experiments\round14\history')).Path.TrimEnd('\', '/')
$source = (Resolve-Path -LiteralPath $SourcePath).Path
$destination = [IO.Path]::GetFullPath($DestinationPath)
if (-not $source.StartsWith($historyRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or
    -not $destination.StartsWith($historyRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or
    -not $historyRoot.StartsWith($workspaceRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or
    (Get-Item -LiteralPath $source).PSIsContainer -or (Test-Path -LiteralPath $destination)) {
    throw 'Receipt move must remain inside the verified workspace history and target a new file.'
}
$before = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
Move-Item -LiteralPath $source -Destination $destination
if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $before) {
    throw 'Supplementary receipt move changed bytes.'
}
"""


def archive(continuation, output):
    complete = verify_completed(continuation)
    if complete['kind'] != 'round14-complete-audited-pipelines-v1' or complete['complete_members'] != 15:
        raise ValueError('Support evidence archive requires the complete audited experiment.')
    delivery = ROOT / complete['stages']['delivery']['path']
    if verify_completed(delivery).get('pass') is not True:
        raise ValueError('Support evidence archive requires the passing final report audit.')
    config = {'kind': 'round14-closed-support-archive-v1', 'source_sha256': {
        **execution_sources(), Path(__file__).relative_to(ROOT).as_posix(): digest(Path(__file__))},
        'continuation_summary_sha256': digest(continuation / 'summary.json'),
        'delivery_summary_sha256': digest(delivery / 'summary.json'),
        'formal_recovery_map_sha256': digest(ROOT / 'docs/experiments/round14/recovery-map.json')}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    round_root = ROOT / 'outputs/experiments/round14'
    if output.parent != round_root / 'audits':
        raise ValueError('Supplementary support audit must be a direct round14/audits directory.')
    if (ROOT / 'docs/experiments/round14/support-evidence').exists():
        raise FileExistsError('Supplementary public support evidence already exists; inspect it before moving files.')
    support = round_root / 'audits/continuation-20261121'
    launch = read_json(support / 'continuation-launch.json')
    shell = shutil.which('pwsh') or shutil.which('powershell')
    check = subprocess.run([shell, '-NoProfile', '-Command',
        f"[bool](Get-Process -Id {int(launch['pid'])} -ErrorAction SilentlyContinue) | ConvertTo-Json -Compress"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if check.returncode or check.stderr.strip() or json.loads(check.stdout) is not False:
        raise RuntimeError('Wait for the original continuation process to exit before archiving its redirected logs.')
    receipt_root = round_root / 'history/support-movement-receipts'
    if receipt_root.exists() and list(receipt_root.glob('*.json')):
        raise FileExistsError('A partial support archive must be investigated before retrying native moves.')
    previous = movement_map()
    trajectory = start_stage(output, config)
    helper = output / 'move-supplementary-receipt.ps1'
    if not helper.exists():
        helper.write_text(RECEIPT_MOVE, encoding='utf-8')
    receipt_root.mkdir(exist_ok=True)
    mappings = []
    # These directories contain early diagnostics, trial logs and original
    # redirected driver logs, and are only archived after their writers exit.
    for source in (round_root / 'audits/preflight-20261121', support):
        command = [shell, '-NoProfile', '-File', str(ROOT / 'scripts/archive_pipeline_round14.ps1'),
                   '-SourcePath', str(source), '-WorkspacePath', str(ROOT),
                   '-Reason', '最终报告及交付核验完成；已退出的早期诊断、试跑与失败记录完整保留', '-AllowCompleted']
        moved = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if moved.returncode:
            raise RuntimeError('Support archive native move failed: ' + moved.stdout + moved.stderr)
        point = json.loads(moved.stdout)
        original_receipt = Path(point['receipt'])
        destination_receipt = receipt_root / original_receipt.name
        receipt = json.loads(original_receipt.read_text(encoding='utf-8-sig'))
        checksum = digest(original_receipt)
        transfer = subprocess.run([shell, '-NoProfile', '-File', str(helper), '-SourcePath', str(original_receipt),
            '-DestinationPath', str(destination_receipt), '-WorkspacePath', str(ROOT)], cwd=ROOT,
            capture_output=True, text=True, encoding='utf-8', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if transfer.returncode or digest(destination_receipt) != checksum or receipt['Status'] != 'verified':
            raise RuntimeError('Supplementary archive receipt move failed: ' + transfer.stdout + transfer.stderr)
        destination = Path(point['destination'])
        files = [p for p in destination.rglob('*') if p.is_file()]
        if len(files) != receipt['FileCount']:
            raise ValueError('Support archive file count differs from its native receipt.')
        for entry in receipt['Files']:
            path = destination / entry['Relative']
            if path.stat().st_size != entry['Bytes'] or digest(path) != entry['SHA256']:
                raise ValueError('Support archive bytes differ from the before/after receipt.')
        mappings.append({'source': source.relative_to(ROOT).as_posix(),
                         'destination': destination.relative_to(ROOT).as_posix(),
                         'receipt': destination_receipt.relative_to(ROOT).as_posix(),
                         'receipt_sha256': checksum, 'files': len(files), 'bytes': receipt['Bytes']})
        trajectory.add('closed_support_archived', **mappings[-1])
    if movement_map() != previous:
        raise ValueError('The original completed formal archive map changed during supplementary moves.')
    docs = ROOT / 'docs/experiments/round14'
    supplemental = {'schema': 'round14-support-recovery-map-v1', 'mappings': mappings,
                    'original_formal_map_sha256': config['formal_recovery_map_sha256'],
                    'formal_map_and_completed_audits_preserved': True}
    write_json(docs / 'recovery-map-support.json', supplemental)
    public = docs / 'support-evidence'
    if public.exists():
        raise FileExistsError('Supplementary public support evidence cannot be overwritten.')
    public.mkdir()
    public_copies = {}
    for index, item in enumerate(mappings):
        source = ROOT / item['receipt']
        name = f'movement-receipt-{index + 1:02d}.json'
        target = public / name
        shutil.copyfile(source, target)
        if digest(target) != item['receipt_sha256']:
            raise ValueError('Public support receipt differs from its verified original bytes.')
        public_copies[name] = {'source': item['receipt'], 'sha256': digest(target), 'bytes': target.stat().st_size}
    text = ('# 第十四轮早期支持证据归档\n\n'
            '最终报告及交付审计完成、原接续程序退出后，早期诊断、试跑、失败与原接续日志完整归入 history。'
            '移动采用 PowerShell 原生命令，逐文件核对数量、大小和 SHA-256。\n\n'
            '正式产物及首次归档的[恢复映射](recovery-map.json)按完成时摘要保留；'
            '后续支持材料由[补充恢复映射](recovery-map-support.json)独立记录。\n\n'
            '| 原位置 | 文件数 | 字节 |\n| --- | ---: | ---: |\n'
            + ''.join(f'| `{item["source"]}` | {item["files"]} | {item["bytes"]} |\n' for item in mappings)
            + '\n[支持材料移动凭证](support-evidence/publication-binding.json) · '
              '[正式归档](archives.md) · [公开交付证据](delivery/README.md) · [结果](results.md)\n')
    (docs / 'archives-support.md').write_text(text, encoding='utf-8')
    result = {'kind': 'round14-byte-verified-support-archive-v1', 'pass': True, 'mappings': mappings,
              'files_moved': sum(item['files'] for item in mappings), 'files_deleted': 0,
              'formal_map_preserved': previous, 'support_recovery_map_sha256': digest(docs / 'recovery-map-support.json')}
    finish_stage(output, result, trajectory)
    shutil.copyfile(output / 'summary.json', public / 'support-archive-audit.json')
    public_copies['support-archive-audit.json'] = {'source': (output / 'summary.json').relative_to(ROOT).as_posix(),
        'sha256': digest(output / 'summary.json'), 'bytes': (output / 'summary.json').stat().st_size}
    if digest(public / 'support-archive-audit.json') != public_copies['support-archive-audit.json']['sha256']:
        raise ValueError('Public support archive summary differs from its original.')
    write_json(public / 'publication-binding.json', {'schema': 'round14-support-public-evidence-v1',
               'copies': public_copies, 'source_script': Path(__file__).relative_to(ROOT).as_posix(),
               'source_script_sha256': digest(Path(__file__)),
               'recovery_map_support_sha256': digest(docs / 'recovery-map-support.json'),
               'archives_support_sha256': digest(docs / 'archives-support.md')})
    print({'support_archive': 'passed', 'directories': len(mappings), 'files': result['files_moved']}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive(args.continuation.resolve(), args.output.resolve())
