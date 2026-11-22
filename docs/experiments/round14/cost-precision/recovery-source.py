"""Recover only the failed independent cost audit after the fixed timer exits."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, archive_incomplete, verify_completed, verify_sources


base = ROOT / 'outputs/experiments/round14'
continuation = base / 'runs/continuation-20261121'
support = base / 'audits/continuation-20261121'
output = base / 'audits/formal-20261121/cost'
status = read_json(continuation / 'status.json')
if status['stage'] != 'cost-audit' or status['status'] != 'technical_failure':
    raise ValueError('Recover only the stopped original cost audit after its recorded technical failure.')
receipt = status['receipt']
log = continuation / 'commands' / f"cost-audit-attempt-{receipt['attempt']}.log"
failure = log.read_text(encoding='utf-8')
if receipt['exit_code'] == 0 or digest(log) != receipt['log_sha256']:
    raise ValueError('The original failure receipt is not bound to its retained log.')
if 'Not equal to tolerance rtol=0, atol=2e-12' not in failure:
    raise ValueError('Investigate a cost audit failure with a different cause before recovery.')
launch = read_json(support / 'continuation-launch.json')
shell = shutil.which('pwsh') or shutil.which('powershell')
check = subprocess.run([shell, '-NoProfile', '-Command',
    f"[bool](Get-Process -Id {int(launch['pid'])} -ErrorAction SilentlyContinue) | ConvertTo-Json -Compress"],
    cwd=ROOT, capture_output=True, text=True, timeout=30,
    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
if check.returncode or check.stderr.strip() or json.loads(check.stdout) is not False:
    raise RuntimeError('The original continuation must exit before starting a single recovery auditor.')
config = read_json(continuation / 'config.json')
verify_sources(config['source_sha256'])
benchmark = base / 'runs/cost-20261121'
complete = verify_completed(benchmark)
if (complete['blocks'] != 100 or complete['processes'] != 20
        or complete['single_requests'] != 2048000 or complete['batch128_requests'] != 40000):
    raise ValueError('Preserve the complete original cost workload before the recovered audit.')
regression = read_json(support / 'cost-precision-regression.json')
originals = read_json(support / 'cost-precision-original-draw-check.json')
if regression.get('pass') is not True or originals.get('pass') is not True:
    raise ValueError('The compensated seam must pass both regression and original-draw checks.')
for name in ('scripts/audit_round14_cost_precision.py', 'tests/round14_supplemental/test_cost_precision.py'):
    if digest(ROOT / name) != regression['source_sha256'][name]:
        raise ValueError('Supplemental audit source changed after its regressions.')
history = None
if output.exists():
    if (output / 'summary.json').exists():
        raise FileExistsError('A complete passing cost audit must not be replaced.')
    history = archive_incomplete(output, '原成本独立审计的固定绝对容差受长请求浮点求和误差影响；保留失败并用高精度复核同一正式数据')
record_path = support / 'cost-precision-recovery-command.json'
log_path = support / 'cost-precision-recovery-command.txt'
if record_path.exists() or log_path.exists():
    raise FileExistsError('Inspect the prior precision recovery attempt before repeating it.')
arguments = [sys.executable, '-X', 'utf8', '-u', '-m', 'scripts.audit_round14_cost_precision',
             '--sources', str(ROOT / config['sources']), '--training', str(ROOT / config['training']),
             '--fitting', str(ROOT / config['paths']['fitting']), '--benchmark', str(benchmark), '--output', str(output)]
started = datetime.now(timezone(timedelta(hours=8))).isoformat()
with log_path.open('x', encoding='utf-8') as handle, subprocess.Popen(arguments, cwd=ROOT, stdout=handle,
        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
    print({'precision_audit': 'started', 'pid': process.pid, 'log': str(log_path)}, flush=True)
    code = process.wait()
record = {'schema': 'round14-compensated-cost-audit-recovery-command-v1', 'argv': arguments,
          'pid': process.pid, 'started_at': started,
          'ended_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'exit_code': code,
          'log_sha256': digest(log_path), 'original_failure_receipt': receipt,
          'original_failure_history': history, 'benchmark_summary_sha256': digest(benchmark / 'summary.json'),
          'regression_sha256': digest(support / 'cost-precision-regression.json'),
          'source_script_sha256': digest(Path(__file__)), 'new_timing': False,
          'experiment_gates_changed': False, 'formal_source_files_changed': False}
with record_path.open('x', encoding='utf-8') as handle:
    json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write('\n')
if code:
    raise RuntimeError('Recovered cost audit failed; its log and original measurements are retained.')
audited = verify_completed(output)
assert audited['pass'] is True and audited['cost_summary_sha256'] == digest(benchmark / 'summary.json')
print({'precision_audit': 'passed', 'requests': audited['requests_recomputed'],
       'original_failure_retained': True, 'new_timing': False}, flush=True)
