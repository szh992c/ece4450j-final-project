"""Independent round15 paths, immutable stage receipts and Windows wake guard."""

import ctypes
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from datetime import datetime, timezone, timedelta

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import read_json


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/experiments/round15'
DOCS = ROOT / 'docs/experiments/round15'
OLD = ROOT / 'outputs/experiments/round14/runs'
SOURCES = OLD / 'sources-20261121'
TRAINING = OLD / 'pipelines-20261121'
FITTING = OLD / 'fitting-20261121'
EVALUATION = OLD / 'evaluation-20261121'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def bounded(path):
    path = Path(path).absolute()
    if path == BASE or not path.is_relative_to(BASE) or not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Round15 artifacts must stay inside the independent round15 output directory.')
    for parent in (path, *path.parents):
        if not parent.is_relative_to(ROOT):
            break
        if parent.exists() and (parent.is_symlink() or getattr(parent.lstat(), 'st_file_attributes', 0)
                                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise ValueError('Round15 output cannot traverse a junction or symbolic link.')
    return path.resolve()


def bindings(paths):
    return {Path(p).resolve().relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify_bindings(values):
    for name, expected in values.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f'Bound execution input changed: {name}')


def start(output, config):
    output = bounded(output)
    verify_bindings(config.get('source_sha256', {}))
    if output.exists():
        if read_json(output / 'config.json') != config:
            raise ValueError('Round15 recovery configuration, data, weights or sources changed.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        for name, expected in config.get('source_sha256', {}).items():
            dest = output / 'source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / name).read_bytes())
            if digest(dest) != expected:
                raise ValueError('Execution source snapshot checksum mismatch.')
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        rows = [json.loads(line) for line in trajectory.path.read_text(encoding='utf-8').splitlines()]
        trajectory.sequence = max((r['sequence'] for r in rows), default=0)
    return trajectory


def complete(output, summary, trajectory):
    verify_bindings(read_json(Path(output) / 'config.json').get('source_sha256', {}))
    finalize(Path(output), summary, trajectory)
    return summary


def completed(output, config=None):
    if config is not None and read_json(Path(output) / 'config.json') != config:
        raise ValueError('Completed experiment differs from the requested round15 configuration.')
    return verify_run(Path(output))


def save_npz(path, arrays, metadata):
    from .round14_data import array_digest
    import numpy as np
    metadata = {**metadata, 'arrays_sha256': {name: array_digest(a) for name, a in arrays.items()}}
    np.savez_compressed(path, **arrays, metadata_json=np.array(json.dumps(metadata, allow_nan=False)))


def load_npz(path):
    from .round14_data import array_digest
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].item())
        arrays = {name: archive[name].copy() for name in archive.files if name != 'metadata_json'}
    if metadata['arrays_sha256'] != {name: array_digest(a) for name, a in arrays.items()}:
        raise ValueError(f'Round15 prediction/weight arrays changed: {path}')
    return arrays, metadata


def run_child(module, args, evidence):
    """Run one child synchronously; retain each command, stdout, stderr and exit."""
    evidence = bounded(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    attempt = len(list(evidence.glob('attempt-*-command.json'))) + 1
    stem = evidence / f'attempt-{attempt:03d}'
    command = [sys.executable, '-u', '-m', module, *map(str, args)]
    record = {'command': command, 'cwd': str(ROOT), 'started': now()}
    write_json(stem.with_name(stem.name + '-command.json'), record)
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}
    with stem.with_name(stem.name + '-stdout.txt').open('w', encoding='utf-8') as stdout, \
            stem.with_name(stem.name + '-stderr.txt').open('w', encoding='utf-8') as stderr:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record.update(finished=now(), returncode=result.returncode)
    write_json(stem.with_name(stem.name + '-command.json'), record)
    if result.returncode:
        raise RuntimeError(f'Round15 child failed ({result.returncode}); evidence: {evidence}')
    return record


class WakeGuard:
    """Keep the system awake only while this process runs; release on exit."""

    def __enter__(self):
        self.started = now()
        self.active = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)) if os.name == 'nt' else False
        if os.name == 'nt' and not self.active:
            raise RuntimeError('Windows system wake guard could not be enabled.')
        return self

    def __exit__(self, *exc):
        if self.active:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def system_events(start_time, destination):
    """Keep raw event query failures as evidence, without inferring their cause."""
    command = [os.environ.get('SystemRoot', 'C:/Windows') + '/System32/WindowsPowerShell/v1.0/powershell.exe',
               '-NoProfile', '-Command',
               "$ErrorActionPreference='Stop'; Get-WinEvent -FilterHashtable @{LogName='System'; "
               f"StartTime=[datetime]::Parse('{start_time}')}} | "
               "Where-Object {$_.Id -in 1,42,107,506,507,4101} | "
               'Select-Object TimeCreated,Id,ProviderName,Message | ConvertTo-Json -Depth 4']
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    row = {'start_time': start_time, 'queried_at': now(), 'command': command, 'returncode': result.returncode,
           'stdout': result.stdout, 'stderr': result.stderr, 'complete': result.returncode == 0}
    write_json(destination, row)
    return row
