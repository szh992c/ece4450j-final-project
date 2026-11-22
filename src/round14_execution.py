"""Bound stage inputs, immutable child summaries and byte-verified recovery."""

import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import stat

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import read_json


ROOT = Path(__file__).resolve().parents[1]


def execution_sources():
    paths = [*sorted((ROOT / 'src').glob('*.py')),
             *sorted((ROOT / 'scripts').glob('*round14.py')),
             *sorted((ROOT / 'tests').glob('*.py')),
             ROOT / 'scripts/archive_pipeline_round14.ps1', ROOT / 'scripts/train_ensemble_member.py',
             ROOT / 'scripts/audit_data_leakage.py',
             ROOT / 'scripts/update_experiment_navigation.py', ROOT / 'scripts/organize_experiments.py',
             ROOT / 'scripts/verify_conditional_auxiliary_round13.py',
             ROOT / 'requirements.txt', ROOT / 'docs/experiments/round14/plan.md']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify_sources(bindings):
    for name, expected in bindings.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f'Round14 executable source changed after sealing: {name}')


def bounded_round_directory(path):
    """Check existing ancestors before any Windows directory mutation."""
    path = Path(path).absolute()
    root = ROOT / 'outputs/experiments/round14'
    if path == root or not path.is_relative_to(root) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Round14 artifact directory must remain inside its project output root.')
    for parent in (path, *path.parents):
        if not parent.is_relative_to(ROOT):
            break
        if parent.exists() and (parent.is_symlink() or getattr(parent, 'is_junction', lambda: False)()
                                or getattr(parent.lstat(), 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise ValueError('Round14 directories cannot traverse a junction or symlink.')
    return path.resolve()


def resume_trajectory(output):
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        rows = [json.loads(line) for line in trajectory.path.read_text(encoding='utf-8').splitlines()]
        trajectory.sequence = max((row['sequence'] for row in rows), default=0)
        if rows:
            wall = (datetime.now().astimezone() - datetime.fromisoformat(rows[0]['timestamp'])).total_seconds()
            trajectory.start -= max(rows[-1]['elapsed_seconds'], wall)
    return trajectory


def start_stage(output, config):
    output = bounded_round_directory(output)
    verify_sources(config['source_sha256'])
    if output.exists():
        if read_json(output / 'config.json') != config:
            raise ValueError('Stage recovery inputs, sources or configuration changed.')
        for name, expected in config['source_sha256'].items():
            if digest(output / 'source' / name) != expected:
                raise ValueError('Stage recovery source snapshot changed.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        for name in config['source_sha256']:
            target = output / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    return resume_trajectory(output)


def verify_completed(output, config=None):
    if config is not None and read_json(output / 'config.json') != config:
        raise ValueError('Completed stage differs from the requested frozen configuration.')
    summary = verify_run(output)
    children = Path(output) / 'completed-children.json'
    if children.exists():
        for name, expected in read_json(children).items():
            if digest(Path(output) / name) != expected:
                raise ValueError(f'Completed child summary changed: {name}')
    return summary


def finish_stage(output, summary, trajectory):
    config = read_json(Path(output) / 'config.json')
    verify_sources(config['source_sha256'])
    children = {p.relative_to(output).as_posix(): digest(p)
                for p in Path(output).rglob('summary.json') if p.parent != Path(output)}
    write_json(Path(output) / 'completed-children.json', children)
    finalize(output, summary, trajectory)
    return summary


def start_audit(output, kind, inputs):
    config = {'kind': kind, 'source_sha256': execution_sources(),
              'inference_precision': inference_precision(),
              'inputs': {name: {'path': path.relative_to(ROOT).as_posix(),
                                'summary_sha256': digest(path / 'summary.json'),
                                'manifest_sha256': digest(path / 'manifest.json')}
                         for name, path in inputs.items()}}
    if Path(output).exists():
        raise FileExistsError('Independent audits need a new output; verified recovery retains prior evidence.')
    return start_stage(output, config)


def archive_incomplete(directory, reason):
    directory = bounded_round_directory(directory)
    if not directory.exists():
        return None
    if (directory / 'summary.json').exists():
        raise ValueError('Recovery cannot archive or replace a completed result.')
    shell = shutil.which('pwsh') or shutil.which('powershell')
    if shell is None:
        raise RuntimeError('PowerShell is required for byte-verified Windows archive moves.')
    command = [shell, '-NoProfile', '-File', str(ROOT / 'scripts/archive_pipeline_round14.ps1'),
               '-SourcePath', str(directory), '-WorkspacePath', str(ROOT), '-Reason', reason]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(f'Incomplete result archive failed: {result.stdout}\n{result.stderr}')
    return json.loads(result.stdout)


def gpu_settings():
    import torch
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Training retains its original cuDNN setting. All later inference and
    # timing use strict float32 to keep batch-size replay numerically aligned.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def inference_precision():
    return {'model_dtype': 'float32', 'input_dtype': 'float32', 'autocast': False,
            'cudnn_allow_tf32': False, 'matmul_allow_tf32': False,
            'cudnn_deterministic': True, 'cudnn_benchmark': False}
