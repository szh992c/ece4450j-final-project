"""Round17 output boundaries and immutable experiment receipts."""

import json
import stat
from pathlib import Path

from .evaluate_baselines import write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import read_json
from .round15_execution import ROOT, SOURCES, TRAINING, bindings, verify_bindings, now, WakeGuard, save_npz, load_npz


BASE = ROOT / 'outputs/experiments/round17'
DOCS = ROOT / 'docs/experiments/round17'
OLD_SURE_TRAINING = ROOT / 'outputs/experiments/round16/runs/training-20261125'
OLD_SURE_EVALUATION = ROOT / 'outputs/experiments/round16/runs/comparison-20261126/evaluation'


def bounded(path):
    path = Path(path).absolute()
    if path == BASE or not path.is_relative_to(BASE) or not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Round17 outputs must stay inside outputs/experiments/round17.')
    for parent in (path, *path.parents):
        if not parent.is_relative_to(ROOT):
            break
        if parent.exists() and (parent.is_symlink() or getattr(parent.lstat(), 'st_file_attributes', 0)
                                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise ValueError('Round17 output cannot traverse a junction or symbolic link.')
    return path.resolve()


def start(output, config, resume=False):
    output = bounded(output)
    verify_bindings(config.get('source_sha256', {}))
    if output.exists():
        if not resume or (output / 'summary.json').exists():
            raise FileExistsError('Completed evidence is immutable. Incomplete training requires same-setting recovery.')
        if read_json(output / 'config.json') != config:
            raise ValueError('Round17 recovery configuration or source bindings changed.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        for name, expected in config.get('source_sha256', {}).items():
            from .cinic_confirmation import digest
            destination = output / 'source' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
            if digest(destination) != expected:
                raise ValueError('Execution source snapshot checksum mismatch.')
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        rows = [json.loads(line) for line in trajectory.path.read_text(encoding='utf-8').splitlines()]
        trajectory.sequence = max((row['sequence'] for row in rows), default=0)
    return trajectory


def complete(output, summary, trajectory):
    verify_bindings(read_json(Path(output) / 'config.json').get('source_sha256', {}))
    finalize(Path(output), summary, trajectory)
    return summary


def completed(output, config=None):
    output = Path(output)
    if config is not None and read_json(output / 'config.json') != config:
        raise ValueError('Completed evidence differs from the requested round17 configuration.')
    return verify_run(output)
