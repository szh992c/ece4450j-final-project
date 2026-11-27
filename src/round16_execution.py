"""Independent round16 receipts; old experiment artifacts remain read-only."""

import json
import stat
from pathlib import Path

from .evaluate_baselines import write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import read_json
from .round15_execution import (ROOT, SOURCES, TRAINING, FITTING, EVALUATION,
                                WakeGuard, bindings, verify_bindings, now,
                                save_npz, load_npz)


BASE = ROOT / 'outputs/experiments/round16'
DOCS = ROOT / 'docs/experiments/round16'
PREPARATION = ROOT / 'outputs/experiments/round15/runs/preparation-20261124'
OLD_SELECTION = ROOT / 'outputs/experiments/round15/runs/evaluation-20261124/selection'
SUFFIX = '20261125'


def bounded(path):
    path = Path(path).absolute()
    if path == BASE or not path.is_relative_to(BASE) or not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Round16 outputs must stay inside outputs/experiments/round16.')
    for parent in (path, *path.parents):
        if not parent.is_relative_to(ROOT):
            break
        if parent.exists() and (parent.is_symlink() or getattr(parent.lstat(), 'st_file_attributes', 0)
                                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise ValueError('Round16 output cannot traverse a junction or symbolic link.')
    return path.resolve()


def start(output, config, resume=False):
    output = bounded(output)
    verify_bindings(config.get('source_sha256', {}))
    if output.exists():
        if not resume or (output / 'summary.json').exists():
            raise FileExistsError('Existing evidence cannot be overwritten; incomplete training uses same-setting resume.')
        if read_json(output / 'config.json') != config:
            raise ValueError('Recovery configuration, source or original-data binding changed.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        for name, expected in config.get('source_sha256', {}).items():
            from .cinic_confirmation import digest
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
        raise ValueError('Completed experiment differs from the requested round16 configuration.')
    return verify_run(Path(output))
