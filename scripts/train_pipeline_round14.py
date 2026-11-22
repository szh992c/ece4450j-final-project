"""Run all fifteen declared backbones sequentially; retain same-seed recovery evidence."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

from scripts.train_pipeline_member_round14 import MEMBERS
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.round14_data import read_json, verify_split


ROOT = Path(__file__).resolve().parents[1]


def run(sources, output):
    verify_run(sources)
    split = sources / 'split-manifest.json'
    verify_split(read_json(split))
    if not read_json(sources / 'summary.json')['stl_source_gate_pass']:
        raise ValueError('Source gate did not pass; no formal training launched by this driver.')
    if (output / 'summary.json').exists():
        verify_run(output)
        return
    output.mkdir(parents=True, exist_ok=True)
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        trajectory.sequence = max(read_json_lines(trajectory.path))
    trajectory.add('training_driver_started', split_sha256=digest(split), fixed_epochs=200, backbones=15)
    completed = []
    for group, roles in MEMBERS.items():
        for role, seed in roles.items():
            folder = output / f'group-{group}' / f'{role}-{seed}'
            if (folder / 'summary.json').exists():
                summary = verify_run(folder)
                if summary['epochs'] != 200 or summary['seed'] != seed or summary['role'] != role or summary['split_sha256'] != digest(split):
                    raise ValueError('Existing member differs from the declared complete pipeline.')
                completed.append(summary)
                continue
            attempt = 0
            logs = output / 'commands'
            logs.mkdir(exist_ok=True)
            while (logs / f'{seed}-attempt-{attempt}.json').exists() or (logs / f'{seed}-attempt-{attempt}.log').exists():
                attempt += 1
            command = [sys.executable, '-X', 'utf8', '-u', '-m', 'scripts.train_pipeline_member_round14',
                       '--seed', str(seed), '--group', str(group), '--role', role,
                       '--split-manifest', str(split), '--output', str(folder)]
            if folder.exists():
                command.append('--resume')
            log = logs / f'{seed}-attempt-{attempt}.log'
            started = datetime.now().astimezone().isoformat()
            trajectory.add('member_started', group=group, role=role, seed=seed, attempt=attempt)
            print({'event': 'member_started', 'group': group, 'role': role, 'seed': seed}, flush=True)
            with log.open('x', encoding='utf-8') as handle, subprocess.Popen(command, cwd=ROOT, stdout=handle,
                    stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                code = process.wait()
            write_json(log.with_suffix('.json'), {'argv': command, 'pid': process.pid, 'exit_code': code,
                                                 'started_at': started, 'ended_at': datetime.now().astimezone().isoformat(),
                                                 'log_sha256': digest(log)})
            if code:
                trajectory.add('member_technical_failure', group=group, role=role, seed=seed, exit_code=code,
                               recovery='same seed and same configuration; completed members remain retained')
                raise RuntimeError(f'Member {seed} failed; evidence retained, resume same driver after diagnosis.')
            completed.append(verify_run(folder))
            trajectory.add('member_completed', group=group, role=role, seed=seed,
                           checkpoint_sha256=completed[-1]['checkpoint_sha256'])
    summary = {'kind': 'round14-fifteen-backbones-v1', 'complete_members': len(completed), 'members': completed,
               'split_sha256': digest(split), 'sources_summary_sha256': digest(sources / 'summary.json'),
               'epochs_each': 200, 'total_epochs': sum(row['epochs'] for row in completed),
               'total_training_seconds': sum(row['training_seconds'] for row in completed)}
    finalize(output, summary, trajectory)
    print({'event': 'fifteen_backbones_completed', 'members': len(completed)}, flush=True)


def read_json_lines(path):
    import json
    return [json.loads(line)['sequence'] for line in path.read_text().splitlines()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.sources.resolve(), args.output.resolve())
