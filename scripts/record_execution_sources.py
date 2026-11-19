"""Bind explicitly reviewed current entrypoints separately from frozen source hashes."""

from datetime import datetime
from pathlib import Path
import shutil

from scripts.organize_experiments import read, write, sha


ROOT = Path(__file__).absolute().parents[1]


def record():
    formal = read(ROOT / 'outputs/final-protocol-v1.json')
    plan = read(ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2/migration-plan.json')
    names = set(Path(p).relative_to(ROOT).as_posix() for p in formal['source_sha256'])
    names.update(('src/asset_paths.py', 'src/demo.py', 'src/analyze_final.py',
                  'scripts/relocate_protocol.py', 'scripts/replay_submission.py',
                  'scripts/audit_cross_layer_round10.py', 'scripts/audit_early_error_round9.py',
                  'scripts/run_independent_model_round11.py', 'src/independent_model_reliability.py',
                  'src/independent_model_runtime.py', 'src/cinic_confirmation.py'))
    existing_path = ROOT / 'docs/experiments/execution-sources.json'
    previous = read(existing_path) if existing_path.exists() else {'files': {}}
    files = {}
    for name in sorted(names):
        path = ROOT / name
        checksum = sha(path)
        snapshot = ROOT / 'outputs/experiments/shared/audits/entrypoint-sources-20261119' / checksum[:2] / (checksum + path.suffix)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            shutil.copyfile(path, snapshot)
        if sha(snapshot) != checksum:
            raise ValueError('Current execution source snapshot checksum changed.')
        historical = set(previous['files'].get(name, {}).get('historical_sha256', []))
        historical.add(checksum)
        if str(path) in formal['source_sha256']:
            historical.add(formal['source_sha256'][str(path)])
        if name in plan['snapshots']:
            historical.add(plan['snapshots'][name]['sha256'])
        files[name] = {'historical_sha256': sorted(historical), 'current_sha256': checksum,
                       'snapshot': snapshot.relative_to(ROOT).as_posix()}
    value = {'schema': 'reviewed-entrypoint-sources-v1', 'recorded_at': datetime.now().astimezone().isoformat(),
             'review_scope': 'explicit migration compatibility and round11 source revisions; historical digests unchanged',
             'files': files, 'entrypoint_dependencies': ['src/asset_paths.py', 'src/final_protocol.py',
                'src/demo.py', 'src/models.py', 'src/analyze_final.py', 'scripts/relocate_protocol.py', 'scripts/replay_submission.py']}
    write(existing_path, value)
    print('Execution sources explicitly recorded:', len(files))
    return value


if __name__ == '__main__':
    record()
