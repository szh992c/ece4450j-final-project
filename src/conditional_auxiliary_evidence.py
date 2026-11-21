"""Round13 bounded source, stage and independent-audit evidence contracts."""

from datetime import datetime
import json
import math
import os
from pathlib import Path

from .asset_paths import AssetResolver, logical_path
from .confirmation_evidence import project_dependencies
from .evaluate_baselines import file_sha256, write_json
from .experiment_utils import Trajectory


ROOT = Path(__file__).absolute().parents[1]
AUDITOR = 'scripts/audit_conditional_auxiliary_round13.py'
ENTRYPOINTS = ('run_conditional_auxiliary_round13.py', 'audit_conditional_auxiliary_round13.py',
              'benchmark_conditional_auxiliary_round13.py', 'analyze_conditional_auxiliary_round13.py')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bounded(path, root=ROOT):
    target = Path(root) / logical_path(path, root)
    if not target.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Round13 path escapes its workspace.')
    return target


def bounded_run(path, root=ROOT):
    target = bounded(path, root)
    run_root = Path(root) / 'outputs/experiments/round13/runs'
    if (target.parent != run_root
            or target.resolve().parent != run_root.resolve()):
        raise ValueError('Round13 runs must be direct children of the physical grouped run root.')
    return target


def publish_exclusive(source, target):
    """Publish complete bytes without replacing an existing scientific entity."""
    source, target = Path(source), Path(target)
    try:
        os.link(source, target)
    except PermissionError:
        if target.exists():
            raise FileExistsError(target)
        # Windows rename fails if a destination already exists and publishes the
        # complete same-volume file atomically. Keep the source for the audit.
        if os.name != 'nt':
            raise
        temporary = target.with_name('.' + target.name + '.publication')
        with temporary.open('xb') as handle:
            handle.write(source.read_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.rename(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


class RunTrajectory(Trajectory):
    def __init__(self, output):
        super().__init__(output)
        if self.path.exists():
            events = read_events(output)
            if events:
                self.sequence = events[-1]['sequence']
                self.start -= max(events[-1]['elapsed_seconds'],
                    (datetime.now().astimezone() - datetime.fromisoformat(events[0]['timestamp'])).total_seconds())


def read_events(run):
    events = [json.loads(line) for line in (run / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    previous = -1.
    last_stamp = None
    for i, event in enumerate(events, 1):
        stamp = datetime.fromisoformat(event['timestamp'])
        if (event['sequence'] != i or not math.isfinite(event['elapsed_seconds'])
                or event['elapsed_seconds'] < previous or stamp.utcoffset() is None
                or last_stamp is not None and stamp < last_stamp
                or i < len(events) and event['event'] in ('completed', 'failed')):
            raise ValueError('Round13 trajectory sequence/time/terminal state changed.')
        previous, last_stamp = event['elapsed_seconds'], stamp
    return events


def check_sources(run, root=ROOT):
    config, protocol = read(run / 'config.json'), read(run / 'frozen-protocol.json')
    if (config['schema'] != 'conditional-auxiliary-round13-v1' or config['new_LR_fits'] != 0
            or config['classifier_training'] is not False or protocol['input_sha256'] != config['input_sha256']):
        raise ValueError('Round13 scientific configuration changed.')
    events = read_events(run)
    anchors = [e for e in events if e['event'] == 'prepared_and_frozen']
    if (len(anchors) != 1 or not events or events[0] != anchors[0]
            or anchors[0]['config_sha256'] != file_sha256(run / 'config.json')
            or anchors[0]['protocol_sha256'] != file_sha256(run / 'frozen-protocol.json')):
        raise ValueError('Frozen preparation evidence is unbound.')
    resolver = AssetResolver(root=root)
    current = dict(config['input_sha256'])
    for event in events:
        if event['event'] != 'engineering_revision_registered':
            continue
        path = bounded(event['path'], root)
        if not path.resolve().is_relative_to((run / 'source-revisions').resolve()) or file_sha256(path) != event['sha256']:
            raise ValueError('Engineering revision entity changed.')
        revision = read(path)
        if (revision['original_config_sha256'] != file_sha256(run / 'config.json')
                or revision['original_protocol_sha256'] != file_sha256(run / 'frozen-protocol.json')
                or revision['scientific_assets_changed'] is not False):
            raise ValueError('Engineering revision changed the scientific assets.')
        for name, record in revision['files'].items():
            if record['previous_sha256'] != current.get(name):
                raise ValueError('Engineering revision does not continue its previous digest.')
            if name in current and Path(name).suffix != '.py':
                raise ValueError('Revisions cannot replace frozen scientific data/model assets.')
            if name in config['input_sha256'] and file_sha256(run / 'source' / name) != config['input_sha256'][name]:
                raise ValueError('Original preparation source snapshot changed.')
            snapshot = bounded(record['snapshot'], root)
            if not snapshot.resolve().is_relative_to(path.parent.resolve()) or file_sha256(snapshot) != record['current_sha256']:
                raise ValueError('Engineering revision snapshot changed.')
            current[name] = record['current_sha256']
    for name, checksum in current.items():
        resolver.resolve(name, checksum)
        # Verify the actual alias path too when a consumer opens that path directly.
        actual = Path(root) / name
        if not actual.resolve().is_relative_to(Path(root).resolve()) or file_sha256(actual) != checksum:
            raise ValueError('The consumed logical entity differs from its frozen mapped bytes.')
        if Path(name).suffix == '.py' and name in config['input_sha256'] and file_sha256(run / 'source' / name) != config['input_sha256'][name]:
            raise ValueError('Prepared execution source snapshot changed.')
    for name, checksum in protocol['local_assets_sha256'].items():
        resolver.resolve(name, checksum)
        if file_sha256(bounded(name, root)) != checksum:
            raise ValueError('A local copied scientific asset changed.')
    for dependency in project_dependencies([Path(root) / 'scripts' / name for name in ENTRYPOINTS], root):
        if logical_path(dependency, root) not in current:
            raise ValueError('An actual execution dependency is not frozen.')
    return config


def frozen_source_digest(run, name, checksum, root=ROOT):
    """Verify the worker version actually used, including preserved revisions."""
    config = read(run / 'config.json')
    if config['input_sha256'].get(name) == checksum:
        snapshot = run / 'source' / name
        if file_sha256(snapshot) != checksum:
            raise ValueError('Original execution snapshot changed.')
        return checksum
    for event in read_events(run):
        if event['event'] != 'engineering_revision_registered':
            continue
        path = bounded(event['path'], root)
        if file_sha256(path) != event['sha256']:
            raise ValueError('Execution revision receipt changed.')
        record = read(path)['files'].get(name)
        if record and record['current_sha256'] == checksum:
            if file_sha256(bounded(record['snapshot'], root)) != checksum:
                raise ValueError('Revised execution snapshot changed.')
            return checksum
    raise ValueError('Observed execution source version is not registered.')


def seal_stage(run, stage):
    folder = run / stage
    if not folder.resolve().is_relative_to(run.resolve()):
        raise ValueError('Stage directory escaped its owning run.')
    receipt = folder / 'stage-receipt.json'
    if receipt.exists():
        raise FileExistsError('A sealed round13 stage cannot be overwritten.')
    files = {p.relative_to(folder).as_posix(): file_sha256(p) for p in folder.rglob('*') if p.is_file()}
    write_json(receipt, {'schema': 'round13-stage-receipt-v1', 'stage': stage,
                         'files_sha256': files, 'config_sha256': file_sha256(run / 'config.json')})
    RunTrajectory(run).add('stage_completed_and_bound', stage=stage, receipt_sha256=file_sha256(receipt))


def verify_stage(run, stage):
    folder = run / stage
    if stage not in ('develop', 'confirm', 'benchmark') or not folder.resolve().is_relative_to(run.resolve()):
        raise ValueError('Stage directory escaped its owning run.')
    receipt = folder / 'stage-receipt.json'
    data = read(receipt)
    anchors = [e for e in read_events(run) if e['event'] == 'stage_completed_and_bound' and e['stage'] == stage]
    if (data.get('schema') != 'round13-stage-receipt-v1' or data.get('stage') != stage
            or data['config_sha256'] != file_sha256(run / 'config.json') or len(anchors) != 1
            or anchors[0]['receipt_sha256'] != file_sha256(receipt)):
        raise ValueError('Stage receipt is unbound or repeated.')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p != receipt}
    if actual != set(data['files_sha256']):
        raise ValueError('Stage receipt omits or adds artifacts.')
    for name, checksum in data['files_sha256'].items():
        target = folder / name
        if '..' in Path(name).parts or not target.resolve().is_relative_to(folder.resolve()) or file_sha256(target) != checksum:
            raise ValueError('Stage evidence changed or escaped its directory.')
    return read(folder / 'summary.json')


def create_audit_directory(run, output, root=ROOT):
    output, run = bounded(output, root), bounded(run, root)
    audit_root = Path(root) / 'outputs/experiments/round13/audits'
    if (not output.is_relative_to(audit_root) or not output.resolve().is_relative_to(audit_root.resolve())
            or output.resolve().is_relative_to(run.resolve()) or run.resolve().is_relative_to(output.resolve())):
        raise ValueError('Audit must use a separate bounded round13 audit directory.')
    output.mkdir(parents=True, exist_ok=False)


def publish_audit(run, output, stage, result, expected_receipt):
    if file_sha256(run / stage / 'stage-receipt.json') != expected_receipt:
        raise ValueError('Stage receipt changed during independent auditing.')
    result.update(stage=stage, run_stage_receipt_sha256=expected_receipt,
                  auditor_sha256=file_sha256(ROOT / AUDITOR))
    path = output / 'audit.json'
    write_json(path, result)
    if not (run / 'summary.json').exists() and not (run / 'failure.json').exists():
        pointer = run / (stage + '-audit.json')
        staged = output / 'pointer.json'
        write_json(staged, {**result, 'audit_path': logical_path(path), 'audit_sha256': file_sha256(path)})
        # A hard link exposes a complete JSON atomically and fails if another audit won publication.
        publish_exclusive(staged, pointer)


def verify_audit(run, stage, root=ROOT):
    config = check_sources(run, root)
    pointer = read(run / (stage + '-audit.json'))
    path = bounded(pointer['audit_path'], root)
    audit_root = Path(root) / 'outputs/experiments/round13/audits'
    if not path.resolve().is_relative_to(audit_root.resolve()) or file_sha256(path) != pointer['audit_sha256']:
        raise ValueError('Independent audit file is absent, changed or out of bounds.')
    result = read(path)
    if (result != {k: v for k, v in pointer.items() if k not in ('audit_path', 'audit_sha256')}
            or result['status'] != 'passed' or result['stage'] != stage
            or result['run_stage_receipt_sha256'] != file_sha256(run / stage / 'stage-receipt.json')
            or result.get('LR_refits') != 0):
        raise ValueError('Independent audit content, status, stage or source is unbound.')
    frozen_source_digest(run, AUDITOR, result['auditor_sha256'], root)
    if stage in ('develop', 'confirm') and (result.get('source_pixels_and_exclusions_recomputed') is not True
            or result.get('paired_input_bytes_recomputed') is not True
            or result.get('features_scores_acceptance_cutoffs_gates_recomputed') is not True
            or result.get('quality_pass') != verify_stage(run, stage)['pass']
            or result.get('LR_models_checked') != 3
            or result.get('bootstrap_draws_recomputed') != (2000 if stage == 'confirm' else 0)):
        raise ValueError('Independent audit is missing required scientific reconstruction evidence.')
    if stage == 'benchmark' and (result.get('raw_calls_recomputed') != 250560
            or result.get('timing_order_membership_checked') is not True
            or result.get('six_processes_verified') is not True
            or result.get('independent_timing_formulas_recomputed') is not True
            or result.get('recorded_predictions_acceptance_calls_replayed') != 250560
            or result.get('replay_measured_as_benchmark') is not False
            or result.get('frozen_models_checked_after_replay') is not True):
        raise ValueError('Independent cost audit is missing complete measured evidence.')
    return result


def ensure_next(run, stage):
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        raise FileExistsError('Completed or failed round13 runs are immutable.')
    check_sources(run)
    if (run / stage).exists():
        raise FileExistsError('An opened stage cannot be repeated.')
    previous = {'confirm': 'develop', 'benchmark': 'confirm'}.get(stage)
    if previous is not None:
        if not verify_stage(run, previous)['pass']:
            raise ValueError('Preceding quality stage failed; later data access is forbidden.')
        verify_audit(run, previous)
