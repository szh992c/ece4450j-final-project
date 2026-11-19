"""Validate confirmation evidence without changing frozen scientific assets."""

import ast
from datetime import datetime
import json
import math
from pathlib import Path

from .asset_paths import AssetResolver, logical_path
from .evaluate_baselines import file_sha256


ROOT = Path(__file__).absolute().parents[1]
AUDITOR = 'scripts/audit_independent_confirmation_round12.py'
REVISION_EVENT = 'engineering_source_revision_registered'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bounded(root, path):
    target = Path(root) / logical_path(path, root)
    if not target.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Evidence path escapes its workspace.')
    return target


def create_audit_directory(run, output, root=ROOT):
    run, output = bounded(root, run), bounded(root, output)
    audit_root = Path(root) / 'outputs/experiments/round12/audits'
    if (not output.is_relative_to(audit_root) or not output.resolve().is_relative_to(audit_root.resolve())
            or output.is_relative_to(run) or output.resolve().is_relative_to(run.resolve())
            or run.resolve().is_relative_to(output.resolve())):
        raise ValueError('Audit outputs must be separate, bounded round12 audit directories.')
    output.mkdir(parents=True, exist_ok=False)
    return output


def project_dependencies(paths, root=ROOT):
    """Include local imports, including imports inside deferred CLI functions."""
    pending, visited = list(paths), set()
    while pending:
        path = bounded(root, pending.pop())
        if path in visited or not path.is_file() or path.suffix != '.py':
            continue
        visited.add(path)
        parts = Path(logical_path(path, root)).with_suffix('').parts
        package = list(parts[:-1])
        modules = set()
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else []
                base += node.module.split('.') if node.module else []
                module = '.'.join(base)
                modules.add(module)
                modules.update(module + '.' + alias.name for alias in node.names)
        for module in modules:
            if module.split('.')[0] not in ('src', 'scripts'):
                continue
            target = Path(root).joinpath(*module.split('.'))
            candidates = [target.with_suffix('.py'), target / '__init__.py']
            candidates.extend(parent / '__init__.py' for parent in target.parents if parent != Path(root))
            pending.extend(p for p in candidates if p.is_file() and p.is_relative_to(Path(root)))
    return sorted(visited)


def trajectory_events(run):
    events = [json.loads(row) for row in (run / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    previous_elapsed, previous_time = -1., None
    stopped = False
    for sequence, event in enumerate(events, 1):
        elapsed = event.get('elapsed_seconds')
        stamp = datetime.fromisoformat(event['timestamp'])
        if (event.get('sequence') != sequence or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed < previous_elapsed or elapsed < 0
                or stamp.utcoffset() is None or (previous_time is not None and stamp < previous_time) or stopped):
            raise ValueError('Trajectory sequence, time, or terminal state is inconsistent.')
        previous_elapsed, previous_time = elapsed, stamp
        stopped = event['event'] in ('completed', 'failed')
    anchors = [e for e in events if e['event'] == 'prepared_and_frozen']
    if len(anchors) != 1 or not events or events[0] != anchors[0]:
        raise ValueError('Preparation must be the unique first trajectory anchor.')
    if (anchors[0]['config_sha256'] != file_sha256(run / 'config.json')
            or anchors[0]['protocol_sha256'] != file_sha256(run / 'frozen-protocol.json')
            or anchors[0]['LR_fits'] != 0 or anchors[0]['original_candidate_reused'] is not True):
        raise ValueError('Preparation is detached from the frozen protocol/configuration.')
    frozen = [e for e in events if e['event'] == 'independent_selection_frozen']
    scoring = [e for e in events if e['event'] == 'confirmation_candidate_scoring_started']
    confirmation = [e for e in events if e['event'] == 'independent_confirmation_completed']
    stage = {name: [e for e in events if e['event'] == 'stage_completed_and_bound' and e['stage'] == name]
             for name in ('select', 'confirm', 'benchmark')}
    if any(len(group) > 1 for group in (*stage.values(), frozen, scoring, confirmation)):
        raise ValueError('A completed selection/scoring stage was repeated.')
    if frozen:
        if (frozen[0]['included_sha256'] != file_sha256(run / 'select/included.json')
                or frozen[0]['excluded_sha256'] != file_sha256(run / 'select/excluded.json')):
            raise ValueError('The selected/excluded source anchors changed.')
    if scoring and (not stage['select'] or stage['select'][0]['sequence'] >= scoring[0]['sequence']
                    or scoring[0]['predictions_used_for_selection'] is not False):
        raise ValueError('Candidate scoring preceded frozen source selection.')
    if confirmation and (not scoring or confirmation[0]['sequence'] <= scoring[0]['sequence']
                         or confirmation[0]['LR_fits'] != 0):
        raise ValueError('Confirmation event order or zero-fit budget changed.')
    if stage['confirm'] and (not confirmation or stage['confirm'][0]['sequence'] <= confirmation[0]['sequence']):
        raise ValueError('Confirmation was sealed before scoring completed.')
    benchmark = [e for e in events if e['event'] == 'benchmark_started']
    if len(benchmark) > 1:
        raise ValueError('The timing stage was opened more than once.')
    if benchmark:
        if (not stage['confirm'] or benchmark[0]['sequence'] <= stage['confirm'][0]['sequence']
                or benchmark[0]['quality_audit_sha256'] != file_sha256(run / 'quality-audit.json')):
            raise ValueError('Timing preceded or became detached from independent quality evidence.')
        pools = [e for e in events if e['event'] == 'timing_pool_completed']
        if (len({e['pool'] for e in pools}) != len(pools)
                or any(e['sequence'] <= benchmark[0]['sequence'] or e['calls'] != 62640 for e in pools)):
            raise ValueError('Timing pool scope or execution order changed.')
        if stage['benchmark'] and (len(pools) != 2 or stage['benchmark'][0]['sequence'] <= max(e['sequence'] for e in pools)):
            raise ValueError('The benchmark was sealed before both timing pools completed.')
    elif stage['benchmark']:
        raise ValueError('A sealed benchmark has no bound start event.')
    if (run / 'confirm/summary.json').exists() and confirmation:
        quality = read(run / 'confirm/summary.json')['pass']
        if confirmation[0]['pass_quality'] != quality or (not quality and (run / 'benchmark').exists()):
            raise ValueError('The confirmation stop condition changed or timing followed failed quality.')
    if (run / 'summary.json').exists():
        summary = read(run / 'summary.json')
        if not events or events[-1]['event'] != 'completed' or events[-1]['stop_stage'] != summary['stop_stage']:
            raise ValueError('Completed status is detached from its terminal trajectory event.')
        if summary['trajectory_events'] != len(events):
            raise ValueError('Completed trajectory event count changed.')
        if summary['stop_stage'] == 'quality_confirmed_cost_reported' and not stage['benchmark']:
            raise ValueError('A completed cost claim has no sealed timing stage.')
    if (run / 'failure.json').exists() and (not events or events[-1]['event'] != 'failed'):
        raise ValueError('Failure evidence is detached from its terminal event.')
    return events


def source_bindings(run, root=ROOT):
    """Keep original hashes; accept only separately anchored execution revisions."""
    config, frozen = read(run / 'config.json'), read(run / 'frozen-protocol.json')
    if frozen['input_sha256'] != config['input_sha256']:
        raise ValueError('Frozen source/asset provenance differs from configuration.')
    resolver = AssetResolver(root=root)
    events = trajectory_events(run)
    original = config['input_sha256']
    current = {name: checksum for name, checksum in original.items() if Path(name).suffix == '.py'}
    versions = {name: {checksum} for name, checksum in current.items()}
    revised = set()
    for event in events:
        if event['event'] != REVISION_EVENT:
            continue
        revision_path = bounded(root, event['revision_path'])
        if not revision_path.is_relative_to(run / 'source-revisions') or file_sha256(revision_path) != event['revision_sha256']:
            raise ValueError('Execution revision is outside its bound immutable evidence directory.')
        revision = read(revision_path)
        if (revision['schema'] != 'round12-execution-source-revision-v1'
                or revision['original_config_sha256'] != file_sha256(run / 'config.json')
                or revision['original_protocol_sha256'] != file_sha256(run / 'frozen-protocol.json')
                or revision['scientific_assets_changed'] is not False
                or revision['applies_to'] != ['audit', 'benchmark', 'finish']):
            raise ValueError('An engineering revision altered the scientific contract.')
        for name, record in revision['files'].items():
            if (Path(name).suffix != '.py' or name != logical_path(name, root)
                    or not name.startswith(('src/', 'scripts/'))):
                raise ValueError('Execution revisions may bind only project Python source.')
            before = record['previous_sha256']
            if name in current and before != current[name]:
                raise ValueError('Execution source revision does not continue its prior digest.')
            if before is not None:
                snapshot = bounded(root, record['previous_snapshot'])
                if file_sha256(snapshot) != before:
                    raise ValueError('The pre-revision source snapshot changed.')
            after = bounded(root, record['snapshot'])
            if not after.is_relative_to(revision_path.parent) or file_sha256(after) != record['current_sha256']:
                raise ValueError('The new execution source snapshot changed.')
            if name in original:
                original_snapshot = run / 'source' / name
                if file_sha256(original_snapshot) != original[name]:
                    raise ValueError('Original prepared execution source bytes changed.')
            current[name] = record['current_sha256']
            versions.setdefault(name, set()).add(record['current_sha256'])
            if before is not None:
                versions[name].add(before)
            revised.add(name)
    for name, expected in original.items():
        if name not in revised:
            resolver.resolve(name, expected)
    for name, checksum in frozen['local_assets_sha256'].items():
        resolver.resolve(name, checksum)
    for name, checksum in current.items():
        if file_sha256(bounded(root, name)) != checksum:
            raise ValueError('Current imported source differs from its registered execution version.')
    entrypoints = [Path(root) / 'scripts' / name for name in (
        'run_independent_confirmation_round12.py', 'audit_independent_confirmation_round12.py',
        'benchmark_independent_confirmation_round12.py')]
    for dependency in project_dependencies(entrypoints, root):
        if logical_path(dependency, root) not in current:
            raise ValueError('An imported execution dependency has no frozen source binding.')
    return config, versions


def verify_independent_audit(run, phase, root=ROOT):
    """Validate the external audit entity, its source version and stage binding."""
    pointer_name, receipt_key, stage = {
        'selection': ('selection-audit.json', 'selection_receipt_sha256', 'select'),
        'quality': ('quality-audit.json', 'run_confirm_receipt_sha256', 'confirm'),
        'cost': ('cost-audit.json', 'run_benchmark_receipt_sha256', 'benchmark'),
    }[phase]
    _, versions = source_bindings(run, root)
    pointer = read(run / pointer_name)
    path = bounded(root, pointer['audit_path'])
    audit_root = Path(root) / 'outputs/experiments/round12/audits'
    if not path.resolve().is_relative_to(audit_root.resolve()) or not path.is_file():
        raise ValueError('Independent audit entity is absent or outside the audit directory.')
    if file_sha256(path) != pointer['audit_sha256']:
        raise ValueError('Independent audit bytes differ from their pointer checksum.')
    result = read(path)
    if result != {k: v for k, v in pointer.items() if k not in ('audit_path', 'audit_sha256')}:
        raise ValueError('Independent audit pointer differs from the actual audit content.')
    if (result['status'] != 'passed' or result[receipt_key] != file_sha256(run / stage / 'stage-receipt.json')
            or result['auditor_sha256'] not in versions.get(AUDITOR, set())):
        raise ValueError('Independent audit status, executed source, or stage checksum is unbound.')
    if phase == 'selection':
        if (result['candidate_inference_performed'] is not False or result['new_model_fits'] != 0
                or result['all_origin_pixels_and_labels_verified'] is not True
                or result['old_overlap_and_internal_groups_independently_recomputed'] is not True):
            raise ValueError('Independent source selection evidence is incomplete.')
    elif phase == 'quality':
        if (result['quality_pass'] != read(run / 'confirm/summary.json')['pass']
                or result['LR_refits'] != 0 or result['LR_models_checked'] != 3
                or result['bootstrap_draws_recomputed'] != 2000 or result['paired_input_bytes_recomputed'] is not True):
            raise ValueError('Independent quality reconstruction evidence is incomplete.')
    elif result['measured_calls_recomputed'] != 125280 or result['timing_membership_and_order_verified'] is not True:
        raise ValueError('Independent cost reconstruction evidence is incomplete.')
    return result


def publish_audit_pointer(run, path, result, filename):
    """A later read-only audit of a sealed run stays in its independent directory."""
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        return False
    pointer = run / filename
    if pointer.exists():
        raise FileExistsError('An independent audit pointer cannot be overwritten.')
    payload = {**result, 'audit_path': str(path), 'audit_sha256': file_sha256(path)}
    with pointer.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    return True
