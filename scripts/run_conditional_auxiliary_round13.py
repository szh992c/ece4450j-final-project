"""Prepare -> develop -> confirm -> benchmark, with immutable stage gates."""

import argparse
from datetime import datetime
import hashlib
from itertools import chain
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from scripts.run_independent_model_round11 import context, verify_frozen
from scripts.run_independent_confirmation_round12 import verify_legacy_source
from scripts.confirm_cross_layer_round10 import old_images
from src.asset_paths import logical_path
from src.augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import ARCHIVE_BYTES, ARCHIVE_MD5, digest, pixel_hash
from src.cinic_partitions import extract_partition, filter_partition, record_pixels
from src.conditional_auxiliary import (BUDGETS, VIEWS, AUGMENTATION_SEED, BOOTSTRAP_SEED,
    method_name, call_threshold, metrics, select_development, paired_comparisons, confirmation_gate, paired_draws)
from src.conditional_auxiliary_evidence import (ROOT, ENTRYPOINTS, RunTrajectory, bounded, read_events,
    read, check_sources, seal_stage, verify_stage, ensure_next, verify_audit, project_dependencies,
    bounded_run, publish_exclusive)
from src.conditional_auxiliary_runtime import ConditionalAuxiliaryRuntime
from src.cross_layer_reliability import cutoff_at_90, paired_bootstrap, ranked_acceptance
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run
from src.independent_model_reliability import validate_bundle, decomposition
from src.asset_paths import AssetResolver


SOURCE = ROOT / 'outputs/experiments/round12/runs/independent-confirmation-20261119'
OLD_TEST = SOURCE / 'select'
ARCHIVE = ROOT / 'data/cinic10/CINIC-10.tar.gz'
ROUND8 = ROOT / 'outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042'
PLAN = ROOT / 'docs/experiments/round13/plan.md'
MODEL_NAMES = ('R0', 'R1-43', 'R1-44')
REFERENCES = (*MODEL_NAMES, 'MSP')


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def load_models(run):
    result = {name: joblib.load(run / 'models' / (name + '.joblib')) for name in MODEL_NAMES}
    for name, bundle in result.items():
        if validate_bundle(bundle) != name:
            raise ValueError('A carried scorer differs from its predeclared method.')
    return result


def checked_context():
    # The historical loader opens legacy junction paths. Verify those exact entities
    # against the prior frozen digests before allowing it to load any model bytes.
    previous = read(SOURCE / 'config.json')['input_sha256']
    resolver = AssetResolver()
    for name, expected in previous.items():
        if name.endswith(('/best.pt', '/models.joblib', '/final-protocol-v1.json', '/config.json', '/summary.json', '/manifest.json')):
            resolver.resolve(name, expected)
            actual = bounded(name)
            if file_sha256(actual) != expected:
                raise ValueError('Historical consumer alias no longer has the frozen asset bytes.')
    return context()


def prepare(run):
    run = bounded_run(run)
    if run.exists():
        raise FileExistsError('A round13 run directory cannot be overwritten.')
    old_summary = verify_run(SOURCE)
    if not old_summary['quality_pass'] or old_summary['selection']['primary'] != 'R1-43':
        raise ValueError('Require the previously confirmed fixed R1-43 and R1-44 replication.')
    verify_legacy_source()
    if ARCHIVE.stat().st_size != ARCHIVE_BYTES or digest(ARCHIVE, 'md5') != ARCHIVE_MD5:
        raise ValueError('Official CINIC archive changed.')
    original, states, assets, provenance = checked_context()
    verify_frozen(original, states)
    del original, states
    run.mkdir(parents=True, exist_ok=False)
    (run / 'models').mkdir()
    for name in MODEL_NAMES:
        shutil.copyfile(SOURCE / 'models' / (name + '.joblib'), run / 'models' / (name + '.joblib'))
    roots = [ROOT / 'scripts' / name for name in ENTRYPOINTS]
    paths = [*project_dependencies(roots), PLAN, ARCHIVE, *assets,
        SOURCE / 'manifest.json', SOURCE / 'summary.json', SOURCE / 'frozen-protocol.json',
        *(SOURCE / 'models' / (name + '.joblib') for name in MODEL_NAMES),
        OLD_TEST / 'included.json', OLD_TEST / 'excluded.json', OLD_TEST / 'stage-receipt.json',
        ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119/fit/input.npz',
        *(ROUND8 / (pool + '-inputs.npz') for pool in ('dev', 'historical')),
        *sorted((ROOT / 'data/cifar-10-batches-py').glob('*')),
        ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy',
        ROOT / 'data/cifar10.2/cifar102_train.npz', ROOT / 'data/cifar10.2/cifar102_test.npz',
        ROOT / 'docs/experiments/path-map.json', ROOT / 'docs/experiments/execution-sources.json',
        ROOT / 'requirements.txt']
    bindings = {}
    for path in sorted(set(Path(p).absolute() for p in paths)):
        if not path.is_file():
            raise ValueError(f'Required source asset is absent: {path}')
        name = logical_path(path)
        bindings[name] = file_sha256(path)
        if path.suffix in ('.py', '.md'):
            target = run / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    config = {'schema': 'conditional-auxiliary-round13-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'source_run': logical_path(SOURCE), 'input_sha256': bindings, 'new_LR_fits': 0,
        'classifier_training': False, 'budgets': list(BUDGETS), 'primary_seed': 43, 'replication_seed': 44,
        'classification_seed': 42, 'auxiliary_training': provenance,
        'augmentation_seed': AUGMENTATION_SEED, 'augmentation_settings': AUGMENTATION_SETTINGS,
        'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_draws': 2000,
        'max_M_increase': .002, 'max_clean_increase': .001, 'min_mean_latency_saving': .25,
        'timing_bootstrap_seed': 20261164, 'timing_bootstrap_draws': 10000,
        'timing_ids_seed': 20261165, 'archive_sha256': bindings[logical_path(ARCHIVE)],
        'development_partition': 'train/ImageNet', 'confirmation_partition': 'valid/ImageNet',
        'old_test_candidates_excluded': 70000, 'source_family_previously_used': True,
        'python': sys.version}
    write_json(run / 'config.json', config)
    write_json(run / 'frozen-protocol.json', {'schema': 'round13-frozen-assets-v1',
        'input_sha256': bindings, 'local_assets_sha256': {
            logical_path(p): file_sha256(p) for p in [run / 'config.json',
                *(run / 'models' / (name + '.joblib') for name in MODEL_NAMES)]}})
    RunTrajectory(run).add('prepared_and_frozen', config_sha256=file_sha256(run / 'config.json'),
        protocol_sha256=file_sha256(run / 'frozen-protocol.json'), LR_fits=0, classifier_training=False)
    return config


def source_select(run, stage, partition):
    folder = run / stage / 'selection'
    folder.mkdir()
    RunTrajectory(run).add('source_selection_started', stage=stage, partition=partition, predictions_used=False)
    records, origin_summary = extract_partition(ARCHIVE, folder / 'images', partition)
    write_json(folder / 'all-origins.json', records)
    old_test = read(OLD_TEST / 'included.json') + read(OLD_TEST / 'excluded.json')
    if len(old_test) != 70000:
        raise ValueError('Old CINIC test exclusion scope changed.')
    previous_train = read(run / 'develop/selection/all-origins.json') if stage == 'confirm' else []
    old_scope = chain(old_images(ROOT), record_pixels(old_test), record_pixels(previous_train))
    retained, excluded, summary = filter_partition(records, old_scope, progress=lambda phase, count:
        print({'stage': stage, 'source_filter': phase, 'images': count}, flush=True))
    write_json(folder / 'included.json', retained)
    write_json(folder / 'excluded.json', excluded)
    write_json(folder / 'summary.json', {**summary, **origin_summary, 'partition': partition,
                                       'all_old_test_candidates': 70000, 'all_old_train_candidates': len(previous_train)})
    RunTrajectory(run).add('source_selection_frozen', stage=stage, partition=partition,
        included_sha256=file_sha256(folder / 'included.json'), excluded_sha256=file_sha256(folder / 'excluded.json'),
        originals=len(retained), groups=summary['groups'])
    return retained


def batch_images(records, ids, view):
    values = []
    for record in records:
        with Image.open(record['path']) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError('Canonical source pixels changed after source selection.')
            rgb = np.asarray(image, np.uint8)
        if pixel_hash(rgb) != record['pixel_sha256']:
            raise ValueError('Source pixel digest changed.')
        values.append(rgb)
    pixels = np.stack(values)
    return pixels.transpose(0, 3, 1, 2).copy() if view == 'clean' else np.stack([
        apply_augmentation(rgb, make_augmentation_plan(int(i), AUGMENTATION_SEED)).numpy()
        for rgb, i in zip(pixels, ids)])


def collect_references(run, stage, records):
    original, states, _, _ = checked_context()
    runtime = ConditionalAuxiliaryRuntime(original, load_models(run))
    ids = np.arange(2_000_000 if stage == 'develop' else 3_000_000,
                   (2_000_000 if stage == 'develop' else 3_000_000) + len(records), dtype=np.int64)
    pairs, input_digests = [], {}
    RunTrajectory(run).add('candidate_scoring_started', stage=stage, classification_seed=42)
    for view in VIEWS:
        parts = {key: [] for key in ('final_logits', 'pooled', 'aux43_logits', 'aux44_logits')}
        digests = []
        for start in range(0, len(records), 128):
            images = batch_images(records[start:start + 128], ids[start:start + 128], view)
            x, raw = runtime.main(images)
            raw.update({f'aux{seed}_logits': runtime.auxiliary(x, seed) for seed in (43, 44)})
            for key, value in raw.items():
                parts[key].append(value)
            digests.append({'start': start, 'rows': len(images), 'dtype': str(images.dtype),
                            'sha256': hashlib.sha256(images.tobytes()).hexdigest()})
            if start % 8192 == 0:
                print({'stage': stage, 'reference_view': view, 'completed': start, 'originals': len(records)}, flush=True)
        pairs.append({key: np.concatenate(values) for key, values in parts.items()})
        input_digests[view] = digests
    data = {'ids': ids, 'targets': np.array([r['label'] for r in records], np.int64),
            'groups': np.array([r['group_id'] for r in records], np.int64),
            **{key: np.stack([part[key] for part in pairs]) for key in pairs[0]}}
    data['errors'] = (data['final_logits'].argmax(2) != data['targets'][None, :]).astype(np.uint8)
    scores = {name: [] for name in REFERENCES}
    for raw in pairs:
        base, r0 = runtime.base(raw)
        scores['R0'].append(r0)
        scores['MSP'].append(1 - base[:, 0])
        for seed in (43, 44):
            scores[f'R1-{seed}'].append(runtime.full_score(raw, base, raw[f'aux{seed}_logits'], seed))
    np.savez_compressed(run / stage / 'input.npz', **data)
    write_json(run / stage / 'paired-input-digests.json', input_digests)
    verify_frozen(runtime, states)
    return runtime, states, data, {name: np.stack(rows) for name, rows in scores.items()}


def collect_conditional(run, stage, records, runtime, data, scores, routes):
    called, logits, forward_receipts = {}, {}, {}
    for name, route in routes.items():
        score = np.empty_like(scores['R0'])
        mask = np.empty(score.shape, bool)
        raw_logits = np.zeros((*score.shape, 10), np.float32)
        receipts, observed_forwards = [], []
        hook = runtime.auxiliaries[route['seed']].register_forward_hook(
            lambda model, inputs, outputs: observed_forwards.append(int(inputs[0].shape[0])))
        for j, view in enumerate(VIEWS):
            for start in range(0, len(records), 128):
                sl = slice(start, start + 128)
                images = batch_images(records[sl], data['ids'][sl], view)
                x = runtime.preprocess(images)
                raw = {key: data[key][j, sl] for key in ('final_logits', 'pooled')}
                base, _ = runtime.base(raw)
                # Preserve the canonical whole-partition R0 score bytes at route boundaries.
                r0 = scores['R0'][j, sl]
                observed_before = len(observed_forwards)
                actual, selected, aux = runtime.conditional(x, raw, base, r0, route['seed'], route['threshold'])
                actual_forward_rows = observed_forwards[observed_before:]
                expected_forward_rows = [int(selected.sum())] if selected.any() else []
                if actual_forward_rows != expected_forward_rows:
                    raise ValueError('Actual auxiliary forward rows differ from the frozen routing mask.')
                score[j, sl], mask[j, sl], raw_logits[j, sl] = actual, selected, aux
                receipts.append({'view': view, 'start': start, 'rows': len(images),
                    'called_ids': data['ids'][sl][selected].tolist(), 'observed_forward_rows': actual_forward_rows,
                    'called_logits_sha256': hashlib.sha256(aux[selected].tobytes()).hexdigest()})
            print({'stage': stage, 'conditional': name, 'view': view, 'called': int(mask[j].sum()),
                   'originals': len(records)}, flush=True)
        hook.remove()
        scores[name], called[name], logits[name] = score, mask, raw_logits
        forward_receipts[name] = receipts
    np.savez_compressed(run / stage / 'conditional-logits.npz', **logits)
    np.savez_compressed(run / stage / 'called.npz', **called)
    write_json(run / stage / 'conditional-forward-receipts.json', forward_receipts)
    return called


def save_quality(run, stage, data, scores, called, cutoffs, result):
    points = metrics(data['ids'], data['errors'], scores, cutoffs)
    accepted = {name: np.stack([ranked_acceptance(data['ids'], row) for row in score]) for name, score in scores.items()}
    np.savez_compressed(run / stage / 'predictions.npz', ids=data['ids'], targets=data['targets'],
        errors=data['errors'], prediction=data['final_logits'].argmax(2), **scores,
        **{name + '_accepted': value for name, value in accepted.items()},
        **{name + '_fixed': score <= cutoffs[name] for name, score in scores.items()})
    write_json(run / stage / 'metrics.json', points)
    write_json(run / stage / 'calls.json', {name: {view: {'called': int(mask[j].sum()),
        'originals': len(data['ids']), 'rate': float(mask[j].mean())} for j, view in enumerate(VIEWS)}
        for name, mask in called.items()})
    write_json(run / stage / 'decomposition.json', {name + ' minus ' + ref:
        decomposition(data['ids'], data['errors'], scores, ref, name)
        for name in called for ref in (f'R1-{int(name[-2:])}', 'MSP')})
    write_json(run / stage / 'summary.json', {**result, 'originals': len(data['ids']),
        'groups': len(np.unique(data['groups'])), 'actual_conditional_auxiliary_forwards': True,
        'new_LR_fits': 0, 'classification_seed': 42})
    seal_stage(run, stage)
    print({'stage': stage, 'pass': result['pass'], 'M': {k: v['M'] for k, v in points.items()}}, flush=True)
    return points


def develop(run):
    ensure_next(run, 'develop')
    (run / 'develop').mkdir()
    records = source_select(run, 'develop', 'train')
    runtime, states, data, scores = collect_references(run, 'develop', records)
    thresholds = {str(q): call_threshold(scores['R0'], q) for q in BUDGETS}
    routes = {method_name(seed, q): {'seed': seed, 'threshold': thresholds[str(q)], 'budget': q}
              for q in BUDGETS for seed in (43, 44)}
    called = collect_conditional(run, 'develop', records, runtime, data, scores, routes)
    cutoffs = {name: cutoff_at_90(score[0]) for name, score in scores.items()}
    points = metrics(data['ids'], data['errors'], scores, cutoffs)
    selection = select_development(points, thresholds)
    write_json(run / 'develop/frozen-routing.json', {'selection': selection, 'all_thresholds': thresholds,
        'routes': routes, 'cutoffs': cutoffs, 'calibration_source': 'develop/clean',
        'actual_conditional_scores_used_for_selection': True})
    verify_frozen(runtime, states)
    save_quality(run, 'develop', data, scores, called, cutoffs, selection)
    return selection


def confirm(run):
    ensure_next(run, 'confirm')
    (run / 'confirm').mkdir()
    frozen = read(run / 'develop/frozen-routing.json')
    selection = frozen['selection']
    records = source_select(run, 'confirm', 'valid')
    runtime, states, data, scores = collect_references(run, 'confirm', records)
    routes = {name: frozen['routes'][name] for name in (selection['primary'], selection['replication'])}
    called = collect_conditional(run, 'confirm', records, runtime, data, scores, routes)
    points = metrics(data['ids'], data['errors'], scores, frozen['cutoffs'])
    bootstrap = paired_draws(data['ids'], data['targets'], data['errors'], scores, data['groups'])
    differences = paired_comparisons(points, bootstrap, tuple(routes))
    result = confirmation_gate(points, differences, selection)
    np.savez_compressed(run / 'confirm/bootstrap.npz', **bootstrap)
    write_json(run / 'confirm/comparisons.json', differences)
    verify_frozen(runtime, states)
    save_quality(run, 'confirm', data, scores, called, frozen['cutoffs'], result)
    return result


def finish(run, stop):
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        raise FileExistsError('Terminal runs cannot be changed.')
    check_sources(run)
    events = read_events(run)
    terminal = [e for e in events if e['event'] in ('completed', 'failed')]
    if terminal and (terminal[-1]['event'] != 'completed'
                     or terminal[-1].get('stop_stage') != stop):
        raise FileExistsError('An incompatible terminal trajectory cannot be finalized.')
    develop_result = verify_stage(run, 'develop')
    verify_audit(run, 'develop')
    if stop == 'development_quality_failed':
        if develop_result['pass'] or (run / 'confirm').exists() or (run / 'benchmark').exists():
            raise ValueError('Development failure must stop before later data.')
    elif stop == 'confirmation_quality_failed':
        if not develop_result['pass'] or verify_stage(run, 'confirm')['pass'] or (run / 'benchmark').exists():
            raise ValueError('Confirmation failure must stop before timing.')
        verify_audit(run, 'confirm')
    elif stop in ('quality_and_cost_passed', 'cost_screen_failed'):
        if not verify_stage(run, 'confirm')['pass']:
            raise ValueError('Cost completion requires passing quality.')
        verify_audit(run, 'confirm')
        cost = verify_stage(run, 'benchmark')
        verify_audit(run, 'benchmark')
        if cost['pass'] != (stop == 'quality_and_cost_passed'):
            raise ValueError('Cost completion status disagrees with actual measurements.')
    else:
        raise ValueError('Unknown terminal status.')
    trajectory = RunTrajectory(run)
    if not terminal:
        trajectory.add('completed', stop_stage=stop)
    manifest = {p.relative_to(run).as_posix(): file_sha256(p) for p in run.rglob('*')
                if p.is_file() and p not in {run / name for name in ('.active-stage.json',
                    'manifest.json', 'summary.json', '.manifest.json.publication', '.summary.json.publication')}}
    manifest_path = run / 'manifest.json'
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError('Interrupted finalization manifest differs from current evidence.')
    else:
        staging = run.parent / ('.' + run.name + '-manifest.json')
        write_json(staging, manifest)
        try:
            publish_exclusive(staging, manifest_path)
        finally:
            staging.unlink(missing_ok=True)
    result = {'kind': 'conditional-auxiliary-round13-v1', 'status': 'complete', 'stop_stage': stop,
        'development_pass': develop_result['pass'], 'selection': read(run / 'develop/frozen-routing.json')['selection'],
        'confirmation_performed': (run / 'confirm').exists(), 'benchmark_performed': (run / 'benchmark').exists(),
        'new_LR_fits': 0, 'classifier_training': False, 'classification_seed': 42,
        'demo_changed': False, 'course_package_changed': False,
        'manifest_sha256': file_sha256(run / 'manifest.json'), 'trajectory_events': trajectory.sequence,
        'report': 'docs/experiments/round13/results.md'}
    staging = run.parent / ('.' + run.name + '-summary.json')
    write_json(staging, result)
    try:
        publish_exclusive(staging, run / 'summary.json')
    finally:
        staging.unlink(missing_ok=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'develop', 'confirm', 'benchmark', 'finish'))
    parser.add_argument('--output', type=Path, default=ROOT / ('outputs/experiments/round13/runs/conditional-auxiliary-' + datetime.now().strftime('%Y%m%d-%H%M%S')))
    args = parser.parse_args(argv)
    run = bounded_run(args.output)
    if (run / 'summary.json').exists() or (run / 'failure.json').exists():
        raise FileExistsError('A completed or failed run cannot continue.')
    # Invalid retries/gates are rejected before ownership, so they cannot poison an existing run.
    if args.phase == 'prepare':
        if run.exists():
            raise FileExistsError('An existing run cannot be prepared again.')
    elif args.phase in ('develop', 'confirm', 'benchmark'):
        ensure_next(run, args.phase)
    else:
        check_sources(run)
    active = run / '.active-stage.json'
    owns_stage = False
    opened_stage = False
    if args.phase != 'prepare':
        with active.open('x', encoding='utf-8') as handle:
            handle.write(args.phase)
        owns_stage = True
    try:
        if args.phase in ('develop', 'confirm', 'benchmark'):
            ensure_next(run, args.phase)
            opened_stage = True
        with threadpool_limits(1):
            torch.set_num_threads(1)
            if args.phase == 'prepare':
                prepare(run)
            elif args.phase == 'develop':
                develop(run)
            elif args.phase == 'confirm':
                confirm(run)
            elif args.phase == 'benchmark':
                from scripts.benchmark_conditional_auxiliary_round13 import benchmark
                benchmark(run)
            else:
                if not verify_stage(run, 'develop')['pass']:
                    stop = 'development_quality_failed'
                elif not verify_stage(run, 'confirm')['pass']:
                    stop = 'confirmation_quality_failed'
                else:
                    stop = 'quality_and_cost_passed' if verify_stage(run, 'benchmark')['pass'] else 'cost_screen_failed'
                finish(run, stop)
    except Exception as error:
        if owns_stage and opened_stage and (run / args.phase).is_dir() and (run / 'config.json').exists() and not (run / 'summary.json').exists():
            RunTrajectory(run).add('failed', phase=args.phase, error_type=type(error).__name__, error=str(error))
            write_json(run / 'failure.json', {'phase': args.phase, 'error_type': type(error).__name__,
                'error': str(error), 'partial_artifacts_preserved': True})
        raise
    finally:
        if owns_stage:
            active.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
