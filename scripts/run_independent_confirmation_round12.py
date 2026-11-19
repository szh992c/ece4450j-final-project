"""Select, verify and evaluate the frozen R1 once; no fitting or model selection."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import joblib
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
import torch

from scripts.run_independent_model_round11 import context, verify_frozen
from scripts.confirm_cross_layer_round10 import old_images
from src.asset_paths import AssetResolver, logical_path
from src.augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_URL, deduplicate,
                                    digest, download_archive, extract_test_images)
from src.cross_layer_reliability import paired_bootstrap, ranked_acceptance
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, verify_run
from src.confirmation_evidence import (project_dependencies, source_bindings,
                                       trajectory_events, verify_independent_audit)
from src.independent_confirmation import (MODEL_METHODS, SCORE_METHODS, VIEWS, SELECTION,
    AUGMENTATION_SEED, BOOTSTRAP_SEED, fixed_metrics, comparisons, confirmation_gate)
from src.independent_model_reliability import features, predict_score, validate_bundle, decomposition
from src.reliability_model import predict_reliability


ROOT = Path(__file__).absolute().parents[1]
SOURCE = ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119'
ROUND8 = ROOT / 'outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042'
PLAN = ROOT / 'docs/experiments/round12/plan.md'
ARCHIVE = ROOT / 'data/cinic10/CINIC-10.tar.gz'
CORE = [Path(__file__).absolute(), PLAN, ROOT / 'src/independent_confirmation.py',
        ROOT / 'scripts/audit_independent_confirmation_round12.py',
        ROOT / 'scripts/benchmark_independent_confirmation_round12.py',
        *(ROOT / 'src' / name for name in ('asset_paths.py', 'augmentation.py', 'baselines.py',
          'cinic_confirmation.py', 'cross_layer_reliability.py', 'early_error.py', 'evaluate_baselines.py',
          'experiment_utils.py', 'final_protocol.py', 'independent_model_reliability.py',
          'independent_model_runtime.py', 'models.py', 'reliability_features.py', 'reliability_model.py')),
        ROOT / 'scripts/run_independent_model_round11.py', ROOT / 'scripts/confirm_cross_layer_round10.py',
        ROOT / 'scripts/benchmark_independent_model_round11.py', ROOT / 'scripts/audit_cross_layer_round10.py',
        ROOT / 'scripts/audit_independent_model_round11.py', ROOT / 'scripts/organize_experiments.py',
        ROOT / 'src/confirmation_evidence.py',
        ROOT / 'scripts/train_confidnet.py', ROOT / 'docs/experiments/path-map.json',
        ROOT / 'docs/experiments/execution-sources.json', ROOT / 'requirements.txt']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


class RunTrajectory(Trajectory):
    def __init__(self, output):
        super().__init__(output)
        if self.path.exists():
            events = [json.loads(row) for row in self.path.read_text(encoding='utf-8').splitlines()]
            if events:
                self.sequence = events[-1]['sequence']
                self.start -= max(events[-1]['elapsed_seconds'],
                                  (datetime.now().astimezone() - datetime.fromisoformat(events[0]['timestamp'])).total_seconds())


def verify_legacy_source(source=SOURCE):
    summary = verify_run(source)
    frozen = read(source / 'frozen-protocol.json')
    policy = read(source / 'policy/summary.json')
    check = read(source / 'check/summary.json')
    if summary['stop_stage'] != 'confirmation_input_contract_failed' or not check['pass']:
        raise ValueError('Require the historical passing Check and preserved input-only failure.')
    if any(policy[key] != value or frozen['selection'][key] != value for key, value in SELECTION.items()):
        raise ValueError('The predeclared R1-43 primary / R1-44 replication roles changed.')
    resolver = AssetResolver()
    for path, expected in frozen['files_sha256'].items():
        try:
            resolver.resolve(path, expected)
        except ValueError:
            if Path(path).suffix not in ('.py', '.md'):
                raise
            snapshot = source / 'source' / logical_path(path)
            if not snapshot.is_file() or file_sha256(snapshot) != expected:
                raise ValueError('Original frozen execution source bytes changed.')
    for name in MODEL_METHODS:
        bundle = joblib.load(source / 'policy/models' / (name + '.joblib'))
        if validate_bundle(bundle) != name:
            raise ValueError('A source model label differs from its frozen method.')
    return frozen


def snapshot_sources(output, paths):
    bindings = {}
    for path in sorted(set(Path(p).absolute() for p in paths)):
        logical = logical_path(path)
        bindings[logical] = file_sha256(path)
        if path.suffix in ('.py', '.md'):
            snapshot = output / 'source' / logical
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, snapshot)
    return bindings


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = RunTrajectory(output)
    verify_legacy_source()
    legacy_audit = ROOT / 'outputs/experiments/round11/audits/completed-run-20261119/audit.json'
    audited = read(legacy_audit)
    if audited['status'] != 'passed' or audited['source_summary_sha256'] != file_sha256(SOURCE / 'summary.json'):
        raise ValueError('The carried candidate lacks the independent audit of its original completion.')
    runtime, states, assets, provenance = context()
    verify_frozen(runtime, states)
    del runtime, states
    torch.cuda.empty_cache()
    archive = download_archive(ARCHIVE)
    original_sha = digest(archive)
    if original_sha != '31b095acf6d75e25a9e028bae82a07a0f94ff6b00671be2802d34ac4efa81a9e':
        raise ValueError('The official archive differs from the independently verified original.')
    paths = [*CORE, *project_dependencies(CORE), *assets, SOURCE / 'manifest.json', SOURCE / 'summary.json',
             SOURCE / 'frozen-protocol.json', SOURCE / 'config.json', SOURCE / 'policy/cutoffs.json',
             SOURCE / 'policy/metrics.json', SOURCE / 'policy/summary.json', SOURCE / 'check/summary.json',
             SOURCE / 'check/comparisons.json', legacy_audit, ARCHIVE,
             *(SOURCE / 'policy/models' / (m + '.joblib') for m in MODEL_METHODS),
             *(ROUND8 / (pool + '-inputs.npz') for pool in ('dev', 'historical')),
             *sorted((ROOT / 'data/cifar-10-batches-py').glob('*')),
             ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy',
             ROOT / 'data/cifar10.2/cifar102_train.npz', ROOT / 'data/cifar10.2/cifar102_test.npz']
    paths = [p for p in paths if Path(p).is_file()]
    cutoffs = read(SOURCE / 'policy/cutoffs.json')
    local_models = output / 'models'
    local_models.mkdir()
    for name in MODEL_METHODS:
        shutil.copyfile(SOURCE / 'policy/models' / (name + '.joblib'), local_models / (name + '.joblib'))
    write_json(output / 'cutoffs.json', {name: cutoffs[name] for name in SCORE_METHODS})
    config = {'schema': 'independent-confirmation-round12-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'source_run': logical_path(SOURCE), 'source_run_manifest_sha256': file_sha256(SOURCE / 'manifest.json'),
        'source_run_summary_sha256': file_sha256(SOURCE / 'summary.json'), 'selection': SELECTION,
        'score_methods': SCORE_METHODS, 'new_LR_fits': 0, 'new_classifier_training': False,
        'bootstrap_draws': 2000, 'bootstrap_seed': BOOTSTRAP_SEED, 'augmentation_seed': AUGMENTATION_SEED,
        'augmentation_settings': AUGMENTATION_SETTINGS, 'min_M_gain': .002, 'max_clean_increase': .001,
        'gray_policy': 'lossless channel repetition; no resampling; original archive unchanged',
        'archive_sha256': original_sha, 'archive_bytes': ARCHIVE_BYTES, 'archive_md5': ARCHIVE_MD5,
        'first_candidate_scoring_on_CINIC': True, 'source_images_previously_inspected': True,
        'input_sha256': snapshot_sources(output, paths), 'auxiliary_training': provenance,
        'python': sys.version, 'engineering_recovery': 'separate source revisions allowed without model/pixel/statistical changes'}
    write_json(output / 'config.json', config)
    bindings = {logical_path(path): file_sha256(path) for path in [output / 'config.json', output / 'cutoffs.json',
                *(local_models / (name + '.joblib') for name in MODEL_METHODS)]}
    write_json(output / 'frozen-protocol.json', {'schema': 'round12-frozen-confirmation-v1', 'selection': SELECTION,
        'input_sha256': config['input_sha256'], 'local_assets_sha256': bindings,
        'freeze_time': datetime.now().astimezone().isoformat(), 'parent_protocol_sha256': file_sha256(SOURCE / 'frozen-protocol.json')})
    trajectory.add('prepared_and_frozen', config_sha256=file_sha256(output / 'config.json'),
                   protocol_sha256=file_sha256(output / 'frozen-protocol.json'), LR_fits=0, original_candidate_reused=True)
    return config


def check_sources(output):
    config, _ = source_bindings(output)
    frozen = read(output / 'frozen-protocol.json')
    if config['schema'] != 'independent-confirmation-round12-v1' or frozen['selection'] != SELECTION:
        raise ValueError('Unexpected candidate or confirmation contract.')
    return config


def seal_stage(output, stage):
    folder = output / stage
    receipt = folder / 'stage-receipt.json'
    if receipt.exists():
        raise FileExistsError('A stage receipt cannot be overwritten.')
    files = {p.relative_to(folder).as_posix(): file_sha256(p) for p in folder.rglob('*') if p.is_file()}
    write_json(receipt, {'schema': 'round12-stage-receipt-v1', 'stage': stage, 'files_sha256': files,
                         'config_sha256': file_sha256(output / 'config.json')})
    RunTrajectory(output).add('stage_completed_and_bound', stage=stage, receipt_sha256=file_sha256(receipt))


def verify_stage(output, stage):
    folder = output / stage
    receipt = folder / 'stage-receipt.json'
    recorded = read(receipt)
    if recorded.get('schema') != 'round12-stage-receipt-v1' or recorded.get('stage') != stage:
        raise ValueError('Unexpected completed-stage receipt schema or phase.')
    events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    anchors = [e for e in events if e['event'] == 'stage_completed_and_bound' and e['stage'] == stage]
    if len(anchors) != 1 or anchors[0]['receipt_sha256'] != file_sha256(receipt) or recorded['config_sha256'] != file_sha256(output / 'config.json'):
        raise ValueError('Completed-stage receipt changed or is unbound.')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p != receipt}
    if set(recorded['files_sha256']) != actual:
        raise ValueError('Completed-stage receipt does not cover its entire artifact set.')
    for name, expected in recorded['files_sha256'].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_sha256(path) != expected:
            raise ValueError('Completed-stage artifact bytes changed.')
    summary = read(folder / 'summary.json')
    if stage == 'confirm':
        expected = confirmation_gate(read(folder / 'metrics.json'), read(folder / 'comparisons.json'))
        if any(summary.get(key) != value for key, value in expected.items()):
            raise ValueError('Confirmation decision differs from its sealed metrics and intervals.')
    return summary


def ensure_next(output, phase):
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('A completed or failed run is immutable.')
    check_sources(output)
    if (output / phase).exists():
        raise FileExistsError('An opened stage cannot be repeated.')
    if phase == 'confirm':
        if not verify_stage(output, 'select')['ready_for_scoring']:
            raise ValueError('Image selection must be frozen before scoring.')
        verify_independent_audit(output, 'selection')
    if phase == 'benchmark':
        if not verify_stage(output, 'confirm')['pass']:
            raise ValueError('Quality failed; timing inputs must not be accessed.')
        verify_independent_audit(output, 'selection')
        verify_independent_audit(output, 'quality')


def authorize_timing_worker(output):
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('A finished or failed run cannot access timing inputs.')
    check_sources(output)
    if not (output / 'benchmark').is_dir() or (output / 'benchmark/stage-receipt.json').exists():
        raise ValueError('A timing worker requires an open, unsealed benchmark stage.')
    if not verify_stage(output, 'confirm')['pass']:
        raise ValueError('Quality failed; timing inputs must not be accessed.')
    verify_independent_audit(output, 'selection')
    verify_independent_audit(output, 'quality')


def stage_select(output):
    ensure_next(output, 'select')
    stage = output / 'select'
    stage.mkdir()
    trajectory = RunTrajectory(output)
    trajectory.add('official_source_selection_started', source_only=True)
    records, discarded = extract_test_images(ARCHIVE, stage / 'images')
    write_json(stage / 'all-origins.json', records)
    retained, excluded, summary = deduplicate(records, old_images(ROOT), progress=lambda phase, count:
        print(json.dumps({'selection': phase, 'images': count}), flush=True))
    if not retained or len({r['label'] for r in retained}) != 10:
        raise ValueError('Source filtering left an empty or incomplete class set.')
    write_json(stage / 'included.json', retained)
    write_json(stage / 'excluded.json', excluded)
    selection = {'archive_url': ARCHIVE_URL, 'archive_bytes': ARCHIVE_BYTES, 'archive_md5': ARCHIVE_MD5,
        'archive_sha256': digest(ARCHIVE), 'cifar_origins_removed': discarded,
        'augmentation_settings': AUGMENTATION_SETTINGS, 'augmentation_seed': AUGMENTATION_SEED,
        'per_class': {str(c): sum(r['label'] == c for r in retained) for c in range(10)}, **summary,
        'native_modes': {mode: sum(r['native_mode'] == mode for r in records) for mode in ('RGB', 'L')},
        'no_labels_revised': True, 'candidate_predictions_used_for_selection': False}
    write_json(stage / 'selection.json', selection)
    write_json(stage / 'summary.json', {'ready_for_scoring': True, 'originals': len(retained),
        'groups': summary['retained_groups'], 'candidate_scoring_started': False})
    trajectory.add('independent_selection_frozen', included_sha256=file_sha256(stage / 'included.json'),
                   excluded_sha256=file_sha256(stage / 'excluded.json'), originals=len(retained))
    seal_stage(output, 'select')
    return selection


def load_models(output):
    models = {name: joblib.load(output / 'models' / (name + '.joblib')) for name in MODEL_METHODS}
    for name, model in models.items():
        if validate_bundle(model) != name:
            raise ValueError('Fixed LR primary/replication contract changed.')
    return models


def stage_confirm(output):
    ensure_next(output, 'confirm')
    stage = output / 'confirm'
    stage.mkdir()
    trajectory = RunTrajectory(output)
    runtime, states, _, _ = context()
    models = load_models(output)
    records = read(output / 'select/included.json')
    n = len(records)
    ids, targets = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64), np.array([r['label'] for r in records], np.int64)
    trajectory.add('confirmation_candidate_scoring_started', originals=n, predictions_used_for_selection=False)
    pairs = []
    input_digest = {}
    for view in VIEWS:
        raw = {name: [] for name in ('final_logits', 'pooled', 'aux43_logits', 'aux44_logits')}
        per_batch = []
        for start in range(0, n, 128):
            pixels = []
            for record in records[start:start + 128]:
                with Image.open(record['path']) as image:
                    if image.mode != 'RGB' or image.size != (32, 32):
                        raise ValueError('Canonical source pixels changed after selection.')
                    rgb = np.asarray(image, np.uint8)
                if hashlib.sha256(rgb.tobytes()).hexdigest() != record['pixel_sha256']:
                    raise ValueError('Selected source pixels differ from the frozen selection.')
                pixels.append(rgb)
            pixels = np.stack(pixels)
            batch = pixels.transpose(0, 3, 1, 2).copy() if view == 'clean' else np.stack([
                apply_augmentation(rgb, make_augmentation_plan(int(i), AUGMENTATION_SEED)).numpy()
                for rgb, i in zip(pixels, ids[start:start + 128])])
            per_batch.append({'start': start, 'rows': len(batch), 'dtype': str(batch.dtype),
                              'input_sha256': hashlib.sha256(batch.tobytes()).hexdigest()})
            values = runtime.collect(batch)
            for key, value in values.items():
                raw[key].append(value)
            if start % 8192 == 0:
                print(json.dumps({'confirmation_view': view, 'completed': start, 'originals': n}), flush=True)
        pairs.append({key: np.concatenate(parts) for key, parts in raw.items()})
        input_digest[view] = per_batch
    data = {'ids': ids, 'targets': targets, 'groups': np.array([r['group_id'] for r in records], np.int64),
            **{key: np.stack([part[key] for part in pairs]) for key in pairs[0]}}
    values = [features(p['final_logits'], p['pooled'], p['aux43_logits'], p['aux44_logits']) for p in pairs]
    data.update({f'x_{name}': np.stack([part[name] for part in values]) for name in MODEL_METHODS})
    data['errors'] = (data['final_logits'].argmax(2) != targets[None, :]).astype(np.uint8)
    data['formal_rm'] = np.stack([1 - predict_reliability(runtime.rm_bundle, part['R0'])['RM-Clean'] for part in values])
    data['MSP'], data['Margin'], data['Entropy'] = 1 - data['x_R0'][:, :, 0], -data['x_R0'][:, :, 2], data['x_R0'][:, :, 1]
    verify_frozen(runtime, states)
    np.savez_compressed(stage / 'input.npz', **data)
    write_json(stage / 'paired-input-digests.json', input_digest)
    scores = {name: predict_score(model, data[f'x_{name}'].reshape(-1, data[f'x_{name}'].shape[-1])).reshape(2, -1)
              for name, model in models.items()}
    scores.update({name: data[name] for name in ('formal_rm', 'MSP', 'Margin', 'Entropy')})
    cutoffs = read(output / 'cutoffs.json')
    metrics = fixed_metrics(data, scores, cutoffs)
    bootstrap = paired_bootstrap(ids, targets, data['errors'], scores, groups=data['groups'], draws=2000, seed=BOOTSTRAP_SEED)
    differences = comparisons(metrics, bootstrap)
    result = confirmation_gate(metrics, differences)
    result.update(originals=n, groups=len(np.unique(data['groups'])), bootstrap_draws=2000,
                  bootstrap_seed=BOOTSTRAP_SEED, new_LR_fits=0, classification_seed=42)
    np.savez_compressed(stage / 'bootstrap.npz', **bootstrap)
    accepted = {name: np.stack([ranked_acceptance(ids, score[j]) for j in range(2)]) for name, score in scores.items()}
    np.savez_compressed(stage / 'predictions.npz', ids=ids, targets=targets, errors=data['errors'], **scores,
        **{name + '_accepted': mask for name, mask in accepted.items()},
        **{name + '_fixed': score <= cutoffs[name] for name, score in scores.items()})
    write_json(stage / 'metrics.json', metrics)
    write_json(stage / 'comparisons.json', differences)
    write_json(stage / 'decomposition.json', {name + ' minus ' + ref: decomposition(ids, data['errors'], scores, ref, name)
                                              for name in ('R1-43', 'R1-44') for ref in ('R0', 'formal_rm')})
    write_json(stage / 'summary.json', result)
    trajectory.add('independent_confirmation_completed', originals=n, pass_quality=result['pass'], LR_fits=0)
    seal_stage(output, 'confirm')
    print(json.dumps({'quality': result, 'M': {name: point['M'] for name, point in metrics.items()}}, ensure_ascii=False), flush=True)
    return result


def finish(output, stop):
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('Completed or failed confirmation directories cannot be overwritten.')
    events = trajectory_events(output)
    if events[-1]['event'] in ('completed', 'failed'):
        raise FileExistsError('A terminal trajectory cannot receive another completion event.')
    check_sources(output)
    quality = verify_stage(output, 'confirm')
    if stop == 'independent_quality_screen_failed':
        if quality['pass'] or (output / 'benchmark').exists():
            raise ValueError('A quality-failure stop requires failed quality and no timing stage.')
    elif stop in ('quality_confirmed_cost_reported', 'quality_confirmed_cost_not_measured'):
        if not quality['pass']:
            raise ValueError('Quality confirmation requires the sealed passing gate.')
        verify_independent_audit(output, 'quality')
        if stop == 'quality_confirmed_cost_reported':
            cost = verify_stage(output, 'benchmark')
            if not cost['measured'] or cost['paired_calls'] != 125280:
                raise ValueError('The complete planned timing stage was not measured.')
            verify_independent_audit(output, 'cost')
        elif (output / 'benchmark').exists():
            raise ValueError('A no-cost completion cannot contain a partial benchmark stage.')
    else:
        raise ValueError('Unknown confirmation completion status.')
    trajectory = RunTrajectory(output)
    trajectory.add('completed', stop_stage=stop)
    manifest = {p.relative_to(output).as_posix(): file_sha256(p) for p in output.rglob('*')
                if p.is_file() and p not in (output / 'manifest.json', output / 'summary.json')}
    write_json(output / 'manifest.json', manifest)
    result = {'kind': 'independent-confirmation-round12-v1', 'status': 'complete', 'stop_stage': stop,
        'new_LR_fits': 0, 'classifier_training': False, 'demo_changed': False, 'course_package_changed': False,
        'selection': SELECTION, 'independent_candidate_scoring_performed': (output / 'confirm/summary.json').exists(),
        'quality_pass': read(output / 'confirm/summary.json')['pass'] if (output / 'confirm/summary.json').exists() else None,
        'benchmark_performed': (output / 'benchmark/summary.json').exists(), 'manifest_sha256': file_sha256(output / 'manifest.json'),
        'trajectory_events': trajectory.sequence, 'seconds': time.perf_counter() - trajectory.start,
        'report': 'docs/experiments/round12/results.md'}
    write_json(output / 'summary.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'select', 'confirm', 'benchmark', 'finish'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('Completed or failed directories are immutable.')
    try:
        with threadpool_limits(1):
            torch.set_num_threads(1)
            if args.phase == 'prepare':
                prepare(output)
            elif args.phase == 'select':
                stage_select(output)
            elif args.phase == 'confirm':
                result = stage_confirm(output)
                if not result['pass']:
                    finish(output, 'independent_quality_screen_failed')
            elif args.phase == 'benchmark':
                ensure_next(output, 'benchmark')
                from scripts.benchmark_independent_confirmation_round12 import benchmark
                benchmark(output)
            else:
                passed = verify_stage(output, 'confirm')['pass']
                stop = ('independent_quality_screen_failed' if not passed else
                        'quality_confirmed_cost_reported' if (output / 'benchmark/stage-receipt.json').exists()
                        else 'quality_confirmed_cost_not_measured')
                finish(output, stop)
    except Exception as error:
        if output.exists() and not (output / 'summary.json').exists():
            RunTrajectory(output).add('failed', phase=args.phase, error_type=type(error).__name__, error=str(error))
            write_json(output / 'failure.json', {'phase': args.phase, 'error_type': type(error).__name__, 'error': str(error),
                'partial_artifacts_preserved': True, 'candidate_predictions_saved': (output / 'confirm/input.npz').exists()})
        raise


if __name__ == '__main__':
    main()
