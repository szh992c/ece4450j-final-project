"""Prepare -> fit -> policy -> check -> confirm -> benchmark, stopping on failure."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time

import joblib
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import torch

from src.asset_paths import AssetResolver, logical_path
from src.cross_layer_reliability import VIEWS, pair_metrics, paired_bootstrap, cutoff_at_90
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, verify_run
from src.final_protocol import load_protocol, verify_assets
from src.independent_model_reliability import (METHODS, LR_SETTINGS, MIN_GAIN, MAX_CLEAN_INCREASE,
    feature_names, features, fit_lr, fit_screens, predict_score, select_policy, evaluation_gate,
    decomposition, ranked_acceptance)
from src.independent_model_runtime import IndependentModelRuntime
from src.models import build_classifier
from src.reliability_model import predict_reliability
from scripts.train_confidnet import configure_torch


ROOT = Path(__file__).absolute().parents[1]
ROUND8 = ROOT / 'outputs/early-exit-round8-20261116-111742-084042'
ROUND10 = ROOT / 'outputs/cross-layer-round10-20261119-003000'
DEVELOPMENT = ROOT / 'outputs/early-exit-round7-development-20261116-005608-600403'
ENSEMBLE = ROOT / 'outputs/b3-ensemble-20261117-161741'
PLAN = ROOT / 'docs/experiments/round11/plan.md'
CORE_FILES = [Path(__file__).absolute(), ROOT / 'src/independent_model_reliability.py',
              ROOT / 'src/independent_model_runtime.py', ROOT / 'src/asset_paths.py',
              ROOT / 'src/cross_layer_reliability.py', ROOT / 'src/early_error.py',
              ROOT / 'src/reliability_features.py', ROOT / 'src/reliability_model.py',
              ROOT / 'src/models.py', ROOT / 'src/final_protocol.py', ROOT / 'src/experiment_utils.py',
              ROOT / 'src/evaluate_baselines.py', ROOT / 'src/cinic_confirmation.py',
              ROOT / 'src/augmentation.py', ROOT / 'scripts/train_confidnet.py',
              ROOT / 'scripts/confirm_independent_model_round11.py',
              ROOT / 'scripts/benchmark_independent_model_round11.py',
              ROOT / 'docs/experiments/path-map.json', PLAN, ROOT / 'requirements.txt']


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


class RunTrajectory(Trajectory):
    def __init__(self, output):
        super().__init__(output)
        if self.path.exists():
            events = [json.loads(s) for s in self.path.read_text(encoding='utf-8').splitlines()]
            if events:
                self.sequence = events[-1]['sequence']
                # CLI stages can be separate processes. Preserve actual wall time
                # since the original preparation across those process boundaries.
                first = datetime.fromisoformat(events[0]['timestamp'])
                elapsed = (datetime.now().astimezone() - first).total_seconds()
                self.start -= max(elapsed, events[-1]['elapsed_seconds'])


def source_snapshot(output, sources):
    result = {}
    for source in sorted(set(Path(s).absolute() for s in sources)):
        result[str(source)] = file_sha256(source)
        if source.suffix in ('.py', '.md', '.ps1'):
            snapshot = output / 'source' / logical_path(source)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, snapshot)
    return result


def check_sources(output):
    resolver = AssetResolver()
    config = read(output / 'config.json')
    if config['schema'] != 'independent-model-round11-v1':
        raise ValueError('Expected the fixed round-eleven configuration.')
    revisions_path = output / 'source-revisions.json'
    revisions = read(revisions_path) if revisions_path.exists() else None
    revised = revisions.get('files', {}) if revisions else {}
    if revisions:
        if revisions['original_config_sha256'] != file_sha256(output / 'config.json') or revisions['fitted_models_changed']:
            raise ValueError('Execution source revision does not preserve the original configuration.')
        for name, record in revised.items():
            if name not in config['input_sha256'] or Path(name).suffix not in ('.py', '.md'):
                raise ValueError('A source revision cannot replace frozen model/data assets.')
            resolver.resolve(name, record['current_sha256'])
            if file_sha256(output / record['snapshot']) != record['current_sha256']:
                raise ValueError('Execution source revision snapshot changed.')
    for path, expected in config['input_sha256'].items():
        if path in revised:
            snapshot = output / 'source' / logical_path(path)
            if file_sha256(snapshot) != expected:
                raise ValueError('Original executed source snapshot changed.')
        else:
            resolver.resolve(path, expected)
    return config


def seal_stage(output, phase):
    stage = output / phase
    receipt = stage / 'stage-receipt.json'
    if receipt.exists():
        raise FileExistsError('A completed stage checksum receipt cannot be overwritten.')
    bindings = {p.relative_to(stage).as_posix(): file_sha256(p)
                for p in stage.rglob('*') if p.is_file() and p != receipt}
    value = {'schema': 'round11-stage-receipt-v1', 'phase': phase, 'files_sha256': bindings,
             'original_config_sha256': file_sha256(output / 'config.json'),
             'completed_at': datetime.now().astimezone().isoformat(), 'source_revision_applied': (output / 'source-revisions.json').exists()}
    write_json(receipt, value)
    RunTrajectory(output).add('stage_completed_and_bound', phase=phase, receipt_sha256=file_sha256(receipt),
                              summary_sha256=bindings['summary.json'])
    return value


def verify_stage(output, phase):
    stage = output / phase
    receipt = stage / 'stage-receipt.json'
    value = read(receipt)
    events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    anchors = [event for event in events if event['event'] == 'stage_completed_and_bound' and event['phase'] == phase]
    if (len(anchors) != 1 or anchors[0]['receipt_sha256'] != file_sha256(receipt)
            or value['original_config_sha256'] != file_sha256(output / 'config.json') or value['phase'] != phase):
        raise ValueError('Completed stage receipt is absent, changed or unbound to execution.')
    for name, expected in value['files_sha256'].items():
        path = (stage / name).resolve()
        if not path.is_relative_to(stage.resolve()) or file_sha256(path) != expected:
            raise ValueError('Preceding stage evidence changed before further data access.')
    if value['files_sha256']['summary.json'] != anchors[0]['summary_sha256']:
        raise ValueError('Stage decision is detached from its completed evidence.')
    summary = read(stage / 'summary.json')
    if phase == 'fit':
        folds = [read(stage / f'fold-{i}/metrics.json') for i in range(5)]
        expected = fit_screens(folds)
        if any(summary[key] != expected[key] for key in expected):
            raise ValueError('Fit gate differs from its complete five-fold metrics.')
    elif phase == 'policy':
        expected = select_policy(read(stage / 'metrics.json'), read(output / 'fit/summary.json')['families'])
        if any(summary[key] != expected[key] for key in expected):
            raise ValueError('Policy selection differs from its frozen comparator metrics.')
    elif phase in ('check', 'confirmation'):
        expected = evaluation_gate(read(stage / 'metrics.json'), read(output / 'policy/summary.json'),
                                   read(stage / 'comparisons.json'), independent=phase == 'confirmation')
        if any(summary[key] != expected[key] for key in expected):
            raise ValueError('Holdout gate differs from its completed scores/intervals.')
    return summary


def access_history(output):
    events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    phases = sorted({event['partition'] for event in events if event['event'] == 'authorized_partition_auxiliary_logits'})
    confirmation = (output / 'confirmation').exists()
    benchmark = (output / 'benchmark').exists()
    return {'retained_original_partitions': phases, 'confirmation_stage_opened': confirmation,
            'independent_selection_recorded': any(e['event'] == 'independent_selection_frozen' for e in events),
            'benchmark_stage_opened': benchmark, 'later_data_accessed': None,
            'access_history_source': 'recorded execution events and stage directories; null means no blanket claim'}


def assert_auxiliary_training(saved, seed, split):
    config = saved['config']
    if (saved['epoch'] != {43: 179, 44: 182}[seed] or config['seed'] != seed or
            config['split_seed'] != 42 or config['train_samples'] != 40000 or
            config['validation_samples'] != 4000 or config['test_data_used'] is not False
            or config['normalization'] != {'mean': [.5] * 3, 'std': [.5] * 3}):
        raise ValueError('Auxiliary checkpoint differs from the approved seed, epoch or training contract.')
    indices = split['indices']
    train = np.asarray(indices['classifier_train'])
    reliability = np.asarray(indices['reliability_train'])
    if (len(train) != 40000 or len(reliability) != 6000 or
            np.intersect1d(train, reliability).size or config['split_sha256'] != file_sha256(ROOT / 'data/splits/cifar10-seed42.json')):
        raise ValueError('Auxiliary training overlaps Reliability originals or has an unbound split.')
    resolver = AssetResolver()
    for path, expected in config['source_sha256'].items():
        resolver.resolve(path, expected, source_snapshot=True)
    return {'seed': seed, 'selected_epoch': saved['epoch'], 'classifier_train_originals': len(train),
            'reliability_originals': len(reliability), 'training_reliability_overlap': 0,
            'split_manifest_sha256': config['split_sha256'], 'training_source_contract_verified': True}


def context():
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError('The preserved CUDA batch protocol requires the existing CUDA environment.')
    protocol_path = ROOT / 'outputs/final-protocol-v1.json'
    protocol = load_protocol(protocol_path)
    verify_assets(protocol)
    main = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=True)
    if main['epoch'] != 194 or main['config']['seed'] != 42:
        raise ValueError('The final answer must come from the fixed seed42 / epoch194 classifier.')
    backbone = build_classifier().to('cuda').eval().requires_grad_(False)
    backbone.load_state_dict(main['model_state_dict'], strict=True)
    sources = [protocol_path, Path(protocol['checkpoint']), Path(protocol['model_run']) / 'models.joblib',
               ROOT / 'data/splits/cifar10-seed42.json']
    split = read(ROOT / 'data/splits/cifar10-seed42.json')
    auxiliaries, states, provenance = {}, {42: main}, {}
    for seed in (43, 44):
        run = ENSEMBLE / f'member-{seed}'
        summary = verify_run(run)
        path = run / 'best.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        provenance[str(seed)] = assert_auxiliary_training(state, seed, split)
        if summary['best_epoch'] != state['epoch'] or read(run / 'config.json') != state['config']:
            raise ValueError('Auxiliary run summary and checkpoint differ.')
        auxiliary = build_classifier().to('cuda').eval().requires_grad_(False)
        auxiliary.load_state_dict(state['model_state_dict'], strict=True)
        auxiliaries[seed], states[seed] = auxiliary, state
        sources += [path, run / 'manifest.json', run / 'summary.json', run / 'config.json']
    runtime = IndependentModelRuntime(backbone, auxiliaries, joblib.load(Path(protocol['model_run']) / 'models.joblib'))
    return runtime, states, sources, provenance


def verify_frozen(runtime, states):
    for seed, model in {42: runtime.backbone, **runtime.auxiliaries}.items():
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Classifiers must remain frozen and in eval mode, including BN.')
        for key, value in model.state_dict().items():
            if not torch.equal(value.cpu(), states[seed]['model_state_dict'][key]):
                raise ValueError(f'Classifier/BN changed: seed{seed}/{key}')


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = RunTrajectory(output)
    verify_run(ROUND8)
    verify_run(ROUND10)
    runtime, states, sources, provenance = context()
    verify_frozen(runtime, states)
    del runtime, states
    sources += [*CORE_FILES, ROUND10 / 'fit/input.npz', ROUND10 / 'manifest.json', ROUND10 / 'summary.json',
                DEVELOPMENT / 'split-ids.npz', ROUND8 / 'reliability-inputs.npz', ROUND8 / 'manifest.json',
                ROUND8 / 'summary.json', ROUND8 / 'dev-inputs.npz', ROUND8 / 'historical-inputs.npz',
                *(ROUND8 / f'quality/reliability-{view}-diagnostic.npz' for view in VIEWS),
                *(ROUND10 / f'fit/fold-{fold}/split.json' for fold in range(5))]
    split = arrays(DEVELOPMENT / 'split-ids.npz')
    if ({k: len(v) for k, v in split.items()} != {'fit': 3000, 'policy': 1500, 'check': 1500}
            or len(np.unique(np.concatenate(list(split.values())))) != 6000):
        raise ValueError('The approved original-image split changed.')
    np.savez_compressed(output / 'split-ids.npz', **split)
    write_json(output / 'config.json', {'schema': 'independent-model-round11-v1',
        'approved_plan': logical_path(PLAN), 'input_sha256': source_snapshot(output, sources),
        'methods': METHODS, 'feature_names': {m: feature_names(m) for m in METHODS}, 'lr': LR_SETTINGS,
        'primary_classifier': {'seed': 42, 'epoch': 194}, 'auxiliary_training': provenance,
        'outer_seed': 20261140, 'tie_rule': 'round10-v1:original_id SHA-256', 'per_view_weight': .5,
        'budget': {'outer_LR_fits': 20, 'full_Fit_refits': 4, 'classifier_training': 0},
        'bootstrap_draws': 2000, 'bootstrap_seed': 20261153, 'confirmation_augmentation_seed': 20261155,
        'min_M_gain': MIN_GAIN, 'max_clean_increase': MAX_CLEAN_INCREASE,
        'old_data_independent': False, 'formal_rm_training_overlap': ['fit', 'policy', 'check'],
        'new_classifier_training': False, 'reliability_labels': 'seed42_prediction != true_label',
        'python': sys.version, 'created_at': datetime.now().astimezone().isoformat()})
    trajectory.add('prepared', originals={key: len(v) for key, v in split.items()},
                   auxiliary_training_reliability_overlap=0, backbone_training=False)


def collect_partition(output, partition):
    """Keep the original 6000-row order/128-row containers, retain authorized rows only."""
    if partition not in ('fit', 'policy', 'check'):
        raise ValueError('Unknown original-image stage.')
    runtime, states, _, _ = context()
    inputs = arrays(ROUND8 / 'reliability-inputs.npz')
    ids = arrays(output / 'split-ids.npz')[partition]
    lookup = {int(i): row for row, i in enumerate(inputs['ids'])}
    selected = np.array([lookup[int(i)] for i in ids])
    mask = np.zeros(len(inputs['ids']), bool)
    mask[selected] = True
    reorder = np.searchsorted(np.flatnonzero(mask), selected)
    result = {'ids': ids, 'targets': inputs['targets'][selected]}
    aux, raw = [], []
    trajectory = RunTrajectory(output)
    for view in VIEWS:
        pieces = {f'aux{seed}_logits': [] for seed in (43, 44)}
        for start in range(0, len(inputs['ids']), 128):
            values = runtime.collect(inputs[view][start:start + 128], include_main=False)
            for key, value in values.items():
                pieces[key].append(value[mask[start:start + 128]])
        aux.append({key: np.concatenate(values)[reorder] for key, values in pieces.items()})
        old = arrays(ROUND8 / f'quality/reliability-{view}-diagnostic.npz')
        np.testing.assert_array_equal(old['ids'], inputs['ids'])
        np.testing.assert_array_equal(old['targets'][selected], result['targets'])
        raw.append({key: old[key][selected] for key in ('final_logits', 'pooled')})
        trajectory.add('authorized_partition_auxiliary_logits', partition=partition, view=view,
                       originals_retained=len(ids), original_container_rows=6000, batch_rows=128,
                       auxiliary_forward_rows=12000, main_forward_rows=0,
                       unretained_outputs_discarded=True, labels_used_for_training=partition == 'fit')
    result.update({key: np.stack([r[key] for r in raw]) for key in raw[0]})
    result.update({key: np.stack([r[key] for r in aux]) for key in aux[0]})
    x = [features(r['final_logits'], r['pooled'], a['aux43_logits'], a['aux44_logits']) for r, a in zip(raw, aux)]
    result.update({f'x_{m}': np.stack([v[m] for v in x]) for m in METHODS})
    result['errors'] = (result['final_logits'].argmax(2) != result['targets'][None, :]).astype(np.uint8)
    result['formal_rm'] = np.stack([1 - predict_reliability(runtime.rm_bundle, v['R0'])['RM-Clean'] for v in x])
    result['MSP'], result['Margin'], result['Entropy'] = 1 - result['x_R0'][:, :, 0], -result['x_R0'][:, :, 2], result['x_R0'][:, :, 1]
    if partition == 'fit':
        old = arrays(ROUND10 / 'fit/input.npz')
        for key in ('ids', 'targets', 'final_logits', 'pooled', 'errors', 'formal_rm', 'MSP', 'Margin', 'Entropy'):
            np.testing.assert_array_equal(result[key], old[key])
        np.testing.assert_array_equal(result['x_R0'], old['x'][:, :, :4])
    verify_frozen(runtime, states)
    write_json(output / f'{partition}-equivalence.json', {'main_cache_reused': True,
        'main_prediction_and_error_labels_unchanged': True, 'main_features_max_abs_difference': 0.,
        'all_three_classifier_and_BN_states_unchanged': True, 'authorized_originals': len(ids),
        'no_next_stage_scores_retained': True})
    return result


def ensure_next(output, phase):
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('Completed or failed runs are immutable; use a new output directory.')
    check_sources(output)
    if (output / phase).exists():
        raise FileExistsError('An opened stage is immutable and cannot be repeated.')
    if phase == 'policy' and not verify_stage(output, 'fit')['continue_policy']:
        raise ValueError('Policy cannot be accessed after Fit failed.')
    if phase == 'check' and not verify_stage(output, 'policy')['continue_check']:
        raise ValueError('Check cannot be accessed after Policy failed.')
    if phase == 'confirmation' and not verify_stage(output, 'check')['pass']:
        raise ValueError('CINIC cannot be downloaded or accessed before Check passes.')
    if phase == 'benchmark' and not verify_stage(output, 'confirmation')['pass']:
        raise ValueError('Timing pools cannot be accessed before independent confirmation passes.')


def save_decisions(stage, data, scores, *, fold=None, cutoffs=None):
    accepted = {name: np.stack([ranked_acceptance(data['ids'], s[j]) for j in range(2)]) for name, s in scores.items()}
    np.savez_compressed(stage / 'predictions.npz', ids=data['ids'], targets=data['targets'], errors=data['errors'],
                        **scores, **{name + '_accepted': value for name, value in accepted.items()},
                        **({name + '_fixed': s <= cutoffs[name] for name, s in scores.items()} if cutoffs else {}))
    write_json(stage / 'decomposition.json', {m + ' minus ' + ref: decomposition(data['ids'], data['errors'], scores, ref, m)
               for m in METHODS[1:] if m in scores for ref in ('R0', 'formal_rm')})
    selections = {}
    for j, view in enumerate(VIEWS):
        e = data['errors'][j].astype(bool)
        high = data['x_R0'][j, :, 0] >= .99
        main_prediction = data['final_logits'][j].argmax(1)
        common = e & (data['aux43_logits'][j].argmax(1) != data['targets']) & (data['aux44_logits'][j].argmax(1) != data['targets'])
        unanimous = common & (data['aux43_logits'][j].argmax(1) == main_prediction) & (data['aux44_logits'][j].argmax(1) == main_prediction)
        selections[view] = {'high_confidence_errors': data['ids'][e & high].tolist(),
                            'all_three_wrong': data['ids'][common].tolist(), 'unanimous_same_wrong': data['ids'][unanimous].tolist(),
                            'high_confidence_error_aux43_disagrees': data['ids'][e & high & (data['aux43_logits'][j].argmax(1) != main_prediction)].tolist(),
                            'high_confidence_error_aux44_disagrees': data['ids'][e & high & (data['aux44_logits'][j].argmax(1) != main_prediction)].tolist(),
                            'false_rejected_correct': {m: data['ids'][~e & ~a[j]].tolist() for m, a in accepted.items()}}
    write_json(stage / 'explanatory-sets.json', {'selection_only_no_tuning': True, 'fold': fold, 'views': selections})


def stage_fit(output):
    ensure_next(output, 'fit')
    stage = output / 'fit'
    stage.mkdir(exist_ok=False)
    data = collect_partition(output, 'fit')
    torch.set_num_threads(1)
    np.savez_compressed(stage / 'input.npz', **data)
    strata = data['targets'] * 2 + (1 - data['errors'][0])
    folds, scores_oof = [], {m: np.empty((2, 3000), np.float64) for m in METHODS}
    fold_ids = np.full(3000, -1, np.int64)
    for fold, (train, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=20261140).split(data['ids'], strata)):
        folder = stage / f'fold-{fold}'
        folder.mkdir()
        saved_split = read(ROUND10 / f'fit/fold-{fold}/split.json')
        np.testing.assert_array_equal(data['ids'][train], saved_split['train_ids'])
        np.testing.assert_array_equal(data['ids'][held], saved_split['held_ids'])
        write_json(folder / 'split.json', saved_split)
        scores, metrics, train_metrics = {}, {}, {}
        for method in METHODS:
            RunTrajectory(output).add('LR_fit_started', scope='outer', fold=fold, method=method,
                                      training_originals=len(train), fit_number=fold * 4 + METHODS.index(method) + 1)
            model = fit_lr(data[f'x_{method}'][:, train], data['errors'][:, train], data['ids'][train], method)
            joblib.dump(model, folder / (method + '.joblib'))
            score = predict_score(model, data[f'x_{method}'][:, held].reshape(-1, len(feature_names(method)))).reshape(2, -1)
            scores[method] = score
            scores_oof[method][:, held] = score
            metrics[method] = pair_metrics(data['ids'][held], data['errors'][:, held], score, probabilities=expit(score))
            training_score = predict_score(model, data[f'x_{method}'][:, train].reshape(-1, len(feature_names(method)))).reshape(2, -1)
            train_metrics[method] = pair_metrics(data['ids'][train], data['errors'][:, train], training_score, probabilities=expit(training_score))
            np.savez_compressed(folder / (method + '-training-scores.npz'), ids=data['ids'][train], scores=training_score)
        for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
            scores[name] = data[name][:, held]
            metrics[name] = pair_metrics(data['ids'][held], data['errors'][:, held], scores[name])
        part = {key: (value[:, held] if value.ndim > 1 and value.shape[:2] == (2, 3000) else
                      value[held] if value.shape[:1] == (3000,) else value) for key, value in data.items()}
        save_decisions(folder, part, scores, fold=fold)
        write_json(folder / 'metrics.json', metrics)
        write_json(folder / 'train-metrics.json', train_metrics)
        fold_ids[held] = fold
        folds.append(metrics)
        RunTrajectory(output).add('outer_fold_completed', fold=fold, methods=METHODS)
        print(json.dumps({'fold': fold, 'M': {m: metrics[m]['M'] for m in METHODS}}), flush=True)
    result = fit_screens(folds)
    result.update(folds=5, outer_LR_fits=20, full_Fit_refits=0,
                  independent_confirmation=False, no_hyperparameter_search=True)
    np.savez_compressed(stage / 'oof-predictions.npz', ids=data['ids'], fold=fold_ids, errors=data['errors'], **scores_oof)
    write_json(stage / 'summary.json', result)
    seal_stage(output, 'fit')
    return result


def stage_policy(output):
    ensure_next(output, 'policy')
    stage = output / 'policy'
    stage.mkdir(exist_ok=False)
    fit = arrays(output / 'fit/input.npz')
    families = read(output / 'fit/summary.json')['families']
    methods = ['R0'] + (['R1-43', 'R1-44'] if families['R1'] else []) + (['R2'] if families['R2'] else [])
    data = collect_partition(output, 'policy')
    torch.set_num_threads(1)
    np.savez_compressed(stage / 'input.npz', **data)
    (stage / 'models').mkdir()
    scores, metrics, cutoffs = {}, {}, {}
    for number, method in enumerate(methods):
        RunTrajectory(output).add('LR_fit_started', scope='full_Fit', method=method,
                                  training_originals=3000, fit_number=number + 1)
        model = fit_lr(fit[f'x_{method}'], fit['errors'], fit['ids'], method)
        joblib.dump(model, stage / 'models' / (method + '.joblib'))
        scores[method] = predict_score(model, data[f'x_{method}'].reshape(-1, len(feature_names(method)))).reshape(2, -1)
    for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
        scores[name] = data[name]
    for name, score in scores.items():
        cutoffs[name] = cutoff_at_90(score[0])
        metrics[name] = pair_metrics(data['ids'], data['errors'], score, cutoff=cutoffs[name],
                                     probabilities=expit(score) if name in methods else None)
    selection = select_policy(metrics, families)
    result = {**selection, 'full_Fit_refits': len(methods), 'families_from_fit': families,
              'selection_source': 'Policy_once', 'threshold_calibration': 'clean_Policy_only'}
    write_json(stage / 'metrics.json', metrics)
    write_json(stage / 'cutoffs.json', cutoffs)
    save_decisions(stage, data, scores, cutoffs=cutoffs)
    write_json(stage / 'summary.json', result)
    if result['continue_check']:
        paths = [*CORE_FILES, output / 'config.json', output / 'split-ids.npz',
                 stage / 'summary.json', stage / 'cutoffs.json', stage / 'metrics.json',
                 *sorted((stage / 'models').glob('*.joblib'))]
        write_json(output / 'frozen-protocol.json', {'schema': 'round11-frozen-policy-v1', 'selection': selection,
            'files_sha256': {str(p.absolute()): file_sha256(p) for p in paths},
            'bootstrap_seed': 20261153, 'augmentation_seed': 20261155, 'bootstrap_draws': 2000,
            'freeze_time': datetime.now().astimezone().isoformat(), 'demo_changed': False})
    seal_stage(output, 'policy')
    return result


def frozen_models(output):
    check_sources(output)
    selection = read(output / 'policy/summary.json')
    if not selection['continue_check']:
        raise ValueError('No eligible frozen Policy candidate.')
    frozen = read(output / 'frozen-protocol.json')
    resolver = AssetResolver()
    revised = read(output / 'source-revisions.json')['files'] if (output / 'source-revisions.json').exists() else {}
    for path, expected in frozen['files_sha256'].items():
        if path in revised:
            original = output / 'source' / logical_path(path)
            if file_sha256(original) != expected:
                raise ValueError('Original frozen policy source binding changed.')
            resolver.resolve(path, revised[path]['current_sha256'])
        else:
            resolver.resolve(path, expected)
    if any(selection.get(key) != frozen['selection'].get(key) for key in frozen['selection']):
        raise ValueError('Single Policy selection and frozen protocol differ.')
    names = ['R0', selection['primary']] + ([selection['replication']] if selection.get('replication') else [])
    return frozen, {name: joblib.load(output / 'policy/models' / (name + '.joblib')) for name in names}


def evaluate_frozen(output, data, stage, *, independent=False, groups=None):
    frozen, models = frozen_models(output)
    cutoffs = read(output / 'policy/cutoffs.json')
    scores, metrics = {}, {}
    for name, model in models.items():
        scores[name] = predict_score(model, data[f'x_{name}'].reshape(-1, len(feature_names(name)))).reshape(2, -1)
    for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
        scores[name] = data[name]
    for name, values in scores.items():
        metrics[name] = pair_metrics(data['ids'], data['errors'], values, cutoff=cutoffs[name],
                                     probabilities=expit(values) if name in models else None)
    boot = paired_bootstrap(data['ids'], data['targets'], data['errors'], scores, groups=groups,
                            draws=2000, seed=20261153)
    np.savez_compressed(stage / 'bootstrap.npz', **boot)
    comparisons = {}
    for name in models:
        if name == 'R0':
            continue
        for reference in ('R0', 'formal_rm'):
            difference = boot[name] - boot[reference]
            comparisons[name + ' minus ' + reference] = {
                'point': {**{v: metrics[name][v]['at_90']['risk'] - metrics[reference][v]['at_90']['risk'] for v in VIEWS},
                          'M': metrics[name]['M'] - metrics[reference]['M']},
                'intervals': {key: np.quantile(difference[:, j], [.025, .975]).tolist()
                              for j, key in enumerate(('clean', 'augmented', 'M'))}}
    save_decisions(stage, data, scores, cutoffs=cutoffs)
    write_json(stage / 'metrics.json', metrics)
    write_json(stage / 'comparisons.json', comparisons)
    result = evaluation_gate(metrics, frozen['selection'], comparisons, independent=independent)
    result.update(originals=len(data['ids']), bootstrap_draws=2000, bootstrap_seed=20261153)
    write_json(stage / 'summary.json', result)
    seal_stage(output, stage.name)
    return result


def stage_check(output):
    ensure_next(output, 'check')
    frozen_models(output)
    stage = output / 'check'
    stage.mkdir(exist_ok=False)
    data = collect_partition(output, 'check')
    np.savez_compressed(stage / 'input.npz', **data)
    return evaluate_frozen(output, data, stage)


def stage_confirm(output):
    ensure_next(output, 'confirmation')
    frozen_models(output)
    from scripts.confirm_independent_model_round11 import confirm
    return confirm(output)


def stage_benchmark(output):
    ensure_next(output, 'benchmark')
    frozen_models(output)
    from scripts.benchmark_independent_model_round11 import benchmark
    return benchmark(output)


def finish(output, stop, stages):
    trajectory = RunTrajectory(output)
    trajectory.add('completed', stop_stage=stop)
    manifest = {p.relative_to(output).as_posix(): file_sha256(p) for p in output.rglob('*')
                if p.is_file() and p not in (output / 'manifest.json', output / 'summary.json')}
    write_json(output / 'manifest.json', manifest)
    summary = {'kind': 'independent-model-round11-v1', 'status': 'complete', 'stop_stage': stop,
               'stages': stages, 'classifier_changed': False, 'demo_changed': False,
               'independent_confirmation_performed': 'confirmation' in stages,
               'manifest_sha256': file_sha256(output / 'manifest.json'),
               'trajectory_events': trajectory.sequence, 'seconds': time.perf_counter() - trajectory.start,
               'report': 'docs/experiments/round11/results.md'}
    write_json(output / 'summary.json', summary)
    print(json.dumps({'output': str(output), 'stop_stage': stop, 'stages': stages}, ensure_ascii=False), flush=True)
    return summary


def complete_failure(output, *, independent_audit=None):
    """Seal a stopped run once, without rewriting its original failure/trajectory."""
    if (output / 'summary.json').exists() or (output / 'manifest.json').exists():
        raise FileExistsError('A failed-run completion cannot overwrite a completed directory.')
    failure = read(output / 'failure.json')
    phases = ('fit', 'policy', 'check', 'confirmation', 'benchmark')
    stages = {phase: read(output / phase / 'summary.json') for phase in phases if (output / phase / 'summary.json').exists()}
    stop = 'confirmation_input_contract_failed' if failure['phase'] == 'confirm' else failure['phase'] + '_execution_failed'
    stages['confirmation' if failure['phase'] == 'confirm' else failure['phase']] = {
        'pass': False, 'completed': False, 'failure_type': failure['error_type'], 'error': failure['error']}
    events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()]
    manifest = {p.relative_to(output).as_posix(): file_sha256(p) for p in output.rglob('*') if p.is_file()}
    write_json(output / 'manifest.json', manifest)
    summary = {'kind': 'independent-model-round11-v1', 'status': 'complete', 'stop_stage': stop,
        'stages': stages, 'classifier_changed': False, 'demo_changed': False,
        'independent_confirmation_performed': False, 'independent_confirmation_attempted': (output / 'confirmation').exists(),
        'independent_quality_conclusion': 'unconfirmed', 'benchmark_executed': (output / 'benchmark').exists(),
        'failure_sha256': file_sha256(output / 'failure.json'), 'original_failure_and_trajectory_bytes_preserved': True,
        'manifest_sha256': file_sha256(output / 'manifest.json'), 'trajectory_events': len(events),
        'source_execution': 'original frozen source used for Fit, Policy, Check and failed official extraction; later safety revisions preserved separately',
        'original_stage_receipts_present': False, 'finalized_at': datetime.now().astimezone().isoformat(),
        'report': 'docs/experiments/round11/results.md'}
    if independent_audit:
        summary['independent_audit_before_finalization'] = {'path': str(independent_audit),
                                                          'sha256': file_sha256(independent_audit)}
    write_json(output / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'prepare', 'fit', 'policy', 'check', 'confirm', 'benchmark'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    output = (args.output or ROOT / 'outputs/experiments/round11/runs' /
              f'independent-model-round11-{datetime.now():%Y%m%d-%H%M%S-%f}').absolute()
    if (output / 'summary.json').exists() or (output / 'failure.json').exists():
        raise FileExistsError('Completed or failed directories are immutable.')
    operations = [('fit', stage_fit, 'fit_quality_screen_failed'),
                  ('policy', stage_policy, 'policy_quality_screen_failed'),
                  ('check', stage_check, 'check_quality_screen_failed'),
                  ('confirmation', stage_confirm, 'independent_confirmation_not_passed'),
                  ('benchmark', stage_benchmark, None)]
    try:
        with threadpool_limits(1):
            torch.set_num_threads(1)
            if args.phase in ('run', 'prepare'):
                prepare(output)
            if args.phase == 'prepare':
                return
            if args.phase != 'run':
                mapped = 'confirmation' if args.phase == 'confirm' else args.phase
                operation = next(op for name, op, _ in operations if name == mapped)
                result = operation(output)
                stop = next(stop for name, _, stop in operations if name == mapped)
                passed = result.get('continue_policy', result.get('continue_check', result.get('pass', True)))
                if not passed or mapped == 'benchmark':
                    stages = {name: read(output / name / 'summary.json') for name, _, _ in operations
                              if (output / name / 'summary.json').exists()}
                    finish(output, stop if not passed else 'quality_confirmed_cost_reported', stages)
                return
            stages = {}
            for name, operation, stop in operations:
                stages[name] = operation(output)
                passed = stages[name].get('continue_policy', stages[name].get('continue_check', stages[name].get('pass', True)))
                if not passed:
                    finish(output, stop, stages)
                    return
            finish(output, 'quality_confirmed_cost_reported', stages)
    except Exception as error:
        if output.exists() and not (output / 'summary.json').exists():
            RunTrajectory(output).add('failed', error_type=type(error).__name__, error=str(error))
            write_json(output / 'failure.json', {'phase': args.phase, 'error_type': type(error).__name__,
                'error': str(error), 'partial_artifacts_preserved': True, **access_history(output)})
            complete_failure(output)
        raise


if __name__ == '__main__':
    main()
