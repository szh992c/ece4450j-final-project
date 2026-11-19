"""Execute the approved round-ten finite search and stop at failed quality gates."""

import argparse
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
import time

import joblib
import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import torch

from src.cross_layer_reliability import (FAMILIES, FEATURE_NAMES, LR_SETTINGS, MLP_SETTINGS, SEEDS, VIEWS,
    MIN_GAIN, MAX_CLEAN_INCREASE, average_seed_metrics, cross_layer_features, cutoff_at_90,
    fit_lr, fit_mlp_epochs, model_metrics, paired_bootstrap, pair_metrics, predict_score,
    ranked_acceptance, select_mlp_epochs)
from src.cross_layer_runtime import CrossLayerRuntime
from src.early_exit import SDNInternalClassifier
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_protocol import load_protocol, verify_assets
from src.models import build_classifier
from src.reliability_features import make_reliability_features
from src.reliability_model import predict_reliability
from scripts.train_confidnet import configure_torch


ROOT = Path(__file__).resolve().parents[1]
ROUND8 = ROOT / 'outputs/early-exit-round8-20261116-111742-084042'
DEVELOPMENT = ROOT / 'outputs/early-exit-round7-development-20261116-005608-600403'
PLAN = ROOT / 'docs/experiments/round10-cross-layer-plan.md'
CORE_FILES = (Path(__file__), ROOT/'src/cross_layer_reliability.py', ROOT/'src/cross_layer_runtime.py',
              ROOT/'src/cinic_confirmation.py', ROOT/'scripts/confirm_cross_layer_round10.py',
              ROOT/'scripts/benchmark_cross_layer_round10.py',
              ROOT/'src/early_exit.py', ROOT/'src/reliability_features.py', ROOT/'src/reliability_model.py',
              ROOT/'src/augmentation.py', ROOT/'src/early_error.py', ROOT/'src/final_protocol.py',
              ROOT/'src/evaluate_baselines.py', ROOT/'src/experiment_utils.py', ROOT/'scripts/train_confidnet.py',
              ROOT/'src/models.py', ROOT/'src/early_exit_timing.py',
              PLAN, ROOT/'requirements.txt')


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class RunTrajectory(Trajectory):
    def __init__(self, output):
        super().__init__(output)
        if self.path.exists():
            records = [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line]
            if records:
                self.sequence = records[-1]['sequence']
                self.start -= records[-1]['elapsed_seconds']


def source_snapshot(output, paths):
    hashes = {}
    for path in paths:
        path = Path(path).resolve()
        hashes[str(path)] = file_sha256(path)
        if path.is_relative_to(ROOT) and path.suffix in ('.py', '.md'):
            snapshot = output/'source'/path.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, snapshot)
    return hashes


def check_sources(output):
    for name, expected in read_json(output/'config.json')['input_sha256'].items():
        if file_sha256(Path(name)) != expected:
            raise ValueError(f'Frozen model/data/core source changed: {name}')


def context():
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError('The approved classifier protocol requires the existing CUDA environment.')
    protocol_path = ROOT/'outputs/final-protocol-v1.json'
    protocol = load_protocol(protocol_path)
    verify_assets(protocol)
    state = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=True)
    if state['epoch'] != 194:
        raise ValueError('Expected the fixed epoch194 backbone.')
    teacher = build_classifier().to('cuda').eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    training = Path(read_json(DEVELOPMENT/'frozen-protocol.json')['training'])
    verify_run(training)
    heads = {}
    sources = [protocol_path, Path(protocol['checkpoint']), training/'manifest.json',
               DEVELOPMENT/'frozen-protocol.json', DEVELOPMENT/'split-ids.npz',
               Path(protocol['model_run'])/'models.joblib']
    for position in ('layer2', 'layer3'):
        path = training/f'{position}-seed42.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved['epoch'] != 25 or saved['seed'] != 42 or saved['position'] != position or
                saved['classifier_sha256'] != file_sha256(Path(protocol['checkpoint']))):
            raise ValueError('Side-head provenance does not match the frozen classifier.')
        head = SDNInternalClassifier(position).to('cuda').eval().requires_grad_(False)
        head.load_state_dict(saved['head'], strict=True)
        heads[position] = head
        sources.append(path)
    rm = joblib.load(Path(protocol['model_run'])/'models.joblib')
    return CrossLayerRuntime(teacher, heads, rm), state, sources


def verify_frozen(runtime, state, head_states):
    for key, value in runtime.backbone.state_dict().items():
        if not torch.equal(value.cpu(), state['model_state_dict'][key]):
            raise ValueError(f'Classifier/BN state changed: {key}')
    for name, head in runtime.heads.items():
        for key, value in head.state_dict().items():
            if not torch.equal(value.cpu(), head_states[name][key]):
                raise ValueError(f'Side-head state changed: {name}/{key}')


def collect_partition(output, partition):
    """Use original 128-row CUDA containers; retain only the authorized partition."""
    runtime, state, _ = context()
    head_states = {name: {k: v.cpu().clone() for k, v in head.state_dict().items()}
                   for name, head in runtime.heads.items()}
    inputs = arrays(ROUND8/'reliability-inputs.npz')
    ids = arrays(DEVELOPMENT/'split-ids.npz')[partition]
    positions = {int(value): row for row, value in enumerate(inputs['ids'])}
    selected_rows = np.array([positions[int(value)] for value in ids])
    retention = np.zeros(len(inputs['ids']), bool)
    retention[selected_rows] = True
    inverse_order = np.searchsorted(np.flatnonzero(retention), selected_rows)
    trajectory = RunTrajectory(output)
    result = {'ids': ids, 'targets': inputs['targets'][selected_rows]}
    pair, differences = [], {}
    for view in VIEWS:
        pieces = {key: [] for key in ('layer2_logits', 'layer3_logits', 'final_logits', 'pooled')}
        for start in range(0, len(inputs['ids']), 128):
            raw = runtime.collect(inputs[view][start:start+128])
            for key, value in raw.items():
                pieces[key].append(value[retention[start:start+128]])
        raw = {key: np.concatenate(values)[inverse_order] for key, values in pieces.items()}
        old = arrays(ROUND8/f'quality/reliability-{view}-diagnostic.npz')
        np.testing.assert_array_equal(old['ids'], inputs['ids'])
        np.testing.assert_array_equal(old['targets'][selected_rows], result['targets'])
        final_delta = float(np.abs(raw['final_logits']-old['final_logits'][selected_rows]).max())
        head_delta = float(np.abs(raw['layer3_logits']-old['layer3-seed42'][selected_rows]).max())
        if final_delta > 1e-5 or head_delta > 1e-5:
            raise ValueError(f'Canonical classifier numerical equivalence failed: {final_delta}, {head_delta}')
        np.testing.assert_array_equal(raw['final_logits'].argmax(1), old['final_logits'][selected_rows].argmax(1))
        np.testing.assert_array_equal(raw['layer3_logits'].argmax(1), old['layer3-seed42'][selected_rows].argmax(1))
        pair.append(raw)
        differences[view] = {'final_logits_max_abs': final_delta, 'layer3_logits_max_abs': head_delta}
        trajectory.add('partition_features', partition=partition, view=view, retained_originals=len(ids),
                       container_rows=len(inputs['ids']), classifier_rows=len(inputs['ids']),
                       labels_used_for_training=partition=='fit', independent_confirmation=False)
    result.update({key: np.stack([p[key] for p in pair]) for key in pair[0]})
    result['x'] = np.stack([cross_layer_features(p['layer2_logits'], p['layer3_logits'], p['final_logits'], p['pooled']) for p in pair])
    result['errors'] = (result['final_logits'].argmax(2) != result['targets'][None, :]).astype(np.uint8)
    result['formal_rm'] = np.stack([1-predict_reliability(runtime.rm_bundle,
        make_reliability_features(p['final_logits'], p['pooled']))['RM-Clean'] for p in pair])
    result['MSP'] = 1-result['x'][:, :, 0]
    result['Margin'] = -result['x'][:, :, 2]
    result['Entropy'] = result['x'][:, :, 1]
    verify_frozen(runtime, state, head_states)
    write_json(output/f'{partition}-equivalence.json', differences)
    return result


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = RunTrajectory(output)
    verify_run(ROUND8)
    _, _, sources = context()
    sources += [ROUND8/'manifest.json', ROUND8/'summary.json', ROUND8/'reliability-inputs.npz',
                ROUND8/'dev-inputs.npz', ROUND8/'historical-inputs.npz',
                *(ROUND8/f'quality/reliability-{v}-diagnostic.npz' for v in VIEWS), *CORE_FILES]
    splits = arrays(DEVELOPMENT/'split-ids.npz')
    if ({k: len(v) for k, v in splits.items()} != {'fit': 3000, 'policy': 1500, 'check': 1500} or
            len(np.unique(np.concatenate(list(splits.values())))) != 6000):
        raise ValueError('The fixed original-image partition changed.')
    np.savez_compressed(output/'split-ids.npz', **splits)
    write_json(output/'config.json', {'schema': 'cross-layer-round10-v1',
        'approved_plan': str(PLAN.relative_to(ROOT)), 'input_sha256': source_snapshot(output, sources),
        'families': FAMILIES, 'seeds': SEEDS, 'feature_names': FEATURE_NAMES,
        'lr': LR_SETTINGS, 'mlp': MLP_SETTINGS, 'outer_seed': 20261140, 'inner_seed_base': 20261141,
        'bootstrap_seed': 20261143, 'confirmation_augmentation_seed': 20261145,
        'min_M_gain': MIN_GAIN, 'max_clean_increase': MAX_CLEAN_INCREASE,
        'old_data_independent': False, 'formal_rm_training_overlap': ['fit', 'policy', 'check'],
        'new_classifier_training': False, 'new_side_head_training': False,
        'missing_values_policy': 'abort_on_nonfinite_no_imputation',
        'created_at': datetime.now().astimezone().isoformat(), 'python': sys.version})
    trajectory.add('prepared', original_partitions={key: len(value) for key, value in splits.items()})


def fold_screen(fold_points, family):
    if len(fold_points) != 5 or any(family not in p for p in fold_points):
        return {'pass': False, 'reason': 'failed_inner_selection_or_missing_fold'}
    deltas, clean, improved = [], [], 0
    for point in fold_points:
        candidate = average_seed_metrics(point[family])
        baseline = average_seed_metrics(point['B0'])
        delta = candidate['M']-baseline['M']
        deltas.append(delta)
        clean.append(candidate['clean']['risk']-baseline['clean']['risk'])
        # Exact fractions keep equal integer-error budgets from counting as gains.
        a = sum(Fraction(p[v]['at_90']['accepted_errors'], p[v]['at_90']['accepted'])
                for p in point[family] for v in VIEWS)/len(point[family])
        b = sum(Fraction(p[v]['at_90']['accepted_errors'], p[v]['at_90']['accepted'])
                for p in point['B0'] for v in VIEWS)/len(point['B0'])
        improved += a < b
    delta, clean_delta = float(np.mean(deltas)), float(np.mean(clean))
    return {'pass': bool(delta <= -MIN_GAIN+1e-14 and clean_delta <= MAX_CLEAN_INCREASE+1e-14 and improved >= 4),
            'M_delta': delta, 'clean_delta': clean_delta, 'improved_folds': int(improved),
            'fold_M_delta': deltas, 'reason': 'fixed_development_screen'}


def stage_fit(output):
    check_sources(output)
    stage = output/'fit'
    stage.mkdir(exist_ok=False)
    data = collect_partition(output, 'fit')
    torch.set_num_threads(1)
    np.savez_compressed(stage/'input.npz', **data)
    strata = data['targets']*2 + (1-data['errors'][0])
    splitter = StratifiedKFold(5, shuffle=True, random_state=20261140)
    all_folds, choices = [], {'B2': [], 'B3': []}
    trajectory = RunTrajectory(output)
    for fold, (train, held) in enumerate(splitter.split(data['ids'], strata)):
        folder = stage/f'fold-{fold}'
        folder.mkdir()
        write_json(folder/'split.json', {'train_ids': data['ids'][train].tolist(), 'held_ids': data['ids'][held].tolist()})
        points, train_points, scores = {}, {}, {}
        for family in ('B0', 'B1'):
            model = fit_lr(data['x'][:, train], data['errors'][:, train], data['ids'][train], family)
            joblib.dump(model, folder/f'{family}-42.joblib')
            points[family] = [model_metrics(model, data['x'][:, held], data['errors'][:, held], data['ids'][held])]
            train_points[family] = [model_metrics(model, data['x'][:, train], data['errors'][:, train], data['ids'][train])]
            scores[f'{family}-42'] = predict_score(model, data['x'][:, held].reshape(-1, 16)).reshape(2, -1)
        inner_train, inner_held = train_test_split(train, test_size=.2, stratify=strata[train], random_state=20261141+fold)
        write_json(folder/'inner-split.json', {'train_ids': data['ids'][inner_train].tolist(),
                                               'held_ids': data['ids'][inner_held].tolist()})
        baseline_model = fit_lr(data['x'][:, inner_train], data['errors'][:, inner_train], data['ids'][inner_train], 'B0')
        joblib.dump(baseline_model, folder/'inner-B0.joblib')
        baseline = model_metrics(baseline_model, data['x'][:, inner_held], data['errors'][:, inner_held], data['ids'][inner_held])
        for family in ('B2', 'B3'):
            selection = select_mlp_epochs(data['x'][:, inner_train], data['errors'][:, inner_train], data['ids'][inner_train],
                data['x'][:, inner_held], data['errors'][:, inner_held], data['ids'][inner_held], baseline, family,
                capture_predictions=True)
            models = selection.pop('selected_models')
            np.savez_compressed(folder/f'{family}-inner-predictions.npz',
                                train_scores=selection.pop('train_scores'), held_scores=selection.pop('held_scores'),
                                train_ids=data['ids'][inner_train], held_ids=data['ids'][inner_held], seeds=np.array(SEEDS))
            selection['train_ids'], selection['held_ids'] = selection['train_ids'].tolist(), selection['held_ids'].tolist()
            write_json(folder/f'{family}-selection.json', selection)
            if models is not None:
                for model in models:
                    joblib.dump(model, folder/f'inner-{family}-{model["seed"]}.joblib')
            if selection['selected'] is None:
                trajectory.add('inner_selection_failed', family=family, fold=fold)
                continue
            epochs = selection['selected']['epoch']
            choices[family].append(epochs)
            points[family], train_points[family] = [], []
            for seed in SEEDS:
                curve = []
                model = fit_mlp_epochs(data['x'][:, train], data['errors'][:, train], data['ids'][train],
                                       family, seed, epochs, callback=curve.append)
                joblib.dump(model, folder/f'{family}-{seed}.joblib')
                write_json(folder/f'{family}-{seed}-train-curve.json', curve)
                points[family].append(model_metrics(model, data['x'][:, held], data['errors'][:, held], data['ids'][held]))
                train_points[family].append(model_metrics(model, data['x'][:, train], data['errors'][:, train], data['ids'][train]))
                scores[f'{family}-{seed}'] = predict_score(model, data['x'][:, held].reshape(-1, 16)).reshape(2, -1)
            print(json.dumps({'fold': fold, 'family': family, 'epochs': epochs,
                              'held_M': average_seed_metrics(points[family])['M']}, ensure_ascii=False), flush=True)
        for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
            points[name] = [pair_metrics(data['ids'][held], data['errors'][:, held], data[name][:, held])]
        np.savez_compressed(folder/'held-predictions.npz', ids=data['ids'][held], errors=data['errors'][:, held], **scores)
        write_json(folder/'metrics.json', points)
        write_json(folder/'train-metrics.json', train_points)
        all_folds.append(points)
        trajectory.add('outer_fold_complete', fold=fold, families=list(points))
    screens = {family: fold_screen(all_folds, family) for family in ('B1', 'B2', 'B3')}
    result = {'screens': screens, 'selected_epochs': {family: int(np.median(epochs)) if len(epochs)==5 else None
                                                  for family, epochs in choices.items()},
              'continue_policy': any(p['pass'] for p in screens.values()),
              'folds': 5, 'independent_confirmation': False}
    write_json(stage/'summary.json', result)
    return result


def gate(candidate, baseline):
    return bool(candidate['M']-baseline['M'] <= -MIN_GAIN+1e-14 and
                candidate['clean']['risk']-baseline['clean']['risk'] <= MAX_CLEAN_INCREASE+1e-14)


def select_policy(candidates):
    passed = [p for p in candidates if p['eligible']]
    if not passed:
        return None
    best = min(passed, key=lambda p: (p['mean']['M'], p['family']))
    linear = [p for p in passed if p['family']=='B1']
    if best['family'] in ('B2', 'B3') and linear and linear[0]['mean']['M']-best['mean']['M'] < MIN_GAIN-1e-14:
        best = linear[0]
    return best


def stage_policy(output):
    check_sources(output)
    stage = output/'policy'
    stage.mkdir(exist_ok=False)
    fit = arrays(output/'fit/input.npz')
    fit_summary = read_json(output/'fit/summary.json')
    families = [family for family, screen in fit_summary['screens'].items() if screen['pass']]
    if not families:
        raise ValueError('No Fit-screened candidates may enter Policy.')
    data = collect_partition(output, 'policy')
    torch.set_num_threads(1)
    np.savez_compressed(stage/'input.npz', **data)
    (stage/'models').mkdir()
    predictions, candidates, metrics, cutoffs = {}, [], {}, {}
    for family in ('B0', *families):
        model_points = []
        for seed in SEEDS if family in ('B2', 'B3') else (42,):
            curve = []
            model = fit_lr(fit['x'], fit['errors'], fit['ids'], family) if family in ('B0', 'B1') else fit_mlp_epochs(
                fit['x'], fit['errors'], fit['ids'], family, seed, fit_summary['selected_epochs'][family], callback=curve.append)
            joblib.dump(model, stage/'models'/f'{family}-{seed}.joblib')
            if curve:
                write_json(stage/f'{family}-{seed}-train-curve.json', curve)
            name = f'{family}-{seed}'
            score = predict_score(model, data['x'].reshape(-1, 16)).reshape(2, -1)
            predictions[name] = score
            cutoffs[name] = cutoff_at_90(score[0])
            point = model_metrics(model, data['x'], data['errors'], data['ids'], cutoffs[name])
            metrics[name] = point
            model_points.append(point)
        metrics[family] = average_seed_metrics(model_points)
    for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
        predictions[name] = data[name]
        cutoffs[name] = cutoff_at_90(data[name][0])
        metrics[name] = pair_metrics(data['ids'], data['errors'], data[name], cutoff=cutoffs[name])
    formal = average_seed_metrics([metrics['formal_rm']])
    for family in families:
        mean = metrics[family]
        eligible = gate(mean, metrics['B0']) and gate(mean, formal)
        candidates.append({'family': family, 'mean': mean, 'M_delta_B0': mean['M']-metrics['B0']['M'],
                           'M_delta_formal': mean['M']-formal['M'], 'eligible': bool(eligible)})
    selected = select_policy(candidates)
    write_json(stage/'metrics.json', metrics)
    write_json(stage/'candidates.json', candidates)
    write_json(stage/'cutoffs.json', cutoffs)
    np.savez_compressed(stage/'predictions.npz', ids=data['ids'], targets=data['targets'], errors=data['errors'], **predictions)
    result = {'selected': selected, 'continue_check': selected is not None, 'families_from_fit': families,
              'independent_confirmation': False, 'selection_source': 'Policy_once'}
    write_json(stage/'summary.json', result)
    if selected is not None:
        paths = [*CORE_FILES, stage/'cutoffs.json', stage/'candidates.json', stage/'summary.json',
                 *sorted((stage/'models').glob('*.joblib'))]
        write_json(output/'frozen-protocol.json', {'family': selected['family'], 'primary_seed': 42,
            'model_seeds': SEEDS if selected['family'] in ('B2', 'B3') else [42],
            'files_sha256': {str(p.resolve()): file_sha256(p) for p in paths},
            'new_data_source': 'CINIC10/test/ImageNet-only', 'bootstrap_draws': 2000,
            'bootstrap_seed': 20261143, 'augmentation_seed': 20261145,
            'freeze_time': datetime.now().astimezone().isoformat(), 'demo_changed': False})
    return result


def frozen_models(output):
    if not (output/'frozen-protocol.json').exists() or not (output/'policy/summary.json').exists():
        raise ValueError('A passing, frozen Policy is required before holdout access.')
    policy = read_json(output/'policy/summary.json')
    if not policy['continue_check'] or policy['selected'] is None:
        raise ValueError('Policy did not select an eligible frozen family.')
    protocol = read_json(output/'frozen-protocol.json')
    if protocol['family'] != policy['selected']['family']:
        raise ValueError('Frozen family does not match the single Policy selection.')
    for name, digest in protocol['files_sha256'].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError('Frozen candidate/protocol was changed before evaluation.')
    family = protocol['family']
    models = {f'{family}-{seed}': joblib.load(output/'policy/models'/f'{family}-{seed}.joblib')
              for seed in protocol['model_seeds']}
    models['B0-42'] = joblib.load(output/'policy/models/B0-42.joblib')
    return protocol, models


def evaluate_frozen(output, data, stage, *, external=False, groups=None):
    protocol, models = frozen_models(output)
    cutoffs = read_json(output/'policy/cutoffs.json')
    scores, metrics = {}, {}
    for name, model in models.items():
        scores[name] = predict_score(model, data['x'].reshape(-1, 16)).reshape(2, -1)
        metrics[name] = model_metrics(model, data['x'], data['errors'], data['ids'], cutoffs[name])
    for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
        scores[name] = data[name]
        metrics[name] = pair_metrics(data['ids'], data['errors'], data[name], cutoff=cutoffs[name])
    boot = paired_bootstrap(data['ids'], data['targets'], data['errors'], scores, groups=groups)
    np.savez_compressed(stage/'bootstrap.npz', **boot)
    np.savez_compressed(stage/'predictions.npz', ids=data['ids'], targets=data['targets'], errors=data['errors'], **scores)
    write_json(stage/'metrics.json', metrics)
    comparisons = {}
    for name in models:
        for reference in ('B0-42', 'formal_rm'):
            if name == reference:
                continue
            delta = boot[name]-boot[reference]
            point = [metrics[name][v]['at_90']['risk']-metrics[reference][v]['at_90']['risk'] for v in VIEWS]
            comparisons[f'{name} minus {reference}'] = {
                'point': {'clean': point[0], 'augmented': point[1], 'M': metrics[name]['M']-metrics[reference]['M']},
                'intervals': {key: np.quantile(delta[:, j], [.025, .975]).tolist()
                              for j, key in enumerate(('clean', 'augmented', 'M'))}}
    write_json(stage/'comparisons.json', comparisons)
    decomposition = {}
    for name in models:
        if name=='B0-42':
            continue
        decomposition[name] = {}
        for view_index, view in enumerate(VIEWS):
            baseline = ranked_acceptance(data['ids'], scores['formal_rm'][view_index])
            candidate = ranked_acceptance(data['ids'], scores[name][view_index])
            new_reject, refill = baseline & ~candidate, ~baseline & candidate
            error = data['errors'][view_index].astype(bool)
            decomposition[name][view] = {'new_rejected_errors': int((new_reject & error).sum()),
                'new_rejected_correct': int((new_reject & ~error).sum()),
                'refilled_errors': int((refill & error).sum()), 'refilled_correct': int((refill & ~error).sum()),
                'net_errors_removed': int((new_reject & error).sum()-(refill & error).sum())}
    write_json(stage/'decomposition.json', decomposition)
    primary = f'{protocol["family"]}-42'
    candidate = average_seed_metrics([metrics[primary]])
    references = ('formal_rm',) if external else ('B0-42', 'formal_rm')
    point_pass = all(gate(candidate, average_seed_metrics([metrics[name]])) for name in references)
    interval = comparisons[f'{primary} minus formal_rm']['intervals']
    second_seed = True if protocol['family']=='B1' else any(
        gate(average_seed_metrics([metrics[f'{protocol["family"]}-{seed}']]), average_seed_metrics([metrics['formal_rm']]))
        for seed in protocol['model_seeds'] if seed != 42)
    passed = point_pass if not external else bool(point_pass and interval['M'][1]<0 and
        interval['clean'][1]<=MAX_CLEAN_INCREASE+1e-14 and second_seed)
    result = {'primary': primary, 'point_pass': point_pass, 'pass': bool(passed),
              'supports_M_improvement': interval['M'][1]<0, 'second_seed_point_pass': bool(second_seed),
              'independent_confirmation': external, 'originals': len(data['ids']), 'bootstrap_draws': 2000}
    write_json(stage/'summary.json', result)
    return result


def stage_check(output):
    check_sources(output)
    stage = output/'check'
    if stage.exists():
        raise FileExistsError('Check is immutable once opened.')
    frozen_models(output)
    stage.mkdir(exist_ok=False)
    data = collect_partition(output, 'check')
    np.savez_compressed(stage/'input.npz', **data)
    return evaluate_frozen(output, data, stage)


def stage_confirm(output):
    check_sources(output)
    if not read_json(output/'check/summary.json')['pass']:
        raise ValueError('Independent data cannot be evaluated before Check passes.')
    from scripts.confirm_cross_layer_round10 import confirm
    return confirm(output)


def finish(output, stop_stage, stages):
    trajectory = RunTrajectory(output)
    summary = {'kind': 'cross-layer-round10-v1', 'status': 'complete', 'stop_stage': stop_stage,
               'stages': stages, 'demo_changed': False, 'classifier_changed': False,
               'independent_confirmation_performed': 'confirmation' in stages,
               'report': 'docs/experiments/round10-results.md'}
    trajectory.add('completed')
    manifest = {str(path.relative_to(output)): file_sha256(path)
                for path in output.rglob('*') if path.is_file() and path not in
                (output/'manifest.json', output/'summary.json')}
    write_json(output/'manifest.json', manifest)
    summary.update(trajectory_events=trajectory.sequence, seconds=time.perf_counter()-trajectory.start,
                   manifest_sha256=file_sha256(output/'manifest.json'))
    write_json(output/'summary.json', summary)
    print(json.dumps({'output': str(output), 'stop_stage': stop_stage, 'stages': stages}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'prepare', 'fit', 'policy', 'check', 'confirm'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/'outputs'/f'cross-layer-round10-{datetime.now():%Y%m%d-%H%M%S-%f}'
    if output.exists() and (output/'summary.json').exists():
        raise FileExistsError('Completed runs are immutable; use a fresh output directory.')
    try:
        with threadpool_limits(1):
            torch.set_num_threads(1)
            if args.phase in ('run', 'prepare'):
                prepare(output)
            if args.phase != 'run':
                if args.phase != 'prepare':
                    {'fit': stage_fit, 'policy': stage_policy, 'check': stage_check, 'confirm': stage_confirm}[args.phase](output)
                return
            stages = {'fit': stage_fit(output)}
            if not stages['fit']['continue_policy']:
                finish(output, 'fit_quality_screen_failed', stages)
                return
            stages['policy'] = stage_policy(output)
            if not stages['policy']['continue_check']:
                finish(output, 'policy_quality_screen_failed', stages)
                return
            stages['check'] = stage_check(output)
            if not stages['check']['pass']:
                finish(output, 'check_quality_screen_failed', stages)
                return
            stages['confirmation'] = stage_confirm(output)
            if not stages['confirmation']['pass']:
                finish(output, 'independent_confirmation_not_passed', stages)
                return
            from scripts.benchmark_cross_layer_round10 import benchmark
            stages['timing'] = benchmark(output)
            finish(output, 'quality_confirmed_cost_reported', stages)
    except Exception as error:
        if output.exists():
            RunTrajectory(output).add('failed', error_type=type(error).__name__, error=str(error))
            write_json(output/'failure.json', {'error_type': type(error).__name__, 'error': str(error),
                                               'phase': args.phase, 'partial_artifacts_preserved': True})
        raise


if __name__ == '__main__':
    main()
