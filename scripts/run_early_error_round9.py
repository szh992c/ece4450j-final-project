"""Run the bounded, error-positive layer3 experiment and honor every stop gate."""

import argparse
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import torch

from src.early_error import (acceptance_metrics, budget_acceptance, early_features, fit_detector,
                             predict_error, risk90, shared_reject_cutoff, summary_features)
from src.early_exit import FrozenEarlyExit, SDNInternalClassifier
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_protocol import load_protocol, verify_assets
from src.models import build_classifier
from src.reliability_features import make_reliability_features
from src.reliability_model import predict_reliability
from scripts.train_confidnet import configure_torch


ROOT = Path(__file__).resolve().parents[1]
ROUND8 = ROOT/'outputs/early-exit-round8-20261116-111742-084042'
DEVELOPMENT = ROOT/'outputs/early-exit-round7-development-20261116-005608-600403'
VIEWS = ('clean', 'augmented')
FOLD_SEED = 20261136
MODEL_SEEDS = (42, 20261122, 20261123)
RHOS = (0., .02, .05, .08)


class RunTrajectory(Trajectory):
    """Append phase events without resetting their sequence or elapsed clock."""

    def __init__(self, output):
        super().__init__(output)
        if self.path.exists():
            events = [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines() if line]
            if events:
                self.sequence = int(events[-1]['sequence'])
                self.start -= float(events[-1]['elapsed_seconds'])


def arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_snapshot(output, paths):
    mapping = {}
    for path in paths:
        path = Path(path).resolve()
        mapping[str(path)] = file_sha256(path)
        if path.is_relative_to(ROOT) and path.suffix in ('.py', '.md'):
            saved = output/'source'/path.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, saved)
    return mapping


def check_sources(output):
    revisions_path = output/'source-revisions.json'
    revisions = read_json(revisions_path)['revisions'] if revisions_path.exists() else []
    revised = {item['path']: item for revision in revisions for item in revision['files']}
    for name, expected in read_json(output/'config.json')['input_sha256'].items():
        if name in revised:
            original = output/'source'/Path(name).relative_to(ROOT)
            if Path(name).name != 'run_early_error_round9.py' and revised[name]['sha256'] != expected:
                raise ValueError(f'Core/model source cannot change during continuation: {name}')
            if file_sha256(original) != expected or file_sha256(Path(name)) != revised[name]['sha256']:
                raise ValueError(f'Explicit source revision is inconsistent: {name}')
        elif file_sha256(Path(name)) != expected:
            raise ValueError(f'Frozen input/source changed: {name}')


def register_execution_sources(output, phase):
    """Preserve prior snapshots and explicitly bind later phase code revisions."""
    path = output/'source-revisions.json'
    document = read_json(path) if path.exists() else {'revisions': []}
    index = len(document['revisions'])
    original = read_json(output/'config.json')['input_sha256']
    core = ROOT/'src/early_error.py'
    if file_sha256(core) != original[str(core.resolve())]:
        raise ValueError('The frozen early-error core changed; continuation cannot revise fitted model code.')
    files = []
    for name in (Path(__file__), ROOT/'src/early_error.py'):
        snapshot = output/'execution-source'/f'revision-{index}'/name.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, snapshot)
        files.append({'path': str(name.resolve()), 'snapshot': str(snapshot.relative_to(output)),
                      'sha256': file_sha256(name)})
    document['revisions'].append({'phase': phase, 'created_at': datetime.now().astimezone().isoformat(),
                                 'files': files, 'model_or_data_revised': False})
    write_json(path, document)
    RunTrajectory(output).add('execution_source_revision', phase=phase, revision=index,
                               preserved_original_snapshots=True, no_model_or_data_revision=True)


def repair_phase_trajectory(output):
    """Keep raw events and label a corrected cross-phase sequence explicitly."""
    path = output/'trajectory.jsonl'
    raw = path.read_text(encoding='utf-8')
    events = [json.loads(line) for line in raw.splitlines() if line]
    if [e['sequence'] for e in events] == list(range(1, len(events)+1)):
        return
    backup = output/'trajectory-before-normalization.jsonl'
    if backup.exists():
        raise ValueError('Raw cross-phase trajectory is already preserved; cannot normalize twice.')
    backup.write_text(raw, encoding='utf-8')
    start = datetime.fromisoformat(events[0]['timestamp'])
    corrected = []
    for index, event in enumerate(events, 1):
        event = dict(event)
        event['original_sequence'] = event['sequence']
        event['original_elapsed_seconds'] = event['elapsed_seconds']
        event['sequence'] = index
        event['elapsed_seconds'] = (datetime.fromisoformat(event['timestamp'])-start).total_seconds()
        event['sequence_repaired_from_raw_phase_events'] = True
        corrected.append(json.dumps(event, allow_nan=False))
    path.write_text('\n'.join(corrected)+'\n', encoding='utf-8')
    RunTrajectory(output).add('cross_phase_trajectory_repaired', raw_event_count=len(events),
        raw_backup=str(backup.relative_to(output)), uses_original_wall_timestamps=True)


def models_and_state():
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError('The approved experiment uses the existing CUDA classifier.')
    protocol_path = ROOT/'outputs/final-protocol-v1.json'
    protocol = load_protocol(protocol_path)
    verify_assets(protocol)
    state = torch.load(protocol['checkpoint'], map_location='cpu', weights_only=True)
    if state['epoch'] != 194:
        raise ValueError('Expected the frozen epoch194 classifier.')
    teacher = build_classifier().to('cuda').eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    training = Path(read_json(DEVELOPMENT/'frozen-protocol.json')['training'])
    verify_run(training)
    saved = torch.load(training/'layer3-seed42.pt', map_location='cpu', weights_only=True)
    if saved['epoch'] != 25 or saved['seed'] != 42:
        raise ValueError('Expected the existing layer3 seed42 epoch25 head.')
    head = SDNInternalClassifier('layer3').to('cuda').eval().requires_grad_(False)
    head.load_state_dict(saved['head'], strict=True)
    bundle = joblib.load(Path(protocol['model_run'])/'models.joblib')
    sources = [protocol_path, Path(protocol['checkpoint']), training/'manifest.json',
               training/'layer3-seed42.pt', DEVELOPMENT/'frozen-protocol.json',
               DEVELOPMENT/'split-ids.npz', Path(protocol['model_run'])/'models.joblib',
               ROUND8/'manifest.json', ROUND8/'summary.json', ROUND8/'reliability-inputs.npz',
               ROOT/'docs/experiments/round9-early-error-plan.md', Path(__file__),
               ROOT/'src/early_error.py', ROOT/'src/early_exit.py', ROOT/'src/models.py',
               ROOT/'src/reliability_features.py', ROOT/'src/reliability_model.py',
               ROOT/'src/experiment_utils.py', ROOT/'requirements.txt']
    return teacher, state, FrozenEarlyExit(teacher, head).eval(), bundle, sources


@torch.inference_mode()
def collect_features(route, pixels, trajectory, condition, retained_rows=None):
    pieces = {'pooled3': [], 'head_logits': [], 'final_logits': [], 'pooled_final': []}
    device = next(route.parameters()).device
    retain = np.ones(len(pixels), bool)
    if retained_rows is not None:
        retain[:] = False
        retain[np.asarray(retained_rows)] = True
    for start in range(0, len(pixels), 128):
        batch = torch.as_tensor(pixels[start:start+128])
        if batch.dtype == torch.uint8:
            inputs = (batch.float()/255*2-1).to(device)
        elif batch.dtype == torch.float32 and torch.isfinite(batch).all() and batch.min() >= 0 and batch.max() <= 1:
            inputs = (batch*2-1).to(device)
        else:
            raise ValueError('Expected uint8 clean pixels or finite float32 [0,1] fixed augmented pixels.')
        features = route.prefix(inputs)
        final, pooled = route.suffix(features)
        values = {'pooled3': features.mean(dim=(2, 3)), 'head_logits': route.head(features),
                  'final_logits': final, 'pooled_final': pooled}
        for key, value in values.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite {key} diagnostic values.')
            pieces[key].append(value.cpu().numpy()[retain[start:start+128]])
        trajectory.add('feature_batch', condition=condition, start=start,
                       originals=len(batch), retained_originals=int(retain[start:start+128].sum()),
                       prefix_calls=1, suffix_calls=1,
                       diagnostic_full_forward=True)
    retained = np.flatnonzero(retain)
    reorder = np.arange(len(retained)) if retained_rows is None else np.searchsorted(retained, retained_rows)
    return {key: np.concatenate(values)[reorder] for key, values in pieces.items()}


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = RunTrajectory(output)
    try:
        prior = verify_run(ROUND8)
        teacher, state, route, bundle, sources = models_and_state()
        pixels = arrays(ROUND8/'reliability-inputs.npz')
        partitions = arrays(DEVELOPMENT/'split-ids.npz')
        if (set(partitions) != {'fit', 'policy', 'check'} or
                len(np.unique(np.concatenate(list(partitions.values())))) != 6000):
            raise ValueError('Expected the fixed, disjoint 3000/1500/1500 originals.')
        ids = partitions['fit']
        rows = np.searchsorted(pixels['ids'], ids)
        np.testing.assert_array_equal(pixels['ids'][rows], ids)
        raw_pair = []
        equivalence = {}
        for view in VIEWS:
            prior_path = ROUND8/f'quality/reliability-{view}-diagnostic.npz'
            sources.append(prior_path)
            old = arrays(prior_path)
            np.testing.assert_array_equal(old['ids'], pixels['ids'])
            np.testing.assert_array_equal(old['targets'], pixels['targets'])
            # Keep the archived 128-row containers to avoid shape-dependent
            # CUDA accumulation changes. Only Fit rows and their labels enter
            # this phase; unused container rows are not retained or evaluated.
            raw = collect_features(route, pixels[view], trajectory, f'fit-{view}', rows)
            final_difference = float(np.abs(raw['final_logits']-old['final_logits'][rows]).max())
            head_difference = float(np.abs(raw['head_logits']-old['layer3-seed42'][rows]).max())
            if final_difference > 1e-5 or head_difference > 1e-5:
                raise ValueError('Feature forward disagrees with the frozen diagnostics.')
            np.testing.assert_array_equal(raw['final_logits'].argmax(1), old['final_logits'][rows].argmax(1))
            np.testing.assert_array_equal(raw['head_logits'].argmax(1), old['layer3-seed42'][rows].argmax(1))
            equivalence[view] = {'final_logits_max_difference': final_difference,
                                 'head_logits_max_difference': head_difference,
                                 'final_error_label_differences': 0}
            raw_pair.append(raw)
        for name, value in teacher.state_dict().items():
            if not torch.equal(value.cpu(), state['model_state_dict'][name]):
                raise ValueError(f'Classifier/BN changed: {name}')
        targets = pixels['targets'][rows]
        x = np.stack([early_features(r['pooled3'], r['head_logits']) for r in raw_pair])
        logits = np.stack([r['final_logits'] for r in raw_pair])
        y_error = logits.argmax(2) != targets[None]
        full_scores = np.stack([1-predict_reliability(bundle,
            make_reliability_features(r['final_logits'], r['pooled_final']))['RM-Clean'] for r in raw_pair])
        model = bundle['models']['RM-Clean']
        for index, r in enumerate(raw_pair):
            features = make_reliability_features(r['final_logits'], r['pooled_final'])
            expected = 1-expit(((features-bundle['scaler'].mean_)/bundle['scaler'].scale_)
                               @ model.coef_[0]+model.intercept_[0])
            np.testing.assert_allclose(expected, full_scores[index], rtol=0, atol=1e-12)
        stage = output/'stage-a'
        stage.mkdir()
        np.savez_compressed(stage/'input.npz', ids=ids, targets=targets, x=x, y_error=y_error,
                            head_logits=np.stack([r['head_logits'] for r in raw_pair]),
                            final_logits=logits, full_scores=full_scores,
                            pooled3=np.stack([r['pooled3'] for r in raw_pair]),
                            pooled_final=np.stack([r['pooled_final'] for r in raw_pair]))
        np.savez_compressed(output/'split-ids.npz', **partitions)
        write_json(output/'feature-verification.json', {'source_round8_status': prior['status'],
            'equivalence': equivalence, 'teacher_and_bn_unchanged': True,
            'new_forward_container_originals': 6000, 'new_forward_container_views': 12000,
            'retained_fit_originals': 3000, 'retained_fit_views': 6000,
            'used_partitions_for_fit_stage': ['fit'], 'layer3_head_seed': 42,
            'formal_RM_source_contains_all_reliability_originals': True})
        provenance = source_snapshot(output, sources)
        write_json(output/'config.json', {'kind': 'early-error-round9-v1',
            'created_at': datetime.now().astimezone().isoformat(), 'input_sha256': provenance,
            'fold_seed': FOLD_SEED, 'inner_split_seed': 20261137, 'quality_bootstrap_seed': 20261138,
            'quality_bootstrap_draws': 2000, 'model_seeds': list(MODEL_SEEDS),
            'rho_grid': list(RHOS), 'head_seed': 42, 'classifier_epoch': 194,
            'target': 'final_error_per_view', 'online_features': 'layer3_GAP256_and_summary3',
            'train_only_partition': 'fit', 'per_original_weight': 1., 'per_view_weight': .5,
            'not_independent_confirmation': True, 'historical_quality_used_for_selection': False,
            'check_used_for_selection': False, 'demo_changed': False,
            'precision': 'float32 backbone; float64 LR/features; TF32 disabled'})
        trajectory.add('fit_features_prepared', originals=3000, views=6000,
                       clean_errors=int(y_error[0].sum()), augmented_errors=int(y_error[1].sum()))
        print(json.dumps({'prepared': str(output), 'fit_errors': y_error.sum(1).tolist()}), flush=True)
        return output
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, error=str(error))
        raise


def rank_mask(ids, scores, coverage=.9):
    required = int(np.ceil(coverage*len(ids)))
    mask = np.zeros(len(ids), bool)
    mask[np.lexsort((ids, scores))[:required]] = True
    return mask


def error_metrics(ids, y_error, scores):
    ids, y, scores = np.asarray(ids), np.asarray(y_error, bool), np.asarray(scores, float)
    if y.shape != ids.shape or scores.shape != ids.shape or not len(y) or not np.isfinite(scores).all():
        raise ValueError('Expected aligned finite error scores and original IDs.')
    accepted = rank_mask(ids, scores)
    both = len(np.unique(y)) == 2
    result = {'samples': len(y), 'errors': int(y.sum()), 'error_prevalence': float(y.mean()),
              'error_auroc': float(roc_auc_score(y, scores)) if both else None,
              'error_ap': float(average_precision_score(y, scores)) if both else None,
              'undefined_ranking_reason': None if both else 'Only one error class.',
              'accepted90': int(accepted.sum()), 'accepted90_errors': int((accepted&y).sum()),
              'risk_at_90': float(y[accepted].mean()),
              'rejected90_errors': int((~accepted&y).sum()),
              'rejected90_correct': int((~accepted&~y).sum())}
    if (scores >= 0).all() and (scores <= 1).all():
        bins = np.minimum((15*scores).astype(int), 14)
        sizes = np.bincount(bins, minlength=15)
        total_score = np.bincount(bins, weights=scores, minlength=15)
        positives = np.bincount(bins, weights=y, minlength=15)
        result.update(brier=float(np.mean((scores-y)**2)),
                      ece15=float(np.abs(total_score-positives).sum()/len(y)),
                      bin_counts=sizes.tolist())
    else:
        result.update(brier=None, ece15=None, bin_counts=None,
                      undefined_calibration_reason='The score is not a probability.')
    return result


def pair_metrics(ids, targets, y_error, scores, head_logits):
    result = {}
    for index, view in enumerate(VIEWS):
        result[view] = error_metrics(ids, y_error[index], scores[index])
        high = summary_features(head_logits[index])[:, 0] >= .975
        if high.any():
            sliced = error_metrics(ids[high], y_error[index, high], scores[index, high])
            overall_rejected = ~rank_mask(ids, scores[index])
            sliced['errors_detected_at_global_90'] = int((overall_rejected&high&y_error[index]).sum())
            sliced['correct_rejected_at_global_90'] = int((overall_rejected&high&~y_error[index]).sum())
            result[view]['high_confidence_slice'] = sliced
        else:
            result[view]['high_confidence_slice'] = None
    result['M'] = float(np.mean([result[v]['risk_at_90'] for v in VIEWS]))
    return result


def aggregate(fold_metrics):
    methods = list(fold_metrics[0])
    result = {}
    for method in methods:
        result[method] = {'M': float(np.mean([fold[method]['M'] for fold in fold_metrics]))}
        for view in VIEWS:
            result[method][view] = {}
            for metric in ('risk_at_90', 'error_ap', 'error_auroc', 'brier', 'ece15'):
                values = [fold[method][view][metric] for fold in fold_metrics]
                result[method][view][metric] = (float(np.mean(values)) if all(v is not None for v in values)
                                               else None)
    return result


def screening(fold_metrics, method, reference='MSP'):
    # Use observed integer errors for fold improvement signs: equal totals may
    # differ by a floating-point last bit when the two domain risks are added.
    differences = [[Fraction(fold[method][view]['accepted90_errors'], fold[method][view]['accepted90'])
                    - Fraction(fold[reference][view]['accepted90_errors'], fold[reference][view]['accepted90'])
                    for view in VIEWS] for fold in fold_metrics]
    deltas = [float(sum(pair)/2) for pair in differences]
    clean = [float(pair[0]) for pair in differences]
    change, clean_change = float(np.mean(deltas)), float(np.mean(clean))
    positive_folds = int(np.count_nonzero(np.asarray(deltas) < 0))
    return {'reference': reference, 'M_delta': change, 'clean_delta': clean_change,
            'M_improved_folds': positive_folds,
            'pass': bool(change <= -.002+1e-14 and clean_change <= .001+1e-14 and positive_folds >= 4)}


def stage_a(output):
    if (output/'summary.json').exists() or (output/'stage-a/fold-0').exists():
        raise FileExistsError('Stage A already exists; use a fresh run instead of repeating fits.')
    check_sources(output)
    trajectory = RunTrajectory(output)
    data = arrays(output/'stage-a/input.npz')
    ids, targets, x, y = (data[k] for k in ('ids', 'targets', 'x', 'y_error'))
    strata = targets*2+(~y[0]).astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=FOLD_SEED).split(ids, strata))
    fold_metrics = []
    split_records = []
    with threadpool_limits(limits=4):
        for index, (train, test) in enumerate(folds):
            folder = output/'stage-a'/f'fold-{index}'
            folder.mkdir(exist_ok=False)
            split_records.append({'fold': index, 'train_ids': ids[train].tolist(), 'test_ids': ids[test].tolist()})
            scores = {'constant': np.full((2, len(test)), y[:, train].mean()),
                      'MSP': 1-x[:, test, 256], 'RM-Clean': data['full_scores'][:, test]}
            train_scores = {'constant': np.full((2, len(train)), y[:, train].mean()),
                            'MSP': 1-x[:, train, 256], 'RM-Clean': data['full_scores'][:, train]}
            for family in ('D1', 'D2'):
                features = x[:, :, 256:] if family == 'D1' else x
                training_x = features[:, train].reshape(-1, features.shape[-1])
                training_y = y[:, train].reshape(-1)
                model = fit_detector(training_x, training_y, np.full(len(training_y), .5), family=family)
                joblib.dump(model, folder/f'{family}.joblib')
                scores[family] = predict_error(model, features[:, test].reshape(-1, features.shape[-1])).reshape(2, -1)
                train_scores[family] = predict_error(model, training_x).reshape(2, -1)
                restored = joblib.load(folder/f'{family}.joblib')
                np.testing.assert_array_equal(scores[family], predict_error(restored,
                    features[:, test].reshape(-1, features.shape[-1])).reshape(2, -1))
                trajectory.add('fit_fold_model', fold=index, family=family, train_originals=len(train),
                    test_originals=len(test), train_views=len(training_y), weight_sum=model['sample_weight_sum'])
            metric = {name: pair_metrics(ids[test], targets[test], y[:, test], value,
                                         data['head_logits'][:, test]) for name, value in scores.items()}
            train_metric = {name: pair_metrics(ids[train], targets[train], y[:, train], value,
                                               data['head_logits'][:, train]) for name, value in train_scores.items()}
            np.savez_compressed(folder/'scores.npz', ids=ids[test], targets=targets[test],
                                y_error=y[:, test], **scores)
            np.savez_compressed(folder/'train-scores.npz', ids=ids[train], targets=targets[train],
                                y_error=y[:, train], **train_scores)
            write_json(folder/'metrics.json', metric)
            write_json(folder/'train-metrics.json', train_metric)
            fold_metrics.append(metric)
            print(json.dumps({'stage_a_fold': index, 'M': {m: metric[m]['M'] for m in metric}}), flush=True)
    write_json(output/'folds.json', split_records)
    summary = {'aggregate': aggregate(fold_metrics), 'screens': {family: screening(fold_metrics, family)
                for family in ('D1', 'D2')}, 'incremental_screens': {'D2': screening(fold_metrics, 'D2', 'D1')},
               'folds': 5, 'fit_originals': 3000, 'fit_views': 6000,
               'new_lr_fits': 10, 'fold_metrics_are_averaged_without_score_pooling': True}
    ap_gain = [np.mean([fold['D2'][view]['error_ap']-fold['D1'][view]['error_ap'] for view in VIEWS])
               for fold in fold_metrics]
    lr_pass = any(value['pass'] for value in summary['screens'].values())
    enter_mlp = bool(not lr_pass and np.mean(ap_gain) >= .01-1e-14 and np.count_nonzero(np.asarray(ap_gain)>0) >= 4)
    summary['D3_entry'] = {'allowed': enter_mlp, 'D2_minus_D1_mean_AP': float(np.mean(ap_gain)),
                           'AP_positive_folds': int(np.count_nonzero(np.asarray(ap_gain)>0)),
                           'uses_policy_or_check': False}
    summary['continue_policy'] = lr_pass
    write_json(output/'stage-a/summary.json', summary)
    trajectory.add('stage_a_lr_complete', screening=summary['screens'], mlp_allowed=enter_mlp)
    print(json.dumps({'stage_a': summary}), flush=True)
    return summary


def collect_partition(output, partition):
    teacher, state, route, bundle, _ = models_and_state()
    pixels = arrays(ROUND8/'reliability-inputs.npz')
    ids = arrays(output/'split-ids.npz')[partition]
    rows = np.searchsorted(pixels['ids'], ids)
    np.testing.assert_array_equal(pixels['ids'][rows], ids)
    targets = pixels['targets'][rows]
    trajectory = RunTrajectory(output)
    raw = [collect_features(route, pixels[v], trajectory, f'{partition}-{v}', rows) for v in VIEWS]
    for name, value in teacher.state_dict().items():
        if not torch.equal(value.cpu(), state['model_state_dict'][name]):
            raise ValueError(f'Classifier/BN changed: {name}')
    for index, view in enumerate(VIEWS):
        prior = arrays(ROUND8/f'quality/reliability-{view}-diagnostic.npz')
        np.testing.assert_array_equal(raw[index]['final_logits'], prior['final_logits'][rows])
        np.testing.assert_array_equal(raw[index]['head_logits'], prior['layer3-seed42'][rows])
    x = np.stack([early_features(r['pooled3'], r['head_logits']) for r in raw])
    logits = np.stack([r['final_logits'] for r in raw])
    result = {'ids': ids, 'targets': targets, 'x': x, 'y_error': logits.argmax(2)!=targets[None],
        'head_logits': np.stack([r['head_logits'] for r in raw]), 'final_logits': logits,
        'pooled3': np.stack([r['pooled3'] for r in raw]),
        'pooled_final': np.stack([r['pooled_final'] for r in raw]),
        'full_scores': np.stack([1-predict_reliability(bundle,
            make_reliability_features(r['final_logits'], r['pooled_final']))['RM-Clean'] for r in raw])}
    final_summary = np.stack([summary_features(r['final_logits']) for r in raw])
    result['baseline_MSP'] = 1-final_summary[:, :, 0]
    result['baseline_Margin'] = -final_summary[:, :, 2]
    a_pair = []
    for view in VIEWS:
        saved = arrays(ROUND8/f'quality/{partition}/F-A/{view}.npz')
        lookup = {int(value): row for row, value in enumerate(saved['ids'])}
        a_pair.append(saved['final_score'][[lookup[int(value)] for value in ids]])
    result['baseline_A'] = np.stack(a_pair)
    trajectory.add('partition_features_retained', partition=partition, originals=len(ids),
        views=2*len(ids), labels_used_for_fitting=partition=='fit', canonical_container_size=6000)
    return result


def final_cutoff(scores, rejected=None):
    scores = np.asarray(scores, dtype=np.float64)
    rejected = np.zeros(len(scores), bool) if rejected is None else np.asarray(rejected, bool)
    if (scores.ndim!=1 or not len(scores) or rejected.shape!=scores.shape
            or not np.isfinite(scores[~rejected]).all()):
        raise ValueError('Calibration needs aligned finite survivor scores and a nonempty population.')
    required = int(np.ceil(.9*len(scores)))
    if int((~rejected).sum()) < required:
        raise ValueError('Too few survivors to calibrate 90% acceptance.')
    return float(np.sort(np.asarray(scores)[~rejected])[required-1])


def policy_point(data, early_scores, early_cutoff, cutoff):
    pair = []
    for index, view in enumerate(VIEWS):
        rejected = (np.zeros(len(data['ids']), bool) if early_cutoff is None else
                    early_scores[index] >= early_cutoff)
        fixed = ~rejected & (data['full_scores'][index] <= cutoff)
        mask90 = budget_acceptance(data['ids'], data['full_scores'][index], rejected)
        pair.append({'view': view, 'early_count': int(rejected.sum()),
            'early_errors': int((rejected&data['y_error'][index]).sum()),
            'early_correct': int((rejected&~data['y_error'][index]).sum()),
            'risk90': risk90(data['ids'], data['full_scores'][index], data['y_error'][index], rejected),
            'at_90': acceptance_metrics(data['y_error'][index], mask90) if mask90 is not None else None,
            'fixed': acceptance_metrics(data['y_error'][index], fixed),
            'maximum_coverage': float((~rejected).mean())})
    risks = [item['risk90'] for item in pair]
    return {'clean': pair[0], 'augmented': pair[1],
            'M': float(np.mean(risks)) if all(r is not None for r in risks) else None}


def stage_b(output):
    if (output/'summary.json').exists() or (output/'stage-b').exists():
        raise FileExistsError('Policy stage already exists; use a fresh run instead of repeating selection.')
    check_sources(output)
    summary_a = read_json(output/'stage-a/summary.json')
    families = [key for key, value in summary_a['screens'].items() if value['pass']]
    if not families:
        raise ValueError('Stage A has no eligible family for Policy.')
    data = collect_partition(output, 'policy')
    stage = output/'stage-b'
    stage.mkdir(exist_ok=False)
    (stage/'models').mkdir()
    np.savez_compressed(stage/'input.npz', **data)
    training = arrays(output/'stage-a/input.npz')
    trajectory = RunTrajectory(output)
    scores_by_family = {}
    for family in families:
        features = training['x'][:, :, 256:] if family=='D1' else training['x']
        model = fit_detector(features.reshape(-1, features.shape[-1]), training['y_error'].reshape(-1),
                             np.full(training['y_error'].size, .5), family=family)
        joblib.dump(model, stage/'models'/f'{family}.joblib')
        policy_x = data['x'][:, :, 256:] if family=='D1' else data['x']
        scores_by_family[family] = predict_error(model, policy_x.reshape(-1, policy_x.shape[-1])).reshape(2, -1)
        trajectory.add('fit_full_model', family=family, train_originals=3000, train_views=6000,
                       weight_sum=model['sample_weight_sum'], policy_not_used_for_fitting=True)
    np.savez_compressed(stage/'predictions.npz', ids=data['ids'], targets=data['targets'],
                        y_error=data['y_error'], full_scores=data['full_scores'], **scores_by_family)
    complete_cutoff = final_cutoff(data['full_scores'][0])
    baseline = policy_point(data, np.zeros_like(data['full_scores']), None, complete_cutoff)
    baseline['final_cutoff'] = complete_cutoff
    write_json(stage/'baseline.json', baseline)
    candidates = []
    for family, early_scores in scores_by_family.items():
        for rho in RHOS:
            cutoff = shared_reject_cutoff(*early_scores, rho)
            rejected = np.zeros(len(data['ids']), bool) if cutoff is None else early_scores[0]>=cutoff
            final = final_cutoff(data['full_scores'][0], rejected)
            point = policy_point(data, early_scores, cutoff, final)
            change = None if point['M'] is None else point['M']-baseline['M']
            clean = None if point['clean']['risk90'] is None else point['clean']['risk90']-baseline['clean']['risk90']
            eligible = bool(rho>0 and change is not None and clean is not None
                            and change<=-.002+1e-14 and clean<=.001+1e-14)
            candidates.append({'family': family, 'seed': 42, 'rho': rho,
                'early_cutoff': cutoff, 'final_cutoff': final, **point,
                'M_delta': change, 'clean_delta': clean, 'eligible': eligible})
    baselines = {}
    for name, key in (('RM-Clean', 'full_scores'), ('F-A', 'baseline_A'),
                      ('F-MSP', 'baseline_MSP'), ('F-Margin', 'baseline_Margin')):
        scores = data[key]
        cutoff = final_cutoff(scores[0])
        baselines[name] = {'policy_final_cutoff': cutoff, 'clean': {}, 'augmented': {}}
        for index, view in enumerate(VIEWS):
            at90 = rank_mask(data['ids'], scores[index])
            baselines[name][view] = {'at_90': acceptance_metrics(data['y_error'][index], at90),
                'fixed': acceptance_metrics(data['y_error'][index], scores[index]<=cutoff),
                'ranking': error_metrics(data['ids'], data['y_error'][index], scores[index])}
        baselines[name]['M'] = float(np.mean([baselines[name][v]['at_90']['risk'] for v in VIEWS]))
    formal = load_protocol(ROOT/'outputs/final-protocol-v1.json')['thresholds']['RM-Clean']['error_score_max']
    baselines['RM-Clean-original-threshold'] = {'original_cutoff': formal,
        **{view: acceptance_metrics(data['y_error'][index], data['full_scores'][index]<=formal)
           for index, view in enumerate(VIEWS)}}
    baselines['early-D1-ranking'] = pair_metrics(data['ids'], data['targets'], data['y_error'],
        scores_by_family['D1'], data['head_logits']) if 'D1' in scores_by_family else None
    write_json(stage/'baseline-comparisons.json', baselines)
    write_json(stage/'candidates.json', candidates)
    passed = [value for value in candidates if value['eligible']]
    selected = min(passed, key=lambda value: (value['M'], value['rho'], 3 if value['family']=='D1' else 259)) if passed else None
    result = {'eligible_families_from_fit': families, 'new_full_lr_fits': len(families),
        'candidate_count': len(candidates), 'selected': selected, 'continue_check': selected is not None,
        'selection_source': 'Policy_clean_and_fixed_augmented_only', 'independent_confirmation': False}
    write_json(stage/'summary.json', result)
    trajectory.add('policy_selection_complete', candidates=len(candidates),
                   selected_family=None if selected is None else selected['family'],
                   continue_check=selected is not None)
    print(json.dumps({'stage_b': result, 'candidates': candidates}), flush=True)
    return result


def finish(output, status, extra=None):
    trajectory = RunTrajectory(output)
    summary = {'kind': 'early-error-round9-v1', 'status': 'complete', 'stop_stage': status,
               'new_independent_confirmation': False, 'demo_changed': False,
               'report': 'docs/experiments/round9-results.md', **(extra or {})}
    finalize(output, summary, trajectory)
    print(json.dumps({'complete': str(output), 'stop_stage': status}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'stage-a', 'stage-b', 'run'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/'outputs'/f'early-error-round9-{datetime.now():%Y%m%d-%H%M%S-%f}'
    if args.phase in ('prepare', 'run'):
        prepare(output)
    if args.phase in ('stage-a', 'run'):
        summary = stage_a(output)
        if args.phase == 'run' and not summary['continue_policy'] and not summary['D3_entry']['allowed']:
            finish(output, 'fit_signal_screen_failed', {'stage_a': summary})
        elif args.phase=='run' and summary['continue_policy']:
            policy = stage_b(output)
            if not policy['continue_check']:
                finish(output, 'policy_early_rejection_screen_failed', {'stage_a': summary, 'stage_b': policy})
    if args.phase=='stage-b':
        if (output/'summary.json').exists() or (output/'stage-b').exists():
            raise FileExistsError('Policy stage is immutable after execution; use a new run.')
        register_execution_sources(output, 'stage-b')
        repair_phase_trajectory(output)
        policy = stage_b(output)
        if not policy['continue_check']:
            finish(output, 'policy_early_rejection_screen_failed',
                   {'stage_a': read_json(output/'stage-a/summary.json'), 'stage_b': policy})


if __name__ == '__main__':
    main()
