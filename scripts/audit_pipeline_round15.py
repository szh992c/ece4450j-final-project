"""Independent true-label/feature/route/acceptance reconstruction and real-weight replay."""

import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from scipy.stats import t
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_pipeline_round14 import (independent_probabilities, independent_base, independent_signals,
                                             independent_ranking, independent_ece, independent_scores)
from scripts.fit_pipeline_round15 import old_records
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json, array_digest, verify_split
from src.round14_pipeline import load_records
from src.round15_execution import ROOT, SOURCES, FITTING, TRAINING, bindings, start, complete, completed, load_npz


OLD_NAMES = {'C25-A': 'Current', 'R1-A': 'Original-always', 'R1-B': 'Original-B-always', 'C25-B': 'Current-B'}


def independent_lr(bundle, x):
    values = (x - bundle['scaler'].mean_) / bundle['scaler'].scale_
    return np.sum(values * bundle['model'].coef_[0], axis=-1, dtype=np.float64) + bundle['model'].intercept_[0]


def independent_anomaly(features, prediction, prototypes):
    norms = np.sqrt(np.square(features.astype(np.float64)).sum(-1))
    x = features.astype(np.float64) / norms[:, None]
    values = np.stack([np.sum(x * p, axis=-1, dtype=np.float64) for p in prototypes], axis=-1)
    own = values[np.arange(len(x)), prediction].copy()
    values[np.arange(len(x)), prediction] = -np.inf
    return values.max(-1) - own


def threshold_mask(values, threshold):
    return np.zeros(values.shape, bool) if threshold is None else values > threshold


def independent_random(ids):
    return np.asarray([int.from_bytes(hashlib.sha256(f'round15-random-probe:{int(i)}'.encode()).digest()[:8], 'big')
                       / 2**64 for i in ids], np.float64)


def independent_quota_threshold(values, budget):
    if not len(values) or budget <= 0:
        return None
    if budget >= len(values):
        return float(np.nextafter(np.min(values), -np.inf))
    return float(np.partition(values, len(values) - budget - 1)[len(values) - budget - 1])


def independent_gate(risk, msp, signal):
    n = risk.shape[1]
    probe_budget, total_budget = int(.05 * n), int(.25 * n)
    thresholds = [independent_quota_threshold(signal[v, msp[v] >= .99], probe_budget) for v in range(2)]
    probe_threshold = max(0., max((value for value in thresholds if value is not None), default=0.))
    probe = (msp >= .99) & (signal > probe_threshold)
    thresholds = [independent_quota_threshold(risk[v, ~probe[v]], total_budget - int(probe[v].sum())) for v in range(2)]
    risk_threshold = max((value for value in thresholds if value is not None), default=None)
    called = probe | threshold_mask(risk, risk_threshold)
    return {'probe_threshold': probe_threshold, 'risk_threshold': risk_threshold,
            'calibration_probe_counts': probe.sum(1).tolist(), 'calibration_call_counts': called.sum(1).tolist(),
            'probe_quota': probe_budget, 'total_quota': total_budget}, called, probe


def independent_offline(ids, risk, msp, signal, name):
    keys = np.asarray([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    called, probe = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
    if name != 'offline-risk':
        random = name == 'offline-random-probe'
        eligible = np.flatnonzero((msp >= .99) & (np.ones(len(ids), bool) if random else signal > 0))
        value = independent_random(ids) if random else signal
        order = eligible[np.lexsort((keys[eligible], -value[eligible]))]
        probe[order[:int(.05 * len(ids))]] = True
        called |= probe
    remaining = np.flatnonzero(~called)
    order = remaining[np.lexsort((keys[remaining], -risk[remaining]))]
    called[order[:int(.25 * len(ids)) - int(called.sum())]] = True
    return called, probe


def independent_new_answer(main, pooled, auxiliary, ids, bundles, prototypes, gate_name, gate,
                           output_rule, conditional_auxiliary=None, recorded_calls=None, recorded_probe=None):
    base = independent_base(main, pooled)
    risk = independent_lr(bundles['R0'], base)
    p = independent_probabilities(main)
    signal = np.stack([independent_anomaly(pooled[v], main[v].argmax(1), prototypes) for v in range(2)])
    probe = np.zeros(risk.shape, bool)
    if gate_name == 'all':
        called = np.ones(risk.shape, bool)
    elif gate_name.startswith('offline-'):
        masks = [independent_offline(ids, risk[v], p[v].max(1), signal[v], gate_name) for v in range(2)]
        called, probe = np.stack([m[0] for m in masks]), np.stack([m[1] for m in masks])
    elif gate_name in ('probe', 'random-probe'):
        anomaly_signal = np.stack([independent_random(ids)] * 2) if gate_name == 'random-probe' else signal
        probe = (p.max(-1) >= .99) & threshold_mask(anomaly_signal, gate['probe_threshold'])
        called = probe | threshold_mask(risk, gate['risk_threshold'])
    else:
        called = threshold_mask(risk, gate['risk_threshold'])
    if recorded_calls is not None:
        mismatch = called != recorded_calls
        distance = np.abs(risk-gate['risk_threshold']) if gate.get('risk_threshold') is not None else np.full(risk.shape,np.inf)
        if np.any(mismatch & (distance > 1e-10)):
            raise ValueError('Saved main-only routing differs from the independent formula beyond threshold equality roundoff.')
        called = np.asarray(recorded_calls).copy()
    if recorded_probe is not None:
        mismatch = probe != recorded_probe
        probe_signal = np.stack([independent_random(ids)]*2) if gate_name=='random-probe' else signal
        distance = np.abs(probe_signal-gate['probe_threshold']) if gate.get('probe_threshold') is not None else np.full(risk.shape,np.inf)
        if np.any(mismatch & (distance > 1e-10)):
            raise ValueError('Saved prototype probe differs from the independent formula beyond threshold equality roundoff.')
        probe = np.asarray(recorded_probe).copy()
    expected = risk.copy()
    for v in range(2):
        rows = called[v]
        z = auxiliary[v, rows] if conditional_auxiliary is None else conditional_auxiliary[v, rows]
        values = np.column_stack((base[v, rows], independent_signals(main[v, rows], z)))
        expected[v, rows] = independent_lr(bundles[output_rule], values)
        if output_rule == 'average':
            p[v, rows] = (p[v, rows] + independent_probabilities(z)) / 2
    return {'scores': expected, 'class_probabilities': p, 'predictions': p.argmax(-1),
            'called': called, 'probe': probe, 'error_probabilities': expit(expected)}


def independent_old_answers(raw, group):
    from src.round14_reliability import METHODS
    folder = FITTING / f'group-{group}'
    bundles = {name: joblib.load(folder / f'{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    threshold = read_json(folder / 'calibration.json')['call_threshold']
    scores, errors, called = independent_scores(raw, bundles, threshold, raw.get('conditional_called'))
    p = independent_probabilities(raw['logits'][0])
    ensemble = independent_probabilities(raw['logits']).mean(0)
    answer = {}
    for j, old in enumerate(METHODS):
        name = OLD_NAMES.get(old, old)
        class_probability = ensemble if old == 'Deep Ensemble' else p
        calls = called if old.startswith('C25') else np.ones(called.shape, bool) if old in ('Deep Ensemble', 'R1-A', 'R1-B') else np.zeros(called.shape, bool)
        probability = expit(scores[j]) if old.startswith(('R0', 'R1', 'C25')) else scores[j] if old in ('MSP', 'RM-Clean', 'Deep Ensemble') else scores[j] / (1+scores[j]) if old == 'DOCTOR' else 1-p.max(-1)
        answer[name] = {'scores': scores[j], 'errors': errors[j], 'predictions': class_probability.argmax(-1),
                        'class_probabilities': class_probability, 'error_probabilities': probability,
                        'called': calls, 'probe': np.zeros(calls.shape, bool)}
    return answer


def verify_point(point, arrays, view, ids, targets, main, auxiliary, reference, cutoff):
    errors = arrays['errors'][view]
    scores, prediction = arrays['scores'][view], arrays['predictions'][view]
    order = independent_ranking(ids, scores)
    n = len(ids)

    def equal(value, reported):
        if value is None:
            if reported is not None:
                raise ValueError('An undefined empty-denominator diagnostic was presented as a measured fraction.')
        else:
            np.testing.assert_allclose(value, reported, rtol=0, atol=2e-12)

    def fraction(a, b):
        return int(a) / int(b) if b else None

    for coverage in (80, 90, 95):
        keep = int(np.ceil(coverage / 100 * n))
        mistakes = int(errors[order[:keep]].sum())
        equal(keep, point[f'accepted_at_{coverage}'])
        equal(mistakes, point[f'accepted_errors_at_{coverage}'])
        equal(mistakes / keep, point[f'risk_at_{coverage}'])
    accepted = np.zeros(n, bool)
    accepted[order[:int(np.ceil(.9 * n))]] = True
    np.testing.assert_array_equal(arrays['ranked_accepted'][view], accepted)
    equal(n, point['samples'])
    equal(int(errors.sum()), point['total_errors'])
    equal(1-errors.mean(), point['accuracy'])
    equal(roc_auc_score(errors, scores) if len(np.unique(errors)) == 2 else None, point['error_auroc'])
    equal(average_precision_score(errors, scores) if len(np.unique(errors)) == 2 else None, point['error_ap'])
    equal((errors[order].cumsum() / np.arange(1, n+1)).mean(), point['aurc'])
    p = arrays['class_probabilities'][view]
    np.testing.assert_array_equal(p.argmax(-1), prediction)
    equal(independent_ece((~errors).astype(np.uint8), p.max(-1)), point['classification']['ece15'])
    equal(-np.log(np.clip(p[np.arange(n), targets], 1e-15, 1)).mean(), point['classification']['nll'])
    equal(((p-np.eye(10)[targets])**2).sum(1).mean(), point['classification']['multiclass_brier'])
    np.testing.assert_array_equal(np.bincount(targets*10+prediction, minlength=100).reshape(10, 10), point['confusion_matrix'])
    q = arrays['error_probabilities'][view]
    equal(independent_ece(errors.astype(np.uint8), q), point['error_calibration']['ece15'])
    equal(-(errors*np.log(np.clip(q, 1e-15, 1)) + (~errors)*np.log(np.clip(1-q, 1e-15, 1))).mean(), point['error_calibration']['nll'])
    equal(((q-errors)**2).mean(), point['error_calibration']['brier'])
    main_wrong = main[view].argmax(-1) != targets
    corrected, spoiled = main_wrong & ~errors, ~main_wrong & errors
    for name, value in {'wrong_to_correct': int(corrected.sum()), 'correct_to_wrong': int(spoiled.sum()),
                        'still_wrong': int((main_wrong & errors).sum()), 'still_correct': int((~main_wrong & ~errors).sum()),
                        'net_correction': int(corrected.sum())-int(spoiled.sum()),
                        'net_correction_rate': (int(corrected.sum())-int(spoiled.sum()))/n}.items():
        equal(value, point['correction'][name])
    called, probe = arrays['called'][view], arrays['probe'][view]
    if np.any(probe & ~called):
        raise ValueError('Probe calls must be part of the actual auxiliary forward subset.')
    for name, value in {'calls': int(called.sum()), 'call_rate': called.mean(), 'probe_calls': int(probe.sum()),
                        'probe_call_rate': probe.mean(), 'called_main_errors': int((called & main_wrong).sum()),
                        'called_main_error_rate': fraction((called & main_wrong).sum(), called.sum()),
                        'main_errors_called_fraction': fraction((called & main_wrong).sum(), main_wrong.sum())}.items():
        equal(value, point['gate'][name])
    high = (independent_probabilities(main[view]).max(-1) >= .99) & main_wrong
    frozen = scores <= cutoff
    for name, value in {'denominator': int(high.sum()), 'called': int((high & called).sum()),
                        'called_fraction': fraction((high & called).sum(), high.sum()), 'corrected': int((high & ~errors).sum()),
                        'corrected_fraction': fraction((high & ~errors).sum(), high.sum()),
                        'rejected_at_90': int((high & ~accepted).sum()),
                        'rejected_fraction_at_90': fraction((high & ~accepted).sum(), high.sum()),
                        'accepted_wrong_at_90': int((high & accepted & errors).sum()),
                        'accepted_wrong_fraction_at_90': fraction((high & accepted & errors).sum(), high.sum()),
                        'frozen_rejected': int((high & ~frozen).sum()),
                        'frozen_accepted_wrong': int((high & frozen & errors).sum())}.items():
        equal(value, point['high_confidence_error'][name])
    for name, value in {'threshold': cutoff, 'accepted': int(frozen.sum()), 'coverage': frozen.mean(),
                        'accepted_errors': int((frozen & errors).sum()),
                        'risk': fraction((frozen & errors).sum(), frozen.sum())}.items():
        equal(value, point['frozen'][name])
    if auxiliary is not None:
        auxiliary_wrong = auxiliary[view].argmax(-1) != targets
        for subset_name, subset in (('all', np.ones(n, bool)), ('called', called), ('not_called', ~called)):
            count = int(subset.sum())
            disagree = int((subset & (main[view].argmax(-1) != auxiliary[view].argmax(-1))).sum())
            common = int((subset & main_wrong & auxiliary_wrong).sum())
            mw, mc = subset & main_wrong, subset & ~main_wrong
            expected = {'samples': count, 'disagreement_count': disagree, 'disagreement_rate': fraction(disagree, count),
                        'common_error_count': common, 'common_error_rate': fraction(common, count),
                        'main_errors': int(mw.sum()), 'main_correct': int(mc.sum()),
                        'aux_correct_given_main_wrong': fraction((mw & ~auxiliary_wrong).sum(), mw.sum()),
                        'aux_wrong_given_main_correct': fraction((mc & auxiliary_wrong).sum(), mc.sum())}
            for name, value in expected.items():
                equal(value, point['complementarity'][subset_name][name])
    before, old_error = reference['ranked_accepted'][view], reference['errors'][view]
    common, exit_mask, enter_mask = before & accepted, before & ~accepted, ~before & accepted
    migration = {'common_accepted': int(common.sum()), 'common_corrected': int((common & old_error & ~errors).sum()),
                 'common_spoiled': int((common & ~old_error & errors).sum()), 'exiting_errors': int((exit_mask & old_error).sum()),
                 'entering_errors': int((enter_mask & errors).sum()),
                 'additional_rejected_correct': int((exit_mask & ~old_error).sum()),
                 'newly_accepted_correct': int((enter_mask & ~errors).sum()),
                 'net_accepted_error_decrease': int((before & old_error).sum())-int((accepted & errors).sum())}
    for name, value in migration.items():
        equal(value, point['acceptance_migration'][name])
    if migration['net_accepted_error_decrease'] != migration['common_corrected']-migration['common_spoiled']+migration['exiting_errors']-migration['entering_errors']:
        raise ValueError('Independent accepted-error migration identity failed.')
    return order


def audit_training(preparation, training, output, audit_groups=(1,2)):
    config = {'kind': 'round15-independent-training-audit-v1',
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_training.py']),
              'preparation_manifest_sha256': digest(preparation / 'manifest.json'),'groups':list(audit_groups)}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    split = verify_split(read_json(SOURCES / 'split-manifest.json'))
    members = []
    with np.load(preparation / 'train-folds.npz', allow_pickle=False) as saved:
        train, labels, groups, folds = [saved[n].copy() for n in ('ids', 'targets', 'groups', 'folds')]
    for path in sorted(training.glob('group-*/*/summary.json')):
        if int(path.parent.parent.name.removeprefix('group-')) not in audit_groups:
            continue
        folder = path.parent
        summary = completed(folder)
        if summary.get('kind') != 'round15-trained-member-v1':
            continue
        config_member = read_json(folder / 'config.json')
        history = read_json(folder / 'history.json')
        expected_seed = 10000 * summary['group'] + 100 * config_member['fold'] + 42 if config_member['role'] == 'teacher' else 100 * summary['group'] + 43
        if config_member['seed'] != expected_seed or summary['seed'] != expected_seed:
            raise ValueError('Member seed does not match its approved group, role and teacher fold.')
        if len(history) != 200 or [r['epoch'] for r in history] != list(range(1, 201)):
            raise ValueError('Formal round15 member has missing, repeated or substituted training epochs.')
        with np.load(folder / 'training-ids.npz', allow_pickle=False) as saved:
            actual_train, validation = saved['train'], saved['validation']
            weights = saved['weights']
        if config_member['role'] == 'teacher':
            fold = config_member['fold']
            np.testing.assert_array_equal(actual_train, train[folds != fold])
            if validation.size or set(groups[folds == fold]) & set(groups[folds != fold]):
                raise ValueError('OOF teacher sees held-out groups or uses validation-based checkpoint selection.')
            if summary['selected_epoch'] != 200 or summary['checkpoint_file'] != 'last.pt':
                raise ValueError('OOF teacher did not select the fixed last checkpoint.')
        else:
            np.testing.assert_array_equal(actual_train, split['train'])
            np.testing.assert_array_equal(validation, split['validation'])
            earliest = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy']) + 1
            if summary['selected_epoch'] != earliest:
                raise ValueError('Auxiliary selected an epoch other than the earliest maximum clean Validation accuracy.')
        if summary['split_sha256'] != digest(SOURCES / 'split-manifest.json'):
            raise ValueError('Round15 training used another dataset split.')
        if config_member['role'] == 'weighted':
            group = summary['group']
            predictions, _ = load_npz(training / f'group-{group}/oof-weights/teacher-predictions.npz')
            arrays, meta = load_npz(training / f'group-{group}/oof-weights/sample-weights.npz')
            probabilities = independent_probabilities(predictions['logits'])
            difficulty = (1 - probabilities[:, np.arange(len(train)), labels]).mean(0)
            np.testing.assert_allclose(difficulty, arrays['difficulty'], rtol=0, atol=1e-14)
            raw = np.ones(len(train))
            keys = np.asarray([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in train])
            normalized = np.ones(len(train))
            for label in range(10):
                rows = np.flatnonzero(labels == label)
                order = rows[np.lexsort((keys[rows], -difficulty[rows]))]
                raw[order[:int(np.ceil(.2 * len(rows)))]] = 3
                normalized[rows] = raw[rows] / raw[rows].mean()
            np.testing.assert_array_equal(raw, arrays['raw_weights'])
            np.testing.assert_array_equal(normalized.astype(np.float32), weights)
            for fold in (1, 2, 3):
                checkpoint = training / f'group-{group}/teacher-fold-{fold}-{10000 * group + 100 * fold + 42}/last.pt'
                if digest(checkpoint) != meta['teacher_checkpoints_sha256'][str(fold)]:
                    raise ValueError('Difficulty source is detached from the held-out teacher weights.')
        checkpoint = torch.load(folder / summary['checkpoint_file'], map_location='cpu', weights_only=True)
        if digest(folder / summary['checkpoint_file']) != summary['checkpoint_sha256'] or checkpoint['config'] != config_member:
            raise ValueError('Classifier package differs from its actual training configuration.')
        members.append({'group': summary['group'], 'role': summary['role'], 'seed': summary['seed'],
                        'selected_epoch': summary['selected_epoch'], 'training_seconds': summary['training_seconds'],
                        'checkpoint_sha256': summary['checkpoint_sha256']})
    if not members or any(not (p.parent / 'summary.json').exists() for p in training.glob('group-*/*/history.json')
                          if int(p.parent.parent.name.removeprefix('group-')) in audit_groups):
        raise ValueError('Training audit cannot declare completion with missing or incomplete formal members.')
    return complete(output, {'kind': config['kind'], 'pass': True, 'members': members,
                    'training_count': len(members), 'all_200_epochs': True, 'OOF_weights_independently_recomputed': True}, trajectory)


def audit_fit(fitting, output, audit_groups=(1,2)):
    config = {'kind': 'round15-independent-fit-audit-v1', 'source_sha256': bindings([Path(__file__)]),
              'groups':list(audit_groups),
              'fitted_manifests': {p.parent.name: digest(p) for p in fitting.glob('group-*/manifest.json')
                                   if int(p.parent.name.removeprefix('group-')) in audit_groups}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    residuals, thresholds_verified = [], 0
    for folder in sorted(fitting.glob('group-*')):
        if int(folder.name.removeprefix('group-')) not in audit_groups:
            continue
        summary = completed(folder)
        group = summary['group']
        fit, _ = old_records(group, 'fit')
        split = verify_split(read_json(SOURCES / 'split-manifest.json'))
        np.testing.assert_array_equal(fit['ids'], np.asarray(split['fit']))
        raw_cal = load_records(folder / 'calibration-original-records.npz')
        partition_path = read_json(folder / 'config.json')['partition_manifest_sha256']
        candidates = list((ROOT / 'outputs/experiments/round15/runs').glob('preparation-*/partition-manifest.json'))
        preparation = next((path.parent for path in candidates if digest(path) == partition_path), None)
        if preparation is None:
            raise ValueError('Fitted calibration partition is not backed by its grouped preparation manifest.')
        with np.load(preparation / 'development-indices.npz', allow_pickle=False) as saved:
            calibration_rows = saved['calibration'].copy()
        original_development, _ = old_records(group, 'development')
        np.testing.assert_array_equal(raw_cal['ids'], original_development['ids'][calibration_rows])
        np.testing.assert_array_equal(raw_cal['targets'], original_development['targets'][calibration_rows])
        np.testing.assert_array_equal(raw_cal['groups'], original_development['groups'][calibration_rows])
        cutoffs = read_json(folder / 'cutoffs.json')
        for name, answer in independent_old_answers(raw_cal, group).items():
            expected_cutoff = np.partition(answer['scores'][0], int(np.ceil(.9 * len(raw_cal['ids']))) - 1)[int(np.ceil(.9 * len(raw_cal['ids']))) - 1]
            np.testing.assert_allclose(cutoffs[name], expected_cutoff, rtol=0, atol=1e-10)
            thresholds_verified += 1
        bank, meta = load_npz(folder / 'train-reference.npz')
        approved = np.asarray(verify_split(read_json(SOURCES / 'split-manifest.json'))['train'])
        np.testing.assert_array_equal(bank['ids'], approved)
        x = bank['pooled'].astype(np.float64)
        x /= np.sqrt(np.square(x).sum(-1))[:, None]
        proto = np.stack([x[bank['targets'] == c].mean(0) for c in range(10)])
        proto /= np.sqrt(np.square(proto).sum(-1))[:, None]
        np.testing.assert_allclose(proto, bank['prototypes'], rtol=0, atol=1e-14)
        for auxiliary in summary['auxiliaries']:
            arrays, _ = load_npz(folder / auxiliary / 'auxiliary-predictions.npz')
            main, aux = fit['logits'][0], arrays['fit_logits']
            base = independent_base(main, fit['pooled'])
            signals = np.stack([independent_signals(main[v], aux[v]) for v in range(2)])
            full = np.concatenate((base, signals), axis=-1)
            predictions = {'R0': main.argmax(-1), 'main': main.argmax(-1),
                            'average': ((independent_probabilities(main) + independent_probabilities(aux)) / 2).argmax(-1)}
            for name in ('R0', 'main', 'average'):
                bundle = joblib.load(folder / auxiliary / f'{name}.joblib')
                values = (base if name == 'R0' else full).reshape(-1, 4 if name == 'R0' else 8)
                y = (predictions[name] != fit['targets']).astype(np.uint8)
                np.testing.assert_array_equal(bundle['train_ids'], fit['ids'])
                if bundle['errors_sha256'] != array_digest(y):
                    raise ValueError('Answer-specific LR targets do not match its actual predicted answer.')
                np.testing.assert_allclose(values.mean(0), bundle['scaler'].mean_, rtol=0, atol=2e-12)
                np.testing.assert_allclose(values.var(0), bundle['scaler'].var_, rtol=1e-12, atol=2e-10)
                standardized = (values - bundle['scaler'].mean_) / bundle['scaler'].scale_
                difference = expit(independent_lr(bundle, values)) - y.reshape(-1)
                gradient = standardized.T @ difference / len(values) + bundle['model'].coef_[0] / (.1 * len(fit['ids']))
                residual = float(max(np.abs(gradient).max(), abs(difference.mean())))
                if residual > 2e-5 or float(bundle['scaler'].n_samples_seen_) != len(fit['ids']):
                    raise ValueError('Fixed paired LR objective or Scaler Fit boundary failed independent reconstruction.')
                residuals.append({'group': group, 'auxiliary': auxiliary, 'answer': name, 'gradient_max': residual})
            directory = folder / auxiliary
            bundles = {name: joblib.load(directory / f'{name}.joblib') for name in ('R0', 'main', 'average')}
            cal_main, cal_features = raw_cal['logits'][0], raw_cal['pooled']
            base = independent_base(cal_main, cal_features)
            risk = independent_lr(bundles['R0'], base)
            msp = independent_probabilities(cal_main).max(-1)
            signals = np.stack([independent_anomaly(cal_features[v], cal_main[v].argmax(1), proto) for v in range(2)])
            gates = read_json(directory / 'gates.json')
            if gates['risk']['risk_threshold'] != read_json(FITTING / f'group-{group}/calibration.json')['call_threshold']:
                raise ValueError('Existing risk call threshold was changed during round15.')
            for gate_name, signal in (('probe', signals), ('random-probe', np.stack([independent_random(raw_cal['ids'])] * 2))):
                independently_calibrated, calls, probes = independent_gate(risk, msp, signal)
                for name, value in independently_calibrated.items():
                    if isinstance(value, float):
                        np.testing.assert_allclose(gates[gate_name][name], value, rtol=0, atol=1e-10)
                    elif gates[gate_name][name] != value:
                        raise ValueError(f'Calibration-only conservative gate mismatch: {gate_name}/{name}')
            all_calibration, _ = load_npz(directory / 'calibration-all-main.npz')
            cal_aux = all_calibration['auxiliary_logits']
            for gate_name in ('risk', 'probe', 'all'):
                for rule in ('main', 'average'):
                    saved, meta = load_npz(directory / f'calibration-{gate_name}-{rule}.npz')
                    np.testing.assert_array_equal(saved['main_logits'], cal_main)
                    np.testing.assert_array_equal(saved['pooled'], cal_features)
                    if meta['ids_sha256'] != array_digest(raw_cal['ids']):
                        raise ValueError('Clean acceptance threshold used another calibration inclusion.')
                    rebuilt = independent_new_answer(cal_main, cal_features, cal_aux, raw_cal['ids'], bundles, proto,
                                                       gate_name, gates[gate_name], rule, saved['auxiliary_logits'],saved['called'],saved['probe'])
                    for key in ('called', 'probe', 'predictions'):
                        np.testing.assert_array_equal(saved[key], rebuilt[key])
                    np.testing.assert_allclose(saved['scores'], rebuilt['scores'], rtol=0, atol=1e-10)
                    cutoff = np.sort(rebuilt['scores'][0])[int(np.ceil(.9 * len(raw_cal['ids']))) - 1]
                    np.testing.assert_allclose(cutoffs[f'{auxiliary}/{gate_name}/{rule}'], cutoff, rtol=0, atol=1e-10)
                    if gate_name == 'probe' and ((saved['called'].sum(1) > int(.25 * len(raw_cal['ids']))).any()
                                                or (saved['probe'].sum(1) > int(.05 * len(raw_cal['ids']))).any()):
                        raise ValueError('Actual conditional calibration forward exceeded a fixed gate quota.')
                    thresholds_verified += 1
            for gate_name in ('random-probe', 'offline-risk', 'offline-probe', 'offline-random-probe'):
                for rule in ('main', 'average'):
                    rebuilt = independent_new_answer(cal_main, cal_features, cal_aux, raw_cal['ids'], bundles, proto,
                                                       gate_name, gates.get(gate_name, gates['probe']), rule)
                    cutoff = np.sort(rebuilt['scores'][0])[int(np.ceil(.9 * len(raw_cal['ids']))) - 1]
                    np.testing.assert_allclose(cutoffs[f'{auxiliary}/{gate_name}/{rule}'], cutoff, rtol=0, atol=1e-9)
                    thresholds_verified += 1
        trajectory.add('group_audited', group=group)
    return complete(output, {'kind': config['kind'], 'pass': True, 'LR_gradients': residuals,
                    'Train_only_prototypes_verified': True, 'actual_answer_labels_verified': True,
                    'calibration_gates_and_clean_cutoffs_independently_recomputed': thresholds_verified}, trajectory)


def audit_evaluation(evaluation, fitting, output, domains):
    config = {'kind': 'round15-independent-evaluation-audit-v1', 'source_sha256': bindings([Path(__file__)]),
              'domain_manifests': {p.parent.relative_to(evaluation).as_posix(): digest(p)
                    for d in domains for p in (evaluation / d).glob('group-*/manifest.json')}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    fields, methods, correction_identities, max_score = 0, 0, 0, 0.
    for domain in domains:
        for folder in sorted((evaluation / domain).glob('group-*')):
            summary = completed(folder)
            group = summary['group']
            raw = load_records(folder / 'original-records.npz')
            ids, targets, main, h = raw['ids'], raw['targets'], raw['logits'][0], raw['pooled']
            reference, _ = load_npz(folder / 'Current-decisions.npz')
            bank, _ = load_npz(fitting / f'group-{group}/train-reference.npz')
            old_answers = independent_old_answers(raw, group)
            cutoffs = read_json(fitting / f'group-{group}/cutoffs.json')
            if domain != 'selection':
                evaluation_config = read_json(folder / 'config.json')
                if not evaluation_config['seal_sha256']:
                    raise ValueError('Final evaluation was performed without the all-five pre-scoring seal.')
            for name in summary['methods']:
                saved, metadata = load_npz(folder / (name.replace('/', '__') + '-decisions.npz'))
                np.testing.assert_array_equal(saved['ids'], ids)
                np.testing.assert_array_equal(saved['targets'], targets)
                auxiliary_logits = raw['logits'][1]
                if '/' in name:
                    auxiliary, gate_name, answer_rule = name.split('/')
                    aux, _ = load_npz(folder / f'{auxiliary}-full-logits.npz')
                    auxiliary_logits = aux['logits']
                    directory = fitting / f'group-{group}' / auxiliary
                    bundles = {n: joblib.load(directory / f'{n}.joblib') for n in ('R0', 'main', 'average')}
                    gates = read_json(directory / 'gates.json')
                    rebuilt = independent_new_answer(main, h, auxiliary_logits, ids, bundles, bank['prototypes'],
                               gate_name, gates.get(gate_name, gates['probe']), answer_rule, saved.get('auxiliary_logits'),
                               saved['called'],saved['probe'])
                else:
                    rebuilt = old_answers[name]
                for key in ('called', 'probe', 'predictions'):
                    np.testing.assert_array_equal(rebuilt[key], saved[key])
                for key, tolerance in (('scores', 1e-10), ('class_probabilities', 1e-14), ('error_probabilities', 1e-14)):
                    np.testing.assert_allclose(rebuilt[key], saved[key], rtol=0, atol=tolerance)
                max_score = max(max_score, float(np.abs(rebuilt['scores']-saved['scores']).max()))
                errors = saved['predictions'] != targets
                np.testing.assert_array_equal(errors, saved['errors'])
                np.testing.assert_allclose(summary['metrics'][name]['M'],
                     np.mean([summary['metrics'][name][v]['risk_at_90'] for v in ('clean','augmented')]), rtol=0, atol=1e-15)
                for v, view in enumerate(('clean', 'augmented')):
                    point = summary['metrics'][name][view]
                    order = verify_point(point, saved, v, ids, targets, main, auxiliary_logits, reference, cutoffs[name])
                    expected_curve = np.cumsum(errors[v, order], dtype=np.int64) / np.arange(1, len(ids) + 1)
                    with np.load(folder / (name.replace('/', '__')+'-risk-coverage.npz'), allow_pickle=False) as curves:
                        np.testing.assert_array_equal(curves['coverage'], np.arange(1,len(ids)+1)/len(ids))
                        np.testing.assert_array_equal(curves['risk'][v], expected_curve)
                    correction_identities += 1
                    fields += len(ids)
                methods += 1
            trajectory.add('evaluation_group_audited', group=group, domain=domain)
            print({'audit_domain': domain, 'group': group, 'methods': len(summary['methods'])}, flush=True)
    return complete(output, {'kind': config['kind'], 'pass': True, 'score_fields': fields, 'method_groups': methods,
                     'accepted_error_identities': correction_identities, 'maximum_formula_score_delta': max_score,
                     'actual_predictions_and_error_labels_verified': True}, trajectory)


def audit_statistics(evaluation, analysis, output):
    source = completed(analysis)
    config = {'kind': 'round15-independent-statistics-audit-v1', 'source_sha256': bindings([Path(__file__)]),
              'analysis_manifest_sha256': digest(analysis / 'manifest.json')}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    maximum = 0.
    for domain, stats in source['domains'].items():
        folder = analysis / domain
        with np.load(folder / 'draws.npz', allow_pickle=False) as saved:
            risk_draws, accuracy_draws, inverse, labels, ids = [saved[n].copy() for n in ('risk', 'accuracy', 'group_inverse', 'group_labels', 'ids')]
        seed_counts, group_counts = np.load(folder / 'seed-counts.npy', mmap_mode='r'), np.load(folder / 'group-counts.npy', mmap_mode='r')
        rng = np.random.default_rng(20261183)
        strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        for draw in range(10000):
            np.testing.assert_array_equal(seed_counts[draw], rng.multinomial(5, np.full(5, .2)))
            for rows in strata:
                np.testing.assert_array_equal(group_counts[draw, rows], rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows))))
        # Independently replay every draw for the predeclared comparisons, using group-error totals and rejected tails.
        names = stats['methods']
        selected_name = source['recipe']
        selected_aux, _, selected_output = selected_name.split('/')
        reconstructed = np.zeros_like(risk_draws)
        acc = np.zeros_like(accuracy_draws)
        for s in range(5):
            for m, name in enumerate(names):
                actual = selected_name if name == 'Selected' else f'{selected_aux}/all/{selected_output}' if name == 'Selected-always' else 'MSP' if name == 'Main-answer' else name
                arrays, _ = load_npz(evaluation / domain / f'group-{s+1}' / (actual.replace('/', '__') + '-decisions.npz'))
                for v in range(2):
                    order = independent_ranking(ids, arrays['scores'][v])[::-1]
                    tail = order[:max(1, int(np.ceil(.25 * len(ids))))]
                    group_sizes = np.bincount(inverse, minlength=len(labels))
                    group_errors = np.bincount(inverse, weights=arrays['errors'][v], minlength=len(labels))
                    for begin in range(0, 10000, 64):
                        stop = min(10000, begin+64)
                        active = np.flatnonzero(seed_counts[begin:stop, s])
                        if not len(active):
                            continue
                        counts = np.asarray(group_counts[begin:stop][active], np.int64)
                        n = counts @ group_sizes
                        keep = np.ceil(.9*n).astype(np.int64)
                        reject = n-keep
                        chosen = tail if np.all(counts[:, inverse[tail]].sum(1) >= reject) else order
                        w = counts[:, inverse[chosen]]
                        preceding = w.cumsum(1)-w
                        rejected = np.clip(reject[:,None]-preceding, 0, w)
                        all_errors = counts @ group_errors
                        retained = all_errors-rejected @ arrays['errors'][v, chosen].astype(np.int64)
                        seed_weight = seed_counts[begin:stop, s][active]/5
                        reconstructed[begin+active,m,v] += retained/keep*seed_weight
                        acc[begin+active,m,v] += (1-all_errors/n)*seed_weight
            print({'statistics_audit_domain': domain, 'seed': s+1}, flush=True)
        reconstructed[:,:,2] = reconstructed[:,:,:2].mean(2)
        acc[:,:,2] = acc[:,:,:2].mean(2)
        maximum = max(maximum, float(np.abs(reconstructed-risk_draws).max()))
        np.testing.assert_allclose(reconstructed, risk_draws, rtol=0, atol=1e-13)
        np.testing.assert_allclose(acc, accuracy_draws, rtol=0, atol=1e-13)
        for name, comparison in stats['comparisons'].items():
            ref = name.split(' minus ')[1]
            a, b = names.index('Selected'), names.index(ref)
            for j, metric in enumerate(('clean','augmented','M')):
                row = comparison[metric]
                values = np.asarray([p['Selected']['M']-p[ref]['M'] if metric == 'M' else
                                     p['Selected'][metric]['risk_at_90']-p[ref][metric]['risk_at_90'] for p in stats['points']])
                np.testing.assert_array_equal(values, row['per_seed'])
                ci = values.mean()+np.array([-1,1])*t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5)
                np.testing.assert_allclose(values.mean(), row['mean'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(values.std(ddof=1), row['sd'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(ci, row['t95'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(np.quantile(reconstructed[:,a,j]-reconstructed[:,b,j],[.025,.975]), row['hierarchical95'], rtol=0, atol=1e-13)
            for j, metric in enumerate(('clean','augmented','mean')):
                row = comparison['accuracy_'+metric]
                values = np.asarray([np.mean([p['Selected'][v]['accuracy']-p[ref][v]['accuracy'] for v in ('clean','augmented')])
                                     if metric == 'mean' else p['Selected'][metric]['accuracy']-p[ref][metric]['accuracy']
                                     for p in stats['points']])
                np.testing.assert_array_equal(values, row['per_seed'])
                ci = values.mean()+np.array([-1,1])*t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5)
                np.testing.assert_allclose(ci, row['t95'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(values.mean(), row['mean'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(values.std(ddof=1), row['sd'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(np.quantile(acc[:,a,j]-acc[:,b,j],[.025,.975]), row['hierarchical95'], rtol=0, atol=1e-13)
        trajectory.add('statistics_domain_verified', domain=domain)
    def upper(row):
        return max(row['t95'][1], row['hierarchical95'][1])
    def lower(row):
        return min(row['t95'][0], row['hierarchical95'][0])
    new = source['domains']['stl-new']['comparisons']
    history = all(source['domains'][d]['comparisons']['Selected minus Current']['M']['mean'] <= 0 for d in ('cinic-valid','stl'))
    current, msp = new['Selected minus Current'], new['Selected minus MSP']
    primary = bool(current['M']['mean'] <= -.002 and upper(current['M']) < 0 and msp['M']['mean'] < 0 and upper(msp['M']) < 0 and history)
    correction = bool(lower(new['Selected minus Main-answer']['accuracy_mean']) > 0 and
                      lower(new['Selected minus Main-answer']['accuracy_clean']) >= -.001) if source['recipe'].endswith('/average') else None
    preservation_by_domain = {d: bool(upper(value['comparisons']['Selected minus Selected-always']['M']) <= .002 and
                                     upper(value['comparisons']['Selected minus Selected-always']['clean']) <= .001)
                              for d,value in source['domains'].items()}
    expected = {'primary_quality_pass': primary, 'historical_mean_non_degradation_pass': history,
                'classification_correction_pass': correction, 'quality_preservation_pass': all(preservation_by_domain.values()),
                'quality_preservation_by_domain': preservation_by_domain,
                'joint_quality_pass': bool(primary and all(preservation_by_domain.values()) and (correction is None or correction))}
    for key, value in expected.items():
        if source['verdict'][key] != value:
            raise ValueError('Final quality verdict differs from independently reconstructed intervals: '+key)
    return complete(output, {'kind':config['kind'],'pass':True,'all_10000_seed_and_group_weights_regenerated':True,
                     'all_risk_and_accuracy_draws_recomputed':True,'maximum_delta':maximum}, trajectory)


def audit_replay(preparation,training,fitting,evaluation,output,domains):
    from scripts.evaluate_pipeline_round15 import domain_images
    from scripts.fit_pipeline_round15 import load_new_aux
    from src.round14_execution import gpu_settings
    from src.round14_pipeline import load_members
    from src.round15_runtime import Runtime
    config={'kind':'round15-real-weight-replay-audit-v1','domains':list(domains),
            'source_sha256':bindings([Path(__file__),ROOT/'src/round15_runtime.py',ROOT/'scripts/evaluate_pipeline_round15.py']),
            'evaluation_manifests':{f'{d}/group-{g}':digest(evaluation/d/f'group-{g}/manifest.json') for d in domains
                                     for g in range(1,6) if (evaluation/d/f'group-{g}/manifest.json').exists()}}
    if (output/'summary.json').exists():
        return completed(output,config)
    trajectory=start(output,config)
    gpu_settings()
    checks=[];max_score=0.
    for domain in domains:
        folders=sorted((evaluation/domain).glob('group-*'))
        if not folders:
            raise ValueError('Real-weight replay domain has no completed evaluation.')
        first_config=read_json(folders[0]/'config.json')
        new_source=None
        if domain=='stl-new':
            candidates=list((ROOT/'outputs/experiments/round15/runs').glob('new-source-*/manifest.json'))
            new_source=next(p.parent for p in candidates if digest(p)==first_config['new_source_manifest_sha256'])
        images,ids,targets,groups,_=domain_images(preparation,domain,new_source)
        for folder in folders:
            summary=completed(folder);group=summary['group']
            members,_,_=load_members(TRAINING,group)
            bank,_=load_npz(fitting/f'group-{group}/train-reference.npz')
            cutoffs=read_json(fitting/f'group-{group}/cutoffs.json')
            for auxiliary in read_json(folder/'config.json')['auxiliaries']:
                model=members['aux-A'] if auxiliary=='original' else load_new_aux(training,group,auxiliary)[0]
                directory=fitting/f'group-{group}'/auxiliary
                bundles={n:joblib.load(directory/f'{n}.joblib') for n in ('R0','main','average')}
                gates=read_json(directory/'gates.json')
                for gate_name in ('risk','probe','all'):
                    for rule in ('main','average'):
                        name=f'{auxiliary}/{gate_name}/{rule}'
                        saved,_=load_npz(folder/(name.replace('/','__')+'-decisions.npz'))
                        runtime=Runtime(members['main'],model,bundles,bank['prototypes'],gates[gate_name],rule,cutoffs[name])
                        for view in range(2):
                            chosen=np.unique(np.r_[np.flatnonzero(saved['called'][view])[:1],np.flatnonzero(~saved['called'][view])[:1]])
                            for index in chosen:
                                actual=runtime.infer(torch.from_numpy(images[view,index:index+1]),always=gate_name=='all',record=True)
                                for key in ('predictions','called','probe','accepted'):
                                    np.testing.assert_array_equal(actual[key],saved[key][view,index:index+1])
                                score_delta=float(np.abs(actual['scores']-saved['scores'][view,index:index+1]).max())
                                max_score=max(max_score,score_delta)
                                np.testing.assert_allclose(actual['scores'],saved['scores'][view,index:index+1],rtol=2e-5,atol=3e-4)
                                np.testing.assert_allclose(actual['class_probabilities'],saved['class_probabilities'][view,index:index+1],rtol=2e-5,atol=3e-5)
                                checks.append({'domain':domain,'group':group,'method':name,'view':view,
                                               'original_id':int(ids[index]),'called':bool(actual['called'][0]),'max_score_delta':score_delta})
                if auxiliary!='original':
                    del model,runtime
                    torch.cuda.empty_cache()
            del members
            torch.cuda.empty_cache()
            trajectory.add('real_group_replayed',domain=domain,group=group)
            print({'real_weight_replay':domain,'group':group},flush=True)
        del images
    write_json(output/'requests.json',checks)
    return complete(output,{'kind':config['kind'],'pass':True,'requests':len(checks),'maximum_score_delta':max_score,
                    'actual_auxiliary_subset_and_CPU_decisions_verified':True,'small_real_inputs_only':True},trajectory)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('training','fit','evaluation','statistics','replay'))
    for name in ('preparation','training','fitting','evaluation','analysis','output'):
        parser.add_argument('--'+name,type=Path,required=name=='output')
    parser.add_argument('--domains',nargs='+',default=['selection'])
    parser.add_argument('--groups',type=int,nargs='+',default=[1,2])
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage=='training':
            audit_training(args.preparation.resolve(),args.training.resolve(),args.output.resolve(),tuple(args.groups))
        elif args.stage=='fit':
            audit_fit(args.fitting.resolve(),args.output.resolve(),tuple(args.groups))
        elif args.stage=='evaluation':
            audit_evaluation(args.evaluation.resolve(),args.fitting.resolve(),args.output.resolve(),args.domains)
        elif args.stage=='statistics':
            audit_statistics(args.evaluation.resolve(),args.analysis.resolve(),args.output.resolve())
        else:
            audit_replay(args.preparation.resolve(),args.training.resolve(),args.fitting.resolve(),args.evaluation.resolve(),args.output.resolve(),args.domains)
