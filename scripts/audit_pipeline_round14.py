"""Independent source components, LR objectives, score/risk and saved-draw replay."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import t
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_data_leakage import ThreeBandIndex, perceptual_hash
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.round14_data import read_json, array_digest, verify_split
from src.round14_pipeline import load_records, source_rows, paired_images, frozen_runtime, verify_member_states
from src.round14_reliability import METHODS
from src.round14_execution import bounded_round_directory, finish_stage, gpu_settings, start_audit, verify_completed


def independent_probabilities(logits):
    values = np.asarray(logits, np.float64)
    exp = np.exp(values - values.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def independent_base(logits, pooled):
    z = np.asarray(logits, np.float64)
    p = independent_probabilities(z)
    top = np.sort(z, axis=-1)
    return np.stack((p.max(-1), -(p * np.log(np.maximum(p, 1e-300))).sum(-1),
                     top[..., -1] - top[..., -2], np.sqrt(np.square(pooled.astype(np.float64)).sum(-1))), axis=-1)


def independent_signals(main, auxiliary):
    main, auxiliary = np.asarray(main, np.float64), np.asarray(auxiliary, np.float64)
    p, q = independent_probabilities(main), independent_probabilities(auxiliary)
    prediction = main.argmax(-1)
    rows = np.arange(len(prediction))
    support = q[rows, prediction]
    competitors = auxiliary.copy()
    competitors[rows, prediction] = -np.inf
    margin = auxiliary[rows, prediction] - competitors.max(-1)
    midpoint = (p + q) / 2
    js = .5 * (np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(midpoint, 1e-300)), axis=-1)
               + np.sum(q * np.log(np.maximum(q, 1e-300) / np.maximum(midpoint, 1e-300)), axis=-1))
    return np.column_stack((support, margin, np.maximum(js, 0.), auxiliary.argmax(-1) == prediction))


def independent_features(records):
    base = independent_base(records['logits'][0], records['pooled'])
    result = {'R0': base, 'RM-Clean': base[:1]}
    for member, suffix in ((1, 'A'), (2, 'B')):
        signals = np.stack([independent_signals(records['logits'][0, view], records['logits'][member, view]) for view in range(2)])
        result['R1-' + suffix] = np.concatenate((base, signals), axis=-1)
    return result


def independent_lr(bundle, values):
    x = (values - bundle['scaler'].mean_) / bundle['scaler'].scale_
    return x @ bundle['model'].coef_[0] + bundle['model'].intercept_[0]


def independent_scores(records, bundles, threshold, routing_calls=None):
    z = records['logits'][0].astype(np.float64)
    p = independent_probabilities(z)
    top = np.sort(z, axis=-1)
    g = np.square(p).sum(-1)
    scores = {'MSP': 1 - p.max(-1), 'Margin': top[..., -2] - top[..., -1],
              'DOCTOR': (1 - g) / g, 'Entropy': -(p * np.log(np.maximum(p, 1e-300))).sum(-1)}
    x = independent_features(records)
    for name in ('R0', 'R1-A', 'R1-B', 'RM-Clean'):
        value = independent_lr(bundles[name], x['R0'] if name == 'RM-Clean' else x[name])
        scores[name] = 1 - expit(value) if name == 'RM-Clean' else value
    called = scores['R0'] > threshold
    if routing_calls is not None:
        recorded_calls = np.asarray(routing_calls, bool)
        mismatch = called != recorded_calls
        if recorded_calls.shape != called.shape or np.any(np.abs(scores['R0'][mismatch] - threshold) > 1e-10):
            raise ValueError('Saved routing differs from independent logits beyond floating-point equality.')
        called = recorded_calls.copy()
    for member, suffix in enumerate(('A', 'B')):
        score = scores['R0'].copy()
        for view in range(2):
            mask = called[view]
            if mask.any():
                aux = (records['conditional_logits'][member, view, mask] if 'conditional_logits' in records
                       else records['logits'][member + 1, view, mask])
                signals = independent_signals(z[view, mask], aux)
                score[view, mask] = independent_lr(bundles['R1-' + suffix], np.column_stack((x['R0'][view, mask], signals)))
        scores['C25-' + suffix] = score
    ensemble = independent_probabilities(records['logits']).mean(0)
    ensemble_prediction = ensemble.argmax(-1)
    scores['Deep Ensemble'] = 1 - ensemble.max(-1)
    main_errors = (z.argmax(-1) != records['targets']).astype(np.uint8)
    errors = {m: main_errors.copy() for m in METHODS}
    errors['Deep Ensemble'] = (ensemble_prediction != records['targets']).astype(np.uint8)
    return np.stack([scores[m] for m in METHODS]), np.stack([errors[m] for m in METHODS]), called


def audit_lr(bundle, values, errors, ids):
    name = bundle['method']
    rows = values.reshape(-1, values.shape[-1])
    y = (1 - errors[:1]).reshape(-1) if name == 'RM-Clean' else errors.reshape(-1)
    mean, variance = rows.mean(0), rows.var(0)
    np.testing.assert_array_equal(bundle['train_ids'], ids)
    np.testing.assert_allclose(bundle['scaler'].mean_, mean, rtol=0, atol=2e-12)
    np.testing.assert_allclose(bundle['scaler'].var_, variance, rtol=1e-12, atol=2e-10)
    np.testing.assert_allclose(bundle['scaler'].scale_, np.where(variance == 0, 1, np.sqrt(variance)), rtol=1e-12, atol=1e-11)
    if float(bundle['scaler'].n_samples_seen_) != len(ids):
        raise ValueError('Scaler sample total is not the original Fit count.')
    standardized = (rows - mean) / bundle['scaler'].scale_
    difference = expit(standardized @ bundle['model'].coef_[0] + bundle['model'].intercept_[0]) - y
    c = 1. if name == 'RM-Clean' else .1
    gradient = standardized.T @ difference / len(rows) + bundle['model'].coef_[0] / (c * len(ids))
    residual = float(max(np.abs(gradient).max(), abs(difference.mean())))
    if residual > 2e-5:
        raise ValueError(f'Independent fixed weighted L2 gradient failed: {name}, {residual}')
    return residual


def audit_sources(sources, output):
    output = bounded_round_directory(output)
    source = verify_run(sources)
    trajectory = start_audit(output, 'round14-independent-source-audit-execution-v1', {'sources': sources})
    records = read_json(sources / 'all-origins.json')
    parents = list(range(len(records)))
    exact, index = {}, ThreeBandIndex()

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        i, j = find(i), find(j)
        parents[max(i, j)] = min(i, j)

    images = {'cifar': np.load(sources / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False),
              'cinic': np.load(sources / 'cinic-pixels.npy', mmap_mode='r', allow_pickle=False),
              'stl': np.load(sources / 'stl-pixels.npy', mmap_mode='r', allow_pickle=False)}
    old_components = None
    for i, row in enumerate(records):
        pixels = images['cifar'][i] if i < 74000 else images['cinic'][i - 74000] if i < 284000 else images['stl'][i - 284000]
        sha = hashlib.sha256(pixels.tobytes()).hexdigest()
        value = perceptual_hash(pixels)
        if sha != row['pixel_sha256'] or f'{value:016x}' != row['phash64']:
            raise ValueError('Independent original RGB/pHash reconstruction mismatch.')
        for neighbor in index.neighbors(value):
            union(i, neighbor)
        if sha in exact:
            union(i, exact[sha])
        else:
            exact[sha] = i
        index.add(value)
        if i == 283999:
            old_components = np.array([find(j) for j in range(284000)], np.int64)
        if (i + 1) % 10000 == 0:
            print({'source_audit': i + 1}, flush=True)
            trajectory.add('source_progress', originals=i + 1)
    independent = np.array([find(i) for i in range(len(records))], np.int64)
    with np.load(sources / 'all-groups.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(independent, saved['combined_groups'])
        np.testing.assert_array_equal(old_components, saved['old_groups'])
    classes, datasets = defaultdict(set), defaultdict(set)
    for i, row in enumerate(records):
        group = int(independent[i])
        classes[group].add(row['label'])
        datasets[group].add(row['dataset'])
    split = read_json(sources / 'split-manifest.json')
    verify_split(split)
    old_classes, old_datasets = defaultdict(set), defaultdict(set)
    for i, row in enumerate(records[:284000]):
        group = int(old_components[i])
        old_classes[group].add(row['label'])
        old_datasets[group].add(row['dataset'])
    owners = {}
    for name, ids in split['indices'].items():
        for i in ids:
            group = int(old_components[i])
            if old_datasets[group] != {'CIFAR10/train'} or len(old_classes[group]) != 1:
                raise ValueError('Retained CIFAR training group touches old external/class conflict.')
            if group in owners and owners[group] != name:
                raise ValueError('Training/Validation/Fit/holdout near-duplicate leakage.')
            owners[group] = name
    cinic_owners = {}
    for part in ('train', 'valid'):
        included = read_json(sources / f'cinic-{part}-included.json')
        for row in included:
            group = row['group_id']
            allowed = {'CINIC/train', 'CINIC/valid'} if part == 'train' else {'CINIC/valid'}
            if (not old_datasets[group] <= allowed or len(old_classes[group]) != 1
                    or old_classes[group] != {row['label']}):
                raise ValueError('Retained CINIC group touches another source/split or crosses classes.')
            if cinic_owners.setdefault(group, part) != part:
                raise ValueError('A near-duplicate group appears in both retained CINIC development and confirmation.')
    stl_rows = read_json(sources / 'stl-included.json')
    for row in stl_rows:
        group = row['group_id']
        if datasets[group] != {'STL10/test'} or len(classes[group]) != 1:
            raise ValueError('Retained STL component touches any old original/class conflict.')
    counts = {str(c): len({r['group_id'] for r in stl_rows if r['label'] == c}) for c in range(10) if c != 6}
    if counts != source['stl_independent_groups_per_class'] or min(counts.values()) < 400:
        raise ValueError('STL pre-scoring source cardinality gate changed.')
    # Independently verify official STL transpose, mapping and Pillow resize.
    root = Path(__file__).resolve().parents[1]
    official_md5 = {'stl10_binary.tar.gz': '91f7769df0f17e558f3565bffb0c7dfb',
                    'test_X.bin': '7f263ba9f9e0b06b93213547f721ac82',
                    'test_y.bin': '36f9794fa4beb8a2c72628de14fa638e'}
    for name, expected in official_md5.items():
        path = root / 'data/stl10' / (name if name.endswith('.gz') else 'stl10_binary/' + name)
        if (digest(path, 'md5') != expected or digest(path) != source['stl_source']['files'][name]['sha256']
                or path.stat().st_size != source['stl_source']['files'][name]['bytes']):
            raise ValueError('Official STL archive/test binary MD5, SHA-256 or size changed.')
    native = np.fromfile(root / 'data/stl10/stl10_binary/test_X.bin', np.uint8).reshape(8000, 3, 96, 96)
    native = native.transpose(0, 1, 3, 2).transpose(0, 2, 3, 1)
    labels = np.fromfile(root / 'data/stl10/stl10_binary/test_y.bin', np.uint8).astype(np.int64) - 1
    mapping = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4, 5: 5, 6: 7, 8: 8, 9: 9}
    candidate = [row for row in records if row['dataset'] == 'STL10/test']
    for row in candidate:
        original = row['stl_test_id']
        expected = np.asarray(Image.fromarray(native[original]).convert('RGB').resize((32, 32), Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(expected, images['stl'][row['pixel_row']])
        if mapping[int(labels[original])] != row['label']:
            raise ValueError('STL independent official mapping mismatch.')
    summary = {'kind': 'round14-independent-source-audit-v1', 'pass': True, 'originals': len(records),
               'independent_three_band_components_exact': True, 'training_boundaries_group_isolated': True,
               'cinic_development_confirmation_groups_isolated': True, 'official_stl_md5_sha256_reverified': True,
               'stl_independent_groups_per_class': counts, 'stl_official_binary_resize_mapping_recomputed': True,
               'source_summary_sha256': digest(sources / 'summary.json'), 'auditor_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    return summary


def audit_fitting(sources, training, fitting, output, replay=True):
    output = bounded_round_directory(output)
    verify_completed(fitting)
    trajectory = start_audit(output, 'round14-independent-fit-audit-execution-v1',
                             {'sources': sources, 'training': training, 'fitting': fitting})
    split = read_json(sources / 'split-manifest.json')
    fit_pixels, fit_ids, fit_targets, fit_groups = source_rows(sources, 'fit')
    dev_pixels, dev_ids, dev_targets, dev_groups = source_rows(sources, 'cinic-train')
    residuals, replays = {}, []
    for group in range(1, 6):
        folder = fitting / f'group-{group}'
        verify_run(folder)
        records = load_records(folder / 'fit-records.npz')
        np.testing.assert_array_equal(records['ids'], split['indices']['fit'])
        for name, expected in [('ids', fit_ids), ('targets', fit_targets), ('groups', fit_groups)]:
            np.testing.assert_array_equal(records[name], expected)
        features = independent_features(records)
        errors = (records['logits'][0].argmax(-1) != records['targets']).astype(np.uint8)
        bundles = {m: joblib.load(folder / f'{m}.joblib') for m in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
        for name, bundle in bundles.items():
            if (bundle['primary_seed'] != 100 * group + 42 or bundle['split_sha256'] != digest(sources / 'split-manifest.json')
                    or bundle['auxiliary_seed'] != (100 * group + 43 if name == 'R1-A' else 100 * group + 44 if name == 'R1-B' else None)):
                raise ValueError('Fitted member seed/role/split mismatch.')
            residuals[f'{group}/{name}'] = audit_lr(bundle, features[name], errors, records['ids'])
        calibration = read_json(folder / 'calibration.json')
        dev = load_records(folder / 'calibration-records.npz')
        for name, expected in [('ids', dev_ids), ('targets', dev_targets), ('groups', dev_groups)]:
            np.testing.assert_array_equal(dev[name], expected)
        if (calibration['fit_samples'] != len(fit_ids) or calibration['development_samples'] != len(dev_ids)
                or calibration['fit_ids_sha256'] != array_digest(fit_ids)
                or calibration['development_ids_sha256'] != array_digest(dev_ids)):
            raise ValueError('Fitting/calibration actual IDs or cardinality differ from the source manifest.')
        raw_r0 = independent_lr(bundles['R0'], independent_features(dev)['R0'])
        from src.round14_reliability import feature_matrices, lr_score
        matrix = feature_matrices(dev['logits'], dev['pooled'])['R0']
        np.testing.assert_allclose(matrix, independent_features(dev)['R0'], rtol=0, atol=1e-12)
        deployed_r0 = lr_score(bundles['R0'], matrix.reshape(-1, 4))[0].reshape(2, -1)
        np.testing.assert_allclose(raw_r0, deployed_r0, rtol=0, atol=1e-10)
        exact_calls = deployed_r0 > calibration['call_threshold']
        np.testing.assert_array_equal(exact_calls, dev['conditional_called'])
        scores, _, called = independent_scores(dev, bundles, calibration['call_threshold'], exact_calls)
        np.testing.assert_array_equal(called, dev['conditional_called'])
        r0 = scores[METHODS.index('R0')]
        expected = max(sorted(row)[int(np.ceil(.75 * len(row))) - 1] for row in r0)
        if abs(expected - calibration['call_threshold']) > 1e-10:
            raise ValueError('R0 development two-view order statistic mismatch.')
        if np.any(called.mean(1) > .25):
            raise ValueError('Either development view exceeds the fixed 25% call budget.')
        for index, method in enumerate(METHODS):
            cutoff = np.sort(scores[index, 0])[int(np.ceil(.9 * len(dev['ids']))) - 1]
            if abs(cutoff - calibration['cutoffs'][method]) > 1e-10:
                raise ValueError('Acceptance cutoff is not development-clean-only order statistic.')
        if replay:
            runtime, _, states = frozen_runtime(training, fitting, group)
            pixels, ids = dev_pixels, dev_ids
            # A few clean and augmented called/uncalled originals per seed.
            for view in range(2):
                selected = np.unique(np.r_[np.flatnonzero(called[view])[:3], np.flatnonzero(~called[view])[:3]])
                images = paired_images(pixels[selected], ids[selected])
                for method in ('MSP', 'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Deep Ensemble'):
                    answer = runtime.infer(torch.from_numpy(images[view]), method)
                    np.testing.assert_allclose(answer['final_score'], scores[METHODS.index(method), view, selected], rtol=2e-5, atol=3e-4)
                    if method.startswith('C25'):
                        np.testing.assert_array_equal(answer['called'], called[view, selected])
                    replays.append({'group': group, 'view': view, 'method': method, 'ids': ids[selected].tolist(),
                                    'calls': int(answer['called'].sum())})
            verify_member_states(runtime, states)
            del runtime
            torch.cuda.empty_cache()
        trajectory.add('fit_calibration_audited', group=group)
    summary = {'kind': 'round14-independent-fitted-audit-v1', 'pass': True, 'LR_models': 20,
               'gradient_residuals': residuals, 'maximum_gradient_residual': max(residuals.values()),
               'scaler_fit_only': True, 'labels_member_roles_and_thresholds_recomputed': True,
               'real_weight_reload_replays': replays, 'fitting_summary_sha256': digest(fitting / 'summary.json'),
               'auditor_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    return summary


def independent_ranking(ids, score):
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    return np.lexsort((keys, score))


def audit_evaluation(evaluation, fitting, output):
    output = bounded_round_directory(output)
    source = verify_completed(evaluation)
    trajectory = start_audit(output, 'round14-independent-evaluation-audit-execution-v1',
                             {'evaluation': evaluation, 'fitting': fitting})
    score_count, max_delta = 0, 0.
    for domain, entries in source['domains'].items():
        for group in range(1, 6):
            folder = evaluation / domain / f'group-{group}'
            verify_run(folder)
            raw = load_records(folder / 'records.npz')
            bundles = {name: joblib.load(fitting / f'group-{group}/{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
            calibration = read_json(fitting / f'group-{group}/calibration.json')
            scores, errors, called = independent_scores(raw, bundles, calibration['call_threshold'], raw['conditional_called'])
            with np.load(folder / 'scores.npz', allow_pickle=False) as saved:
                for name in ('ids', 'targets', 'groups'):
                    np.testing.assert_array_equal(saved[name], raw[name])
                np.testing.assert_array_equal(saved['methods'], np.array(METHODS))
                max_delta = max(max_delta, float(np.abs(scores - saved['scores']).max()))
                np.testing.assert_allclose(scores, saved['scores'], rtol=0, atol=1e-10)
                np.testing.assert_array_equal(errors, saved['errors'])
                np.testing.assert_array_equal(called, saved['called'])
                np.testing.assert_array_equal(called, raw['conditional_called'])
                np.testing.assert_array_equal(saved['scores'][METHODS.index('R0')] > calibration['call_threshold'], called)
                main_probability = independent_probabilities(raw['logits'][0])
                ensemble_probability = independent_probabilities(raw['logits']).mean(0)
                np.testing.assert_allclose(saved['class_probabilities'], np.stack((main_probability, ensemble_probability)),
                                           rtol=0, atol=1e-12)
                expected_predictions = np.stack([ensemble_probability.argmax(-1) if method == 'Deep Ensemble'
                                                 else raw['logits'][0].argmax(-1) for method in METHODS])
                np.testing.assert_array_equal(saved['predictions'], expected_predictions)
                probability = np.empty_like(scores)
                for index, name in enumerate(METHODS):
                    probability[index] = (scores[index] if name in ('MSP', 'Deep Ensemble', 'RM-Clean')
                                          else scores[METHODS.index('MSP')] if name in ('Margin', 'Entropy')
                                          else scores[index] / (1 + scores[index]) if name == 'DOCTOR'
                                          else expit(scores[index]))
                np.testing.assert_allclose(probability, saved['error_probabilities'], rtol=0, atol=1e-12)
                if np.any(raw['conditional_logits'][:, ~called] != 0):
                    raise ValueError('Uncalled auxiliary placeholders were populated.')
                with np.load(folder / 'risk-coverage.npz', allow_pickle=False) as curves:
                    np.testing.assert_array_equal(curves['methods'], np.array(METHODS))
                    np.testing.assert_array_equal(curves['coverage'], np.arange(1, len(raw['ids']) + 1) / len(raw['ids']))
                    recorded_curves = curves['risk'].copy()
                for method, name in enumerate(METHODS):
                    for view in range(2):
                        # Reconstruct values independently, then apply exact
                        # ordering/cutoff to the verified deployed float64 score.
                        # A difference of one ULP at a boundary must not change
                        # the specified strict/equal decision of that score.
                        deployed_score = saved['scores'][method, view]
                        order = independent_ranking(raw['ids'], deployed_score)
                        keep = int(np.ceil(.9 * len(order)))
                        mask = np.zeros(len(order), bool)
                        mask[order[:keep]] = True
                        np.testing.assert_array_equal(mask, saved['ranked_accepted'][method, view])
                        np.testing.assert_array_equal(deployed_score <= calibration['cutoffs'][name], saved['frozen_accepted'][method, view])
                        point = entries[group - 1]['metrics'][name][('clean', 'augmented')[view]]
                        count = int(errors[method, view, mask].sum())
                        if point['accepted'] != keep or point['accepted_errors'] != count or abs(point['risk_at_90'] - count / keep) > 1e-14:
                            raise ValueError('Independent accepted-set risk numerator/denominator mismatch.')
                        risk_curve = np.cumsum(errors[method, view, order]) / np.arange(1, len(order) + 1)
                        np.testing.assert_array_equal(recorded_curves[method, view], risk_curve)
                        aurc = float(risk_curve.mean())
                        if abs(aurc - point['aurc']) > 1e-14:
                            raise ValueError('Independent hash-ranked AURC mismatch.')
                        if (point['total_errors'] != int(errors[method, view].sum())
                                or abs(point['accuracy'] - (1 - errors[method, view].mean())) > 1e-14):
                            raise ValueError('Independent classification accuracy/error count mismatch.')
                        if len(np.unique(errors[method, view])) == 2:
                            if abs(roc_auc_score(errors[method, view], deployed_score) - point['error_auroc']) > 1e-13:
                                raise ValueError('Independent error AUROC mismatch.')
                        elif point['error_auroc'] is not None:
                            raise ValueError('Single error class must have undefined AUROC.')
                        p = probability[method, view]
                        y = errors[method, view]
                        expected_calibration = {
                            'brier': float(np.square(p - y).mean()),
                            'nll': float(-(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1))).mean()),
                            'ece15': independent_ece(y, p)}
                        for calibration_metric, value in expected_calibration.items():
                            if abs(value - point['error_calibration'][calibration_metric]) > 1e-12:
                                raise ValueError('Independent error-probability calibration mismatch.')
                        frozen = deployed_score <= calibration['cutoffs'][METHODS[method]]
                        fixed = point['frozen']
                        if (fixed['accepted'] != int(frozen.sum()) or fixed['errors'] != int(y[frozen].sum())
                                or abs(fixed['coverage'] - frozen.mean()) > 1e-14):
                            raise ValueError('Independent frozen threshold count/coverage mismatch.')
                        expected_risk = float(y[frozen].mean()) if frozen.any() else None
                        if ((expected_risk is None) != (fixed['risk'] is None)
                                or expected_risk is not None and abs(expected_risk - fixed['risk']) > 1e-14):
                            raise ValueError('Independent frozen threshold risk mismatch.')
                    point_M = entries[group - 1]['metrics'][METHODS[method]]['M']
                    expected_M = np.mean([entries[group - 1]['metrics'][METHODS[method]][view]['risk_at_90']
                                          for view in ('clean', 'augmented')])
                    if abs(point_M - expected_M) > 1e-14:
                        raise ValueError('The recorded M does not average its two domain risks.')
                for family, p in [('main', main_probability), ('Deep Ensemble', ensemble_probability)]:
                    for view, name in enumerate(('clean', 'augmented')):
                        y = raw['targets']
                        expected = {'accuracy': float((p[view].argmax(-1) == y).mean()),
                                    'ece15': independent_ece((p[view].argmax(-1) == y).astype(np.uint8), p[view].max(-1)),
                                    'nll': float(-np.log(np.clip(p[view, np.arange(len(y)), y], 1e-15, 1)).mean()),
                                    'multiclass_brier': float(np.square(p[view] - np.eye(10)[y]).sum(-1).mean())}
                        for key, value in expected.items():
                            if abs(value - entries[group - 1]['classification'][family][name][key]) > 1e-12:
                                raise ValueError('Independent classification probability metric mismatch.')
            score_count += scores.size
            trajectory.add('evaluation_group_audited', domain=domain, group=group)
            print({'audited_domain': domain, 'group': group}, flush=True)
    summary = {'kind': 'round14-independent-evaluation-audit-v1', 'pass': True, 'score_values': score_count,
               'max_score_delta': max_delta, 'every_acceptance_and_risk_recomputed': True,
               'actual_conditional_logits_used': True, 'ensemble_own_errors_recomputed': True,
               'evaluation_summary_sha256': digest(evaluation / 'summary.json'), 'auditor_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    return summary


def audit_statistics(evaluation, analysis, output):
    output = bounded_round_directory(output)
    source = verify_completed(analysis)
    verify_completed(evaluation)
    if source['evaluation_summary_sha256'] != digest(evaluation / 'summary.json'):
        raise ValueError('Statistics are detached from the completed evaluation.')
    trajectory = start_audit(output, 'round14-independent-statistics-audit-execution-v1',
                             {'evaluation': evaluation, 'analysis': analysis})
    max_delta, fields = 0., 0
    for domain in ('cinic-valid', 'stl'):
        stats = source['domains'][domain]
        folder = analysis / domain
        with np.load(folder / 'draws.npz', allow_pickle=False) as saved:
            recorded = saved['risks'].copy()
            inverse, ids, labels = saved['group_inverse'].copy(), saved['original_ids'].copy(), saved['group_labels'].copy()
            group_ids = saved['group_ids'].copy()
            np.testing.assert_array_equal(saved['methods'], np.array(METHODS))
        seed_counts = np.load(folder / 'seed-counts.npy', mmap_mode='r')
        group_counts = np.load(folder / 'group-counts.npy', mmap_mode='r')
        if recorded.shape != (10000, len(METHODS), 3) or seed_counts.shape != (10000, 5) or group_counts.shape != (10000, len(labels)):
            raise ValueError('The fixed 10,000-draw hierarchical scope changed.')
        # Check actual multinomial draws with an independent generation pass.
        rng = np.random.default_rng(20261172)
        strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        for draw in range(10000):
            np.testing.assert_array_equal(seed_counts[draw], rng.multinomial(5, np.full(5, .2)))
            for rows in strata:
                np.testing.assert_array_equal(group_counts[draw, rows], rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows))))
        counts_total = np.bincount(inverse, minlength=len(labels)).astype(np.int64)
        reconstructed = np.zeros_like(recorded)
        for seed in range(5):
            with np.load(evaluation / domain / f'group-{seed + 1}/scores.npz', allow_pickle=False) as saved:
                scores, errors = saved['scores'].copy(), saved['errors'].copy()
                np.testing.assert_array_equal(saved['ids'], ids)
                np.testing.assert_array_equal(saved['targets'], labels[inverse])
                np.testing.assert_array_equal(saved['groups'], group_ids[inverse])
            for method in range(len(METHODS)):
                for view in range(2):
                    # Independent aggregation uses reverse cumulative rejected tail,
                    # with float64 copy weights and a full tail fallback per batch.
                    order = independent_ranking(ids, scores[method, view])[::-1]
                    tail_size = max(1, int(np.ceil(.25 * len(ids))))
                    tail = order[:tail_size]
                    for start in range(0, 10000, 64):
                        stop = min(10000, start + 64)
                        active = np.flatnonzero(seed_counts[start:stop, seed])
                        if not len(active):
                            continue
                        gc = np.asarray(group_counts[start:stop][active], np.int64)
                        total = gc @ counts_total
                        keep = np.ceil(.9 * total).astype(np.int64)
                        reject = total - keep
                        chosen_tail = tail if np.all(gc[:, inverse[tail]].sum(1) >= reject) else order
                        w = gc[:, inverse[chosen_tail]]
                        preceding = w.cumsum(1) - w
                        rejected = np.clip(reject[:, None] - preceding, 0, w)
                        # Aggregate total errors by original group without using
                        # the production image-multiplicity or risk helpers.
                        group_errors = np.bincount(inverse, weights=errors[method, view], minlength=len(labels))
                        accepted_errors = gc @ group_errors - rejected @ errors[method, view, chosen_tail].astype(np.int64)
                        reconstructed[start + active, method, view] += accepted_errors / keep * seed_counts[start:stop, seed][active] / 5
                    fields += 10000
            print({'statistics_audit': domain, 'completed_seed': seed + 1}, flush=True)
            trajectory.add('statistics_seed_replayed', domain=domain, seed=seed)
        reconstructed[:, :, 2] = reconstructed[:, :, :2].mean(2)
        delta = float(np.abs(recorded - reconstructed).max())
        max_delta = max(max_delta, delta)
        np.testing.assert_allclose(recorded, reconstructed, rtol=0, atol=1e-13)
        points = [read_json(evaluation / domain / f'group-{g}/summary.json')['metrics'] for g in range(1, 6)]
        for comparison, item in stats['comparisons'].items():
            candidate, reference = comparison.split(' minus ')
            a, b = METHODS.index(candidate), METHODS.index(reference)
            for j, metric in enumerate(('clean', 'augmented', 'M')):
                deltas = np.array([p[candidate]['M'] - p[reference]['M'] if metric == 'M' else
                    p[candidate][metric]['risk_at_90'] - p[reference][metric]['risk_at_90'] for p in points])
                mean, sd = deltas.mean(), deltas.std(ddof=1)
                interval = mean + np.array([-1, 1]) * t.ppf(.975, df=4) * sd / np.sqrt(5)
                np.testing.assert_allclose(interval, item[metric]['t95'], rtol=0, atol=1e-14)
                np.testing.assert_allclose(deltas, item[metric]['per_seed'], rtol=0, atol=1e-14)
                np.testing.assert_allclose([mean, sd], [item[metric]['mean'], item[metric]['sd']], rtol=0, atol=1e-14)
                if item[metric]['df'] != 4 or item[metric]['n_seeds'] != 5:
                    raise ValueError('Seed t interval does not use five complete repetitions and df=4.')
                np.testing.assert_allclose(np.quantile(reconstructed[:, a, j] - reconstructed[:, b, j], [.025, .975]),
                                           item[metric]['hierarchical95'], rtol=0, atol=1e-13)
            if reference == 'MSP':
                passed = bool(item['M']['mean'] < 0 and item['M']['t95'][1] < 0 and item['M']['hierarchical95'][1] < 0)
                if item['average_gain_pass'] != passed:
                    raise ValueError('Average gain pass flag differs from the registered comparison.')
            else:
                passed = (max(item['M']['t95'][1], item['M']['hierarchical95'][1]) <= .002
                          and max(item['clean']['t95'][1], item['clean']['hierarchical95'][1]) <= .001)
                if item['quality_preservation_pass'] != bool(passed):
                    raise ValueError('Quality preservation pass flag differs from the registered bounds.')
            expected_degraded = [142 + 100 * i for i, delta in enumerate(item['M']['per_seed']) if delta >= 0]
            if item['degraded_seeds'] != expected_degraded:
                raise ValueError('Non-improving seed accounting differs from the complete differences.')
        for method in METHODS:
            values = np.array([p[method]['M'] for p in points])
            point = stats['method_M'][method]
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)], [point['mean'], point['sd']], rtol=0, atol=1e-14)
        trajectory.add('statistics_domain_audited', domain=domain)
    if (source['average_gain_pass'] != all(source['domains'][domain]['comparisons']['C25-A minus MSP']['average_gain_pass']
                                          for domain in ('cinic-valid', 'stl'))
            or source['quality_preservation_A_pass'] != all(source['domains'][domain]['comparisons']['C25-A minus R1-A']['quality_preservation_pass']
                                                          for domain in ('cinic-valid', 'stl'))):
        raise ValueError('Overall quality flags differ from the two predeclared domains.')
    summary = {'kind': 'round14-independent-hierarchical-statistics-audit-v1', 'pass': True,
               'bootstrap_draws_each': 10000, 'risk_fields_reconstructed': fields, 'maximum_difference': max_delta,
               'all_seed_and_group_draws_regenerated': True, 't_df4_and_percentile_intervals_recomputed': True,
               'analysis_summary_sha256': digest(analysis / 'summary.json'), 'auditor_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    return summary


def independent_ece(labels, probabilities):
    bins = np.minimum(np.floor(probabilities * 15).astype(np.int64), 14)
    return float(sum(abs((labels[bins == index] - probabilities[bins == index]).sum()) / len(labels)
                     for index in range(15)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('sources', 'fit', 'evaluation', 'statistics'))
    parser.add_argument('--sources', type=Path)
    parser.add_argument('--training', type=Path)
    parser.add_argument('--fitting', type=Path)
    parser.add_argument('--evaluation', type=Path)
    parser.add_argument('--analysis', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        gpu_settings()
        if args.stage == 'sources':
            audit_sources(args.sources.resolve(), args.output.resolve())
        elif args.stage == 'fit':
            audit_fitting(args.sources.resolve(), args.training.resolve(), args.fitting.resolve(), args.output.resolve())
        elif args.stage == 'evaluation':
            audit_evaluation(args.evaluation.resolve(), args.fitting.resolve(), args.output.resolve())
        else:
            audit_statistics(args.evaluation.resolve(), args.analysis.resolve(), args.output.resolve())
