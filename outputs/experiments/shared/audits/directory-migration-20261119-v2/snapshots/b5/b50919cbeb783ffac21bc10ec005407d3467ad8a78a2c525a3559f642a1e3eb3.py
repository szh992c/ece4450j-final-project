"""Weighted C training, frozen decisions and paired uncertainty for round three."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import torch

from .geometry_reliability import normalized_vectors, retention_at_coverage
from .reliability_features import make_reliability_features
from .reliability_model import FIT_SETTINGS
from .rm_evaluation import weighted_metrics
from .round2_reliability import MODEL_COLUMNS, class_distance_signals, feature_matrix, fixed_views, stability_signals
from .train_reliability import metrics_table
from .validation_cache import array_sha256


METHODS = ('Constant', 'MSP', 'Margin', 'Prototype-only', 'C-Clean', 'C-Augmented', 'D-Clean')
PAIRS = [('C-Augmented', 'C-Clean'), ('C-Clean', 'D-Clean'), ('C-Augmented', 'D-Clean'),
         ('C-Clean', 'Prototype-only'), ('C-Augmented', 'Prototype-only')]
DRAW_METRICS = ('error_auroc', 'aurc', 'risk_at_90pct_coverage', 'frozen_coverage', 'frozen_risk',
                'frozen_accepted_errors')
BOOTSTRAP_SEED = 20261116


def paired_training_weights(clean_ids, augmented_ids):
    clean, augmented = np.asarray(clean_ids), np.asarray(augmented_ids)
    if (clean.ndim != 1 or not len(clean) or not np.issubdtype(clean.dtype, np.integer)
            or not np.issubdtype(augmented.dtype, np.integer) or np.any(clean < 0)
            or len(np.unique(clean)) != len(clean) or not np.array_equal(clean, augmented)):
        raise ValueError('Require one ordered clean/augmented pair per unique original ID.')
    return np.full(2 * len(clean), .5)


def fit_augmented(prior, clean, augmented):
    weights = paired_training_weights(clean['original_image_id'], augmented['original_image_id'])
    np.testing.assert_array_equal(clean['targets'], augmented['targets'])
    x = np.concatenate([clean['features'], augmented['features']])
    y = np.concatenate([clean['correct'], augmented['correct']])
    if x.shape != (len(y), 8) or not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Require eight finite features and both binary correctness classes.')
    scaler = prior['scaler']
    np.testing.assert_allclose(scaler.mean_, clean['features'].mean(axis=0), atol=1e-12, rtol=0)
    if scaler.n_samples_seen_ != len(clean['correct']):
        raise ValueError('Scaler must be fit only on the original clean RM training set.')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**FIT_SETTINGS).fit(scaler.transform(x)[:, MODEL_COLUMNS['C']], y,
                                                       sample_weight=weights)
    if model.n_iter_.max() >= FIT_SETTINGS['max_iter']:
        raise RuntimeError('Augmented correctness model did not converge.')
    return {'scaler': scaler, 'models': {'C-Clean': prior['models']['C'], 'C-Augmented': model,
                                        'D-Clean': prior['models']['D']},
            'columns': {'C-Clean': MODEL_COLUMNS['C'], 'C-Augmented': MODEL_COLUMNS['C'],
                        'D-Clean': MODEL_COLUMNS['D']},
            'constant_probability': float(clean['correct'].mean()), 'train_originals': len(clean['correct']),
            'train_rows': len(y), 'weight_sum': float(weights.sum()),
            'clean_errors': int((1-clean['correct']).sum()), 'augmented_errors': int((1-augmented['correct']).sum())}


def score_features(bundle, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 8 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require eight finite feature columns.')
    z = bundle['scaler'].transform(x)
    probabilities = {'Constant': np.full(len(x), bundle['constant_probability']), 'MSP': x[:, 0]}
    probabilities.update({name: model.predict_proba(z[:, bundle['columns'][name]])[:, 1]
                          for name, model in bundle['models'].items()})
    scores = {name: 1 - probabilities[name] if name in probabilities else
              -x[:, 2] if name == 'Margin' else -x[:, 3] for name in METHODS}
    return scores, probabilities


def freeze_cutoffs(scores):
    thresholds = {}
    for name, values in scores.items():
        s = np.asarray(values, dtype=float)
        if s.ndim != 1 or not len(s) or not np.isfinite(s).all():
            raise ValueError('Threshold calibration requires finite nonempty score vectors.')
        thresholds[name] = float(np.sort(s)[int(np.ceil(.9 * len(s))) - 1])
    return thresholds


def fixed_decisions(correct, scores, cutoff, msp):
    y, s, p = np.asarray(correct), np.asarray(scores, dtype=float), np.asarray(msp, dtype=float)
    if (y.ndim != 1 or not len(y) or s.shape != y.shape or p.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all()
            or not np.isfinite(p).all() or not np.isfinite(cutoff)):
        raise ValueError('Require aligned binary correctness and finite scores/probabilities/cutoff.')
    accepted, errors = s <= cutoff, y == 0
    tp, fp = int((~accepted & errors).sum()), int((~accepted & ~errors).sum())
    fn, tn = int((accepted & errors).sum()), int((accepted & ~errors).sum())
    return {'frozen_coverage': float(accepted.mean()), 'frozen_risk': fn / int(accepted.sum()) if accepted.any() else None,
            'frozen_risk_undefined_reason': None if accepted.any() else 'No accepted images.',
            'frozen_accepted_errors': fn, 'frozen_rejected_correct': fp,
            'frozen_error_precision': tp/(tp+fp) if tp+fp else None,
            'frozen_error_recall': tp/(tp+fn) if tp+fn else None,
            'frozen_error_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'confusion_error_positive': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn},
            'high_msp_errors': int(((p >= .99) & errors).sum()),
            'high_msp_errors_rejected_frozen': int(((p >= .99) & errors & ~accepted).sum())}


def stratified_counts(classes, repeats=2000, seed=BOOTSTRAP_SEED):
    labels = np.asarray(classes)
    if labels.ndim != 1 or not len(labels) or repeats < 1:
        raise ValueError('Require nonempty class labels and positive bootstrap repetitions.')
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    rng, result = np.random.default_rng(seed), np.empty((repeats, len(labels)), dtype=np.int32)
    for start in range(0, repeats, 100):
        size = min(100, repeats-start)
        indices = np.concatenate([g[rng.integers(len(g), size=(size, len(g)))] for g in groups], axis=1)
        offsets = np.arange(size)[:, None] * len(labels)
        result[start:start+size] = np.bincount((indices+offsets).ravel(), minlength=size*len(labels)).reshape(size, -1)
    return result


def bootstrap_metrics(correct, scores, thresholds, counts):
    y = np.asarray(correct)
    draws = np.empty((len(counts), len(scores), len(DRAW_METRICS)))
    for j, (name, score) in enumerate(scores.items()):
        accept = np.asarray(score) <= thresholds[name]
        for start in range(0, len(counts), 100):
            c = counts[start:start+100]
            accepted = c @ accept.astype(float)
            errors = c @ (accept * (1-y)).astype(float)
            risk = np.divide(errors, accepted, out=np.full(len(c), np.nan), where=accepted != 0)
            draws[start:start+len(c), j] = np.column_stack([
                weighted_metrics(y, score, c), accepted/c.sum(axis=1), risk, errors])
    return draws


def interval(values):
    finite = np.isfinite(values)
    return {'ci95': np.quantile(values[finite], [.025, .975]).tolist() if finite.any() else None,
            'undefined_replicates': int((~finite).sum())}


def evaluate(records, bundle, thresholds, counts):
    x, y = records['features'], records['correct']
    scores, probabilities = score_features(bundle, x)
    metrics = metrics_table(y, scores, probabilities)
    for name, score in scores.items():
        accept90 = retention_at_coverage(score)
        metrics[name].update(fixed_decisions(y, score, thresholds[name], x[:, 0]))
        metrics[name].update(error_average_precision=float(average_precision_score(1-y, score)),
                             accepted_errors_at_90pct=float(accept90 @ (1-y)),
                             rejected_correct_at_90pct=float((1-accept90) @ y),
                             high_msp_errors_rejected_at_90pct=float((1-accept90) @ ((x[:, 0] >= .99) & (y == 0))))
    draws = bootstrap_metrics(y, scores, thresholds, counts)
    comparisons = {}
    for a, b in PAIRS:
        comparisons[f'{a} minus {b}'] = {}
        for j, key in enumerate(DRAW_METRICS):
            av, bv = metrics[a][key], metrics[b][key]
            comparisons[f'{a} minus {b}'][key] = {
                'delta': av-bv if av is not None and bv is not None else None,
                **interval(draws[:, METHODS.index(a), j]-draws[:, METHODS.index(b), j])}
    for i, name in enumerate(METHODS):
        metrics[name]['bootstrap_ci'] = {key: interval(draws[:, i, j]) for j, key in enumerate(DRAW_METRICS)}
    return scores, metrics, comparisons, draws


def collect_features(model, bank, pixels, ids, targets, device, progress=None):
    """Predict original and four fixed views; labels never enter feature computation."""
    if len(pixels) != len(ids) or len(targets) != len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Require aligned unique original IDs, pixels and targets.')
    logits, pooled, changed, base_hashes, view_hashes = [], [], [], [], []
    captured = []
    hook = model.fc.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().cpu().numpy().copy()))
    try:
        with torch.inference_mode():
            for start in range(0, len(ids), 128):
                batch = pixels[start:start+128]
                views = fixed_views(batch)
                captured.clear()
                logits.append(model((batch*2-1).to(device)).cpu().numpy())
                pooled.append(captured.pop())
                changed.append(np.stack([model((views[:, j]*2-1).to(device)).cpu().numpy() for j in range(4)], axis=1))
                captured.clear()
                base_hashes.extend([array_sha256(p.numpy()) for p in batch])
                view_hashes.extend([[array_sha256(v.numpy()) for v in row] for row in views])
                if progress:
                    progress(min(start+128, len(ids)), len(ids))
    finally:
        hook.remove()
    logits, pooled, changed = np.concatenate(logits), np.concatenate(pooled), np.concatenate(changed)
    predicted = logits.argmax(axis=1)
    sim = normalized_vectors(pooled) @ bank['prototypes'].T
    own = sim[np.arange(len(ids)), predicted].copy()
    sim[np.arange(len(ids)), predicted] = -np.inf
    prototype = own-sim.max(axis=1)
    distances = class_distance_signals(bank, pooled, predicted, ids, device=device)
    stability = stability_signals(logits, changed)
    x = feature_matrix(make_reliability_features(logits, pooled), prototype, distances, stability)
    return {'original_image_id': np.asarray(ids), 'targets': np.asarray(targets), 'predicted_labels': predicted,
            'correct': (predicted == targets).astype(np.uint8), 'features': x, 'logits': logits,
            'pooled_features': pooled, 'transformed_logits': changed,
            'base_pixel_sha256': np.array(base_hashes), 'transformed_pixel_sha256': np.array(view_hashes),
            'class_mean_distances': distances['class_mean_distances']}
