"""Fit-only final-error detectors and protected early-rejection budgets.

Every detector score is P(the original final classifier is wrong). Deployment
features use only layer3; final outputs belong to separate diagnostic forwards.
"""

import copy
import warnings

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


SUMMARY_NAMES = ('msp', 'entropy', 'logit_margin')
LR_SETTINGS = {'C': 1., 'l1_ratio': 0., 'solver': 'lbfgs', 'max_iter': 5000,
               'tol': 1e-6, 'class_weight': None}


def _binary_vector(value, name, n=None):
    array = np.asarray(value)
    if array.ndim != 1 or (n is not None and len(array) != n) or not np.isin(array, [0, 1]).all():
        raise ValueError(f'Expected an aligned binary {name} vector.')
    return array.astype(bool)


def _feature_matrix(x, family, allow_empty=False):
    if family not in ('D1', 'D2', 'D3'):
        raise ValueError('Detector family must be D1, D2 or D3.')
    x = np.asarray(x, dtype=np.float64)
    dimension = 3 if family == 'D1' else 259
    if (x.ndim != 2 or x.shape[1] != dimension or not np.isfinite(x).all()
            or (not allow_empty and not len(x))):
        raise ValueError(f'Expected finite N by {dimension} {family} features.')
    return x


def summary_features(logits):
    """Return float64 MSP, entropy and raw top-two logit margin, in that order."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError('Expected finite N by C logits with C >= 2.')
    shifted = z - z.max(axis=1, keepdims=True)
    log_p = shifted - logsumexp(shifted, axis=1, keepdims=True)
    p = np.exp(log_p)
    top_two = np.sort(z, axis=1)[:, -2:]
    return np.column_stack((p.max(axis=1), -(p * log_p).sum(axis=1),
                            top_two[:, 1] - top_two[:, 0]))


def early_features(layer3_pooled, logits):
    """Concatenate the 256-dimensional layer3 GAP vector and three summaries."""
    h = np.asarray(layer3_pooled, dtype=np.float64)
    summaries = summary_features(logits)
    if h.shape != (len(summaries), 256) or not np.isfinite(h).all():
        raise ValueError('Expected aligned finite N by 256 layer3 pooled features.')
    return np.column_stack((h, summaries))


def fit_detector(x, y_error, weights, family='D1', seed=42, epochs=None, *, epoch_callback=None):
    """Fit only supplied rows; label 1 means an error by the frozen final head.

    The returned dict is pickle/joblib serializable. Its scaler is fitted with
    the same supplied sample weights as its detector. No class balancing is used.
    """
    x = _feature_matrix(x, family)
    y = _binary_vector(y_error, 'final-error', len(x))
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.shape != (len(x),) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0
            or len(np.unique(y[weights > 0])) != 2):
        raise ValueError('Training requires finite nonnegative weights and both weighted error classes.')
    if family != 'D3' and (epochs is not None or epoch_callback is not None):
        raise ValueError('epochs applies only to D3.')
    scaler = StandardScaler().fit(x, sample_weight=weights)
    bundle = {'family': family, 'target': 'final_error', 'scaler': scaler,
              'seed': int(seed), 'epochs': None, 'samples': len(x), 'errors': int(y.sum()),
              'sample_weight_sum': float(weights.sum())}
    if family == 'D3':
        return _fit_mlp(bundle, scaler.transform(x), y, weights, epochs, epoch_callback)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        try:
            model = LogisticRegression(**LR_SETTINGS).fit(scaler.transform(x), y,
                                                         sample_weight=weights)
        except ConvergenceWarning as error:
            raise RuntimeError('Final-error logistic regression did not converge.') from error
    if int(model.n_iter_.max()) >= LR_SETTINGS['max_iter']:
        raise RuntimeError('Final-error logistic regression exhausted its iteration budget.')
    bundle['model'] = model
    return bundle


def _fit_mlp(bundle, x, y, weights, epochs, callback):
    epochs = 100 if epochs is None else epochs
    if (not isinstance(epochs, (int, np.integer)) or isinstance(epochs, bool)
            or not 1 <= epochs <= 100):
        raise ValueError('D3 requires an integer epoch count between 1 and 100.')
    rng = np.random.default_rng(bundle['seed'])
    features = torch.from_numpy(x.astype(np.float32))
    labels = torch.from_numpy(y.astype(np.float32))
    sample_weights = torch.from_numpy(weights.astype(np.float32))
    # CPU-only fitting avoids touching CUDA RNGs; fork_rng restores the caller's
    # CPU state even if a callback or a training operation raises an exception.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(bundle['seed'])
        model = torch.nn.Sequential(torch.nn.Linear(259, 32, device='cpu', dtype=torch.float32),
                                    torch.nn.ReLU(),
                                    torch.nn.Linear(32, 1, device='cpu', dtype=torch.float32))
        bundle['model'] = model
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        normalizer = float(weights.mean())
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(x))
            for start in range(0, len(order), 256):
                rows = order[start:start + 256]
                optimizer.zero_grad(set_to_none=True)
                logits = model(features[rows]).flatten()
                losses = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, labels[rows], reduction='none')
                loss = (losses * sample_weights[rows]).mean() / normalizer
                if not torch.isfinite(loss):
                    raise RuntimeError('D3 training produced a nonfinite weighted BCE.')
                loss.backward()
                optimizer.step()
            bundle['epochs'] = epoch
            model.eval()
            if callback is not None:
                # The callback receives the live bundle; deepcopy retained checkpoints.
                callback(epoch, bundle)
        model.eval().requires_grad_(False)
    return bundle


def predict_error(bundle, x):
    """Return P(final_error), preserving the caller's row order."""
    if bundle.get('target') != 'final_error':
        raise ValueError('Expected a detector explicitly fitted for final_error.')
    x = _feature_matrix(x, bundle['family'], allow_empty=True)
    if not len(x):
        return np.empty(0, dtype=np.float64)
    transformed = bundle['scaler'].transform(x)
    model = bundle['model']
    if bundle['family'] == 'D3':
        with torch.inference_mode():
            logits = model(torch.from_numpy(transformed.astype(np.float32))).flatten()
            score = torch.sigmoid(logits).numpy().astype(np.float64)
    else:
        positive = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(positive) != 1:
            raise ValueError('Detector has no unambiguous final-error class.')
        score = np.asarray(model.predict_proba(transformed)[:, positive[0]], dtype=np.float64)
    if not np.isfinite(score).all() or (score < 0).any() or (score > 1).any():
        raise ValueError('Detector must return finite final-error probabilities.')
    return score


def reject_cutoff(scores, rho):
    """Calibrate score >= tau to reject at most floor(rho*N), with whole ties.

    None explicitly disables rejection for rho=0. A positive quota too small
    for the highest-scoring tie group yields the next float above that score.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()
            or not np.isfinite(rho) or not 0 <= rho <= 1):
        raise ValueError('Expected nonempty error probabilities and rho in [0, 1].')
    if rho == 0:
        return None
    budget = int(np.floor(rho * len(scores)))
    descending = np.sort(scores)[::-1]
    if budget == 0:
        return float(np.nextafter(descending[0], np.inf))
    boundary = descending[budget - 1]
    if int((scores >= boundary).sum()) <= budget:
        return float(boundary)
    return float(np.nextafter(boundary, np.inf))


def shared_reject_cutoff(clean_scores, augmented_scores, rho):
    """Use the stricter of two separately budgeted development-view cutoffs."""
    clean = reject_cutoff(clean_scores, rho)
    augmented = reject_cutoff(augmented_scores, rho)
    if len(clean_scores) != len(augmented_scores):
        raise ValueError('Development views must contain the same original-image count.')
    return None if clean is None else max(clean, augmented)


def budget_acceptance(ids, final_scores, early_rejected, counts=None, coverage=.9):
    """Accept ceil(coverage*N) survivor copies by (final error score, ID).

    Early rejects remain rejected. None denotes insufficient survivors or an
    empty resample. Without counts this returns a boolean mask; with integer
    bootstrap multiplicities it returns aligned accepted multiplicities. Copies
    of the last ID may be split to meet the exact offline budget. This ranking
    is an offline evaluation rule, never a deployment decision rule.
    """
    ids = np.asarray(ids)
    scores = np.asarray(final_scores, dtype=np.float64)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or scores.shape != ids.shape):
        raise ValueError('Expected aligned scores and unique integer original-image IDs.')
    rejected = _binary_vector(early_rejected, 'early-rejected', len(ids))
    if not np.isfinite(scores[~rejected]).all():
        raise ValueError('All survivor final scores must be finite; early-reject scores may be absent.')
    if not np.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError('coverage must be in [0, 1].')
    if counts is None:
        multiplicities = np.ones(len(ids), dtype=np.int64)
    else:
        multiplicities = np.asarray(counts)
        if (multiplicities.shape != ids.shape or not np.issubdtype(multiplicities.dtype, np.number)
                or not np.isfinite(multiplicities).all() or (multiplicities < 0).any()
                or not np.equal(multiplicities, np.floor(multiplicities)).all()):
            raise ValueError('Bootstrap counts must be aligned nonnegative integers.')
        multiplicities = multiplicities.astype(np.int64)
    total = int(multiplicities.sum())
    target = int(np.ceil(coverage * total))
    if total == 0 or int(multiplicities[~rejected].sum()) < target:
        return None
    survivors = np.flatnonzero(~rejected)
    order = survivors[np.lexsort((ids[survivors], scores[survivors]))]
    prior_count = np.cumsum(multiplicities[order]) - multiplicities[order]
    selected = np.zeros(len(ids), dtype=np.int64)
    selected[order] = np.clip(target - prior_count, 0, multiplicities[order])
    return selected.astype(bool) if counts is None else selected


def risk90(ids, final_scores, y_error, early_rejected=None, counts=None, coverage=.9):
    """Risk at an exact offline acceptance budget with every early reject protected."""
    y = _binary_vector(y_error, 'final-error', len(ids))
    rejected = np.zeros(len(y), dtype=bool) if early_rejected is None else early_rejected
    selected = budget_acceptance(ids, final_scores, rejected, counts=counts, coverage=coverage)
    if selected is None or not selected.sum():
        return None
    return float(np.dot(selected.astype(np.int64), y.astype(np.int64)) / selected.sum())


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def error_metrics(y_error, scores):
    """Final-error AP/AUROC, probability Brier/BCE, and 15 equal-width-bin ECE.

    Ranking metrics are explicitly undefined for empty or single-class inputs.
    Probability calibration metrics still apply to a nonempty single-class set.
    """
    y = _binary_vector(y_error, 'final-error')
    score = np.asarray(scores, dtype=np.float64)
    if (score.shape != y.shape or not np.isfinite(score).all()
            or (score < 0).any() or (score > 1).any()):
        raise ValueError('Expected aligned finite final-error probabilities in [0, 1].')
    reason = 'empty' if not len(y) else 'single_class' if len(np.unique(y)) < 2 else None
    bucket = np.minimum((score * 15).astype(int), 14)
    counts = np.bincount(bucket, minlength=15)
    score_sum = np.bincount(bucket, weights=score, minlength=15)
    error_sum = np.bincount(bucket, weights=y.astype(float), minlength=15)
    clipped = np.clip(score, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    return {'samples': len(y), 'errors': int(y.sum()),
            'error_prevalence': _ratio(int(y.sum()), len(y)),
            'error_average_precision': float(average_precision_score(y, score)) if reason is None else None,
            'error_auroc': float(roc_auc_score(y, score)) if reason is None else None,
            'binary_brier': float(np.mean((score - y) ** 2)) if len(y) else None,
            'bce': float(-np.mean(y * np.log(clipped) + (~y) * np.log1p(-clipped))) if len(y) else None,
            'ece_15_equal_width': _ratio(float(np.abs(score_sum - error_sum).sum()), len(y)),
            'bucket_counts': counts.tolist(), 'undefined_reason': reason}


def acceptance_metrics(y_error, accepted):
    """Rejection is the positive error-detection decision; acceptance risk is separate."""
    y = _binary_vector(y_error, 'final-error')
    accept = _binary_vector(accepted, 'accepted', len(y))
    tp, fp = int((y & ~accept).sum()), int((~y & ~accept).sum())
    fn, tn = int((y & accept).sum()), int((~y & accept).sum())
    return {'samples': len(y), 'accepted': tn + fn, 'accepted_errors': fn,
            'rejected_errors': tp, 'rejected_correct': fp, 'accepted_correct': tn,
            'coverage': _ratio(tn + fn, len(y)), 'risk': _ratio(fn, tn + fn),
            'automatic_accuracy': _ratio(tn, tn + fn),
            'leaked_errors_per_1000': _ratio(1000 * fn, len(y)),
            'takeovers_per_1000': _ratio(1000 * (tp + fp), len(y)),
            'error_detection_precision': _ratio(tp, tp + fp),
            'error_detection_recall': _ratio(tp, tp + fn),
            'error_detection_f1': _ratio(2 * tp, 2 * tp + fp + fn),
            'rejected_correct_fraction': _ratio(fp, tp + fp),
            'correct_rejection_rate': _ratio(fp, tn + fp)}


def train_mlp_curve(x, y_error, weights, validation_x, validation_y,
                    validation_ids, baseline_msp_scores, seed=42, max_epochs=100,
                    *, training_ids=None):
    """Run one inner-training pass and select a checkpoint on two inner views.

    validation_x/y/MSP scores use shape (2, N, features)/(2, N)/(2, N),
    ordered clean then augmented. The only selection rule is minimum inner M
    with clean risk increase <=0.001 relative to MSP, ties to the earlier epoch.
    The result has curve, selected_epoch, selected_bundle and final_bundle.
    None selected_epoch denotes no eligible epoch. Final_bundle is diagnostic;
    outer fitting must start again and use selected_epoch on all outer rows.

    Training rows are clean then augmented blocks when training_ids is supplied;
    each epoch then includes separate training-view metrics and exact risk@90.
    Without those IDs only pooled training calibration/ranking is returned.
    """
    x = _feature_matrix(x, 'D3')
    y = _binary_vector(y_error, 'final-error', len(x))
    val_x = np.asarray(validation_x, dtype=np.float64)
    val_y = np.asarray(validation_y)
    ids = np.asarray(validation_ids)
    baseline = np.asarray(baseline_msp_scores, dtype=np.float64)
    n = len(ids)
    if (val_x.shape != (2, n, 259) or val_y.shape != (2, n)
            or baseline.shape != (2, n) or not n):
        raise ValueError('Expected two aligned nonempty inner validation views.')
    baseline_risks = []
    for view in range(2):
        _feature_matrix(val_x[view], 'D3')
        error_metrics(val_y[view], baseline[view])
        baseline_risks.append(risk90(ids, baseline[view], val_y[view]))
    train_ids = None if training_ids is None else np.asarray(training_ids)
    if train_ids is not None and len(x) != 2 * len(train_ids):
        raise ValueError('Training IDs must align with two equal-sized training view blocks.')
    result = {'curve': [], 'selected_epoch': None, 'selected_bundle': None,
              'selected_M': None, 'selected_clean_delta': None,
              'baseline_msp_risks': baseline_risks}

    def evaluate(epoch, bundle):
        train_score = predict_error(bundle, x)
        point = {'epoch': epoch, 'train_combined': error_metrics(y, train_score), 'validation': []}
        if train_ids is not None:
            size = len(train_ids)
            point['train'] = []
            for view in range(2):
                rows = slice(view * size, (view + 1) * size)
                metric = error_metrics(y[rows], train_score[rows])
                metric['risk_at_90'] = risk90(train_ids, train_score[rows], y[rows])
                point['train'].append(metric)
        risks = []
        for view in range(2):
            score = predict_error(bundle, val_x[view])
            metric = error_metrics(val_y[view], score)
            metric['risk_at_90'] = risk90(ids, score, val_y[view])
            risks.append(metric['risk_at_90'])
            point['validation'].append(metric)
        clean_delta = risks[0] - baseline_risks[0]
        mean_risk = float(np.mean(risks))
        eligible = clean_delta <= .001
        point.update({'M': mean_risk, 'clean_delta': clean_delta, 'eligible': bool(eligible)})
        result['curve'].append(point)
        if eligible and (result['selected_M'] is None or mean_risk < result['selected_M']):
            result.update({'selected_epoch': epoch, 'selected_bundle': copy.deepcopy(bundle),
                           'selected_M': mean_risk, 'selected_clean_delta': clean_delta})

    result['final_bundle'] = fit_detector(x, y, weights, family='D3', seed=seed,
        epochs=max_epochs, epoch_callback=evaluate)
    return result
