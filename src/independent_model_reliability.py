"""Fixed low-dimensional disagreement features; the seed42 answer never changes."""

import warnings

import numpy as np
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .cross_layer_reliability import (MAX_CLEAN_INCREASE, MIN_GAIN, VIEWS, LR_SETTINGS,
                                    cutoff_at_90, pair_metrics, ranked_acceptance)
from .reliability_features import make_reliability_features


METHODS = ('R0', 'R1-43', 'R1-44', 'R2')
BASE_NAMES = ('final_msp', 'final_entropy', 'final_margin', 'final_norm')
SINGLE_NAMES = ('aux_support_probability', 'aux_support_margin', 'aux_final_js', 'aux_final_agree')
DOUBLE_NAMES = ('aux_mean_support_probability', 'aux_min_support_margin',
                'aux_mean_final_js', 'aux_disagreement_fraction')
SCHEMA = 'independent-model-round11-lr-v1'


def _logits(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 10 or not np.isfinite(result).all():
        raise ValueError('Require finite N by 10 CIFAR logits.')
    return result


def auxiliary_signals(final_logits, auxiliary_logits):
    final, auxiliary = _logits(final_logits), _logits(auxiliary_logits)
    if auxiliary.shape != final.shape:
        raise ValueError('Auxiliary logits must align with the original predictions.')
    prediction = final.argmax(1)
    rows = np.arange(len(final))
    log_main = final - logsumexp(final, axis=1, keepdims=True)
    log_aux = auxiliary - logsumexp(auxiliary, axis=1, keepdims=True)
    main, aux = np.exp(log_main), np.exp(log_aux)
    support = aux[rows, prediction]
    competitors = auxiliary.copy()
    competitors[rows, prediction] = -np.inf
    margin = auxiliary[rows, prediction] - competitors.max(1)
    log_mid = np.logaddexp(log_main, log_aux) - np.log(2.)
    js = .5 * ((main * (log_main - log_mid)).sum(1) + (aux * (log_aux - log_mid)).sum(1))
    return np.column_stack((support, margin, np.maximum(js, 0.), auxiliary.argmax(1) == prediction))


def feature_names(method):
    if method not in METHODS:
        raise ValueError('Unknown fixed round-eleven comparator.')
    return BASE_NAMES if method == 'R0' else BASE_NAMES + (DOUBLE_NAMES if method == 'R2' else SINGLE_NAMES)


def features(final_logits, pooled, auxiliary43, auxiliary44):
    base = make_reliability_features(final_logits, pooled)
    a, b = auxiliary_signals(final_logits, auxiliary43), auxiliary_signals(final_logits, auxiliary44)
    double = np.column_stack(((a[:, 0] + b[:, 0]) / 2, np.minimum(a[:, 1], b[:, 1]),
                              (a[:, 2] + b[:, 2]) / 2, ((1 - a[:, 3]) + (1 - b[:, 3])) / 2))
    return {'R0': base, 'R1-43': np.column_stack((base, a)),
            'R1-44': np.column_stack((base, b)), 'R2': np.column_stack((base, double))}


def checked_training(x, errors, ids, method):
    x, errors, ids = np.asarray(x, np.float64), np.asarray(errors), np.asarray(ids)
    if (ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or x.shape != (2, len(ids), len(feature_names(method)))
            or not np.isfinite(x).all() or errors.shape != (2, len(ids))
            or not np.isin(errors, [0, 1]).all() or len(np.unique(errors)) != 2):
        raise ValueError('Training requires unique originals, paired finite inputs and both original-error classes.')
    return x, errors.astype(np.uint8), ids.astype(np.int64)


def fit_lr(x, errors, ids, method):
    x, errors, ids = checked_training(x, errors, ids, method)
    values = x.reshape(-1, x.shape[-1])
    weights = np.full(errors.size, .5)
    scaler = StandardScaler().fit(values, sample_weight=weights)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**LR_SETTINGS).fit(scaler.transform(values), errors.reshape(-1), sample_weight=weights)
    if model.n_iter_.max() >= 5000:
        raise RuntimeError('The fixed LR iteration budget was exhausted.')
    return {'schema': SCHEMA, 'method': method, 'target': 'seed42_final_error',
            'feature_names': feature_names(method), 'model': model, 'scaler': scaler,
            'train_ids': ids.copy(), 'weight_sum': len(ids), 'per_view_weight': .5,
            'settings': dict(LR_SETTINGS), 'auxiliary_seeds': [] if method == 'R0' else
            [43, 44] if method == 'R2' else [int(method[-2:])], 'primary_seed': 42}


def validate_bundle(bundle):
    method = bundle.get('method')
    expected_seeds = [] if method == 'R0' else [43, 44] if method == 'R2' else [43] if method == 'R1-43' else [44]
    if (bundle.get('schema') != SCHEMA or method not in METHODS or bundle.get('target') != 'seed42_final_error'
            or tuple(bundle.get('feature_names', ())) != feature_names(method)
            or bundle.get('settings') != LR_SETTINGS or bundle.get('per_view_weight') != .5
            or bundle.get('primary_seed') != 42 or bundle.get('auxiliary_seeds') != expected_seeds):
        raise ValueError('The deployed LR differs from the fixed round-eleven contract.')
    model, scaler = bundle['model'], bundle['scaler']
    n = len(feature_names(method))
    ids = np.asarray(bundle['train_ids'])
    if (not np.array_equal(model.classes_, [0, 1]) or model.n_features_in_ != n
            or scaler.n_features_in_ != n or ids.ndim != 1 or len(np.unique(ids)) != len(ids)
            or bundle['weight_sum'] != len(ids) or float(scaler.n_samples_seen_) != len(ids)
            or any(model.get_params()[key] != value for key, value in LR_SETTINGS.items())
            or int(model.n_iter_.max()) >= 5000
            or any(not np.isfinite(v).all() for v in (model.coef_, model.intercept_, scaler.mean_, scaler.scale_))):
        raise ValueError('Invalid frozen LR/scaler/training provenance.')
    return method


def predict_score(bundle, x):
    method = validate_bundle(bundle)
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[1] != len(feature_names(method)) or not np.isfinite(x).all():
        raise ValueError('Scoring inputs differ from the frozen feature contract.')
    if not len(x):
        return np.empty(0, np.float64)
    result = np.asarray(bundle['model'].decision_function(bundle['scaler'].transform(x)), np.float64)
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise FloatingPointError('LR produced invalid error scores.')
    return result


def point_gate(candidate, reference):
    return bool(candidate['M'] - reference['M'] <= -MIN_GAIN + 1e-14 and
                candidate['clean']['at_90']['risk'] - reference['clean']['at_90']['risk'] <= MAX_CLEAN_INCREASE + 1e-14)


def fit_screens(folds):
    if len(folds) != 5 or any(set(METHODS) - set(row) for row in folds):
        raise ValueError('All twenty outer LR fits must be retained before screening.')
    from fractions import Fraction
    screens = {}
    for method in METHODS[1:]:
        deltas = [r[method]['M'] - r['R0']['M'] for r in folds]
        clean = [r[method]['clean']['at_90']['risk'] - r['R0']['clean']['at_90']['risk'] for r in folds]
        total = lambda r, m: sum(Fraction(r[m][v]['at_90']['accepted_errors'], r[m][v]['at_90']['accepted']) for v in VIEWS)
        improved = sum(total(r, method) < total(r, 'R0') for r in folds)
        screens[method] = {'pass': bool(np.mean(deltas) <= -MIN_GAIN + 1e-14 and
                                       np.mean(clean) <= MAX_CLEAN_INCREASE + 1e-14 and improved >= 4),
                           'M_delta': float(np.mean(deltas)), 'clean_delta': float(np.mean(clean)),
                           'improved_folds': int(improved), 'fold_M_delta': deltas, 'fold_clean_delta': clean}
    families = {'R1': screens['R1-43']['pass'] and screens['R1-44']['pass'], 'R2': screens['R2']['pass']}
    return {'methods': screens, 'families': families, 'continue_policy': any(families.values())}


def select_policy(metrics, families):
    eligible = {}
    for family in ('R1', 'R2'):
        methods = ('R1-43', 'R1-44') if family == 'R1' else ('R2',)
        eligible[family] = bool(families.get(family, False) and all(
            point_gate(metrics[m], metrics[reference]) for m in methods for reference in ('R0', 'formal_rm')))
    if not any(eligible.values()):
        return {'selected': None, 'eligible': eligible, 'continue_check': False}
    selected = 'R1' if eligible['R1'] else 'R2'
    gain = None
    if eligible['R1'] and eligible['R2']:
        gain = (metrics['R1-43']['M'] + metrics['R1-44']['M']) / 2 - metrics['R2']['M']
        if gain >= MIN_GAIN - 1e-14:
            selected = 'R2'
    return {'selected': selected, 'primary': 'R1-43' if selected == 'R1' else 'R2',
            'replication': 'R1-44' if selected == 'R1' else None,
            'eligible': eligible, 'R2_gain_vs_R1_mean': gain, 'continue_check': True}


def evaluation_gate(metrics, selection, comparisons, *, independent=False):
    methods = (selection['primary'],) + ((selection['replication'],) if selection.get('replication') else ())
    points = {m: all(point_gate(metrics[m], metrics[r]) for r in ('R0', 'formal_rm')) for m in methods}
    interval = comparisons[selection['primary'] + ' minus formal_rm']['intervals']
    intervals_pass = interval['M'][1] < 0 and interval['clean'][1] <= MAX_CLEAN_INCREASE + 1e-14
    return {'pass': bool(all(points.values()) and (intervals_pass or not independent)),
            'point_pass': points, 'interval_pass': bool(intervals_pass),
            'independent_confirmation': independent, 'primary': selection['primary'],
            'replication': selection.get('replication')}


def decomposition(ids, errors, scores, reference, candidate):
    result = {}
    for j, view in enumerate(VIEWS):
        e = np.asarray(errors[j], bool)
        a, b = ranked_acceptance(ids, scores[reference][j]), ranked_acceptance(ids, scores[candidate][j])
        new_reject, refill = a & ~b, ~a & b
        groups = {'new_rejected_errors': new_reject & e, 'new_rejected_correct': new_reject & ~e,
                  'refilled_errors': refill & e, 'refilled_correct': refill & ~e}
        result[view] = {key: {'count': int(mask.sum()), 'ids': np.asarray(ids)[mask].tolist()} for key, mask in groups.items()}
        result[view]['net_errors_removed'] = int((new_reject & e).sum() - (refill & e).sum())
    return result
