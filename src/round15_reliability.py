"""Answer-specific paired LR fitting and main-only risk/prototype call gates."""

import hashlib
import warnings

import numpy as np
from scipy.special import expit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .cross_layer_reliability import LR_SETTINGS, cutoff_at_90, tie_keys
from .geometry_reliability import normalized_vectors
from .independent_model_reliability import auxiliary_signals
from .reliability_features import make_reliability_features, FEATURE_NAMES
from .round14_data import array_digest


AUXILIARIES = ('original', 'light', 'weighted')
GATES = ('risk', 'probe')
OUTPUTS = ('main', 'average')
COMBINATIONS = tuple(f'{a}/{g}/{o}' for a in AUXILIARIES for g in GATES for o in OUTPUTS)
SCHEMA = 'round15-answer-specific-LR-v1'


def matrices(main, auxiliary, pooled):
    base = np.stack([make_reliability_features(main[v], pooled[v]) for v in range(2)])
    signals = np.stack([auxiliary_signals(main[v], auxiliary[v]) for v in range(2)])
    return base, np.concatenate((base, signals), axis=-1)


def fit_answer_models(main, auxiliary, pooled, targets, ids, group, source):
    base, full = matrices(main, auxiliary, pooled)
    main_prediction = np.asarray(main).argmax(-1)
    average_prediction = ((softmax(np.asarray(main, np.float64), axis=-1)
                           + softmax(np.asarray(auxiliary, np.float64), axis=-1)) / 2).argmax(-1)
    result = {}
    for name, x, prediction in (('R0', base, main_prediction), ('main', full, main_prediction),
                                ('average', full, average_prediction)):
        y = (prediction != targets[None, :]).astype(np.uint8)
        if len(np.unique(y)) != 2 or len(np.unique(ids)) != len(ids):
            raise ValueError('Answer-specific Fit requires unique originals and both actual error labels.')
        flat = x.reshape(-1, x.shape[-1])
        weights = np.full(2 * len(ids), .5)
        scaler = StandardScaler().fit(flat, sample_weight=weights)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            lr = LogisticRegression(**LR_SETTINGS).fit(scaler.transform(flat), y.reshape(-1), sample_weight=weights)
        if int(lr.n_iter_.max()) >= LR_SETTINGS['max_iter']:
            raise RuntimeError('The fixed round15 LR budget was exhausted.')
        result[name] = {'schema': SCHEMA, 'method': name, 'model': lr, 'scaler': scaler,
                        'settings': dict(LR_SETTINGS), 'group': group, 'primary_seed': 100 * group + 42,
                        'train_ids': np.asarray(ids).copy(), 'train_ids_sha256': array_digest(ids),
                        'train_samples': len(ids), 'target': 'main_error' if name != 'average' else 'probability_average_error',
                        'fit_views': ['clean', 'augmented'], 'per_view_weight': .5,
                        'errors_sha256': array_digest(y), 'source': source,
                        'feature_names': list(FEATURE_NAMES) + ([] if name == 'R0' else
                            ['aux_support_probability', 'aux_support_margin', 'aux_main_js', 'aux_main_agree'])}
    return result


def validate(bundle):
    n = 4 if bundle['method'] == 'R0' else 8
    ids = bundle['train_ids']
    if (bundle['schema'] != SCHEMA or bundle['settings'] != LR_SETTINGS
            or bundle['fit_views'] != ['clean', 'augmented'] or bundle['per_view_weight'] != .5
            or bundle['train_samples'] != len(ids) or bundle['train_ids_sha256'] != array_digest(ids)
            or float(bundle['scaler'].n_samples_seen_) != len(ids)
            or bundle['scaler'].n_features_in_ != n or bundle['model'].n_features_in_ != n
            or not np.array_equal(bundle['model'].classes_, [0, 1])
            or any(bundle['model'].get_params()[k] != v for k, v in LR_SETTINGS.items())):
        raise ValueError('Answer-specific LR/scaler differs from the fixed Fit boundary or configuration.')


def score_lr(bundle, x):
    z = bundle['scaler'].transform(x)
    return (np.sum(z * bundle['model'].coef_[0], axis=-1, dtype=np.float64)
            + bundle['model'].intercept_[0])


def prototypes(train_features, train_targets, train_ids, approved_ids):
    if not np.array_equal(train_ids, approved_ids):
        raise ValueError('Prototype source must be exactly the approved Train originals, without Fit or development.')
    x = normalized_vectors(train_features)
    proto = normalized_vectors(np.stack([x[train_targets == c].mean(0) for c in range(10)]))
    return {'prototypes': proto, 'train_ids': np.asarray(train_ids).copy(),
            'train_ids_sha256': array_digest(train_ids), 'class_counts': np.bincount(train_targets, minlength=10),
            'definition': 'mean of unit Train vectors per true class, then normalized'}


def anomaly(features, prediction, prototype):
    x = normalized_vectors(features)
    prediction = np.asarray(prediction)
    # Per-class reductions keep the strict gate identical for single and batched requests.
    similarity = np.column_stack([np.sum(x * vector, axis=1, dtype=np.float64) for vector in prototype])
    own = similarity[np.arange(len(x)), prediction].copy()
    similarity[np.arange(len(x)), prediction] = -np.inf
    return similarity.max(1) - own


def random_probe_signal(ids):
    return np.asarray([int.from_bytes(hashlib.sha256(f'round15-random-probe:{int(i)}'.encode()).digest()[:8], 'big')
                       / 2**64 for i in ids], np.float64)


def quota_threshold(values, quota):
    """Strict > the order statistic accepts at most quota, without splitting ties."""
    values = np.asarray(values, np.float64)
    if not len(values) or quota <= 0:
        return None
    if quota >= len(values):
        return float(np.nextafter(values.min(), -np.inf))
    return float(np.sort(values)[len(values) - quota - 1])


def call_from_threshold(values, threshold):
    return np.zeros(np.asarray(values).shape, bool) if threshold is None else np.asarray(values) > threshold


def calibrate_probe(risk, msp, anomalous):
    risk, msp, anomalous = map(np.asarray, (risk, msp, anomalous))
    if risk.ndim != 2 or risk.shape[0] != 2 or msp.shape != risk.shape or anomalous.shape != risk.shape:
        raise ValueError('Probe calibration requires the two aligned main-only development views.')
    n = risk.shape[1]
    probe_quota, total_quota = int(np.floor(.05 * n)), int(np.floor(.25 * n))
    high = msp >= .99
    thresholds = [quota_threshold(anomalous[v, high[v]], probe_quota) for v in range(2)]
    threshold = max(0., max((t for t in thresholds if t is not None), default=0.))
    probes = high & call_from_threshold(anomalous, threshold)
    if (probes.sum(1) > probe_quota).any():
        raise ValueError('Conservative probe threshold exceeds the five-percent calibration budget.')
    risk_thresholds = [quota_threshold(risk[v, ~probes[v]], total_quota - int(probes[v].sum())) for v in range(2)]
    risk_threshold = max((t for t in risk_thresholds if t is not None), default=None)
    calls = probes | call_from_threshold(risk, risk_threshold)
    if (calls.sum(1) > total_quota).any():
        raise ValueError('Conservative union gate exceeds the total 25% calibration budget.')
    return {'gate': 'probe', 'probe_threshold': threshold, 'risk_threshold': risk_threshold,
            'msp_min': .99, 'probe_quota': probe_quota, 'total_quota': total_quota, 'calibration_samples': n,
            'prototype_inconsistency': 'anomaly strictly positive; another true-class Train prototype is closer',
            'calibration_call_counts': calls.sum(1).tolist(), 'calibration_probe_counts': probes.sum(1).tolist(),
            'comparison': 'strictly greater; max(two view thresholds); risk fills remaining per-view budget',
            'deployment_budget': 'fixed thresholds; out-of-domain call rate may vary'}


def route(risk, msp, anomalous, gate):
    if gate['gate'] == 'risk':
        called = call_from_threshold(risk, gate['risk_threshold'])
        return called, np.zeros(called.shape, bool)
    if gate['gate'] == 'all':
        return np.ones(np.asarray(risk).shape, bool), np.zeros(np.asarray(risk).shape, bool)
    if gate['gate'] != 'probe':
        raise ValueError('Unknown declared gate.')
    probe = (msp >= gate['msp_min']) & call_from_threshold(anomalous, gate['probe_threshold'])
    return probe | call_from_threshold(risk, gate['risk_threshold']), probe


def exact_quota_route(ids, risk, msp, anomalous, use_probe, random=False):
    """Offline fixed-25% diagnostic; cannot provide production latency evidence."""
    n, keys = len(ids), tie_keys(ids)
    total, probe_budget = int(np.floor(.25 * n)), int(np.floor(.05 * n))
    called, probes = np.zeros(n, bool), np.zeros(n, bool)
    if use_probe:
        rows = np.flatnonzero((msp >= .99) & (np.ones(n, bool) if random else anomalous > 0))
        value = random_probe_signal(ids) if random else anomalous
        order = rows[np.lexsort((keys[rows], -value[rows]))]
        probes[order[:probe_budget]] = True
        called |= probes
    rows = np.flatnonzero(~called)
    order = rows[np.lexsort((keys[rows], -risk[rows]))]
    called[order[:total - int(called.sum())]] = True
    if called.sum() != total:
        raise ValueError('Offline matching must give every method exactly the same 25% call count.')
    return called, probes


def score_answer(main, auxiliary, pooled, bundles, gate, output, prototype, ids, forced=None):
    base, full = matrices(main, auxiliary, pooled)
    r0 = score_lr(bundles['R0'], base.reshape(-1, 4)).reshape(2, -1)
    p_main, p_aux = softmax(np.asarray(main, np.float64), axis=-1), softmax(np.asarray(auxiliary, np.float64), axis=-1)
    msp = p_main.max(-1)
    signal = np.stack([anomaly(pooled[v], main[v].argmax(1), prototype) for v in range(2)]) if gate['gate'] == 'probe' else np.zeros(r0.shape)
    called, probe = route(r0, msp, signal, gate) if forced is None else forced
    full_score = score_lr(bundles[output], full.reshape(-1, 8)).reshape(2, -1)
    scores = np.where(called, full_score, r0)
    probabilities = np.where(called[..., None], (p_main + p_aux) / 2, p_main) if output == 'average' else p_main
    return {'scores': scores, 'error_probabilities': expit(scores), 'class_probabilities': probabilities,
            'predictions': probabilities.argmax(-1), 'called': called, 'probe': probe,
            'main_risk': r0, 'main_msp': msp, 'anomaly': signal}
