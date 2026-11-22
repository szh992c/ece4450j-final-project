"""Declared-seed round14 LR bundles and actual conditional auxiliary inference."""

import warnings

import numpy as np
from scipy.special import expit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from .baselines import baseline_error_scores
from .cross_layer_reliability import LR_SETTINGS, cutoff_at_90
from .deep_ensemble import mean_member_probabilities
from .independent_model_reliability import auxiliary_signals
from .reliability_features import make_reliability_features, FEATURE_NAMES
from .reliability_model import FIT_SETTINGS
from .round14_data import array_digest


METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Entropy')
LR_METHODS = ('RM-Clean', 'R0', 'R1-A', 'R1-B')
MEMBER_ROLES = ('main', 'aux-A', 'aux-B')
VIEWS = ('clean', 'augmented')
AUGMENTATION_SEED = 20261155
SCHEMA = 'round14-declared-member-LR-v1'


def feature_matrices(logits, pooled):
    logits, pooled = np.asarray(logits), np.asarray(pooled)
    if logits.ndim != 4 or logits.shape[0] != 3 or logits.shape[1] != 2 or logits.shape[-1] != 10:
        raise ValueError('Require main/A/B x clean/augmented x originals x ten logits.')
    if pooled.shape != (2, logits.shape[2], 512):
        raise ValueError('Require main pooled features aligned with two original views.')
    base = np.stack([make_reliability_features(logits[0, j], pooled[j]) for j in range(2)])
    result = {'R0': base, 'RM-Clean': base[:1]}
    for member, suffix in ((1, 'A'), (2, 'B')):
        signals = np.stack([auxiliary_signals(logits[0, j], logits[member, j]) for j in range(2)])
        result[f'R1-{suffix}'] = np.concatenate((base, signals), axis=2)
    return result


def fit_bundles(records, seeds, split_sha256):
    ids, targets = records['ids'], records['targets']
    values = feature_matrices(records['logits'], records['pooled'])
    errors = (records['logits'][0].argmax(-1) != targets[None, :]).astype(np.uint8)
    if len(np.unique(ids)) != len(ids) or len(np.unique(errors)) != 2:
        raise ValueError('Fit original IDs must be unique and contain both error classes.')
    result = {}
    for method in LR_METHODS:
        x = values[method].reshape(-1, values[method].shape[-1])
        y = (1 - errors[:1]).reshape(-1) if method == 'RM-Clean' else errors.reshape(-1)
        if len(np.unique(y)) != 2:
            raise ValueError('Fit clean correctness must contain both classes.')
        weights = np.ones(len(ids)) if method == 'RM-Clean' else np.full(2 * len(ids), .5)
        settings = dict(FIT_SETTINGS if method == 'RM-Clean' else LR_SETTINGS)
        scaler = StandardScaler().fit(x, sample_weight=weights)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = LogisticRegression(**settings).fit(scaler.transform(x), y, sample_weight=weights)
        if int(model.n_iter_.max()) >= settings['max_iter']:
            raise RuntimeError('Declared LR did not converge within its fixed budget.')
        auxiliary_seed = seeds[1] if method == 'R1-A' else seeds[2] if method == 'R1-B' else None
        result[method] = {'schema': SCHEMA, 'method': method, 'primary_seed': seeds[0],
                          'auxiliary_seed': auxiliary_seed, 'model': model, 'scaler': scaler,
                          'train_ids': ids.copy(), 'train_ids_sha256': array_digest(ids),
                          'train_samples': len(ids), 'fit_views': ['clean'] if method == 'RM-Clean' else list(VIEWS),
                          'per_view_weight': 1. if method == 'RM-Clean' else .5,
                          'weight_sum': len(ids), 'settings': settings, 'split_sha256': split_sha256,
                          'target': 'main_correct' if method == 'RM-Clean' else 'main_error',
                          'feature_names': list(FEATURE_NAMES) + ([] if auxiliary_seed is None else
                             ['aux_support_probability', 'aux_support_margin', 'aux_main_js', 'aux_main_agree'])}
        validate_bundle(result[method])
    return result


def validate_bundle(bundle):
    method = bundle.get('method')
    if bundle.get('schema') != SCHEMA or method not in LR_METHODS:
        raise ValueError('Invalid round14 declared-seed LR schema/method.')
    n = 8 if method.startswith('R1') else 4
    model, scaler, ids = bundle['model'], bundle['scaler'], np.asarray(bundle['train_ids'])
    settings = FIT_SETTINGS if method == 'RM-Clean' else LR_SETTINGS
    weight = 1. if method == 'RM-Clean' else .5
    views = ['clean'] if method == 'RM-Clean' else list(VIEWS)
    target = 'main_correct' if method == 'RM-Clean' else 'main_error'
    if (bundle['settings'] != settings or bundle['per_view_weight'] != weight or bundle['fit_views'] != views
            or bundle['target'] != target or bundle['train_samples'] != len(ids)
            or bundle['weight_sum'] != len(ids) or len(np.unique(ids)) != len(ids)
            or bundle['train_ids_sha256'] != array_digest(ids) or float(scaler.n_samples_seen_) != len(ids)
            or model.n_features_in_ != n or scaler.n_features_in_ != n or not np.array_equal(model.classes_, [0, 1])
            or any(model.get_params()[key] != value for key, value in settings.items())
            or any(not np.isfinite(value).all() for value in (model.coef_, model.intercept_, scaler.mean_, scaler.scale_))):
        raise ValueError('LR/scaler/role/provenance differs from the fixed Fit contract.')
    primary = bundle['primary_seed']
    auxiliary = bundle['auxiliary_seed']
    expected_aux = primary + 1 if method == 'R1-A' else primary + 2 if method == 'R1-B' else None
    if primary not in (142, 242, 342, 442, 542) or auxiliary != expected_aux:
        raise ValueError('LR model member role differs from the declared pipeline seeds.')
    return method


def lr_score(bundle, x):
    # Validation happens at loading/fitting. The timing path executes the actual
    # scaler and LR, without repeatedly hashing fixed training provenance.
    # A fixed per-row reduction avoids BLAS changing the final ULP with batch
    # length. The strict gate must preserve equality at its order statistic.
    standardized = bundle['scaler'].transform(x)
    score = np.sum(standardized * bundle['model'].coef_[0], axis=1, dtype=np.float64)
    score += bundle['model'].intercept_[0]
    if bundle['method'] == 'RM-Clean':
        return 1 - expit(score), 1 - expit(score)
    return score, expit(score)


def score_records(records, bundles, routing_threshold):
    logits, targets = records['logits'], records['targets']
    matrices = feature_matrices(logits, records['pooled'])
    main_prediction = logits[0].argmax(-1)
    main_errors = (main_prediction != targets[None, :]).astype(np.uint8)
    scores, probabilities, errors, predictions = {}, {}, {}, {}
    main_probability = softmax(logits[0].astype(np.float64), axis=-1)
    for view in range(2):
        for method, value in baseline_error_scores(logits[0, view]).items():
            scores.setdefault(method, np.empty(main_errors.shape, np.float64))[view] = value
    for method in LR_METHODS:
        x = matrices['R0'] if method == 'RM-Clean' else matrices[method]
        shape = main_errors.shape
        value, probability = lr_score(bundles[method], x.reshape(-1, x.shape[-1]))
        scores[method], probabilities[method] = value.reshape(shape), probability.reshape(shape)
    called = scores['R0'] > routing_threshold
    for suffix in ('A', 'B'):
        method = f'C25-{suffix}'
        scores[method] = np.where(called, scores[f'R1-{suffix}'], scores['R0'])
        probabilities[method] = expit(scores[method])
    if 'conditional_scores' in records:
        if (records['conditional_scores'].shape != (2, *main_errors.shape)
                or not np.array_equal(records['conditional_called'], called)):
            raise ValueError('Actual conditional record routes differ from the frozen threshold.')
        for member, suffix in enumerate(('A', 'B')):
            scores[f'C25-{suffix}'] = records['conditional_scores'][member]
            probabilities[f'C25-{suffix}'] = expit(scores[f'C25-{suffix}'])
    ensemble_probability = np.stack([mean_member_probabilities(logits[:, j]) for j in range(2)])
    predictions['Deep Ensemble'] = ensemble_probability.argmax(-1)
    errors['Deep Ensemble'] = (predictions['Deep Ensemble'] != targets[None, :]).astype(np.uint8)
    scores['Deep Ensemble'] = 1 - ensemble_probability.max(-1)
    probabilities['Deep Ensemble'] = scores['Deep Ensemble']
    probabilities['MSP'] = scores['MSP']
    # DOCTOR-alpha maps exactly to its Gini numerator as an error-probability
    # diagnostic. Margin/Entropy use main MSP for calibration, named separately.
    probabilities['DOCTOR'] = scores['DOCTOR'] / (1 + scores['DOCTOR'])
    for method in ('Margin', 'Entropy'):
        probabilities[method] = scores['MSP']
    for method in METHODS:
        if method != 'Deep Ensemble':
            predictions[method] = main_prediction
            errors[method] = main_errors
    return {'scores': np.stack([scores[m] for m in METHODS]),
            'error_probabilities': np.stack([probabilities[m] for m in METHODS]),
            'errors': np.stack([errors[m] for m in METHODS]),
            'predictions': np.stack([predictions[m] for m in METHODS]), 'called': called,
            'class_probabilities': np.stack([main_probability, ensemble_probability])}


def calibration(records, bundles):
    first = score_records(records, bundles, np.inf)
    r0 = first['scores'][METHODS.index('R0')]
    rank = int(np.ceil(.75 * r0.shape[1])) - 1
    threshold = float(np.sort(r0, axis=1)[:, rank].max())
    scored = score_records(records, bundles, threshold)
    cutoffs = {method: cutoff_at_90(scored['scores'][i, 0]) for i, method in enumerate(METHODS)}
    return threshold, cutoffs, scored


class PipelineRuntime:
    def __init__(self, members, bundles, threshold, cutoffs):
        if set(members) != set(MEMBER_ROLES) or set(bundles) != set(LR_METHODS) or set(cutoffs) != set(METHODS):
            raise ValueError('Require all declared members, fitted comparators and clean-only cutoffs.')
        for name, bundle in bundles.items():
            if validate_bundle(bundle) != name:
                raise ValueError('Frozen bundle names disagree.')
        self.members = {role: model.eval().requires_grad_(False) for role, model in members.items()}
        self.bundles, self.threshold, self.cutoffs = bundles, threshold, cutoffs
        self.device = next(members['main'].parameters()).device

    def preprocess(self, images):
        x = torch.as_tensor(images)
        if x.device.type != 'cpu' or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError('Timing/inference starts from decoded CPU NCHW images.')
        if x.dtype == torch.uint8:
            x = x.float() / 255
        elif x.dtype != torch.float32 or not torch.isfinite(x).all() or (len(x) and (x.min() < 0 or x.max() > 1)):
            raise ValueError('Expected uint8 or float32 [0,1] images.')
        return ((x - .5) / .5).to(self.device)

    @torch.inference_mode()
    def collect(self, images):
        x = self.preprocess(images)
        b = self.members['main']
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
        pooled = b.avgpool(h).flatten(1)
        logits = [b.fc(pooled).cpu().numpy()]
        logits.extend(self.members[role](x).cpu().numpy() for role in ('aux-A', 'aux-B'))
        return np.stack(logits), pooled.cpu().numpy()

    @torch.inference_mode()
    def infer(self, images, method):
        if method not in METHODS:
            raise ValueError('Unknown fixed round14 method.')
        x = self.preprocess(images)
        b = self.members['main']
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
        pooled_tensor = b.avgpool(h).flatten(1)
        logits = b.fc(pooled_tensor).cpu().numpy()
        prediction = logits.argmax(1)
        called = np.zeros(len(x), bool)
        conditional_logits = np.zeros((len(x), 10), np.float32)
        if method in ('MSP', 'Margin', 'DOCTOR', 'Entropy'):
            z = logits.astype(np.float64)
            if method == 'Margin':
                top_two = np.partition(z, -2, axis=1)[:, -2:]
                score = top_two.min(1) - top_two.max(1)
            else:
                p = softmax(z, axis=1)
                if method == 'MSP':
                    score = 1 - p.max(1)
                elif method == 'DOCTOR':
                    g = np.square(p).sum(1)
                    score = (1 - g) / g
                else:
                    score = -(p * np.log(p)).sum(1)
        elif method == 'Deep Ensemble':
            all_logits = np.stack([logits, *[self.members[role](x).cpu().numpy() for role in ('aux-A', 'aux-B')]])
            probability = mean_member_probabilities(all_logits)
            prediction = probability.argmax(1)
            score = 1 - probability.max(1)
            called[:] = True
        else:
            base = make_reliability_features(logits, pooled_tensor.cpu().numpy())
            if method in ('RM-Clean', 'R0'):
                score, _ = lr_score(self.bundles[method], base)
            elif method.startswith('R1'):
                role = 'aux-' + method[-1]
                auxiliary = self.members[role](x).cpu().numpy()
                score, _ = lr_score(self.bundles[method], np.column_stack((base, auxiliary_signals(logits, auxiliary))))
                called[:] = True
            else:
                score, _ = lr_score(self.bundles['R0'], base)
                called = score > self.threshold
                if called.any():
                    indices = torch.as_tensor(np.flatnonzero(called), device=self.device)
                    auxiliary = self.members['aux-' + method[-1]](x.index_select(0, indices)).cpu().numpy()
                    conditional_logits[called] = auxiliary
                    values = np.column_stack((base[called], auxiliary_signals(logits[called], auxiliary)))
                    score[called], _ = lr_score(self.bundles['R1-' + method[-1]], values)
        return {'prediction': prediction, 'accepted': score <= self.cutoffs[method],
                'called': called, 'final_score': score, 'conditional_logits': conditional_logits}
