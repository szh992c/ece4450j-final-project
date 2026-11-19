"""Bounded, paired-view correctness scoring with train-only model selection."""

import copy
import hashlib
import warnings

import numpy as np
from scipy.special import expit, logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from .early_error import acceptance_metrics, error_metrics, summary_features


FEATURE_NAMES = (
    'final_msp', 'final_entropy', 'final_margin', 'final_norm',
    'layer2_msp', 'layer2_entropy', 'layer2_margin',
    'layer3_msp', 'layer3_entropy', 'layer3_margin',
    'layer2_layer3_js', 'layer2_layer3_agree',
    'layer2_final_js', 'layer2_final_agree',
    'layer3_final_js', 'layer3_final_agree',
)
FAMILIES = ('B0', 'B1', 'B2', 'B3')
SEEDS = (42, 142, 242)
VIEWS = ('clean', 'augmented')
LR_SETTINGS = {'C': .1, 'l1_ratio': 0., 'solver': 'lbfgs', 'max_iter': 5000,
               'tol': 1e-6, 'class_weight': None}
MLP_SETTINGS = {'hidden': 16, 'dropout': .2, 'lr': .001, 'weight_decay': .01,
                'batch_originals': 128, 'max_epochs': 100, 'patience': 10,
                'coverage': .9, 'coverage_penalty': 32., 'dtype': 'float32'}
MIN_GAIN = .002
MAX_CLEAN_INCREASE = .001


def cross_layer_features(layer2_logits, layer3_logits, final_logits, pooled):
    logits = [np.asarray(z, dtype=np.float64) for z in
              (layer2_logits, layer3_logits, final_logits)]
    n = len(logits[2])
    if any(z.shape != (n, 10) or not np.isfinite(z).all() for z in logits):
        raise ValueError('Require aligned finite N by 10 logits for all three layers.')
    h = np.asarray(pooled, dtype=np.float64)
    if h.shape != (n, 512) or not np.isfinite(h).all():
        raise ValueError('Require aligned finite N by 512 final pooled features.')
    result = [summary_features(logits[2]), np.linalg.norm(h, axis=1)[:, None],
              summary_features(logits[0]), summary_features(logits[1])]
    log_prob = [z - logsumexp(z, axis=1, keepdims=True) for z in logits]
    probabilities = [np.exp(z) for z in log_prob]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        log_mid = np.logaddexp(log_prob[a], log_prob[b]) - np.log(2.)
        js = .5 * (np.sum(probabilities[a] * (log_prob[a] - log_mid), axis=1) +
                   np.sum(probabilities[b] * (log_prob[b] - log_mid), axis=1))
        agree = logits[a].argmax(axis=1) == logits[b].argmax(axis=1) if n else np.empty(0)
        result.extend((np.maximum(js, 0.)[:, None], agree[:, None]))
    return np.column_stack(result)


def checked_pair(x, errors, ids):
    x, y, ids = np.asarray(x, dtype=np.float64), np.asarray(errors), np.asarray(ids)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
            len(np.unique(ids)) != len(ids) or not len(ids) or
            x.shape != (2, len(ids), 16) or not np.isfinite(x).all() or
            y.shape != (2, len(ids)) or not np.isin(y, [0, 1]).all()):
        raise ValueError('Require unique integer originals and two finite paired 16-feature views.')
    return x, y.astype(np.uint8), ids.astype(np.int64)


def tie_keys(ids):
    return np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest()
                     for i in np.asarray(ids)], dtype='U64')


def ranked_acceptance(ids, scores, counts=None, coverage=.9):
    ids, scores = np.asarray(ids), np.asarray(scores, dtype=np.float64)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or
            len(np.unique(ids)) != len(ids) or scores.shape != ids.shape or
            not np.isfinite(scores).all() or not np.isfinite(coverage) or not 0 <= coverage <= 1):
        raise ValueError('Ranking requires aligned unique integer IDs, finite scores and valid coverage.')
    weights = np.ones(len(ids), dtype=np.int64) if counts is None else np.asarray(counts)
    if (weights.shape != ids.shape or not np.issubdtype(weights.dtype, np.integer) or
            (weights < 0).any()):
        raise ValueError('Counts must be aligned nonnegative integers.')
    keep = int(np.ceil(coverage * int(weights.sum())))
    order = np.lexsort((tie_keys(ids), scores))
    accepted = np.zeros(len(ids), dtype=np.int64)
    accepted[order] = np.clip(keep - (np.cumsum(weights[order]) - weights[order]),
                             0, weights[order])
    return accepted.astype(bool) if counts is None else accepted


def cutoff_at_90(scores):
    score = np.asarray(scores, dtype=np.float64)
    if score.ndim != 1 or not len(score) or not np.isfinite(score).all():
        raise ValueError('Calibration requires nonempty finite scores.')
    return float(np.sort(score)[int(np.ceil(.9 * len(score))) - 1])


def pair_metrics(ids, errors, scores, *, cutoff=None, probabilities=None, probability_diagnostic=False):
    ids, errors, scores = np.asarray(ids), np.asarray(errors), np.asarray(scores, dtype=np.float64)
    if errors.shape != (2, len(ids)) or scores.shape != errors.shape or not np.isin(errors, [0, 1]).all():
        raise ValueError('Metrics require two aligned error/score views.')
    result = {}
    for index, view in enumerate(VIEWS):
        mask = ranked_acceptance(ids, scores[index])
        point = {'at_90': acceptance_metrics(errors[index], mask)}
        y = errors[index].astype(bool)
        defined = len(np.unique(y)) == 2
        point['ranking'] = {
            'error_average_precision': float(average_precision_score(y, scores[index])) if defined else None,
            'error_auroc': float(roc_auc_score(y, scores[index])) if defined else None,
            'undefined_reason': None if defined else 'empty' if not len(y) else 'single_class',
        }
        if probabilities is not None:
            point['probability'] = error_metrics(y, np.asarray(probabilities)[index])
            point['probability']['diagnostic_only'] = bool(probability_diagnostic)
        if cutoff is not None:
            point['fixed'] = acceptance_metrics(y, scores[index] <= cutoff)
        result[view] = point
    result['M'] = float(np.mean([result[v]['at_90']['risk'] for v in VIEWS]))
    return result


def average_seed_metrics(points):
    if not points:
        raise ValueError('Need at least one model result.')
    return {'M': float(np.mean([p['M'] for p in points])),
            **{view: {'risk': float(np.mean([p[view]['at_90']['risk'] for p in points])),
                      'accepted_errors': float(np.mean([p[view]['at_90']['accepted_errors'] for p in points])),
                      'accepted': points[0][view]['at_90']['accepted']}
               for view in VIEWS}}


def model_columns(family):
    if family not in FAMILIES:
        raise ValueError('Unknown round-ten family.')
    return np.arange(4 if family == 'B0' else 16)


def _scaler(x):
    return StandardScaler().fit(x.reshape(-1, x.shape[-1]), sample_weight=np.full(x.shape[0] * x.shape[1], .5))


def fit_lr(x, errors, ids, family):
    if family not in ('B0', 'B1'):
        raise ValueError('Only B0/B1 use logistic regression.')
    x, y, ids = checked_pair(x, errors, ids)
    if len(np.unique(y)) != 2:
        raise ValueError('Training requires both final-error classes.')
    columns = model_columns(family)
    values = x[:, :, columns]
    scaler = _scaler(values)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**LR_SETTINGS).fit(
            scaler.transform(values.reshape(-1, len(columns))), y.reshape(-1),
            sample_weight=np.full(y.size, .5))
    if int(model.n_iter_.max()) >= LR_SETTINGS['max_iter']:
        raise RuntimeError('Round-ten LR did not converge within its budget.')
    return {'schema': 'cross-layer-score-v1', 'family': family, 'seed': 42,
            'feature_names': tuple(FEATURE_NAMES[i] for i in columns),
            'scaler': scaler, 'model': model, 'train_ids': ids.copy(),
            'target': 'final_error', 'weight_sum': len(ids), 'epochs': None,
            'settings': dict(LR_SETTINGS)}


class ScoreMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Dropout(.2), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def paired_loss(logits, errors, family):
    if family not in ('B2', 'B3') or logits.shape != errors.shape or logits.ndim != 2 or logits.shape[0] != 2:
        raise ValueError('Need two paired MLP view blocks.')
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, errors)
    if family == 'B2':
        return bce
    accepted = torch.sigmoid(-logits)
    risks = (accepted * errors).sum(dim=1) / accepted.sum(dim=1).clamp_min(1e-8)
    penalty = 32. * (.9 - accepted.mean(dim=1)).clamp_min(0.).square()
    return bce + (risks + penalty).mean()


class MLPTrainer:
    """One seed's training state; keeps original pairs together and isolates RNG."""

    def __init__(self, x, errors, ids, family, seed):
        if family not in ('B2', 'B3') or seed not in SEEDS:
            raise ValueError('Need a fixed MLP family/seed.')
        x, errors, ids = checked_pair(x, errors, ids)
        if len(np.unique(errors)) != 2:
            raise ValueError('MLP training requires both final-error classes.')
        self.family, self.seed, self.ids = family, seed, ids
        self.scaler = _scaler(x)
        self.x = torch.from_numpy(self.scaler.transform(x.reshape(-1, 16)).reshape(x.shape).astype(np.float32))
        self.y = torch.from_numpy(errors.astype(np.float32))
        self.order_rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = ScoreMLP().to(device='cpu', dtype=torch.float32)
            self.rng_state = torch.random.get_rng_state().clone()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=.01)
        self.epoch = 0

    def step(self):
        if self.epoch >= 100:
            raise ValueError('The MLP epoch budget is exhausted.')
        self.model.train()
        total = 0.
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(self.rng_state)
            order = self.order_rng.permutation(len(self.ids))
            for start in range(0, len(order), 128):
                rows = order[start:start + 128]
                values = self.x[:, rows]
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(values.reshape(-1, 16)).reshape(2, len(rows))
                loss = paired_loss(logits, self.y[:, rows], self.family)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite round-ten training loss.')
                loss.backward()
                self.optimizer.step()
                total += float(loss.detach()) * len(rows)
            self.rng_state = torch.random.get_rng_state().clone()
        self.epoch += 1
        self.model.eval()
        return total / len(self.ids)

    def bundle(self):
        return {'schema': 'cross-layer-score-v1', 'family': self.family, 'seed': self.seed,
                'target': 'final_error', 'feature_names': FEATURE_NAMES, 'scaler': self.scaler,
                'state': {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()},
                'train_ids': self.ids.copy(), 'weight_sum': len(self.ids), 'epochs': self.epoch,
                'settings': dict(MLP_SETTINGS)}


def validate_bundle(bundle):
    if bundle.get('schema') != 'cross-layer-score-v1' or bundle.get('target') != 'final_error':
        raise ValueError('Expected a frozen round-ten final-error model bundle.')
    columns = model_columns(bundle['family'])
    if tuple(bundle['feature_names']) != tuple(FEATURE_NAMES[i] for i in columns):
        raise ValueError('Model feature contract mismatch.')
    return columns


def predict_score(bundle, x):
    columns = validate_bundle(bundle)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 16 or not np.isfinite(x).all():
        raise ValueError('Scoring requires finite N by 16 features.')
    family = bundle['family']
    if not len(x):
        return np.empty(0, dtype=np.float64)
    transformed = bundle['scaler'].transform(x[:, columns])
    if family in ('B0', 'B1'):
        score = np.asarray(bundle['model'].decision_function(transformed), dtype=np.float64)
    else:
        with torch.random.fork_rng(devices=[]):
            model = ScoreMLP()
        model.load_state_dict(bundle['state'], strict=True)
        model.eval().requires_grad_(False)
        with torch.inference_mode():
            score = np.concatenate([model(torch.from_numpy(transformed[i:i + 4096].astype(np.float32))).numpy()
                                    for i in range(0, len(x), 4096)]).astype(np.float64)
    if score.shape != (len(x),) or not np.isfinite(score).all():
        raise FloatingPointError('Scorer produced nonfinite or misaligned error logits.')
    return score


def model_metrics(bundle, x, errors, ids, cutoff=None):
    x, errors, ids = checked_pair(x, errors, ids)
    score = predict_score(bundle, x.reshape(-1, 16)).reshape(2, len(ids))
    return pair_metrics(ids, errors, score, cutoff=cutoff, probabilities=expit(score),
                        probability_diagnostic=bundle['family'] == 'B3')


class FrozenScorer:
    """Load neural weights once for repeated deployed scoring calls."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.family = bundle['family']
        self.columns = validate_bundle(bundle)
        if self.family in ('B2','B3'):
            with torch.random.fork_rng(devices=[]):
                self.model = ScoreMLP()
            self.model.load_state_dict(bundle['state'], strict=True)
            self.model.eval().requires_grad_(False)
        else:
            self.model = bundle['model']

    def __call__(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 16 or not np.isfinite(x).all():
            raise ValueError('Frozen inference requires finite N by 16 features.')
        if not len(x):
            return np.empty(0,dtype=np.float64)
        standardized = self.bundle['scaler'].transform(x[:,self.columns])
        if self.family in ('B0','B1'):
            score = np.asarray(self.model.decision_function(standardized),dtype=np.float64)
        else:
            with torch.inference_mode():
                score = self.model(torch.from_numpy(standardized.astype(np.float32))).numpy().astype(np.float64)
        if score.shape != (len(x),) or not np.isfinite(score).all():
            raise FloatingPointError('Deployed scorer produced nonfinite or misaligned error logits.')
        return score


def select_mlp_epochs(train_x, train_errors, train_ids, held_x, held_errors, held_ids,
                      baseline, family, *, callback=None, max_epochs=100, capture_predictions=False):
    """Select only on the inner holdout, using a shared three-seed epoch."""
    if not 1 <= max_epochs <= 100:
        raise ValueError('Epoch cap must be in [1,100].')
    if np.intersect1d(train_ids, held_ids).size:
        raise ValueError('An original leaks across inner training/holdout.')
    trainers = [MLPTrainer(train_x, train_errors, train_ids, family, seed) for seed in SEEDS]
    curves, selected, saved = [], None, None
    captured_train, captured_held = [], []
    best_seen, no_gain = np.inf, 0
    for epoch in range(1, max_epochs + 1):
        point = {'epoch': epoch, 'seeds': {}}
        held_points, train_scores, held_scores = [], [], []
        for trainer in trainers:
            loss = trainer.step()
            bundle = trainer.bundle()
            train_score = predict_score(bundle, np.asarray(train_x).reshape(-1, 16)).reshape(2, -1)
            held_score = predict_score(bundle, np.asarray(held_x).reshape(-1, 16)).reshape(2, -1)
            train = pair_metrics(train_ids, train_errors, train_score, probabilities=expit(train_score),
                                 probability_diagnostic=family=='B3')
            held = pair_metrics(held_ids, held_errors, held_score, probabilities=expit(held_score),
                                probability_diagnostic=family=='B3')
            train_scores.append(train_score)
            held_scores.append(held_score)
            held_points.append(held)
            point['seeds'][str(trainer.seed)] = {'training_objective': loss, 'train': train, 'held': held}
        mean = average_seed_metrics(held_points)
        eligible = mean['clean']['risk'] - baseline['clean']['at_90']['risk'] <= MAX_CLEAN_INCREASE + 1e-14
        point.update(mean=mean, eligible=bool(eligible))
        curves.append(point)
        if capture_predictions:
            captured_train.append(np.stack(train_scores))
            captured_held.append(np.stack(held_scores))
        if mean['M'] < best_seen - 1e-14:
            best_seen, no_gain = mean['M'], 0
        else:
            no_gain += 1
        if eligible and (selected is None or mean['M'] < selected['M'] - 1e-14):
            selected = {'epoch': epoch, 'M': mean['M'], 'clean_risk': mean['clean']['risk']}
            saved = [copy.deepcopy(trainer.bundle()) for trainer in trainers]
        if callback is not None:
            callback(point)
        if no_gain >= 10:
            break
    return {'selected': selected, 'curves': curves, 'stopped_epoch': epoch,
            'stop_reason': 'patience' if no_gain >= 10 else 'epoch_cap',
            'selected_models': saved, 'train_ids': np.asarray(train_ids), 'held_ids': np.asarray(held_ids),
            **({'train_scores': np.stack(captured_train), 'held_scores': np.stack(captured_held)}
               if capture_predictions else {})}


def fit_mlp_epochs(x, errors, ids, family, seed, epochs, *, callback=None):
    if not isinstance(epochs, (int, np.integer)) or not 1 <= epochs <= 100:
        raise ValueError('Fixed MLP epochs must be in [1,100].')
    trainer = MLPTrainer(x, errors, ids, family, seed)
    for epoch in range(1, int(epochs) + 1):
        loss = trainer.step()
        if callback is not None:
            callback({'epoch': epoch, 'training_objective': loss,
                      'train': model_metrics(trainer.bundle(), x, errors, ids)})
    return trainer.bundle()


def paired_bootstrap(ids, targets, errors, scores_by_method, *, groups=None, draws=2000, seed=20261143):
    """Image/near-duplicate-group paired sampling; both views share multiplicities."""
    ids, targets, errors = map(np.asarray, (ids, targets, errors))
    n = len(ids)
    if (not n or targets.shape != (n,) or errors.shape != (2, n) or
            not np.isin(errors, [0, 1]).all() or draws < 1):
        raise ValueError('Need nonempty aligned bootstrap inputs.')
    group_ids = ids if groups is None else np.asarray(groups)
    if group_ids.shape != ids.shape:
        raise ValueError('Bootstrap group IDs must align with originals.')
    unique, first, inverse = np.unique(group_ids, return_index=True, return_inverse=True)
    labels = targets[first]
    if not np.array_equal(labels[inverse], targets):
        raise ValueError('A bootstrap near-duplicate group crosses classes.')
    strata = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    keys = tie_keys(ids)
    orders = {}
    for name, scores in scores_by_method.items():
        values = np.asarray(scores, dtype=np.float64)
        if values.shape != (2, n) or not np.isfinite(values).all():
            raise ValueError('Bootstrap scores must contain both complete finite views.')
        orders[name] = [np.lexsort((keys, values[view])) for view in range(2)]
    rng = np.random.default_rng(seed)
    samples = {name: np.empty((draws, 3)) for name in orders}
    for draw in range(draws):
        cluster_counts = np.zeros(len(unique), dtype=np.int64)
        for rows in strata:
            cluster_counts[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        counts = cluster_counts[inverse]
        keep = int(np.ceil(.9 * counts.sum()))
        for name, view_orders in orders.items():
            risks = []
            for view, order in enumerate(view_orders):
                selected = np.clip(keep - (np.cumsum(counts[order]) - counts[order]), 0, counts[order])
                risks.append(float(np.dot(selected, errors[view, order]) / keep))
            samples[name][draw] = (*risks, np.mean(risks))
    return samples
