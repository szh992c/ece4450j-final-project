"""Exact reference-feature signals and small correctness models for round one."""

import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .reliability_model import FIT_SETTINGS


FEATURE_NAMES = ('msp', 'entropy', 'logit_margin', 'prototype_margin', 'knn_agreement')
MODEL_COLUMNS = {'RM-3': [0, 1, 2], 'RM-3+Prototype': [0, 1, 2, 3], 'RM-3+kNN': [0, 1, 2, 4]}


def normalized_vectors(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite matrix of feature vectors.')
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError('Feature norms must be finite and positive; no imputation is used.')
    return x / norms[:, None]


def integer_vector(values, n, name):
    result = np.asarray(values)
    if result.shape != (n,) or not np.issubdtype(result.dtype, np.integer) or np.any(result < 0):
        raise ValueError(f'{name} must contain aligned nonnegative integers.')
    return result


def build_reference(vectors, labels, original_ids):
    x = normalized_vectors(vectors)
    labels = integer_vector(labels, len(x), 'Reference labels')
    ids = integer_vector(original_ids, len(x), 'Reference IDs')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Reference original IDs must be unique.')
    classes = np.unique(labels)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError('Reference labels must cover contiguous classes starting at zero.')
    order = np.argsort(ids)
    prototypes = normalized_vectors(np.stack([x[labels == c].mean(axis=0) for c in classes]))
    return {'vectors': x[order], 'labels': labels[order], 'original_ids': ids[order],
            'prototypes': prototypes, 'class_counts': np.bincount(labels)}


def geometry_signals(bank, vectors, predicted_labels, original_ids, k=20, device='cpu',
                     batch_size=128, on_progress=None):
    """Query all references; preserve classifier predictions and exclude original overlap.

    Exact equal similarities are ordered by reference original ID. topk is
    sufficient unless the kth boundary ties; those rows use a full stable sort.
    Query ground-truth labels are deliberately not accepted by this interface.
    """
    x = normalized_vectors(vectors)
    predicted = integer_vector(predicted_labels, len(x), 'Predicted labels')
    ids = integer_vector(original_ids, len(x), 'Query IDs')
    if len(np.unique(ids)) != len(ids) or np.intersect1d(ids, bank['original_ids']).size:
        raise ValueError('Queries must have unique IDs and be disjoint from the reference originals.')
    if x.shape[1] != bank['vectors'].shape[1] or np.any(predicted >= len(bank['prototypes'])):
        raise ValueError('Query dimensions or predicted classes do not match the reference.')
    if not isinstance(k, int) or not 1 <= k <= len(bank['vectors']) or batch_size < 1:
        raise ValueError('Invalid neighbor count or query batch size.')
    proto_sim = x @ bank['prototypes'].T
    own = proto_sim[np.arange(len(x)), predicted].copy()
    proto_sim[np.arange(len(x)), predicted] = -np.inf
    margin = own - proto_sim.max(axis=1)
    indices = np.empty((len(x), k), dtype=np.int64)
    similarities = np.empty((len(x), k), dtype=np.float64)
    ties = 0
    reference = torch.as_tensor(bank['vectors'], dtype=torch.float64, device=device)
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            end = min(start + batch_size, len(x))
            scores = torch.as_tensor(x[start:end], dtype=torch.float64, device=device) @ reference.T
            values, neighbors = torch.topk(scores, min(k + 1, len(reference)), dim=1, sorted=True)
            values, neighbors = values.cpu().numpy(), neighbors.cpu().numpy()
            for row in range(end - start):
                if k < len(reference) and values[row, k - 1] == values[row, k]:
                    full = scores[row].cpu().numpy()
                    chosen = np.argsort(-full, kind='stable')[:k]
                    selected = full[chosen]
                    ties += 1
                else:
                    chosen, selected = neighbors[row, :k], values[row, :k]
                    order = np.lexsort((bank['original_ids'][chosen], -selected))
                    chosen, selected = chosen[order], selected[order]
                indices[start + row], similarities[start + row] = chosen, selected
            if on_progress:
                on_progress(end, len(x))
    return {'prototype_margin': margin,
            'knn_agreement': (bank['labels'][indices] == predicted[:, None]).mean(axis=1),
            'neighbor_ids': bank['original_ids'][indices], 'neighbor_similarities': similarities,
            'boundary_ties': ties}


def feature_matrix(raw_features, signals):
    raw = np.asarray(raw_features, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError('Expected the four original reliability features.')
    x = np.column_stack([raw[:, :3], signals['prototype_margin'], signals['knn_agreement']])
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('All geometry model features must be finite.')
    return x


def fit_models(x, correct):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(correct)
    if x.shape != (len(y), 5) or not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Expected five finite features and both correctness classes.')
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name, columns in MODEL_COLUMNS.items():
            model = LogisticRegression(**FIT_SETTINGS).fit(z[:, columns], y, sample_weight=np.ones(len(y)))
            if model.n_iter_.max() >= FIT_SETTINGS['max_iter'] or not np.array_equal(model.classes_, [0, 1]):
                raise RuntimeError(f'Invalid or unconverged correctness model: {name}')
            models[name] = model
    return {'scaler': scaler, 'models': models, 'columns': MODEL_COLUMNS, 'feature_names': FEATURE_NAMES,
            'fit_settings': FIT_SETTINGS, 'train_samples': len(y), 'train_errors': int((1 - y).sum())}


def predict_models(bundle, x):
    z = bundle['scaler'].transform(x)
    return {name: model.predict_proba(z[:, bundle['columns'][name]])[:, 1]
            for name, model in bundle['models'].items()}


def retention_at_coverage(error_scores, coverage=.9):
    scores = np.asarray(error_scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < coverage <= 1:
        raise ValueError('Expected finite error scores and coverage in (0,1].')
    keep = int(np.ceil(len(scores) * coverage))
    cutoff = np.partition(scores, keep - 1)[keep - 1]
    accepted = (scores < cutoff).astype(float)
    tied = scores == cutoff
    accepted[tied] = (keep - accepted.sum()) / tied.sum()
    return accepted
