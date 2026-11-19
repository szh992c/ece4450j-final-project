"""Class-conditional distances and fixed-view stability for four frozen-classifier RMs."""

import warnings

import numpy as np
from scipy.special import rel_entr, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from .geometry_reliability import integer_vector, normalized_vectors
from .reliability_model import FIT_SETTINGS


FEATURE_NAMES = ('msp', 'entropy', 'logit_margin', 'prototype_margin',
                 'predicted_class_distance', 'class_distance_margin', 'probability_drop', 'mean_js')
MODEL_COLUMNS = {'A': [0, 1, 2, 3], 'B': [0, 1, 2, 3, 4, 5],
                 'C': [0, 1, 2, 3, 6, 7], 'D': list(range(8))}
VIEW_NAMES = ('horizontal_flip', 'translate_right_2_reflect', 'brightness_0.9', 'brightness_1.1')


def class_distance_signals(bank, vectors, predicted_labels, original_ids, k=20,
                           device='cpu', batch_size=128, on_progress=None):
    x = normalized_vectors(vectors)
    predicted = integer_vector(predicted_labels, len(x), 'Predicted labels')
    ids = integer_vector(original_ids, len(x), 'Query IDs')
    classes = len(bank['prototypes'])
    if (len(np.unique(ids)) != len(ids) or np.intersect1d(ids, bank['original_ids']).size
            or x.shape[1] != bank['vectors'].shape[1] or np.any(predicted >= classes)):
        raise ValueError('Queries must match reference dimensions/classes and have unique disjoint original IDs.')
    if not isinstance(k, int) or k < 1 or np.any(bank['class_counts'] < k) or batch_size < 1:
        raise ValueError('Every reference class must contain at least k neighbors.')
    neighbor_ids = np.empty((len(x), classes, k), dtype=np.int64)
    similarities = np.empty((len(x), classes, k), dtype=np.float64)
    ties = 0
    query = torch.as_tensor(x, dtype=torch.float64, device=device)
    with torch.inference_mode():
        for label in range(classes):
            members = np.flatnonzero(bank['labels'] == label)
            members = members[np.argsort(bank['original_ids'][members])]
            member_ids = bank['original_ids'][members]
            reference = torch.as_tensor(bank['vectors'][members], dtype=torch.float64, device=device)
            for start in range(0, len(x), batch_size):
                end = min(start + batch_size, len(x))
                scores = query[start:end] @ reference.T
                values, positions = torch.topk(scores, min(k + 1, len(reference)), dim=1, sorted=True)
                values, positions = values.cpu().numpy(), positions.cpu().numpy()
                for row in range(end - start):
                    if k < len(reference) and values[row, k - 1] == values[row, k]:
                        full = scores[row].cpu().numpy()
                        chosen = np.argsort(-full, kind='stable')[:k]
                        selected = full[chosen]
                        ties += 1
                    else:
                        chosen, selected = positions[row, :k], values[row, :k]
                        ordering = np.lexsort((member_ids[chosen], -selected))
                        chosen, selected = chosen[ordering], selected[ordering]
                    neighbor_ids[start + row, label] = member_ids[chosen]
                    similarities[start + row, label] = selected
            if on_progress:
                on_progress(label + 1, classes)
    means = (1 - similarities).mean(axis=2)
    own = means[np.arange(len(x)), predicted]
    others = means.copy()
    others[np.arange(len(x)), predicted] = np.inf
    return {'predicted_class_distance': own, 'class_distance_margin': others.min(axis=1) - own,
            'class_mean_distances': means, 'neighbor_ids': neighbor_ids,
            'neighbor_similarities': similarities, 'boundary_ties': ties}


def fixed_views(pixels):
    """Four independent deterministic transforms of NCHW float pixels in [0,1]."""
    if (not torch.is_tensor(pixels) or pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 32, 32)
            or not len(pixels) or not pixels.is_floating_point() or not torch.isfinite(pixels).all()
            or pixels.min() < 0 or pixels.max() > 1):
        raise ValueError('Expected nonempty finite N x 3 x 32 x 32 float pixels in [0,1].')
    translated = F.pad(pixels, (2, 0, 0, 0), mode='reflect')[..., :32]
    return torch.stack([pixels.flip(-1), translated, (pixels * .9).clamp(0, 1),
                        (pixels * 1.1).clamp(0, 1)], dim=1)


def stability_signals(base_logits, transformed_logits):
    base, changed = np.asarray(base_logits, dtype=np.float64), np.asarray(transformed_logits, dtype=np.float64)
    if (base.ndim != 2 or not len(base) or base.shape[1] < 2
            or changed.shape != (len(base), len(VIEW_NAMES), base.shape[1])
            or not np.isfinite(base).all() or not np.isfinite(changed).all()):
        raise ValueError('Expected finite aligned base logits and exactly four transformed logits per image.')
    p, q = softmax(base, axis=1), softmax(changed, axis=2)
    predicted = base.argmax(axis=1)
    selected = q[np.arange(len(base))[:, None], np.arange(len(VIEW_NAMES))[None, :], predicted[:, None]]
    drop = p[np.arange(len(base)), predicted] - selected.mean(axis=1)
    midpoint = (p[:, None] + q) / 2
    js = .5 * (rel_entr(p[:, None], midpoint).sum(axis=2) + rel_entr(q, midpoint).sum(axis=2))
    return {'probability_drop': drop, 'mean_js': np.maximum(js.mean(axis=1), 0)}


def feature_matrix(raw, prototype, distances, stability):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError('Expected the original four raw reliability features.')
    x = np.column_stack([raw[:, :3], prototype, distances['predicted_class_distance'],
                         distances['class_distance_margin'], stability['probability_drop'], stability['mean_js']])
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('All round-two inputs must be finite; no imputation is used.')
    return x


def fit_models(x, correct):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(correct)
    if (x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('Expected eight finite features and both aligned correctness classes.')
    scaler = StandardScaler().fit(x)
    z, models = scaler.transform(x), {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name, columns in MODEL_COLUMNS.items():
            model = LogisticRegression(**FIT_SETTINGS).fit(z[:, columns], y, sample_weight=np.ones(len(y)))
            if model.n_iter_.max() >= FIT_SETTINGS['max_iter'] or not np.array_equal(model.classes_, [0, 1]):
                raise RuntimeError(f'Invalid or unconverged correctness model: {name}')
            models[name] = model
    return {'scaler': scaler, 'models': models, 'columns': MODEL_COLUMNS, 'feature_names': FEATURE_NAMES,
            'settings': FIT_SETTINGS, 'train_samples': len(y), 'train_errors': int((1 - y).sum())}


def predict_models(bundle, x):
    z = bundle['scaler'].transform(x)
    return {name: model.predict_proba(z[:, bundle['columns'][name]])[:, 1]
            for name, model in bundle['models'].items()}
