"""Raw four-feature reliability data, before any standardization or RM fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .validation_cache import array_sha256


FEATURE_NAMES = ('msp', 'entropy', 'logit_margin', 'feature_norm')
SOURCE_KEYS = ('original_image_id', 'targets', 'logits', 'pooled_features')
ARRAY_KEYS = (*SOURCE_KEYS, 'predicted_labels', 'correct', 'features')
CACHE_KIND = 'clean-reliability-train-v1'


def make_reliability_features(logits, pooled_features) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    h = np.asarray(pooled_features, dtype=np.float64)
    if (z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2
            or h.ndim != 2 or h.shape[0] != z.shape[0] or h.shape[1] == 0
            or not np.isfinite(z).all() or not np.isfinite(h).all()):
        raise ValueError('Expected aligned nonempty finite logits and pooled feature vectors.')
    shifted = z - z.max(axis=1, keepdims=True)
    log_p = shifted - logsumexp(shifted, axis=1, keepdims=True)
    p = np.exp(log_p)
    top_two = np.sort(z, axis=1)[:, -2:]
    return np.column_stack((p.max(axis=1), -(p * log_p).sum(axis=1),
                            top_two[:, 1] - top_two[:, 0], np.linalg.norm(h, axis=1)))


def source_array_hashes(arrays: dict) -> dict:
    return {name: array_sha256(arrays[name]) for name in SOURCE_KEYS}


def cache_digest(arrays: dict, provenance: dict) -> str:
    content = {'kind': CACHE_KIND, 'features': FEATURE_NAMES, 'provenance': provenance,
               'arrays': {name: array_sha256(arrays[name]) for name in ARRAY_KEYS}}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def save_reliability_cache(path: Path, arrays: dict, provenance: dict) -> None:
    np.savez_compressed(path, **{name: arrays[name] for name in ARRAY_KEYS},
                        cache_kind=np.array(CACHE_KIND), feature_names=np.array(FEATURE_NAMES),
                        provenance_json=np.array(json.dumps(provenance, allow_nan=False)),
                        payload_sha256=np.array(cache_digest(arrays, provenance)))


def load_reliability_cache(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as saved:
        required = set(ARRAY_KEYS) | {'cache_kind', 'feature_names', 'provenance_json', 'payload_sha256'}
        if not required.issubset(saved.files) or saved['cache_kind'].item() != CACHE_KIND:
            raise ValueError('Unsupported or incomplete reliability feature cache.')
        if tuple(saved['feature_names'].tolist()) != FEATURE_NAMES:
            raise ValueError('Unexpected reliability feature names/order.')
        arrays = {name: saved[name].copy() for name in ARRAY_KEYS}
        provenance = json.loads(saved['provenance_json'].item())
        expected_digest = saved['payload_sha256'].item()
    shapes = {'original_image_id': (6000,), 'targets': (6000,), 'logits': (6000, 10),
              'pooled_features': (6000, 512), 'predicted_labels': (6000,),
              'correct': (6000,), 'features': (6000, 4)}
    if any(arrays[name].shape != shape for name, shape in shapes.items()):
        raise ValueError('Expected all 6000 Reliability Train records with 10 logits and 512 pooled features.')
    integer_names = ['original_image_id', 'targets', 'predicted_labels', 'correct']
    if (any(not np.issubdtype(arrays[name].dtype, np.integer) for name in integer_names)
            or any(not np.issubdtype(arrays[name].dtype, np.floating)
                   or not np.isfinite(arrays[name]).all()
                   for name in ['logits', 'pooled_features', 'features'])):
        raise ValueError('Expected integer IDs/labels and finite floating-point features/logits.')
    ids, targets = arrays['original_image_id'], arrays['targets']
    if (len(np.unique(ids)) != 6000 or np.any(ids < 0) or np.any(ids >= 50000)
            or np.any(targets < 0) or np.any(targets >= 10)
            or not np.array_equal(np.bincount(targets, minlength=10), np.full(10, 600))):
        raise ValueError('Invalid Reliability Train IDs or class counts.')
    if not isinstance(provenance, dict) or cache_digest(arrays, provenance) != expected_digest:
        raise ValueError('Reliability cache integrity check failed.')
    if (provenance.get('dataset') != 'CIFAR10/train' or provenance.get('split') != 'reliability_train'
            or provenance.get('augmentation') != {'type': 'none', 'parameters': {}}):
        raise ValueError('Expected clean Reliability Train provenance.')
    if source_array_hashes(arrays) != provenance.get('source_array_hashes'):
        raise ValueError('Reliability cache differs from verified source arrays.')
    predicted = arrays['logits'].argmax(axis=1)
    correct = (predicted == targets).astype(np.uint8)
    if not np.array_equal(predicted, arrays['predicted_labels']) or not np.array_equal(correct, arrays['correct']):
        raise ValueError('Cached predictions/correctness labels are inconsistent.')
    recomputed = make_reliability_features(arrays['logits'], arrays['pooled_features'])
    if not np.allclose(recomputed, arrays['features'], rtol=1e-12, atol=1e-12):
        raise ValueError('Cached reliability features do not match logits and pooled vectors.')
    flags = ['classifier_state_unchanged', 'fc_projection_verified', 'checkpoint_and_split_files_unchanged']
    if any(provenance.get(flag) is not True for flag in flags):
        raise ValueError('Missing successful extraction verification.')
    observed = {'samples': 6000, 'correct': int(correct.sum()), 'errors': int((1 - correct).sum()),
                'accuracy': float(correct.mean())}
    if provenance.get('observed_reliability_train') != observed:
        raise ValueError('Cached correctness counts differ from source extraction.')
    return arrays, provenance
