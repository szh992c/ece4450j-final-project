"""Versioned prediction caches with integrity and full-Validation checks."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


FORMAT_VERSION = 1


def array_sha256(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    if values.dtype.hasobject:
        raise ValueError('Object arrays are not supported in prediction caches.')
    digest = hashlib.sha256()
    digest.update(json.dumps([values.dtype.str, list(values.shape)]).encode('utf-8'))
    digest.update(b'\0')
    digest.update(values.tobytes())
    return digest.hexdigest()


def validation_ids_sha256(image_ids) -> str:
    return array_sha256(np.asarray(image_ids, dtype='<i8'))


def prediction_array_hashes(image_ids, targets, logits) -> dict[str, str]:
    return {name: array_sha256(values) for name, values in
            [('original_image_id', image_ids), ('targets', targets), ('logits', logits)]}


def payload_sha256(image_ids, targets, logits, provenance: dict) -> str:
    digest = hashlib.sha256(b'cifar10-validation-cache-v1\0')
    for name, values in [('original_image_id', image_ids), ('targets', targets), ('logits', logits)]:
        digest.update(name.encode('utf-8') + b'\0' + array_sha256(values).encode('ascii'))
    digest.update(json.dumps(provenance, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode('utf-8'))
    return digest.hexdigest()


def save_prediction_cache(path: Path, image_ids, targets, logits, provenance: dict) -> None:
    """Bind arrays, their dtype/shape/order and source inference evidence together."""
    np.savez_compressed(path, original_image_id=image_ids, targets=targets, logits=logits,
                        provenance_json=np.array(json.dumps(provenance, allow_nan=False)),
                        format_version=np.array(FORMAT_VERSION),
                        payload_sha256=np.array(payload_sha256(image_ids, targets, logits, provenance)))


def load_validation_cache(path: Path) -> tuple:
    """Verify before returning data; replay needs neither the model nor image files."""
    with np.load(path, allow_pickle=False) as saved:
        required = {'original_image_id', 'targets', 'logits', 'provenance_json',
                    'format_version', 'payload_sha256'}
        if not required.issubset(saved.files):
            raise ValueError('Cache has no complete integrity manifest; rerun with --checkpoint '
                             'to create a new cache. The original file will not be modified.')
        if saved['format_version'].item() != FORMAT_VERSION:
            raise ValueError('Unsupported prediction cache version; rerun with --checkpoint.')
        image_ids, targets, logits = (saved[key].copy() for key in
                                      ['original_image_id', 'targets', 'logits'])
        provenance = json.loads(saved['provenance_json'].item())
        expected_digest = saved['payload_sha256'].item()
    if not isinstance(provenance, dict):
        raise ValueError('Invalid source inference provenance.')
    if (logits.shape != (4000, 10) or targets.shape != (4000,) or image_ids.shape != (4000,)
            or not np.issubdtype(logits.dtype, np.floating)
            or not np.issubdtype(targets.dtype, np.integer)
            or not np.issubdtype(image_ids.dtype, np.integer)):
        raise ValueError('Expected a complete Validation cache: 4000 images, 10 classes, integer IDs/labels.')
    if (not np.isfinite(logits).all() or np.any(targets < 0) or np.any(targets >= 10)
            or np.any(image_ids < 0) or np.any(image_ids >= 50000)
            or len(np.unique(image_ids)) != 4000
            or not np.array_equal(np.bincount(targets, minlength=10), np.full(10, 400))):
        raise ValueError('Invalid Validation IDs, class counts, labels or nonfinite logits.')
    if payload_sha256(image_ids, targets, logits, provenance) != expected_digest:
        raise ValueError('Prediction cache integrity check failed: arrays or provenance changed.')
    if provenance.get('dataset') != 'CIFAR10/train' or provenance.get('split') != 'validation':
        raise ValueError('Only a Validation prediction cache is accepted by this entry point.')
    if validation_ids_sha256(image_ids) != provenance.get('validation_ids_sha256'):
        raise ValueError('Cache image IDs do not match the source Validation split/order.')
    flags = ['checkpoint_validation_reproduced', 'classifier_state_unchanged',
             'checkpoint_and_split_files_unchanged']
    if any(provenance.get(flag) is not True for flag in flags):
        raise ValueError('Cache lacks successful source inference verification; rerun with --checkpoint.')
    z = logits.astype(np.float64)
    observed = {'samples': 4000, 'accuracy': float((z.argmax(axis=1) == targets).mean()),
                'loss': float((logsumexp(z, axis=1) - z[np.arange(4000), targets]).mean())}
    for name, tolerance in [('observed_validation', 1e-10), ('recorded_validation', 1e-5)]:
        expected = provenance.get(name)
        if (not isinstance(expected, dict) or expected.get('samples') != 4000
                or expected.get('accuracy') != observed['accuracy']
                or not isinstance(expected.get('loss'), (int, float))
                or not math.isfinite(expected['loss'])
                or not math.isclose(expected['loss'], observed['loss'], rel_tol=tolerance, abs_tol=1e-10)):
            raise ValueError(f'Cached validation metrics differ from source {name}.')
    if prediction_array_hashes(image_ids, targets, logits) != provenance.get('prediction_arrays_sha256'):
        raise ValueError('Cache does not match the source prediction arrays; rerun with --checkpoint.')
    verification = {
        'payload_sha256_verified': True, 'full_validation_schema_verified': True,
        'source_validation_ids_verified': True, 'source_validation_metrics_verified': True,
        'source_prediction_arrays_verified': True,
        'recomputed_validation': observed,
    }
    return image_ids, targets, logits, provenance, verification
