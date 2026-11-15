"""Weighted clean/augmented reliability training with the fixed clean scaler."""

import copy
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .reliability_model import FIT_SETTINGS, checked_features


def fit_augmented_models(clean_bundle, clean, augmented):
    if clean_bundle['settings'] != FIT_SETTINGS:
        raise ValueError('Augmented and clean models must use identical regularization settings.')
    if (not np.array_equal(clean['original_image_id'], augmented['original_image_id'])
            or not np.array_equal(clean['targets'], augmented['targets'])):
        raise ValueError('Clean/augmented records must refer to the same original images in the same order.')
    for records in [clean, augmented]:
        expected = (records['logits'].argmax(axis=1) == records['targets']).astype(int)
        if not np.array_equal(expected, records['correct']):
            raise ValueError('Each view needs its own recomputed correctness labels.')
    x = np.vstack([checked_features(clean['features']), checked_features(augmented['features'])])
    y = np.concatenate([clean['correct'], augmented['correct']])
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Reliability training requires both correctness classes.')
    bundle = copy.deepcopy(clean_bundle)
    z = bundle['scaler'].transform(x)
    weights = np.full(len(y), .5)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name, columns in [('RM-Augmented', [0, 1, 2, 3]), ('RM-Augmented-NoNorm', [0, 1, 2])]:
            model = LogisticRegression(**FIT_SETTINGS).fit(z[:, columns], y, sample_weight=weights)
            if model.n_iter_.max() >= FIT_SETTINGS['max_iter'] or not np.array_equal(model.classes_, [0, 1]):
                raise RuntimeError(f'Invalid or unconverged augmented model: {name}')
            bundle['models'][name] = model
            bundle['feature_indices'][name] = columns
    bundle['augmented_training'] = {
        'clean_records': len(clean['correct']), 'augmented_records': len(augmented['correct']),
        'per_record_weight': .5, 'weight_sum': float(weights.sum()), 'per_original_total_weight': 1.0,
        'clean_errors': int((1 - clean['correct']).sum()),
        'augmented_errors': int((1 - augmented['correct']).sum()),
        'scaler_refitted': False,
    }
    return bundle
