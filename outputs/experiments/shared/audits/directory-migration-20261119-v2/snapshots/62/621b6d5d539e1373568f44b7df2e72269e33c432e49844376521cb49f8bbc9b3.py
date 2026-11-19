"""Small supervised correctness models with a shared training-only scaler."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .reliability_features import FEATURE_NAMES


FIT_SETTINGS = {'C': 1.0, 'l1_ratio': 0.0, 'solver': 'lbfgs', 'class_weight': None,
                'max_iter': 2000, 'tol': 1e-8}
FEATURE_INDICES = {'RM-Clean': [0, 1, 2, 3], 'RM-NoNorm': [0, 1, 2]}


def checked_features(features):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError('Expected a finite nonempty N x 4 raw reliability feature matrix.')
    return x


def fit_clean_models(features, correct) -> dict:
    x = checked_features(features)
    y = np.asarray(correct)
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Training needs aligned correctness labels containing both 0 and 1.')
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name, columns in FEATURE_INDICES.items():
            model = LogisticRegression(**FIT_SETTINGS)
            model.fit(z[:, columns], y, sample_weight=np.ones(len(y)))
            if not np.array_equal(model.classes_, [0, 1]) or model.n_iter_.max() >= FIT_SETTINGS['max_iter']:
                raise RuntimeError(f'{name} has invalid class order or did not converge.')
            models[name] = model
    return {'scaler': scaler, 'models': models, 'feature_indices': FEATURE_INDICES,
            'feature_names': FEATURE_NAMES, 'settings': FIT_SETTINGS,
            'train_samples': len(y), 'train_correct': int(y.sum()), 'train_errors': int((1 - y).sum())}


def predict_reliability(bundle: dict, features) -> dict[str, np.ndarray]:
    z = bundle['scaler'].transform(checked_features(features))
    return {name: model.predict_proba(z[:, bundle['feature_indices'][name]])[:, 1]
            for name, model in bundle['models'].items()}
