"""Round 28 post-hoc orthogonal 3-signal + temperature calibration mechanisms (1x inference)."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray,
                    bounds: tuple[float, float] = (0.05, 10.0)) -> dict:
    """Fit scalar temperature T* minimizing cross-entropy NLL strictly on clean validation logits."""
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.int64)
    if logits.ndim != 2 or targets.shape != (len(logits),) or len(logits) == 0:
        raise ValueError('val_logits (N, C) and val_targets (N,) must be aligned and nonempty.')
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite validation logits.')

    rows = np.arange(len(logits))

    def nll(temp: float) -> float:
        lsm = log_softmax(logits / float(temp), axis=1)
        return float(-np.mean(lsm[rows, targets]))

    nll_before = nll(1.0)
    res = minimize_scalar(nll, bounds=bounds, method='bounded', options={'xatol': 1e-7})
    if not res.success:
        raise RuntimeError(f'Temperature scaling optimization failed: {res.message}')
    t_star = float(res.x)
    nll_after = float(res.fun)
    if nll_before < nll_after:
        t_star = 1.0
        nll_after = nll_before
    return {'temperature': t_star, 'nll_before': float(nll_before), 'nll_after': float(nll_after)}


def fit_normalized_pca_subspace(train_features: np.ndarray, variance_threshold: float = 0.95) -> dict:
    """Fit L2-normalized clean-train PCA principal subspace and return its orthogonal complement basis."""
    feats = np.asarray(train_features, dtype=np.float64)
    if feats.ndim != 2 or len(feats) < 2 or feats.shape[1] < 2:
        raise ValueError('train_features must be 2D (N >= 2, D >= 2).')
    if not (0.0 < variance_threshold < 1.0):
        raise ValueError('variance_threshold must be strictly between 0 and 1.')

    norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    u = feats / norms
    mean_u = u.mean(axis=0)
    uc = u - mean_u
    _, s, vt = np.linalg.svd(uc, full_matrices=False)
    var = s ** 2
    total_var = float(np.sum(var))
    if total_var <= 0.0:
        raise ValueError('Degenerate zero-variance normalized features.')
    cum = np.cumsum(var) / total_var
    k = int(np.searchsorted(cum, variance_threshold, side='left')) + 1
    k = min(max(k, 1), vt.shape[0] - 1)
    v_perp = np.ascontiguousarray(vt[k:].T)
    return {
        'mean_u': mean_u,
        'v_perp': v_perp,
        'k': k,
        'residual_dim': int(vt.shape[0] - k),
        'explained_variance': float(cum[k - 1]),
        'variance_threshold': float(variance_threshold),
    }


def angular_residual_shift(features: np.ndarray, subspace: dict) -> np.ndarray:
    """Compute negative angular off-manifold residual norm (larger = more in-distribution)."""
    feats = np.asarray(features, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[1] != len(subspace['mean_u']):
        raise ValueError('features shape mismatch with fitted subspace.')
    norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    u = feats / norms
    proj = (u - subspace['mean_u']) @ subspace['v_perp']
    return -np.linalg.norm(proj, axis=1)


def normalized_entropy_risk(probabilities: np.ndarray) -> np.ndarray:
    """Compute normalized Shannon entropy H(p)/ln(C) in [0, 1] as base risk (higher = riskier)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2 or not np.isfinite(probs).all():
        raise ValueError('probabilities must be finite 2D (N, C >= 2).')
    clipped = np.clip(probs, 1e-15, 1.0)
    entropy = -np.sum(probs * np.log(clipped), axis=1)
    return entropy / np.log(float(probs.shape[1]))


def multiplicative_dual_sirc_risk(
    base_risk: np.ndarray,
    s_norm: np.ndarray,
    gate_norm: dict,
    s_res: np.ndarray,
    gate_res: dict,
) -> np.ndarray:
    """Combine base uncertainty with multiplicative radial norm and angular residual SIRC gates."""
    base = np.maximum(np.asarray(base_risk, dtype=np.float64), 1e-12)
    sn = np.asarray(s_norm, dtype=np.float64)
    sr = np.asarray(s_res, dtype=np.float64)
    if not (base.shape == sn.shape == sr.shape and base.ndim == 1):
        raise ValueError('base_risk, s_norm, and s_res must be aligned 1D arrays.')
    if not (np.isfinite(base).all() and np.isfinite(sn).all() and np.isfinite(sr).all()):
        raise ValueError('Non-finite inputs to multiplicative_dual_sirc_risk.')
    exp_norm = np.exp(np.clip(-float(gate_norm['a']) * (sn - float(gate_norm['b'])), -30.0, 30.0))
    exp_res = np.exp(np.clip(-float(gate_res['a']) * (sr - float(gate_res['b'])), -30.0, 30.0))
    return base * (1.0 + exp_norm) * (1.0 + exp_res)
