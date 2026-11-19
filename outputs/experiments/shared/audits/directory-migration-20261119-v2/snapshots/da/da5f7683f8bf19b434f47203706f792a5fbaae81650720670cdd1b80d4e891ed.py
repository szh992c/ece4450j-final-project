"""Eager layer3 rejection with canonical CPU detector and formal RM scoring."""

import numpy as np
import torch

from .early_error import early_features, predict_error, summary_features
from .reliability_features import make_reliability_features
from .reliability_model import predict_reliability


def full_score(rm_bundle, logits, pooled):
    """Return the frozen formal RM-Clean P(error), using its CPU float64 formula."""
    raw = make_reliability_features(logits, pooled)
    probability_correct = predict_reliability(rm_bundle, raw)['RM-Clean']
    score = 1 - np.asarray(probability_correct, dtype=np.float64)
    if (score.shape != (len(raw),) or not np.isfinite(score).all()
            or (score < 0).any() or (score > 1).any()):
        raise ValueError('Formal RM-Clean must return one finite error probability per survivor.')
    return score


class EarlyErrorRuntime:
    """Resident CPU CIFAR pixels to actual conditional classification decisions.

    The frozen prefix is evaluated once. Layer3 rejects never have a final
    prediction, logit vector, or RM score; only survivors may invoke the suffix.
    """

    def __init__(self, route, detector_bundle, rm_bundle, early_cutoff, final_cutoff):
        if getattr(route, 'position', None) != 'layer3':
            raise ValueError('Early-error inference requires the frozen layer3 route.')
        if detector_bundle.get('target') != 'final_error' or detector_bundle.get('family') not in ('D1', 'D2', 'D3'):
            raise ValueError('Expected a layer3 final-error detector bundle.')
        if early_cutoff is not None and not np.isfinite(early_cutoff):
            raise ValueError('early_cutoff must be finite or None to disable early rejection.')
        if np.isnan(final_cutoff):
            raise ValueError('final_cutoff must not be NaN.')
        self.route = route.eval().requires_grad_(False)
        self.detector_bundle, self.rm_bundle = detector_bundle, rm_bundle
        self.early_cutoff, self.final_cutoff = early_cutoff, float(final_cutoff)
        self.device = next(route.parameters()).device
        self.classes = int(route.backbone.fc.out_features)

    def full_score(self, logits, pooled):
        return full_score(self.rm_bundle, logits, pooled)

    def _preprocess(self, images):
        if isinstance(images, np.ndarray):
            images = torch.as_tensor(images)
        if (not isinstance(images, torch.Tensor) or images.device.type != 'cpu'
                or images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32)
                or images.dtype not in (torch.uint8, torch.float32)):
            raise ValueError('Expected resident CPU N by 3 by 32 by 32 uint8 or float32 pixels.')
        if images.dtype == torch.float32 and (not torch.isfinite(images).all()
                or (images < 0).any() or (images > 1).any()):
            raise ValueError('Float32 input pixels must be finite and in [0, 1].')
        # Match the canonical CPU normalization operation order before transfer.
        scaled = images.float() / 255 if images.dtype == torch.uint8 else images
        return (scaled * 2 - 1).to(self.device)

    def _empty_result(self, n):
        prediction = np.empty(n, dtype=object)
        prediction.fill(None)
        return {'prediction': prediction,
                'logits': np.full((n, self.classes), np.nan, dtype=np.float32),
                'prediction_valid': np.zeros(n, dtype=bool),
                'accepted': np.zeros(n, dtype=bool),
                'early_rejected': np.zeros(n, dtype=bool),
                'decision_stage': np.full(n, 'final', dtype='U6'),
                'decision': np.full(n, 'reject', dtype='U6'),
                'early_error_score': np.full(n, np.nan, dtype=np.float64),
                'final_error_score': np.full(n, np.nan, dtype=np.float64)}

    def _finish_survivors(self, features, rows, result):
        if not len(rows):
            return result
        remaining = (features if len(rows) == len(features) else features.index_select(
            0, torch.as_tensor(rows, device=features.device)))
        final, pooled = self.route.suffix(remaining)
        logits = final.cpu().numpy()
        if logits.shape != (len(rows), self.classes) or not np.isfinite(logits).all():
            raise ValueError('The frozen suffix must return aligned finite final logits.')
        scores = self.full_score(logits, pooled.cpu().numpy())
        result['prediction'][rows] = [int(value) for value in logits.argmax(axis=1)]
        result['logits'][rows] = logits
        result['prediction_valid'][rows] = True
        result['accepted'][rows] = scores <= self.final_cutoff
        result['decision'][rows] = np.where(result['accepted'][rows], 'accept', 'reject')
        result['final_error_score'][rows] = scores
        return result

    @torch.inference_mode()
    def full(self, images):
        """Full RM-Clean control with no detector work and the same output contract."""
        x = self._preprocess(images)
        result = self._empty_result(len(x))
        if not len(x):
            return result
        self.route.eval()
        features = self.route.prefix(x)
        return self._finish_survivors(features, np.arange(len(x)), result)

    @torch.inference_mode()
    def infer(self, images):
        """Return ordered decisions; None early_cutoff closes only the early gate."""
        x = self._preprocess(images)
        result = self._empty_result(len(x))
        if not len(x):
            return result
        self.route.eval()
        features = self.route.prefix(x)
        head_logits = self.route.head(features).cpu().numpy()
        if self.detector_bundle['family'] == 'D1':
            detector_x = summary_features(head_logits)
        else:
            pooled = features.mean(dim=(2, 3)).cpu().numpy()
            detector_x = early_features(pooled, head_logits)
        score = predict_error(self.detector_bundle, detector_x)
        rejected = (np.zeros(len(x), dtype=bool) if self.early_cutoff is None
                    else score >= self.early_cutoff)
        result['early_error_score'][:] = score
        result['early_rejected'][:] = rejected
        result['decision_stage'][rejected] = 'layer3'
        return self._finish_survivors(features, np.flatnonzero(~rejected), result)
