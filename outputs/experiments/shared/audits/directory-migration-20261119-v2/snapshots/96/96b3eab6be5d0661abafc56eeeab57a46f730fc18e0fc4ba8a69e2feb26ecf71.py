"""Single SDN exit with a frozen CIFAR ResNet and real conditional execution."""

import numpy as np
import torch
from torch import nn


class SDNInternalClassifier(nn.Module):
    """Match the pinned SDN InternalClassifier, including unconstrained alpha."""

    def __init__(self, position):
        super().__init__()
        if position not in ('layer2', 'layer3'):
            raise ValueError('Only layer2 and layer3 are supported.')
        self.position = position
        size, channels = (16, 128) if position == 'layer2' else (8, 256)
        self.max_pool = nn.MaxPool2d(size // 4)
        self.avg_pool = nn.AvgPool2d(size // 4)
        self.alpha = nn.Parameter(torch.rand(1))
        self.linear = nn.Linear(channels * 16, 10)

    def forward(self, x):
        mixed = self.alpha * self.max_pool(x) + (1 - self.alpha) * self.avg_pool(x)
        return self.linear(mixed.reshape(len(x), -1))


class FrozenEarlyExit(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.head = head
        self.position = head.position

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def prefix(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer2(b.layer1(x))
        return b.layer3(x) if self.position == 'layer3' else x

    def suffix(self, features):
        b = self.backbone
        if self.position == 'layer2':
            features = b.layer3(features)
        pooled = b.avgpool(b.layer4(features)).flatten(1)
        return b.fc(pooled), pooled

    def forward(self, x):
        """Diagnostic path; always computes both heads, never used for timing."""
        with torch.no_grad():
            features = self.prefix(x)
            final, pooled = self.suffix(features)
        return self.head(features), final, pooled

    @torch.inference_mode()
    def infer(self, x, gate, exit_threshold, final_scorer, final_threshold):
        """Gate/scorer consume float32 logits on CPU and score in float64.

        Prefix executes once. Only survivors execute the suffix, using existing
        features. Returned arrays retain the input order; early answers cannot
        subsequently be rejected. A None exit threshold disables exiting.
        """
        n = len(x)
        if n == 0:
            return {'prediction': np.empty(0, dtype=np.int64), 'accepted': np.empty(0, dtype=bool),
                    'early': np.empty(0, dtype=bool), 'exit': np.empty(0, dtype='U6'),
                    'logits': np.empty((0, 10), dtype=np.float32),
                    'gate_probability': np.empty(0), 'final_score': np.empty(0)}
        features = self.prefix(x)
        early_logits = self.head(features).cpu().numpy()
        confidence = np.asarray(gate(early_logits), dtype=np.float64)
        if confidence.shape != (n,) or not np.isfinite(confidence).all():
            raise ValueError('Gate must return one finite probability per input.')
        early = np.zeros(n, dtype=bool) if exit_threshold is None else confidence >= exit_threshold
        logits = early_logits.copy()
        accepted = early.copy()
        scores = np.full(n, np.nan)
        survivors = np.flatnonzero(~early)
        if len(survivors):
            # Avoid GPU nonzero and its separate synchronization.
            if len(survivors) == n:
                remaining = features
            else:
                indices = torch.as_tensor(survivors, device=features.device)
                remaining = features.index_select(0, indices)
            final, pooled = self.suffix(remaining)
            final = final.cpu().numpy()
            pooled = pooled.cpu().numpy()
            score = np.asarray(final_scorer(final, pooled, early_logits[survivors]), dtype=np.float64)
            if score.shape != (len(survivors),) or not np.isfinite(score).all():
                raise ValueError('Final scorer must return aligned finite error scores.')
            logits[survivors] = final
            scores[survivors] = score
            accepted[survivors] = score <= final_threshold
        return {'prediction': logits.argmax(1), 'accepted': accepted, 'early': early,
                'exit': np.where(early, self.position, 'final'), 'logits': logits,
                'gate_probability': confidence, 'final_score': scores}


def author_sdn_predictions(early_logits, final_logits, threshold):
    """Author's fallback selects the most confident head; project uses final."""
    from scipy.special import softmax
    a = softmax(np.asarray(early_logits, dtype=np.float64), axis=1).max(1)
    b = softmax(np.asarray(final_logits, dtype=np.float64), axis=1).max(1)
    take_early = (a >= threshold) | (a >= b)
    return np.where(take_early, np.asarray(early_logits).argmax(1), np.asarray(final_logits).argmax(1))
