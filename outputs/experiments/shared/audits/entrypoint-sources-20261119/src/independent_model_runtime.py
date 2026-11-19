"""Frozen classifier inference and scoring with one to three complete forwards."""

import numpy as np
import torch

from .independent_model_reliability import auxiliary_signals, predict_score, validate_bundle
from .reliability_features import make_reliability_features
from .reliability_model import predict_reliability


class IndependentModelRuntime:
    def __init__(self, backbone, auxiliaries, rm_bundle, scorer=None, cutoffs=None):
        if set(auxiliaries) != {43, 44}:
            raise ValueError('Both predeclared auxiliary seeds must be available.')
        self.backbone = backbone.eval().requires_grad_(False)
        self.auxiliaries = {s: m.eval().requires_grad_(False) for s, m in auxiliaries.items()}
        self.rm_bundle, self.scorer, self.cutoffs = rm_bundle, scorer, cutoffs or {}
        self.device = next(backbone.parameters()).device
        if scorer is not None:
            validate_bundle(scorer)

    @property
    def scorer(self):
        return self._scorer

    @scorer.setter
    def scorer(self, value):
        if value is not None:
            validate_bundle(value)
        self._scorer = value

    def preprocess(self, images):
        x = torch.as_tensor(images)
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError('Require NCHW CIFAR images.')
        if x.dtype == torch.uint8:
            x = x.float() / 255
        elif x.dtype != torch.float32 or not torch.isfinite(x).all() or (len(x) and (x.min() < 0 or x.max() > 1)):
            raise ValueError('Images must be uint8 or finite float32 in [0,1].')
        return (x * 2 - 1).to(self.device)

    @torch.inference_mode()
    def collect(self, images, seeds=(43, 44), *, include_main=True):
        x = self.preprocess(images)
        result = {}
        if include_main:
            b = self.backbone
            h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
            h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
            pooled = b.avgpool(h).flatten(1)
            result = {'final_logits': b.fc(pooled).cpu().numpy(), 'pooled': pooled.cpu().numpy()}
        for seed in seeds:
            result[f'aux{seed}_logits'] = self.auxiliaries[seed](x).cpu().numpy()
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError('Frozen classifier produced nonfinite logits.')
        return result

    @torch.inference_mode()
    def infer(self, images, method='candidate'):
        if method not in ('candidate', 'RM-Clean', 'R0') or (method == 'candidate' and self.scorer is None):
            raise ValueError('Expected a frozen candidate or complete main-model reference.')
        seeds = self.scorer['auxiliary_seeds'] if method == 'candidate' else []
        raw = self.collect(images, seeds)
        base = make_reliability_features(raw['final_logits'], raw['pooled'])
        if method == 'RM-Clean':
            score = 1 - predict_reliability(self.rm_bundle, base)['RM-Clean']
        else:
            bundle = self.scorer if method == 'candidate' else self.r0_bundle
            x = base
            if seeds:
                signals = [auxiliary_signals(raw['final_logits'], raw[f'aux{s}_logits']) for s in seeds]
                if len(seeds) == 1:
                    combined = signals[0]
                else:
                    a, b = signals
                    combined = np.column_stack(((a[:, 0] + b[:, 0]) / 2, np.minimum(a[:, 1], b[:, 1]),
                                                (a[:, 2] + b[:, 2]) / 2, (2 - a[:, 3] - b[:, 3]) / 2))
                x = np.column_stack((base, combined))
            score = predict_score(bundle, x)
        return {'prediction': raw['final_logits'].argmax(1), 'accepted': score <= self.cutoffs[method],
                'final_score': score}
