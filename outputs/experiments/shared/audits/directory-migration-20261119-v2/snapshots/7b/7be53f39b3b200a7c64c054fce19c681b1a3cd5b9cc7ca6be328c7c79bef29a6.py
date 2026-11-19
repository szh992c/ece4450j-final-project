"""One frozen backbone pass, two side heads and a final reliability decision."""

import numpy as np
import torch

from .cross_layer_reliability import cross_layer_features, FrozenScorer
from .reliability_features import make_reliability_features
from .reliability_model import predict_reliability


class CrossLayerRuntime:
    def __init__(self, backbone, heads, rm_bundle, scorer=None, cutoffs=None):
        if set(heads) != {'layer2', 'layer3'}:
            raise ValueError('Both frozen side heads are required.')
        self.backbone = backbone.eval().requires_grad_(False)
        self.heads = {key: head.eval().requires_grad_(False) for key, head in heads.items()}
        self.rm_bundle, self.cutoffs = rm_bundle, cutoffs or {}
        self._scorer = None
        self.scorer = scorer
        self.device = next(backbone.parameters()).device

    @property
    def scorer(self):
        return self._scorer

    @scorer.setter
    def scorer(self,bundle):
        self._scorer = None if bundle is None else FrozenScorer(bundle)

    def preprocess(self, images):
        x = torch.as_tensor(images)
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError('Require NCHW 32x32 RGB images.')
        if x.dtype == torch.uint8:
            x = x.float() / 255
        elif x.dtype != torch.float32 or not torch.isfinite(x).all() or (len(x) and (x.min() < 0 or x.max() > 1)):
            raise ValueError('Images must be uint8 or finite float32 in [0,1].')
        return (x * 2 - 1).to(self.device)

    @torch.inference_mode()
    def collect(self, images, *, side_heads=True):
        inputs = self.preprocess(images)
        if not len(inputs):
            return {'final_logits': np.empty((0, 10), np.float32), 'pooled': np.empty((0, 512), np.float32),
                    'layer2_logits': np.empty((0, 10), np.float32), 'layer3_logits': np.empty((0, 10), np.float32)}
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(inputs))))
        x = b.layer2(b.layer1(x))
        z2 = self.heads['layer2'](x) if side_heads else None
        x = b.layer3(x)
        z3 = self.heads['layer3'](x) if side_heads else None
        pooled = b.avgpool(b.layer4(x)).flatten(1)
        final = b.fc(pooled)
        result = {'final_logits': final.cpu().numpy(), 'pooled': pooled.cpu().numpy()}
        if side_heads:
            result.update(layer2_logits=z2.cpu().numpy(), layer3_logits=z3.cpu().numpy())
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError('Frozen inference produced nonfinite features.')
        return result

    @torch.inference_mode()
    def infer(self, images, method='candidate'):
        if method not in ('candidate', 'RM-Clean'):
            raise ValueError('Expected candidate or RM-Clean inference.')
        if method == 'candidate' and self.scorer is None:
            raise ValueError('Candidate weights are missing.')
        if len(images) == 0:
            self.preprocess(images)
            return {'prediction': np.empty(0, np.int64), 'accepted': np.empty(0, bool),
                    'final_score': np.empty(0, np.float64)}
        raw = self.collect(images, side_heads=method == 'candidate')
        if method == 'candidate':
            features = cross_layer_features(raw['layer2_logits'], raw['layer3_logits'],
                                             raw['final_logits'], raw['pooled'])
            scores = self.scorer(features)
        else:
            scores = 1 - predict_reliability(self.rm_bundle,
                make_reliability_features(raw['final_logits'], raw['pooled']))['RM-Clean']
        return {'prediction': raw['final_logits'].argmax(1),
                'accepted': scores <= self.cutoffs.get(method, np.inf), 'final_score': scores}
