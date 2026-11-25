"""Actual selected auxiliary forwards and answer-specific CPU decisions."""

import numpy as np
from scipy.special import expit, softmax
import torch

from .independent_model_reliability import auxiliary_signals
from .reliability_features import make_reliability_features
from .round15_reliability import anomaly, route, score_lr, validate


class Runtime:
    def __init__(self, main, auxiliary, bundles, prototype, gate, output, cutoff):
        for bundle in bundles.values():
            validate(bundle)
        if output not in ('main', 'average'):
            raise ValueError('Unknown output rule.')
        self.main, self.auxiliary = main.eval().requires_grad_(False), auxiliary.eval().requires_grad_(False)
        self.bundles, self.prototype, self.gate = bundles, np.asarray(prototype), gate
        self.output, self.cutoff = output, cutoff
        self.device = next(main.parameters()).device

    def preprocess(self, images):
        x = torch.as_tensor(images)
        if x.device.type != 'cpu' or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError('End-to-end inference starts with decoded CPU NCHW images.')
        if x.dtype == torch.uint8:
            x = x.float() / 255
        elif x.dtype != torch.float32:
            raise ValueError('Input must be uint8 pixels or float32 [0,1].')
        return ((x - .5) / .5).to(self.device)

    @torch.inference_mode()
    def infer(self, images, always=False, record=False):
        x = self.preprocess(images)
        b = self.main
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
        h = b.avgpool(h).flatten(1)
        logits, pooled = b.fc(h).cpu().numpy(), h.cpu().numpy()
        base = make_reliability_features(logits, pooled)
        prediction = logits.argmax(1)
        probability = softmax(logits.astype(np.float64), axis=-1) if self.output == 'average' or record else None
        risk = score_lr(self.bundles['R0'], base) if not always else np.zeros(len(x))
        anomalous = anomaly(pooled, logits.argmax(1), self.prototype) if not always and self.gate['gate'] == 'probe' else np.zeros(len(x))
        called, probe = route(risk, base[:, 0], anomalous, self.gate) if not always else (np.ones(len(x), bool), np.zeros(len(x), bool))
        auxiliary_logits = np.zeros_like(logits) if record else None
        scores = risk.copy()
        if called.any():
            rows = torch.as_tensor(np.flatnonzero(called), device=self.device)
            auxiliary = self.auxiliary(x.index_select(0, rows)).cpu().numpy()
            if record:
                auxiliary_logits[called] = auxiliary
            features = np.column_stack((base[called], auxiliary_signals(logits[called], auxiliary)))
            scores[called] = score_lr(self.bundles[self.output], features)
            if self.output == 'average':
                probability[called] = (probability[called] + softmax(auxiliary.astype(np.float64), axis=-1)) / 2
                prediction = probability.argmax(1)
        result = {'predictions': prediction, 'scores': scores, 'called': called, 'probe': probe,
                  'accepted': scores <= self.cutoff}
        if record:
            result.update(class_probabilities=probability, error_probabilities=expit(scores), main_logits=logits,
                          pooled=pooled, auxiliary_logits=auxiliary_logits, main_risk=risk, anomaly=anomalous)
        return result


def collect_actual(runtime, images, always=False):
    result = {}
    for view in range(2):
        pieces = {}
        for begin in range(0, len(images[view]), 128):
            row = runtime.infer(torch.from_numpy(images[view, begin:begin + 128]), always=always, record=True)
            for name, value in row.items():
                pieces.setdefault(name, []).append(value)
        for name, values in pieces.items():
            result.setdefault(name, []).append(np.concatenate(values))
    return {name: np.stack(values) for name, values in result.items()}
