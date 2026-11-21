"""Actual conditional auxiliary forward, including empty and partial batches."""

import numpy as np
from scipy.special import expit, logsumexp
import torch

from .conditional_auxiliary import call_mask
from .independent_model_reliability import auxiliary_signals, predict_score, validate_bundle
from .independent_model_runtime import IndependentModelRuntime
from .reliability_features import make_reliability_features


class ConditionalAuxiliaryRuntime(IndependentModelRuntime):
    def __init__(self, original, models, routes=None, cutoffs=None):
        super().__init__(original.backbone, original.auxiliaries, original.rm_bundle, cutoffs=cutoffs)
        if set(models) != {'R0', 'R1-43', 'R1-44'}:
            raise ValueError('Require all three frozen R0/R1 scoring bundles.')
        for name, bundle in models.items():
            if validate_bundle(bundle) != name:
                raise ValueError('Frozen method and model label differ.')
        self.models, self.routes = models, routes or {}

    @torch.inference_mode()
    def main(self, images, include_pooled=True):
        x = self.preprocess(images)
        if not len(x):
            return x, {'final_logits': np.empty((0, 10), np.float32),
                       'pooled': np.empty((0, 512), np.float32)}
        b = self.backbone
        h = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        h = b.layer4(b.layer3(b.layer2(b.layer1(h))))
        pooled = b.avgpool(h).flatten(1)
        result = {'final_logits': b.fc(pooled).cpu().numpy()}
        if include_pooled:
            result['pooled'] = pooled.cpu().numpy()
        return x, result

    @torch.inference_mode()
    def auxiliary(self, x, seed):
        if seed not in (43, 44):
            raise ValueError('Only the predeclared auxiliary seeds are available.')
        return self.auxiliaries[seed](x).cpu().numpy() if len(x) else np.empty((0, 10), np.float32)

    def base(self, raw):
        if not len(raw['final_logits']):
            return np.empty((0, 4), np.float64), np.empty(0, np.float64)
        values = make_reliability_features(raw['final_logits'], raw['pooled'])
        return values, predict_score(self.models['R0'], values)

    def full_score(self, raw, base, auxiliary_logits, seed):
        if not len(base):
            return np.empty(0, np.float64)
        signals = auxiliary_signals(raw['final_logits'], auxiliary_logits)
        return predict_score(self.models[f'R1-{seed}'], np.column_stack((base, signals)))

    @torch.inference_mode()
    def conditional(self, x, raw, base, r0_score, seed, threshold):
        called = call_mask(r0_score, threshold)
        score = r0_score.copy()
        # Uncalled slots are zero placeholders, never consumed as auxiliary evidence.
        logits = np.zeros((len(score), 10), np.float32)
        if called.any():
            selected = torch.as_tensor(np.flatnonzero(called), device=x.device)
            actual = self.auxiliary(x.index_select(0, selected), seed)
            logits[called] = actual
            selected_raw = {key: value[called] for key, value in raw.items()}
            score[called] = self.full_score(selected_raw, base[called], actual, seed)
        return score, called, logits

    @torch.inference_mode()
    def infer(self, images, method):
        if method not in ('MSP', 'R0', 'R1-43', 'R1-44') and method not in self.routes:
            raise ValueError('Unknown frozen inference path.')
        if method not in self.cutoffs:
            raise ValueError('Every inference path needs a frozen acceptance cutoff.')
        x, raw = self.main(images, include_pooled=method != 'MSP')
        if not len(x):
            return {'prediction': np.empty(0, np.int64), 'accepted': np.empty(0, bool),
                    'called': np.empty(0, bool), 'final_score': np.empty(0, np.float64)}
        called = np.zeros(len(x), bool)
        if method == 'MSP':
            z = raw['final_logits'].astype(np.float64)
            score = 1 - np.exp(z.max(1) - logsumexp(z, axis=1))
        else:
            base = make_reliability_features(raw['final_logits'], raw['pooled'])
            if method.startswith('R1-'):
                seed = int(method[-2:])
                score = self.full_score(raw, base, self.auxiliary(x, seed), seed)
                called[:] = True
            else:
                r0_score = predict_score(self.models['R0'], base)
                if method == 'R0':
                    score = r0_score
                else:
                    route = self.routes[method]
                    score, called, _ = self.conditional(x, raw, base, r0_score, route['seed'], route['threshold'])
        return {'prediction': raw['final_logits'].argmax(1), 'accepted': score <= self.cutoffs[method],
                'called': called, 'final_score': score,
                'error_probability': score if method == 'MSP' else expit(score)}
