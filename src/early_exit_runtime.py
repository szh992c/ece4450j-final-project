"""Two bounded, equivalent implementations of the round-eight inference paths."""

from contextlib import nullcontext

import numpy as np
from scipy.special import expit, logsumexp
import torch

from .early_exit_reliability import a_features


METHODS = ('F-MSP', 'F-Margin', 'F-A', 'E-Margin', 'E-A')


def cpu_msp(logits):
    z = np.asarray(logits, dtype=np.float64)
    shifted = z - z.max(axis=1, keepdims=True)
    return np.exp(shifted - logsumexp(shifted, axis=1, keepdims=True)).max(axis=1)


def cpu_margin(logits):
    top = np.sort(np.asarray(logits, dtype=np.float64), axis=1)[:, -2:]
    return top[:, 0] - top[:, 1]


def tensor_features(logits):
    z = logits.to(torch.float64)
    shifted = z-z.max(dim=1, keepdim=True).values
    log_p = shifted-torch.logsumexp(shifted, dim=1, keepdim=True)
    p = log_p.exp()
    top = z.topk(2, dim=1).values
    return torch.stack((p.max(dim=1).values, -(p*log_p).sum(dim=1), top[:, 0]-top[:, 1]), dim=1)


class FixedAScorer:
    """Original A-LR parameters and four feature definitions, without refitting."""

    def __init__(self, bundle, prototypes, device):
        columns = bundle['columns']['A']
        self.mean = np.asarray(bundle['scaler'].mean_[columns], dtype=np.float64)
        self.scale = np.asarray(bundle['scaler'].scale_[columns], dtype=np.float64)
        self.coef = np.asarray(bundle['models']['A'].coef_[0], dtype=np.float64)
        self.intercept = float(bundle['models']['A'].intercept_[0])
        self.prototypes = np.asarray(prototypes, dtype=np.float64)
        self.t_mean, self.t_scale, self.t_coef, self.t_prototypes = (
            torch.as_tensor(value, dtype=torch.float64, device=device)
            for value in (self.mean, self.scale, self.coef, self.prototypes))

    def cpu(self, logits, pooled):
        x = a_features(logits, pooled, self.prototypes)
        return 1-expit(((x-self.mean)/self.scale) @ self.coef+self.intercept)

    def tensor(self, logits, pooled):
        h = pooled.to(torch.float64)
        sim = (h/torch.linalg.vector_norm(h, dim=1, keepdim=True)) @ self.t_prototypes.T
        prediction = logits.argmax(dim=1)
        own = sim.gather(1, prediction[:, None]).flatten()
        other = sim.scatter(1, prediction[:, None], -torch.inf).max(dim=1).values
        x = torch.cat((tensor_features(logits), (own-other)[:, None]), dim=1)
        return 1-torch.sigmoid(((x-self.t_mean)/self.t_scale) @ self.t_coef+self.intercept)


class EarlyExitRuntime:
    """Resident CPU pixels to the original CPU result contract; no diagnostic work."""

    def __init__(self, teacher, routes, scorer, version='v1', cutoffs=None, threshold=.975):
        if version not in ('v1', 'v2'):
            raise ValueError('Only the two approved implementations are available.')
        self.teacher, self.routes, self.scorer = teacher, routes, scorer
        self.version, self.cutoffs, self.threshold = version, cutoffs or {}, threshold
        self.device = next(teacher.parameters()).device
        self.profile = False

    def scope(self, name):
        return torch.profiler.record_function(name) if self.profile else nullcontext()

    def score(self, name, logits, pooled=None, cutoff=np.inf):
        if self.version == 'v2':
            if name == 'F-MSP':
                z = logits.to(torch.float64)
                value = 1-torch.softmax(z, dim=1).max(dim=1).values
            elif name in ('F-Margin', 'E-Margin'):
                top = logits.to(torch.float64).topk(2, dim=1).values
                value = top[:, 1]-top[:, 0]
            else:
                value = self.scorer.tensor(logits, pooled)
            score = value.cpu().numpy()
            # Preserve exact CPU decisions at a frozen numerical boundary.
            near = np.flatnonzero(np.abs(score-cutoff) <= 1e-8)
            if len(near):
                z = logits[near].cpu().numpy()
                if name == 'F-MSP':
                    score[near] = 1-cpu_msp(z)
                elif name in ('F-Margin', 'E-Margin'):
                    score[near] = cpu_margin(z)
                else:
                    score[near] = self.scorer.cpu(z, pooled[near].cpu().numpy())
            if score.shape != (len(logits),) or not np.isfinite(score).all():
                raise ValueError('Final scorer must return aligned finite error scores.')
            return score
        z = logits.cpu().numpy()
        if name == 'F-MSP':
            score = 1-cpu_msp(z)
        elif name in ('F-Margin', 'E-Margin'):
            score = cpu_margin(z)
        else:
            score = self.scorer.cpu(z, pooled.cpu().numpy())
        if score.shape != (len(logits),) or not np.isfinite(score).all():
            raise ValueError('Final scorer must return aligned finite error scores.')
        return score

    @torch.inference_mode()
    def infer(self, name, images, seed=42, mode='normal'):
        if name not in METHODS or mode not in ('normal', 'all', 'closed'):
            raise ValueError('Unsupported inference path.')
        n = len(images)
        if n == 0:
            return {'prediction': np.empty(0, dtype=np.int64), 'logits': np.empty((0, 10), np.float32),
                    'accepted': np.empty(0, bool), 'early': np.empty(0, bool),
                    'exit': np.empty(0, dtype='U6'), 'final_score': np.empty(0),
                    'gate_probability': np.empty(0)}
        with self.scope('r8.preprocess_h2d'):
            # GPU uint8 division changed frozen cutoff decisions in the first
            # equivalence audit, so both versions retain the CPU operation order.
            x = images
            x = x.float()/255 if x.dtype == torch.uint8 else x
            x = (x*2-1).to(self.device)
        cutoff = self.cutoffs.get((name, seed), self.cutoffs.get(name, np.inf))
        model = self.routes[seed]
        if not name.startswith('E-'):
            with self.scope('r8.full_backbone'):
                if name == 'F-A':
                    z, pooled = model.suffix(model.prefix(x))
                else:
                    z, pooled = self.teacher(x), None
            with self.scope('r8.final_score'):
                scores = self.score(name, z, pooled, cutoff)
            with self.scope('r8.output_cpu'):
                logits = z.cpu().numpy()
            return {'prediction': logits.argmax(1), 'logits': logits, 'accepted': scores <= cutoff,
                    'early': np.zeros(n, bool), 'exit': np.full(n, 'final'), 'final_score': scores,
                    'gate_probability': np.full(n, np.nan)}
        with self.scope('r8.prefix'):
            features = model.prefix(x)
        with self.scope('r8.head'):
            z = model.head(features)
        with self.scope('r8.gate_sync'):
            if self.version == 'v2':
                confidence = torch.softmax(z.to(torch.float64), dim=1).max(dim=1).values.cpu().numpy()
                logits = z.cpu().numpy().copy()
            else:
                logits = z.cpu().numpy().copy()
                confidence = cpu_msp(logits)
            if not np.isfinite(confidence).all():
                raise ValueError('Gate must return aligned finite probabilities.')
            near = np.abs(confidence-self.threshold) <= 1e-8
            if self.version == 'v2' and near.any():
                confidence[near] = cpu_msp(logits[near])
            early = confidence >= self.threshold
            if mode != 'normal':
                early[:] = mode == 'all'
        scores = np.full(n, np.nan)
        accepted = early.copy()
        with self.scope('r8.survivor_selection'):
            survivors = np.flatnonzero(~early)
            if len(survivors) == n:
                remaining = features
            elif len(survivors):
                remaining = features.index_select(0, torch.as_tensor(survivors, device=self.device))
        if len(survivors):
            with self.scope('r8.suffix'):
                final, pooled = model.suffix(remaining)
            with self.scope('r8.final_score'):
                score = self.score(name, final, pooled if name == 'E-A' else None, cutoff)
            with self.scope('r8.output_cpu'):
                logits[survivors] = final.cpu().numpy()
                scores[survivors] = score
                accepted[survivors] = score <= cutoff
        return {'prediction': logits.argmax(1), 'logits': logits, 'accepted': accepted, 'early': early,
                'exit': np.where(early, 'layer3', 'final'), 'final_score': scores,
                'gate_probability': confidence}
