"""Looped small CNN structures and fixed Round25 statistical helpers."""

import hashlib

import numpy as np
import torch
from torch import nn


SEEDS = (142, 242)
VARIANTS = ('A', 'B', 'C')
HEADS = ('joint', 'independent')
CHANNELS = (32, 64, 128)
RESOLUTIONS = (32, 16, 8)
GN_GROUPS = 8
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261205


class ResidualModule(nn.Sequential):
    """F(h) = GN(conv(ReLU(GN(conv(h))))); the caller applies the fixed update rule."""

    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(GN_GROUPS, channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(GN_GROUPS, channels),
        )


class Transition(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(GN_GROUPS, out_channels),
            nn.ReLU(inplace=False),
        )


class LoopedCNN(nn.Module):
    """A executes each stage module once; B repeats it; C uses two independent modules."""

    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(f'Round25 variant must be one of {VARIANTS}.')
        super().__init__()
        self.variant = variant
        blocks_per_stage = 2 if variant == 'C' else 1
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                  nn.GroupNorm(GN_GROUPS, 32), nn.ReLU(inplace=False))
        self.transitions = nn.ModuleList([Transition(32, 64), Transition(64, 128)])
        self.modules_list = nn.ModuleList([ResidualModule(CHANNELS[stage])
                                           for stage in range(3) for _ in range(blocks_per_stage)])
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.backbone(x))

    def backbone(self, x):
        x = self.stem(x)
        for stage in range(3):
            if self.variant == 'B':
                block = self.modules_list[stage]
                for _ in range(2):
                    x = nn.functional.relu(x + .5 * block(x))
            else:
                offset = 2 if self.variant == 'C' else 1
                for block in self.modules_list[stage * offset:(stage + 1) * offset]:
                    x = nn.functional.relu(x + .5 * block(x))
            if stage < 2:
                x = self.transitions[stage](x)
        return x.mean((2, 3))


def build_model(variant, seed=None):
    """Build one model with the declared deterministic initialization."""
    model = LoopedCNN(variant)
    if seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            reference = LoopedCNN('A')
        common = {name: value.detach().clone() for name, value in reference.state_dict().items()
                  if not name.startswith('modules_list.')}
        model.load_state_dict(common, strict=False)
        blocks_per_stage = 2 if variant == 'C' else 1
        for stage in range(3):
            model.modules_list[stage * blocks_per_stage].load_state_dict(
                reference.modules_list[stage].state_dict(), strict=True)
        if variant == 'C':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) + 20261205)
                extra = nn.ModuleList([ResidualModule(CHANNELS[stage]) for stage in range(3)])
            for stage, block in enumerate(extra):
                model.modules_list[stage * 2 + 1].load_state_dict(block.state_dict(), strict=True)
    return model


def model_shape(variant):
    calls = (1, 2, 2)[VARIANTS.index(variant)]
    return {'modules_per_stage': (calls, calls, calls), 'forward_calls': calls}


def forward_macs(variant):
    """Multiply-accumulate operations for one 32x32 RGB forward, ignoring affine normalization."""
    calls = model_shape(variant)['modules_per_stage']
    values = [3 * 32 * 32 * 32 * 9, 32 * 64 * 16 * 16 * 9, 64 * 128 * 8 * 8 * 9]
    for index, count in enumerate(calls):
        channels, resolution = CHANNELS[index], RESOLUTIONS[index]
        values.append(2 * channels * channels * resolution * resolution * 9 * count)
    values.append(128 * 10)
    return int(sum(values))


def parameter_count(model):
    return int(sum(value.numel() for value in model.parameters()))


def shared_parameter_audit(variant='B'):
    """Return proof that repeated calls use one parameter object and accumulate its gradient."""
    model = build_model(variant, 142)
    x = torch.randn(2, 3, 32, 32)
    block = model.modules_list[0]
    first = next(block.parameters())
    feature = model.stem(x).detach()
    block(feature).sum().backward()
    grad = first.grad.detach().clone()
    block(feature).sum().backward()
    ratio = first.grad.detach().cpu().numpy() / grad.detach().cpu().numpy()
    if not np.allclose(ratio, 2., rtol=1e-4, atol=1e-4):
        raise ValueError('Two calls through one shared block did not double its gradient.')
    model.zero_grad(set_to_none=True)
    return {'repeats_same_object': True, 'grad_two_calls_equals_two_single_calls': True}


def architecture_audit(seed=142):
    models = {variant: build_model(variant, seed) for variant in VARIANTS}
    states = {variant: value.state_dict() for variant, value in models.items()}
    common = ('stem', 'transitions', 'head')
    for name, value in states['A'].items():
        if not name.startswith(common):
            continue
        for variant in ('B', 'C'):
            torch.testing.assert_close(states[variant][name], value, rtol=0, atol=0)
    for stage in range(3):
        reference = states['A'][f'modules_list.{stage}.0.weight']
        torch.testing.assert_close(states['B'][f'modules_list.{stage}.0.weight'], reference, rtol=0, atol=0)
        torch.testing.assert_close(states['C'][f'modules_list.{stage * 2}.0.weight'], reference, rtol=0, atol=0)
    counts = {variant: parameter_count(model) for variant, model in models.items()}
    macs = {variant: forward_macs(variant) for variant in VARIANTS}
    if counts['A'] != counts['B'] or macs['B'] != macs['C']:
        raise ValueError('The declared A/B parameter or B/C compute identity failed.')
    independent = all(not torch.equal(states['B'][f'modules_list.{stage}.0.weight'],
                                      states['C'][f'modules_list.{stage * 2 + 1}.0.weight'])
                      for stage in range(3))
    return {'parameter_counts': counts, 'macs': macs,
            'shared_module_state': shared_parameter_audit('B'), 'independent_second_module': independent}


def tie_keys(ids):
    return np.array([hashlib.sha256(f'round10-v1:{int(value)}'.encode()).hexdigest()
                     for value in np.asarray(ids)], dtype='U64')


def group_resample_weights(groups, labels):
    groups, labels = np.asarray(groups), np.asarray(labels)
    if groups.shape != labels.shape or len(groups) == 0:
        raise ValueError('Bootstrap requires aligned nonempty groups and labels.')
    unique, first_rows, inverse = np.unique(groups, return_index=True, return_inverse=True)
    group_labels = labels[first_rows]
    if not np.array_equal(labels, group_labels[inverse]):
        raise ValueError('Round25 bootstrap requires class-pure near-duplicate groups.')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((BOOTSTRAP_DRAWS + 1, len(unique)), dtype=np.int16)
    for label in np.unique(group_labels):
        rows = np.flatnonzero(group_labels == label)
        weights[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), BOOTSTRAP_DRAWS)
    return weights, unique, inverse


def accuracy_draws(errors, weights, inverse):
    errors = np.asarray(errors, dtype=np.bool_)
    if errors.ndim != 1 or len(errors) != len(inverse) or not np.isin(errors, [0, 1]).all():
        raise ValueError('Accuracy bootstrap requires aligned binary error labels.')
    counts = weights[:, inverse].astype(np.int64)
    return 1. - counts @ errors / counts.sum(1)


def macro_accuracy_draws(errors_by_condition, weights, inverse):
    return np.mean([accuracy_draws(errors, weights, inverse)
                    for errors in errors_by_condition], axis=0)


def accuracy_intervals(values_by_condition, weights, inverse):
    """Shared resamples for methods, with observed difference as index zero."""
    draws = {name: macro_accuracy_draws(rows, weights, inverse)
             for name, rows in values_by_condition.items()}
    comparisons = {}
    for candidate, reference in (('B', 'A'), ('B', 'C'), ('C', 'A')):
        delta = draws[candidate] - draws[reference]
        comparisons[f'{candidate} minus {reference}'] = {
            'delta': float(delta[0]), 'interval95': np.quantile(delta[1:], [.025, .975]).tolist()}
    return draws, comparisons
