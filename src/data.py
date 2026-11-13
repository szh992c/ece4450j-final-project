"""Deterministic, disjoint splits of the CIFAR-10 training set."""

import hashlib
import json
from pathlib import Path

import numpy as np


def make_splits(targets: list[int], seed: int) -> dict[str, list[int]]:
    labels = np.asarray(targets, dtype=np.int64)
    if labels.shape != (50000,) or not np.array_equal(
        np.unique(labels, return_counts=True),
        np.array([np.arange(10), np.full(10, 5000)]),
    ):
        raise ValueError('Expected CIFAR-10 train: 50000 images, 5000 per class.')
    rng = np.random.default_rng(seed)
    splits = {'classifier_train': [], 'reliability_train': [], 'validation': []}
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        for name, part in zip(splits, (indices[:4000], indices[4000:4600], indices[4600:])):
            splits[name].extend(part.tolist())
    for indices in splits.values():
        rng.shuffle(indices)
    return splits


def load_or_create_splits(path: Path, targets: list[int], seed: int) -> dict:
    splits = make_splits(targets, seed)
    manifest = {
        'dataset': 'CIFAR10/train',
        'algorithm': 'numpy-stratified-v1',
        'seed': seed,
        'targets_sha256': hashlib.sha256(bytes(targets)).hexdigest(),
        'indices': splits,
    }
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError(f'Split manifest differs from expected data/seed: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return splits
