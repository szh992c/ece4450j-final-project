"""Verified CIFAR-10-C blocks and fixed classifier preprocessing."""

import json
from pathlib import Path

import numpy as np
import torch

from .evaluate_baselines import file_sha256


CORRUPTIONS = ('gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression')
SEVERITIES = (1, 3, 5)
CONDITIONS = ('clean', *(f'{kind}-{level}' for kind in CORRUPTIONS for level in SEVERITIES))


def severity_bounds(severity):
    if severity not in SEVERITIES:
        raise ValueError('The frozen protocol uses only severity 1, 3 and 5.')
    return (severity - 1) * 10000, severity * 10000


def validate_labels(labels, clean_targets):
    labels, targets = np.asarray(labels), np.asarray(clean_targets)
    if (targets.shape != (10000,) or not np.issubdtype(targets.dtype, np.integer)
            or not np.array_equal(np.bincount(targets, minlength=10), np.full(10, 1000))
            or not np.issubdtype(labels.dtype, np.integer)):
        raise ValueError('Expected the ten thousand clean CIFAR-10 test labels.')
    if labels.shape == (10000,):
        blocks = labels[None, :]
    elif labels.shape == (50000,):
        blocks = labels.reshape(5, 10000)
    else:
        raise ValueError('Unexpected CIFAR-10-C label shape.')
    if not np.array_equal(blocks, np.broadcast_to(targets, blocks.shape)):
        raise ValueError('Corruption labels are not aligned with clean test original IDs.')


def corruption_slice(pixels, severity, pre_sliced):
    start, stop = severity_bounds(severity)
    expected = (10000 if pre_sliced else 50000, 32, 32, 3)
    if pixels.shape != expected or pixels.dtype != np.uint8:
        raise ValueError('Expected an official uint8 CIFAR-10-C image array.')
    return pixels if pre_sliced else pixels[start:stop]


def verify_corruption_files(directory):
    source_path = directory / 'source.json'
    metadata = json.loads(source_path.read_text(encoding='utf-8'))
    pre_sliced = metadata.get('mode') == 'official_archive_ranges'
    if pre_sliced:
        required = {f'{kind}-{level}.npy' for kind in CORRUPTIONS for level in SEVERITIES} | {'labels.npy'}
        if metadata.get('severity_slices') != list(SEVERITIES) or metadata.get('http_content_ranges_verified') is not True:
            raise ValueError('Unverified HTTP ranges or wrong severity slices.')
    else:
        required = {f'{kind}.npy' for kind in CORRUPTIONS} | {'labels.npy'}
        if metadata.get('archive_md5_verified') is not True:
            raise ValueError('A full archive must have its published MD5 verified.')
    if set(metadata['extracted']) != required:
        raise ValueError('The source manifest must contain all frozen corruption conditions.')
    hashes = {str(source_path.resolve()): file_sha256(source_path)}
    for name in sorted(required):
        path, expected = directory / name, metadata['extracted'][name]
        if path.stat().st_size != expected['bytes'] or file_sha256(path) != expected['sha256']:
            raise ValueError(f'Corruption file integrity mismatch: {name}')
        hashes[str(path.resolve())] = expected['sha256']
    return pre_sliced, metadata, hashes


class ArrayImages:
    def __init__(self, pixels, targets):
        self.pixels, self.targets = pixels, np.asarray(targets)
        if pixels.shape != (10000, 32, 32, 3) or pixels.dtype != np.uint8 or self.targets.shape != (10000,):
            raise ValueError('Each final condition must contain all ten thousand original images.')

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        x = torch.from_numpy(self.pixels[index].transpose(2, 0, 1).copy()).float() / 255
        return (x - .5) / .5, int(self.targets[index])


def condition_dataset(directory, kind, severity, targets, pre_sliced):
    if kind not in CORRUPTIONS:
        raise ValueError('Corruption is outside the frozen protocol.')
    name = f'{kind}-{severity}.npy' if pre_sliced else f'{kind}.npy'
    pixels = np.load(Path(directory) / name, mmap_mode='r', allow_pickle=False)
    return ArrayImages(corruption_slice(pixels, severity, pre_sliced), targets)
