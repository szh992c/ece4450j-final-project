"""Extract benchmark examples and illustrate RegMixup with a fixed pixel blend."""

import pickle
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def main():
    index = 89
    with (ROOT / 'data/cifar-10-batches-py/test_batch').open('rb') as handle:
        batch = pickle.load(handle, encoding='bytes')
    clean = batch[b'data'][index].reshape(3, 32, 32).transpose(1, 2, 0)
    noise = np.load(ROOT / 'data/cifar10-c/gaussian_noise-3.npy', mmap_mode='r', allow_pickle=False)
    labels = np.load(ROOT / 'data/cifar10-c/labels.npy', allow_pickle=False)
    if noise.shape != (10000, 32, 32, 3) or noise.dtype != np.uint8:
        raise ValueError('Expected the existing 10,000-view severity-three benchmark slice.')
    np.testing.assert_array_equal(labels[:10000], batch[b'labels'])
    if batch[b'labels'][index] != 9:
        raise ValueError('The aligned clean/noisy example must be truck #50089.')
    partner = batch[b'data'][3].reshape(3, 32, 32).transpose(1, 2, 0)
    if batch[b'labels'][3] != 0:
        raise ValueError('The mixing partner must be airplane #50003.')
    # The illustration fixes lambda=0.5; training samples lambda from Beta(10,10).
    # Averaging integer RGB pixels is algebraically equal to mixing normalized inputs.
    mixed = np.rint(0.5 * clean.astype(np.float64) + 0.5 * partner.astype(np.float64)).astype(np.uint8)
    for name, pixels in [('clean', clean), ('gaussian-noise-3', noise[index]), ('regmixup', mixed)]:
        output = ROOT / f'docs/course/assets/r27-noise-example-{name}-id50089.png'
        Image.fromarray(pixels).save(output)
        with Image.open(output) as saved:
            np.testing.assert_array_equal(np.asarray(saved), pixels)
    print('Pixel-verified clean/Gaussian Noise 3 images and a fixed-lambda RegMixup illustration.')


if __name__ == '__main__':
    main()
