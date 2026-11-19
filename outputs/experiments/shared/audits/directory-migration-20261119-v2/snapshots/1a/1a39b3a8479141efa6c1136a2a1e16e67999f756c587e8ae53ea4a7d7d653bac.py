"""Fixed light/moderate image corruptions, reproducible by original image ID."""

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur


AUGMENTATION_SETTINGS = {
    'version': 'light-moderate-v1', 'input_range': [0, 1], 'clip_range': [0, 1],
    'choice': 'uniform over three kinds; one variant per original image',
    'gaussian_noise_sigma': [0.02, 0.06], 'gaussian_blur_sigma': [0.4, 0.9],
    'gaussian_blur_kernel': 5, 'brightness_factor': [0.7, 1.3],
    'train_seed': 20261114, 'validation_seed': 20261115,
}


def make_augmentation_plan(original_id: int, seed: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([seed, original_id]))
    kind = ['gaussian_noise', 'gaussian_blur', 'brightness'][int(rng.integers(3))]
    plan = {'original_image_id': int(original_id), 'seed': seed, 'kind': kind}
    if kind == 'gaussian_noise':
        plan.update(sigma=float(rng.uniform(*AUGMENTATION_SETTINGS['gaussian_noise_sigma'])),
                    noise_seed=int(rng.integers(0, 2**32)))
    elif kind == 'gaussian_blur':
        plan.update(sigma=float(rng.uniform(*AUGMENTATION_SETTINGS['gaussian_blur_sigma'])),
                    kernel_size=AUGMENTATION_SETTINGS['gaussian_blur_kernel'])
    else:
        plan['factor'] = float(rng.uniform(*AUGMENTATION_SETTINGS['brightness_factor']))
    return plan


def apply_augmentation(image: np.ndarray, plan: dict) -> torch.Tensor:
    if image.shape != (32, 32, 3) or image.dtype != np.uint8:
        raise ValueError('Expected one uint8 CIFAR image in HWC order.')
    x = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1).copy()) / 255
    if plan['kind'] == 'gaussian_noise':
        noise = np.random.default_rng(plan['noise_seed']).normal(0, plan['sigma'], size=x.shape).astype(np.float32)
        x = x + torch.from_numpy(noise)
    elif plan['kind'] == 'gaussian_blur':
        x = gaussian_blur(x, [plan['kernel_size']] * 2, [plan['sigma']] * 2)
    elif plan['kind'] == 'brightness':
        x = x * plan['factor']
    else:
        raise ValueError(f'Unknown augmentation: {plan["kind"]}')
    return x.clamp(0, 1)
