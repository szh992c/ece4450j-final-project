import unittest

import numpy as np

from src.augmentation import apply_augmentation, make_augmentation_plan


class AugmentationTests(unittest.TestCase):
    def test_plan_is_per_image_reproducible_and_within_fixed_bounds(self):
        plans = [make_augmentation_plan(i, 20261114) for i in range(30)]
        self.assertEqual(plans, [make_augmentation_plan(i, 20261114) for i in range(30)])
        self.assertNotEqual(plans, [make_augmentation_plan(i, 20261115) for i in range(30)])
        self.assertEqual({p['kind'] for p in plans}, {'gaussian_noise', 'gaussian_blur', 'brightness'})
        for p in plans:
            if p['kind'] == 'gaussian_noise':
                self.assertTrue(0.02 <= p['sigma'] <= 0.06)
            elif p['kind'] == 'gaussian_blur':
                self.assertTrue(0.4 <= p['sigma'] <= 0.9)
            else:
                self.assertTrue(0.7 <= p['factor'] <= 1.3)

    def test_transform_units_clipping_and_deterministic_noise(self):
        image = np.full((32, 32, 3), 128, dtype=np.uint8)
        dark = apply_augmentation(image, {'kind': 'brightness', 'factor': 0.7})
        np.testing.assert_allclose(dark.numpy(), 128 / 255 * 0.7, atol=1e-7)
        blur = apply_augmentation(image, {'kind': 'gaussian_blur', 'sigma': 0.8, 'kernel_size': 5})
        np.testing.assert_allclose(blur.numpy(), 128 / 255, atol=1e-6)
        plan = {'kind': 'gaussian_noise', 'sigma': 0.06, 'noise_seed': 7}
        first, second = apply_augmentation(image, plan), apply_augmentation(image, plan)
        np.testing.assert_array_equal(first.numpy(), second.numpy())
        self.assertEqual(tuple(first.shape), (3, 32, 32))
        self.assertTrue(float(first.min()) >= 0 and float(first.max()) <= 1)
        self.assertGreater(float(first.std()), 0.04)


if __name__ == '__main__':
    unittest.main()
