import unittest

import numpy as np
import torch

from scripts.evaluate_b3_ensemble import inference_cpu_inputs
from src.deep_ensemble import gpu_cifar_augmentation, mean_member_probabilities


class EnsembleTests(unittest.TestCase):
    def test_inference_is_contiguous_and_matches_original_per_image_preprocessing(self):
        pixels = np.arange(2*32*32*3, dtype=np.int64).astype(np.uint8).reshape(2, 32, 32, 3)
        expected = torch.stack([(torch.from_numpy(image.transpose(2, 0, 1).copy()).float()/255-.5)/.5 for image in pixels])
        actual = inference_cpu_inputs(pixels)
        self.assertTrue(actual.is_contiguous())
        self.assertEqual(actual.stride(), expected.stride())
        self.assertTrue(torch.equal(actual, expected))

    def test_averages_probabilities_not_logits_and_relabels(self):
        logits = np.array([[[10., 0.]], [[0., 2.]], [[0., 2.]]])
        probability = mean_member_probabilities(logits)
        # Two confident members can outvote the largest single logit scale.
        self.assertEqual(int(probability.argmax(axis=1)[0]), 1)
        self.assertEqual(int(logits.mean(axis=0).argmax(axis=1)[0]), 0)
        np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-15)
        expected = np.stack([torch.softmax(torch.tensor(z), dim=1).numpy() for z in logits]).mean(axis=0)
        np.testing.assert_allclose(probability, expected, atol=1e-15)

    def test_aggregation_rejects_nonfinite_or_misaligned_data(self):
        for bad in (np.zeros((2, 10)), np.zeros((0, 2, 10)), np.zeros((2, 2, 1)),
                    np.full((2, 2, 10), np.nan)):
            with self.assertRaises(ValueError):
                mean_member_probabilities(bad)

    def test_crops_preserve_normalized_pixel_values_and_reproduce_rng(self):
        pixels = torch.arange(3 * 32 * 32, dtype=torch.int64).remainder(255).to(torch.uint8)
        pixels = pixels.reshape(1, 3, 32, 32).repeat(8, 1, 1, 1)
        result = gpu_cifar_augmentation(pixels, torch.Generator().manual_seed(43))
        repeated = gpu_cifar_augmentation(pixels, torch.Generator().manual_seed(43))
        self.assertTrue(torch.equal(result, repeated))
        self.assertEqual(tuple(result.shape), (8, 3, 32, 32))
        self.assertTrue(torch.all(result >= -1) and torch.all(result <= 1))
        recovered = ((result + 1) * 127.5).round().to(torch.uint8)
        # Zero padding must become -1, rather than zero after normalization.
        self.assertTrue(torch.any(result == -1))
        self.assertTrue(torch.all((recovered.float() - (result + 1) * 127.5).abs() < 1e-4))

    def test_crop_matches_explicit_zero_pad_and_crop_for_saved_offsets(self):
        pixels = torch.arange(3 * 32 * 32, dtype=torch.int64).remainder(256).to(torch.uint8).reshape(1, 3, 32, 32)
        generator = torch.Generator().manual_seed(7)
        top = int(torch.randint(9, (1, 1, 1), generator=generator))
        left = int(torch.randint(9, (1, 1, 1), generator=generator))
        flip = bool(torch.rand(1, 1, 1, 1, generator=generator) < .5)
        expected = torch.nn.functional.pad(pixels, (4, 4, 4, 4), value=0)[:, :, top:top+32, left:left+32]
        if flip:
            expected = expected.flip(-1)
        expected = (expected.float() / 255 - .5) / .5
        self.assertTrue(torch.equal(expected, gpu_cifar_augmentation(pixels, torch.Generator().manual_seed(7))))


if __name__ == '__main__':
    unittest.main()
