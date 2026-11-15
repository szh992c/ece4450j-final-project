import unittest

import numpy as np
import torch
from torch import nn

from src.demo import predict_image
from src.reliability_model import fit_clean_models


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 10)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.bias.copy_(torch.arange(10).float())

    def forward(self, images):
        return self.fc(images.mean((2, 3))[:, :2])


class DemoTests(unittest.TestCase):
    def test_unlabelled_image_inference_and_inclusive_frozen_threshold(self):
        model = TinyClassifier()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        bundle = fit_clean_models(np.ones((4, 4)), np.array([0, 1, 0, 1]))
        pixels = np.full((32, 32, 3), 128, dtype=np.uint8)
        cutoffs = {'RM-Clean': {'error_score_max': .5}}
        accepted = predict_image(model, bundle, cutoffs, pixels, torch.device('cpu'), 'RM-Clean')
        self.assertEqual(accepted['predicted_class'], 'truck')
        self.assertEqual(accepted['reliability'], .5)
        self.assertTrue(accepted['accepted'])
        cutoffs['RM-Clean']['error_score_max'] = .49
        rejected = predict_image(model, bundle, cutoffs, pixels, torch.device('cpu'), 'RM-Clean')
        self.assertFalse(rejected['accepted'])
        self.assertEqual(rejected['status'], '不确定，需要人工检查')
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_inputs_outside_the_verified_pixel_format_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_image(TinyClassifier(), None, None, np.zeros((64, 64, 3), dtype=np.uint8),
                          torch.device('cpu'), 'RM-Clean')


if __name__ == '__main__':
    unittest.main()
