import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.transforms.functional import rotate, hflip, to_tensor

from src.confidnet_baseline import (
    ConfidNetHead, clone_encoder, confidence_train_mode, frozen_teacher_forward,
    geometric_augmentation, tcp_loss,
)
from src.confidnet_upstream import load_reference_classes


class ConfidNetBaselineTests(unittest.TestCase):
    def test_original_head_loss_gradient_and_adam_step_match(self):
        torch.set_num_threads(2)
        reference = load_reference_classes()
        config = {'data': {'input_channels': 3, 'num_classes': 10},
                  'training': {'task': 'classification', 'loss': {'weighting': 1}}}
        original = reference['VGG16SelfConfidClassic'](config, 'cpu')
        head = ConfidNetHead().double()
        for name, layer in head.named_children():
            getattr(original, name).double().load_state_dict(layer.state_dict())
        x = torch.randn(8, 512, dtype=torch.float64)
        teacher = torch.randn(8, 10, dtype=torch.float64)
        target = torch.arange(8)
        a, b = head(x), reference['reference_head'](original, x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        loss_a = tcp_loss(teacher, a, target)
        loss_b = reference['SelfConfidMSELoss'](config, 'cpu')((teacher, b), target)
        torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
        reference_params = [p for name, p in original.named_parameters() if 'uncertainty' in name]
        opt_a, opt_b = torch.optim.Adam(head.parameters(), lr=1e-4), torch.optim.Adam(reference_params, lr=1e-4)
        loss_a.backward(); loss_b.backward()
        for p, q in zip(head.parameters(), reference_params):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        opt_a.step(); opt_b.step()
        for p, q in zip(head.parameters(), reference_params):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 686801)

    def test_tcp_does_not_backpropagate_into_teacher(self):
        teacher = torch.tensor([[4., 0.]], requires_grad=True)
        confidence = torch.zeros((1, 1), requires_grad=True)
        loss = tcp_loss(teacher, confidence, torch.tensor([1]))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(confidence.grad.abs().item(), 0)

    def test_all_batchnorm_stats_frozen_but_copy_affine_trainable(self):
        from src.models import build_classifier
        teacher = build_classifier().eval().requires_grad_(False)
        encoder, head = clone_encoder(teacher), ConfidNetHead()
        confidence_train_mode(teacher, head, encoder)
        self.assertNotEqual(teacher.conv1.weight.data_ptr(), encoder.conv1.weight.data_ptr())
        for name, layer in encoder.named_modules():
            if isinstance(layer, nn.BatchNorm2d):
                self.assertFalse(layer.training, name)
                self.assertTrue(layer.weight.requires_grad, name)
        tracked = {k: v.clone() for k, v in encoder.state_dict().items() if 'running_' in k or 'num_batches' in k}
        x = torch.randn(2, 3, 32, 32)
        logits, _ = frozen_teacher_forward(teacher, x)
        tcp_loss(logits, head(encoder(x)), torch.tensor([0, 1])).backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertIsNotNone(encoder.layer2[0].downsample[1].weight.grad)
        for k, v in tracked.items():torch.testing.assert_close(v, encoder.state_dict()[k], rtol=0, atol=0)

    def test_batched_geometry_matches_pil_and_tensor_reference(self):
        rng = np.random.default_rng(5)
        images = rng.integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
        angles, flips = [0., 15., -15., 7.5], [False, True, False, True]
        pixels = torch.from_numpy(images.transpose(0, 3, 1, 2).copy())
        result = geometric_augmentation(pixels, angles, flips)
        for i in range(4):
            source = Image.fromarray(images[i])
            if flips[i]:source = hflip(source)
            expected = to_tensor(rotate(source, angles[i], fill=0))
            torch.testing.assert_close(result[i], expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
