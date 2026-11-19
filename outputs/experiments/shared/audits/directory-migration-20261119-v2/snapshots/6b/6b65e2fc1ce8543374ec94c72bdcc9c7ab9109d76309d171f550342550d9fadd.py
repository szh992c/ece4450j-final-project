import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.prepare_reliability_data import collect_reliability_records, main


class PoolClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(2, eps=0)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [1., 1.]]))

    def forward(self, images):
        return self.fc(self.pool(self.bn(images)).flatten(1))


class ExtractionTests(unittest.TestCase):
    def test_capture_fc_input_and_record_batches_without_changing_model(self):
        model = PoolClassifier()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        images = torch.tensor([[3., 4.], [5., 12.]])[:, :, None, None].expand(-1, -1, 2, 2)
        labels = torch.tensor([0, 2])
        loader = DataLoader(TensorDataset(images, labels), batch_size=1, shuffle=False)
        batches = []
        logits, pooled, targets = collect_reliability_records(model, loader, torch.device('cpu'),
                                                             batches.append)
        np.testing.assert_array_equal(pooled, [[3, 4], [5, 12]])
        np.testing.assert_array_equal(logits, [[3, 4, 7], [5, 12, 17]])
        np.testing.assert_array_equal(targets, [0, 2])
        self.assertEqual([(b['row_start'], b['row_stop'], b['correct']) for b in batches],
                         [(0, 1, 0), (1, 2, 1)])
        self.assertFalse(model.training)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_failure_is_recorded_and_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'failed-run'
            with self.assertRaises(FileNotFoundError):
                main(['--checkpoint', str(Path(directory) / 'missing.pt'), '--output-dir', str(output)])
            events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text().splitlines()]
            self.assertEqual([event['event'] for event in events], ['started', 'failed'])
            self.assertFalse((output / 'summary.json').exists())
            before = (output / 'trajectory.jsonl').read_bytes()
            with self.assertRaises(FileExistsError):
                main(['--checkpoint', 'missing.pt', '--output-dir', str(output)])
            self.assertEqual((output / 'trajectory.jsonl').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
