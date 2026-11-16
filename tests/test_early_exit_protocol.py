import unittest

import numpy as np
import torch

from scripts.confirm_early_exit_round7 import exact_dedup
from scripts.run_early_exit_round7 import training_augmentation
from scripts.audit_early_exit_round7 import independent_risk
from src.early_exit_reliability import paired_bootstrap, risk90


class EarlyExitProtocolTests(unittest.TestCase):
    def test_bootstrap_counts_match_explicit_copies_with_protected_errors(self):
        targets = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        prediction = targets.copy()
        prediction[[0, 3]] = 2
        early = np.array([True, False, True, False, False, False, False, False, False, False])
        scores = np.array([np.nan, .9, np.nan, .1, .3, .2, .5, .5, .4, .8])
        counts = np.array([2, 0, 1, 2, 0, 1, 1, 1, 1, 1])
        self.assertEqual(risk90(prediction, targets, early, scores, counts),
                         independent_risk(prediction, targets, early, scores, counts))
        result = {'prediction': prediction, 'early': early, 'final_score': scores}
        draws, interval = paired_bootstrap([result, result], [result, result], targets, draws=30)
        np.testing.assert_array_equal(draws, np.zeros((30, 3)))
        self.assertTrue(interval['supports_noninferiority'])

    def test_confirmation_dedup_checks_existing_and_new_file(self):
        source = np.zeros((4, 32, 32, 3), dtype=np.uint8)
        source[1] = 1; source[2] = 1; source[3] = 2
        included, excluded = exact_dedup(source, [source[:1]])
        np.testing.assert_array_equal(included, [1, 3])
        self.assertEqual([entry['reason'] for entry in excluded],
                         ['existing_exact_duplicate', 'within_file_duplicate'])

    def test_more_than90_percent_is_unreachable_even_when_ceil_rounds_up(self):
        self.assertIsNone(risk90(np.zeros(11), np.zeros(11), np.array([True]*10+[False]), np.zeros(11)))

    def test_training_crop_matches_zero_padded_reference_and_flip(self):
        torch.set_num_threads(2)
        pixels = torch.arange(4 * 3 * 32 * 32).reshape(4, 3, 32, 32).remainder(256).to(torch.uint8)
        torch.manual_seed(102)
        offsets = torch.randint(0, 9, (4, 2))
        flipped = torch.rand(4) < .5
        padded = torch.nn.functional.pad(pixels.float()/255, (4, 4, 4, 4))
        reference = torch.stack([padded[i, :, y:y+32, x:x+32].flip(-1) if flipped[i] else
                                 padded[i, :, y:y+32, x:x+32] for i, (y, x) in enumerate(offsets)]) * 2 - 1
        torch.manual_seed(102)
        torch.testing.assert_close(training_augmentation(pixels), reference, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
