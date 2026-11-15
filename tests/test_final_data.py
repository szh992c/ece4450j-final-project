import unittest

import numpy as np

from src.final_data import corruption_slice, severity_bounds, validate_labels


class FinalDataTests(unittest.TestCase):
    def test_severity_uses_the_original_ten_thousand_image_block(self):
        self.assertEqual(severity_bounds(1), (0, 10000))
        self.assertEqual(severity_bounds(3), (20000, 30000))
        self.assertEqual(severity_bounds(5), (40000, 50000))
        for value in (0, 2, 4, 6):
            with self.assertRaises(ValueError):
                severity_bounds(value)

    def test_all_label_blocks_must_match_clean_test_original_order(self):
        targets = np.tile(np.arange(10), 1000)
        validate_labels(np.tile(targets, 5), targets)
        validate_labels(targets, targets)
        changed = np.tile(targets, 5)
        changed[40000] = 9
        with self.assertRaises(ValueError):
            validate_labels(changed, targets)

    def test_full_and_downloaded_slice_formats_have_identical_index_semantics(self):
        # Constant per-severity pixels expose off-by-one block selection.
        pixels = np.broadcast_to(np.arange(5, dtype=np.uint8)[:, None, None, None, None],
                                 (5, 10000, 32, 32, 3)).reshape(50000, 32, 32, 3)
        full = corruption_slice(pixels, 3, pre_sliced=False)
        selected = corruption_slice(np.full((10000, 32, 32, 3), 2, dtype=np.uint8), 3, pre_sliced=True)
        np.testing.assert_array_equal(full, selected)


if __name__ == '__main__':
    unittest.main()
