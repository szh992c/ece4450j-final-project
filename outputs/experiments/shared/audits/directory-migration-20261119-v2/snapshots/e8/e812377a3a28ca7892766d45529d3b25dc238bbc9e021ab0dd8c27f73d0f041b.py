import tempfile
import unittest
from pathlib import Path

from scripts.organize_experiments import bounded, translate, validate_moves, actual_old
from src.asset_paths import AssetResolver, digest


class MigrationTests(unittest.TestCase):
    def test_expected_digest_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            asset = root / 'asset.bin'
            asset.write_bytes(b'frozen')
            expected = digest(asset)
            resolver = AssetResolver(root)
            self.assertEqual(resolver.resolve('asset.bin', expected), asset)
            self.assertEqual(resolver.expected({str(asset): expected}, 'asset.bin'), expected)
            asset.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                resolver.resolve('asset.bin', expected)
            with self.assertRaises(ValueError):
                resolver.resolve('../asset.bin', expected)
            with self.assertRaises(ValueError):
                resolver.resolve('asset.bin', 'invalid')

    def test_boundary_and_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path in ('../outside', root.parent / 'outside'):
                with self.assertRaises(ValueError):
                    bounded(root, path)

    def test_conflict_and_parent_child_rejected_before_move(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'run').mkdir()
            (root / 'run/child').write_bytes(b'data')
            (root / 'occupied').mkdir()
            with self.assertRaises(FileExistsError):
                validate_moves(root, [{'source': 'run', 'destination': 'occupied'}])
            with self.assertRaises(ValueError):
                validate_moves(root, [{'source': 'run', 'destination': 'new'},
                                      {'source': 'run/child', 'destination': 'second'}])
            self.assertEqual((root / 'run/child').read_bytes(), b'data')

    def test_historical_mapping_is_followed_and_missing_evidence_not_invented(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'archive').mkdir()
            (root / 'archive/item').write_bytes(b'original')
            maps = [{'Source': 'old', 'Destination': 'archive'}]
            self.assertEqual(actual_old(root, 'old/item', maps), 'archive/item')
            with self.assertRaises(FileNotFoundError):
                actual_old(root, 'missing/item', maps)
            self.assertEqual(translate('archive/item', [{'source': 'archive', 'destination': 'group/history/archive'}]),
                             'group/history/archive/item')


if __name__ == '__main__':
    unittest.main()
