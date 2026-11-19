import tempfile
import unittest
import json
import os
import subprocess
from pathlib import Path

from scripts.organize_experiments import bounded, translate, validate_moves, actual_old
from src.asset_paths import AssetResolver, digest


class MigrationTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'PowerShell junction boundary check is Windows-specific.')
    def test_native_move_rejects_a_normal_directory_below_an_outside_junction(self):
        with tempfile.TemporaryDirectory() as workspace, tempfile.TemporaryDirectory() as external:
            root, outside = Path(workspace), Path(external)
            (root / 'run').mkdir()
            original = root / 'run/file.bin'
            original.write_bytes(b'frozen')
            (outside / 'nested').mkdir()
            helper = root / 'make-link.ps1'
            helper.write_text("param($LinkPath,$TargetPath)\nNew-Item -ItemType Junction -Path $LinkPath -Target $TargetPath | Out-Null\n", encoding='utf-8')
            subprocess.run(['powershell', '-NoProfile', '-File', str(helper), str(root / 'link'), str(outside)],
                           capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
            plan = root / 'plan.json'
            plan.write_text(json.dumps({'root': str(root), 'moves': [{'source': 'run', 'destination': 'link/nested/run',
                'kind': 'directory', 'file_count': 1, 'files': [{'relative': 'file.bin', 'bytes': 6, 'sha256': digest(original)}]}]}), encoding='utf-8')
            script = Path(__file__).absolute().parents[1] / 'scripts/migrate_experiments.ps1'
            result = subprocess.run(['powershell', '-NoProfile', '-File', str(script), '-Plan', str(plan),
                                     '-ExpectedSHA256', digest(plan)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(original.read_bytes(), b'frozen')
            self.assertFalse((outside / 'nested/run').exists())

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

    def test_historical_snapshot_does_not_authorize_unregistered_current_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'models.py'
            source.write_bytes(b'original')
            original_digest = digest(source)
            resolver = AssetResolver(root)
            source.write_bytes(b'unknown change')
            with self.assertRaises(ValueError):
                resolver.verify_execution({'models.py': original_digest})
            snapshot = root / 'approved-models.py'
            snapshot.write_bytes(source.read_bytes())
            (root / 'docs/experiments').mkdir(parents=True)
            manifest = {'schema': 'reviewed-entrypoint-sources-v1', 'files': {'models.py': {
                'historical_sha256': [original_digest], 'current_sha256': digest(source),
                'snapshot': 'approved-models.py'}}, 'entrypoint_dependencies': ['models.py']}
            (root / 'docs/experiments/execution-sources.json').write_text(json.dumps(manifest), encoding='utf-8')
            self.assertTrue(resolver.verify_execution({'models.py': original_digest}))
            source.write_bytes(b'another unknown change')
            with self.assertRaises(ValueError):
                resolver.verify_execution({'models.py': original_digest})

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
