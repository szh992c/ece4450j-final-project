import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.organize_experiments import sha, write
from scripts.repository import check_registry, experiment_base, list_experiments, register


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).absolute()
        self.docs = self.root / 'docs/experiments/round16'
        self.docs.mkdir(parents=True)
        (self.docs / 'README.md').write_text('# Test experiment\n', encoding='utf-8')
        self.registry = self.root / 'docs/experiments/runs.json'
        write(self.registry, {'runs': [], 'relocations': [{'original': 'preserved'}]})
        self.base = self.root / 'outputs/experiments/round16'
        self.stage = self.base / 'runs/stage'
        self.stage.mkdir(parents=True)
        (self.stage / 'records.txt').write_text('original', encoding='utf-8')
        write(self.stage / 'manifest.json', {'records.txt': sha(self.stage / 'records.txt')})
        write(self.stage / 'summary.json', {'kind': 'test-stage',
                                          'manifest_sha256': sha(self.stage / 'manifest.json')})

    def append(self, name):
        return register(self.root, 'round16', 'docs/experiments/round16/README.md',
                        self.base / 'audits' / name)

    def test_registration_is_idempotent_and_preserves_history(self):
        first = self.append('first')
        before = self.registry.read_bytes()
        second = self.append('second')
        self.assertEqual(first['added_rows'], 1)
        self.assertEqual(second['added_rows'], 0)
        self.assertEqual(before, self.registry.read_bytes())
        self.assertEqual(second['historical_relocations_preserved'], 1)
        result = check_registry(self.root, 'round16', True)
        self.assertEqual(result['manifests_verified'], 1)

    def test_corrupt_stage_cannot_change_registry(self):
        before = self.registry.read_bytes()
        (self.stage / 'records.txt').write_text('changed', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.append('corrupt')
        self.assertEqual(before, self.registry.read_bytes())

    def test_summary_changes_are_detected_after_registration(self):
        self.append('first')
        summary = json.loads((self.stage / 'summary.json').read_text(encoding='utf-8'))
        summary['kind'] = 'changed'
        write(self.stage / 'summary.json', summary)
        with self.assertRaisesRegex(ValueError, 'summary changed'):
            check_registry(self.root, 'round16', True)
        (self.stage / 'manifest.json').unlink()
        with self.assertRaises(FileNotFoundError):
            check_registry(self.root, 'round16', True)

    def test_failed_gate_and_source_snapshots_keep_their_roles(self):
        summary = json.loads((self.stage / 'summary.json').read_text(encoding='utf-8'))
        summary['pass'] = False
        write(self.stage / 'summary.json', summary)
        snapshot = self.stage / 'source'
        snapshot.mkdir()
        write(snapshot / 'summary.json', summary)
        write(snapshot / 'manifest.json', {})
        receipt = self.append('first')
        row = json.loads(self.registry.read_text(encoding='utf-8'))['runs'][0]
        self.assertEqual(receipt['verified_stages'], 1)
        self.assertEqual(row['usage'], '历史保留')

    def test_catalog_and_output_boundaries(self):
        self.assertEqual(list_experiments(self.root)[0]['experiment'], 'round16')
        with self.assertRaises(ValueError):
            experiment_base(self.root, '../round16')
        with self.assertRaises(ValueError):
            register(self.root, 'round16', 'docs/experiments/round16/README.md',
                     self.base / 'runs/invalid')

    def test_exclusive_lock_and_failed_replace_preserve_registry(self):
        before = self.registry.read_bytes()
        lock = self.registry.with_suffix('.json.lock')
        lock.write_text('another registrar', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.append('locked')
        self.assertTrue(lock.exists())
        lock.unlink()
        with patch('scripts.repository.os.replace', side_effect=OSError('test failure')):
            with self.assertRaises(OSError):
                self.append('replace-failed')
        self.assertEqual(before, self.registry.read_bytes())
        receipt = json.loads((self.base / 'audits/replace-failed/registration.json').read_text(encoding='utf-8'))
        self.assertEqual(receipt['status'], 'prepared')
        self.assertFalse(lock.exists())

    def test_historical_directory_entry_is_supported(self):
        self.append('first')
        registry = json.loads(self.registry.read_text(encoding='utf-8'))
        registry['runs'][0]['current_entry'] = self.stage.relative_to(self.root).as_posix()
        registry['runs'][0].pop('artifact_summary_sha256')
        registry['runs'][0].pop('artifact_manifest_sha256')
        write(self.registry, registry)
        self.assertEqual(check_registry(self.root)['registered_entries_checked'], 1)

    def test_metadata_check_works_without_local_runs(self):
        self.append('first')
        self.stage.rename(self.stage.with_name('offline'))
        self.assertEqual(check_registry(self.root, metadata_only=True),
                         {'registered_rows_checked': 1, 'reports_checked': 1,
                          'rows_without_report': 0, 'historical_relocations': 1,
                          'local_artifacts_checked': False})
        with self.assertRaises(FileNotFoundError):
            check_registry(self.root)
        (self.docs / 'README.md').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Registered report is missing'):
            check_registry(self.root, metadata_only=True)


if __name__ == '__main__':
    unittest.main()
