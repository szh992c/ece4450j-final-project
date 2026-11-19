import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_github_publication import (bound_config, completed_bindings, digest,
                                              merge_bindings, validate_copy_source, write)


class PublicationEvidenceTests(unittest.TestCase):
    def test_altered_file_is_rejected_against_original_completion_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / 'run'
            (run / 'fit').mkdir(parents=True)
            source = run / 'fit/summary.json'
            source.write_bytes(b'{"pass":false}')
            write(run / 'manifest.json', {'fit/summary.json': digest(source)})
            checksum = digest(run / 'manifest.json')
            write(run / 'summary.json', {'manifest_sha256': checksum})
            with patch('scripts.prepare_github_publication.ROOT', root):
                bindings = completed_bindings(run, checksum)
                self.assertEqual(validate_copy_source(source, bindings, {})['status'], 'historical_digest_verified')
                source.write_bytes(b'{"pass":true}')
                with self.assertRaises(ValueError):
                    validate_copy_source(source, bindings, {})

    def test_missing_binding_must_be_explicitly_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'explanation.json'
            source.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                validate_copy_source(source, {}, {})
            evidence = validate_copy_source(source, {}, {source: 'No historical manifest existed.'})
            self.assertEqual(evidence['status'], 'historical_binding_absent')
            self.assertNotIn('expected_sha256', evidence)

    def test_changed_config_is_rejected_before_loading_its_source_bindings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            write(path, {'input_sha256': {}})
            bindings = {path: {'sha256': digest(path), 'binding': 'original-completion'}}
            self.assertEqual(bound_config(path, bindings), {'input_sha256': {}})
            path.write_bytes(b'{"input_sha256":{"metrics.json":"replacement"}}')
            with self.assertRaises(ValueError):
                bound_config(path, bindings)

    def test_binding_conflict_is_rejected_without_replacing_historical_digest(self):
        path = Path('metrics.json')
        original = {'sha256': 'a' * 64, 'binding': 'original-completion'}
        bindings = {path: original.copy()}
        merge_bindings(bindings, {path: {'sha256': 'a' * 64, 'binding': 'additional-evidence'}})
        self.assertEqual(bindings[path], original)
        with self.assertRaises(ValueError):
            merge_bindings(bindings, {path: {'sha256': 'b' * 64, 'binding': 'replacement-config'}})
        self.assertEqual(bindings[path], original)


if __name__ == '__main__':
    unittest.main()
