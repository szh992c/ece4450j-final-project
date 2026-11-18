import json
import tempfile
import unittest
from pathlib import Path

from scripts.report_b3_ensemble import verify_audited_run
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize


class EnsembleAuditProvenanceTests(unittest.TestCase):
    def make_run(self, path, value):
        path.mkdir()
        write_json(path/'metrics.json', {'accuracy': value})
        finalize(path, {'accuracy': value}, Trajectory(path))

    def make_audit(self, path, run, include_binding=True):
        path.mkdir()
        report = {'member_probability_and_label_checks': True}
        if include_binding:
            report['audited_run'] = {
                'manifest_sha256': file_sha256(run/'manifest.json'),
                'summary_sha256': file_sha256(run/'summary.json'),
            }
        finalize(path, report, Trajectory(path))

    def test_successful_audit_cannot_be_reused_for_a_different_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original, other, audit = root/'original', root/'other', root/'audit'
            self.make_run(original, .9)
            self.make_run(other, .95)
            self.make_audit(audit, original)
            summary, _ = verify_audited_run(original, audit)
            self.assertEqual(summary['accuracy'], .9)
            with self.assertRaisesRegex(ValueError, 'exact evaluation'):
                verify_audited_run(other, audit)

    def test_changed_summary_and_legacy_unbound_audit_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, audit, legacy = root/'run', root/'audit', root/'legacy'
            self.make_run(run, .9)
            self.make_audit(audit, run)
            self.make_audit(legacy, run, include_binding=False)
            with self.assertRaisesRegex(ValueError, 'exact evaluation'):
                verify_audited_run(run, legacy)
            summary = json.loads((run/'summary.json').read_text())
            summary['accuracy'] = .99
            write_json(run/'summary.json', summary)
            with self.assertRaisesRegex(ValueError, 'exact evaluation'):
                verify_audited_run(run, audit)


if __name__ == '__main__':
    unittest.main()
