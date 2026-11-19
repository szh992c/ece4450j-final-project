import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.independent_confirmation import SCORE_METHODS, fixed_metrics, comparisons, confirmation_gate
from scripts.run_independent_confirmation_round12 import (ensure_next, seal_stage, verify_stage,
                                                         finish, authorize_timing_worker)
from scripts.audit_independent_confirmation_round12 import independent_aurc
from src.baselines import risk_coverage_curve
from src.confirmation_evidence import (publish_audit_pointer, trajectory_events,
                                       verify_independent_audit, project_dependencies, create_audit_directory)
from src.evaluate_baselines import file_sha256


def point(clean, augmented):
    return {'clean': {'at_90': {'risk': clean}}, 'augmented': {'at_90': {'risk': augmented}},
            'M': (clean + augmented) / 2}


class ConfirmationTests(unittest.TestCase):
    def test_fixed_calibration_uses_error_probabilities_and_original_labels(self):
        n = 20
        ids = np.arange(n)
        errors = np.tile(np.r_[np.zeros(10), np.ones(10)], (2, 1)).astype(np.uint8)
        values = np.tile(np.linspace(-2, 2, n), (2, 1))
        scores = {name: values.copy() for name in SCORE_METHODS}
        scores['MSP'] = scores['formal_rm'] = 1 / (1 + np.exp(-values))
        cutoffs = {name: .25 for name in SCORE_METHODS}
        result = fixed_metrics({'ids': ids, 'errors': errors}, scores, cutoffs)
        self.assertAlmostEqual(result['formal_rm']['clean']['probability']['binary_brier'],
                               ((scores['formal_rm'][0] - errors[0]) ** 2).mean())
        self.assertNotIn('probability', result['Margin']['clean'])
        self.assertNotIn('probability', result['Entropy']['clean'])
        self.assertEqual(result['R1-43']['clean']['accuracy'], .5)
        self.assertEqual(cutoffs['R1-43'], .25)

    def test_bootstrap_requires_replication_and_complete_draws(self):
        metrics = {name: point(.03, .18) for name in SCORE_METHODS}
        bootstrap = {name: np.tile([.03, .18, .105], (2000, 1)) for name in SCORE_METHODS}
        missing = dict(bootstrap)
        missing.pop('R1-44')
        with self.assertRaises(ValueError):
            comparisons(metrics, missing)
        missing = dict(bootstrap)
        missing['R1-44'] = np.zeros((1999, 3))
        with self.assertRaises(ValueError):
            comparisons(metrics, missing)

    def test_quality_gate_requires_primary_interval_and_replication_point_gain(self):
        metrics = {name: point(.03, .18) for name in SCORE_METHODS}
        metrics['R1-43'] = point(.029, .172)
        metrics['R1-44'] = point(.029, .17)
        differences = {name + ' minus ' + ref: {'intervals': {'clean': [-.003, .0005], 'augmented': [-.02, .002], 'M': [-.01, -.0001]}}
                       for name in ('R1-43', 'R1-44') for ref in ('R0', 'formal_rm')}
        self.assertTrue(confirmation_gate(metrics, differences)['pass'])
        differences['R1-43 minus formal_rm']['intervals']['M'][1] = .0001
        self.assertFalse(confirmation_gate(metrics, differences)['pass'])
        differences['R1-43 minus formal_rm']['intervals']['M'][1] = -.0001
        metrics['R1-44'] = point(.03, .18)
        self.assertFalse(confirmation_gate(metrics, differences)['pass'])

    def test_stage_receipt_covers_all_files_and_rejects_tampered_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'config.json').write_text('{}')
            (run / 'confirm').mkdir()
            (run / 'confirm/summary.json').write_text('{"pass": false}')
            metrics = {name: point(.03, .18) for name in SCORE_METHODS}
            differences = {name + ' minus ' + ref: {'intervals': {'clean': [0, .001], 'M': [0, .001]}}
                           for name in ('R1-43', 'R1-44') for ref in ('R0', 'formal_rm')}
            (run / 'confirm/metrics.json').write_text(json.dumps(metrics))
            (run / 'confirm/comparisons.json').write_text(json.dumps(differences))
            seal_stage(run, 'confirm')
            with patch('scripts.run_independent_confirmation_round12.check_sources'):
                with self.assertRaises(ValueError):
                    ensure_next(run, 'benchmark')
            (run / 'confirm/summary.json').write_text('{"pass": true}')
            with self.assertRaises(ValueError):
                verify_stage(run, 'confirm')
            self.assertFalse((run / 'benchmark').exists())

    def test_finished_run_rejects_further_model_or_data_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'summary.json').write_text('{}')
            with patch('scripts.run_independent_confirmation_round12.check_sources') as checks:
                with self.assertRaises(FileExistsError):
                    ensure_next(run, 'confirm')
                checks.assert_not_called()

    def test_aurc_uses_expected_tie_order_and_matches_independent_prefix_formula(self):
        errors = np.array([0, 1, 0, 1, 1, 0])
        scores = np.array([.1, .1, .3, .3, .3, .8])
        _, risk = risk_coverage_curve(1 - errors, scores)
        self.assertAlmostEqual(independent_aurc(errors, scores), risk.mean(), places=15)

    def test_independent_gate_requires_actual_audit_bytes_and_frozen_auditor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'outputs/experiments/round12/runs/test'
            audit_path = root / 'outputs/experiments/round12/audits/test/audit.json'
            (run / 'select').mkdir(parents=True)
            audit_path.parent.mkdir(parents=True)
            (run / 'select/stage-receipt.json').write_text('{}')
            result = {'status': 'passed', 'selection_receipt_sha256': file_sha256(run / 'select/stage-receipt.json'),
                'auditor_sha256': 'a' * 64, 'candidate_inference_performed': False, 'new_model_fits': 0,
                'all_origin_pixels_and_labels_verified': True,
                'old_overlap_and_internal_groups_independently_recomputed': True}
            audit_path.write_text(json.dumps(result))
            publish_audit_pointer(run, audit_path, result, 'selection-audit.json')
            bound = ({}, {'scripts/audit_independent_confirmation_round12.py': {'a' * 64}})
            with patch('src.confirmation_evidence.source_bindings', return_value=bound):
                self.assertEqual(verify_independent_audit(run, 'selection', root)['status'], 'passed')
                audit_path.write_text('{}')
                with self.assertRaises(ValueError):
                    verify_independent_audit(run, 'selection', root)
                audit_path.unlink()
                with self.assertRaises(ValueError):
                    verify_independent_audit(run, 'selection', root)

    def test_read_only_audit_never_appends_to_a_sealed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'summary.json').write_text('{}')
            before = list(run.iterdir())
            self.assertFalse(publish_audit_pointer(run, run / 'external.json', {'status': 'passed'}, 'quality-audit.json'))
            self.assertEqual(list(run.iterdir()), before)

    def test_trajectory_checks_protocol_sequence_monotonic_time_and_terminal_event(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'config.json').write_text('{}')
            (run / 'frozen-protocol.json').write_text('{}')
            anchor = {'sequence': 1, 'timestamp': '2026-11-19T10:00:00+08:00', 'elapsed_seconds': 0,
                'event': 'prepared_and_frozen', 'config_sha256': file_sha256(run / 'config.json'),
                'protocol_sha256': file_sha256(run / 'frozen-protocol.json'), 'LR_fits': 0,
                'original_candidate_reused': True}
            path = run / 'trajectory.jsonl'
            def save(events):
                path.write_text('\n'.join(json.dumps(e) for e in events))
            save([anchor])
            self.assertEqual(len(trajectory_events(run)), 1)
            for event in ({**anchor, 'sequence': 3}, {**anchor, 'protocol_sha256': 'b' * 64}):
                save([event])
                with self.assertRaises(ValueError):
                    trajectory_events(run)
            second = {'sequence': 2, 'timestamp': '2026-11-19T10:00:01+08:00', 'elapsed_seconds': -.1, 'event': 'progress'}
            save([anchor, second])
            with self.assertRaises(ValueError):
                trajectory_events(run)
            second.update(elapsed_seconds=1, event='failed')
            save([anchor, second, {**second, 'sequence': 3, 'event': 'progress'}])
            with self.assertRaises(ValueError):
                trajectory_events(run)

    def test_dependency_binding_includes_deferred_and_relative_project_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'scripts').mkdir()
            (root / 'src').mkdir()
            entry = root / 'scripts/entry.py'
            entry.write_text('def work():\n    from src.worker import execute\n')
            (root / 'src/worker.py').write_text('from .helpers import value\n')
            (root / 'src/helpers.py').write_text('value = 1\n')
            self.assertEqual({p.relative_to(root).as_posix() for p in project_dependencies([entry], root)},
                             {'scripts/entry.py', 'src/worker.py', 'src/helpers.py'})

    def test_cost_completion_requires_sealed_timing_and_independent_cost_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            with patch('scripts.run_independent_confirmation_round12.trajectory_events', return_value=[{'event': 'progress'}]), \
                    patch('scripts.run_independent_confirmation_round12.check_sources'), \
                    patch('scripts.run_independent_confirmation_round12.verify_independent_audit'), \
                    patch('scripts.run_independent_confirmation_round12.verify_stage',
                          side_effect=[{'pass': True}, {'measured': False, 'paired_calls': 0}]):
                with self.assertRaises(ValueError):
                    finish(run, 'quality_confirmed_cost_reported')
            self.assertFalse((run / 'summary.json').exists())
            self.assertFalse((run / 'manifest.json').exists())

    def test_direct_timing_worker_rejects_closed_stage_before_pool_access(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            with patch('scripts.run_independent_confirmation_round12.check_sources'):
                with self.assertRaises(ValueError):
                    authorize_timing_worker(run)
            (run / 'summary.json').write_text('{}')
            with patch('scripts.run_independent_confirmation_round12.check_sources') as checks:
                with self.assertRaises(FileExistsError):
                    authorize_timing_worker(run)
                checks.assert_not_called()

    def test_audit_directory_rejects_run_child_and_traversal_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'outputs/experiments/round12/runs/sealed'
            run.mkdir(parents=True)
            (run / 'summary.json').write_text('{}')
            invalid = [run / 'later-audit', root.parent / 'outside-audit',
                       root / 'outputs/experiments/round12/audits/../runs/sealed/later']
            for target in invalid:
                with self.assertRaises(ValueError):
                    create_audit_directory(run, target, root)
                self.assertFalse(target.exists())
            target = root / 'outputs/experiments/round12/audits/valid'
            self.assertEqual(create_audit_directory(run, target, root), target)

    def test_direct_finish_rejects_failed_and_terminal_runs_before_any_write(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'failure.json').write_text('{}')
            with patch('scripts.run_independent_confirmation_round12.check_sources') as sources:
                with self.assertRaises(FileExistsError):
                    finish(run, 'quality_confirmed_cost_reported')
                sources.assert_not_called()
            (run / 'failure.json').unlink()
            with patch('scripts.run_independent_confirmation_round12.trajectory_events', return_value=[{'event': 'failed'}]), \
                    patch('scripts.run_independent_confirmation_round12.check_sources') as sources:
                with self.assertRaises(FileExistsError):
                    finish(run, 'quality_confirmed_cost_reported')
                sources.assert_not_called()
            self.assertFalse((run / 'manifest.json').exists())
            self.assertFalse((run / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
