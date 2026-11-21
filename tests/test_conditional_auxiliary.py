import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json

import numpy as np

from src.conditional_auxiliary import (BUDGETS, call_mask, call_threshold, method_name,
                                       point_gate, select_development, confirmation_gate)
from src.conditional_auxiliary_runtime import ConditionalAuxiliaryRuntime
from src.cinic_partitions import filter_partition
from src.conditional_auxiliary_evidence import (ensure_next, verify_stage, create_audit_directory,
                                              bounded_run, publish_exclusive)


def point(clean, augmented):
    return {'clean': {'at_90': {'risk': clean, 'accepted_errors': round(clean * 1000000), 'accepted': 1000000}},
            'augmented': {'at_90': {'risk': augmented, 'accepted_errors': round(augmented * 1000000), 'accepted': 1000000}},
            'M': (clean + augmented) / 2}


class ConditionalAuxiliaryTests(unittest.TestCase):
    def test_shared_threshold_bounds_both_domains_and_does_not_split_ties(self):
        scores = np.stack([np.arange(100.), np.arange(100.) + 12])
        for budget in BUDGETS:
            threshold = call_threshold(scores, budget)
            for row in scores:
                self.assertLessEqual(int(call_mask(row, threshold).sum()), int(budget * 100))
        self.assertFalse(call_mask(np.ones(10), 1.).any())
        self.assertTrue(call_mask(np.ones(10), .9).all())
        self.assertEqual(call_mask(np.array([1., 2., 3.]), 2.).tolist(), [False, False, True])

    def test_route_uses_a_fixed_threshold_independent_of_batch_membership(self):
        values = np.array([-2., 3., 1., 4.])
        np.testing.assert_array_equal(call_mask(values, 2.),
            np.concatenate([call_mask(values[:1], 2.), call_mask(values[1:], 2.)]))

    def test_lowest_eligible_budget_requires_both_predeclared_seeds(self):
        points = {'MSP': point(.03, .15), 'R1-43': point(.02, .13), 'R1-44': point(.02, .13)}
        for q in BUDGETS:
            for seed in (43, 44):
                points[method_name(seed, q)] = point(.0205, .132)
        points['C10-44'] = point(.025, .15)
        result = select_development(points, {str(q): 1. for q in BUDGETS})
        self.assertEqual(result['primary'], 'C25-43')
        self.assertEqual(result['replication'], 'C25-44')
        points['C25-43'] = points['C40-43'] = point(.03, .16)
        self.assertFalse(select_development(points, {str(q): 1. for q in BUDGETS})['pass'])

    def test_point_gate_msp_strict_and_full_noninferiority_are_separate(self):
        self.assertFalse(point_gate(point(.03, .15), point(.03, .15), point(.03, .15))['pass'])
        self.assertFalse(point_gate(point(.022, .131), point(.02, .13), point(.04, .16))['pass'])
        self.assertTrue(point_gate(point(.021, .133), point(.02, .13), point(.04, .16))['pass'])

    def test_confirmation_requires_primary_intervals_and_replication_points(self):
        points = {'MSP': point(.03, .15), 'R1-43': point(.02, .13), 'R1-44': point(.02, .13),
                  'C25-43': point(.0205, .132), 'C25-44': point(.0205, .132)}
        selection = {'primary': 'C25-43', 'replication': 'C25-44'}
        delta = {'C25-43 minus R1-43': {'intervals': {'clean': [-.001, .001], 'M': [0, .002]}},
                 'C25-43 minus MSP': {'intervals': {'M': [-.01, -.001]}}}
        self.assertTrue(confirmation_gate(points, delta, selection)['pass'])
        delta['C25-43 minus R1-43']['intervals']['M'][1] = .00201
        self.assertFalse(confirmation_gate(points, delta, selection)['pass'])

    def test_reject_nonfinite_or_undeclared_settings(self):
        with self.assertRaises(ValueError):
            call_threshold(np.ones((2, 10)), .5)
        with self.assertRaises(ValueError):
            call_mask(np.array([np.nan]), 2.)
        with self.assertRaises(ValueError):
            method_name(45, .25)

    def test_actual_auxiliary_processes_only_called_rows_and_restores_order(self):
        import torch
        runtime = object.__new__(ConditionalAuxiliaryRuntime)
        calls = []
        runtime.auxiliary = lambda x, seed: (calls.append((len(x), seed)) or np.tile(np.arange(10), (len(x), 1)).astype(np.float32))
        runtime.full_score = lambda raw, base, logits, seed: raw['final_logits'][:, 0] + 10
        raw = {'final_logits': np.column_stack((np.arange(4), np.zeros((4, 9)))), 'pooled': np.ones((4, 2))}
        base, score = np.ones((4, 4)), np.array([0., 3., 1., 4.])
        result, called, logits = runtime.conditional(torch.zeros(4, 3, 32, 32), raw, base, score, 43, 2.)
        self.assertEqual(calls, [(2, 43)])
        np.testing.assert_array_equal(result, [0., 11., 1., 13.])
        self.assertFalse(logits[~called].any())
        runtime.conditional(torch.zeros(4, 3, 32, 32), raw, base, score, 43, 10.)
        self.assertEqual(calls, [(2, 43)])

    def test_source_filter_preserves_old_and_cross_class_exclusion(self):
        pixels = np.zeros((32, 32, 3), np.uint8)
        records = [{'source_id': str(c), 'label': c, 'pixel_sha256': str(c), 'phash64': f'{2 ** (c * 5) - 1:016x}'}
                   for c in range(10)]
        with patch('src.cinic_partitions.pixel_hash', return_value='old'), patch('src.cinic_partitions.phash', return_value=2**64-1):
            retained, _, summary = filter_partition(records, [pixels])
        self.assertEqual(len(retained), 10)
        self.assertEqual(summary['old_originals_checked'], 1)
        self.assertFalse(summary['model_scores_used_for_selection'])

    def test_failed_development_prevents_confirmation_without_creating_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            with patch('src.conditional_auxiliary_evidence.check_sources'), \
                    patch('src.conditional_auxiliary_evidence.verify_stage', return_value={'pass': False}):
                with self.assertRaises(ValueError):
                    ensure_next(run, 'confirm')
            self.assertFalse((run / 'confirm').exists())

    def test_terminal_run_rejects_next_before_source_access(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'summary.json').write_text('{}')
            with patch('src.conditional_auxiliary_evidence.check_sources') as sources:
                with self.assertRaises(FileExistsError):
                    ensure_next(run, 'benchmark')
                sources.assert_not_called()

    def test_premature_cli_request_does_not_mark_existing_run_failed(self):
        from scripts.run_conditional_auxiliary_round13 import main
        with patch('scripts.run_conditional_auxiliary_round13.ensure_next', side_effect=ValueError('failed gate')), \
                patch('scripts.run_conditional_auxiliary_round13.RunTrajectory') as trajectory:
            with self.assertRaises(ValueError):
                main(['confirm', '--output', str(Path(__file__).absolute().parents[1] / 'outputs/experiments/round13/runs/unit-rejected')])
            trajectory.assert_not_called()

    def test_stage_receipt_rejects_extra_or_modified_files(self):
        from src.conditional_auxiliary_evidence import seal_stage
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            (run / 'config.json').write_text('{}')
            (run / 'develop').mkdir()
            (run / 'develop/summary.json').write_text('{"pass": false}')
            seal_stage(run, 'develop')
            self.assertFalse(verify_stage(run, 'develop')['pass'])
            (run / 'develop/extra.txt').write_text('unbound')
            with self.assertRaises(ValueError):
                verify_stage(run, 'develop')

    def test_audit_output_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'outputs/experiments/round13/runs/unit'
            run.mkdir(parents=True)
            with self.assertRaises(ValueError):
                create_audit_directory(run, run / 'audit', root)
            with self.assertRaises(ValueError):
                create_audit_directory(run, root / 'outputs/experiments/round13/audits/../runs/escaped', root)
            create_audit_directory(run, root / 'outputs/experiments/round13/audits/valid', root)

    def test_cost_gate_requires_all_mean_and_tail_constraints(self):
        from scripts.benchmark_conditional_auxiliary_round13 import cost_gate
        summary = {name: {'1': {'mean_ms': mean, 'p95_ms': tail}} for name, mean, tail in
                   [('MSP', 4., 5.), ('R1-43', 8., 10.), ('conditional', 5., 7.)]}
        means = np.tile([4., 4., 8., 5.], (10000, 1))
        tails = np.tile([5., 5., 10., 7.], (10000, 1))
        self.assertTrue(cost_gate(summary, means, tails)['pass'])
        summary['conditional']['1']['mean_ms'] = 6.1
        self.assertFalse(cost_gate(summary, means, tails)['pass'])

    def test_timed_msp_and_full_r1_do_not_execute_r0_scorer(self):
        import torch
        runtime = object.__new__(ConditionalAuxiliaryRuntime)
        runtime.cutoffs = {'MSP': 1., 'R1-43': 1.}
        runtime.routes = {}
        runtime.main = lambda images, include_pooled=True: (torch.zeros(2, 3, 32, 32),
            {'final_logits': np.tile(np.arange(10, dtype=np.float32), (2, 1)), 'pooled': np.ones((2, 2))})
        runtime.auxiliary = lambda x, seed: np.tile(np.arange(10, dtype=np.float32), (2, 1))
        runtime.full_score = lambda raw, base, aux, seed: np.array([0., 0.])
        with patch('src.conditional_auxiliary_runtime.predict_score', side_effect=AssertionError('extra R0 scorer')):
            self.assertFalse(runtime.infer(None, 'MSP')['called'].any())
            self.assertTrue(runtime.infer(None, 'R1-43')['called'].all())

    def test_equal_integer_error_total_is_not_an_msp_improvement(self):
        a, b = point(.03, .15), point(.03, .15)
        for row, counts in ((a, (8006, 9695)), (b, (8007, 9694))):
            for view, count in zip(('clean', 'augmented'), counts):
                row[view]['at_90'].update(accepted_errors=count, accepted=60000, risk=count / 60000)
            row['M'] = sum(row[v]['at_90']['risk'] for v in ('clean', 'augmented')) / 2
        self.assertFalse(point_gate(a, a, b)['pass'])

    def test_new_run_cannot_be_nested_in_a_sealed_existing_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = root / 'outputs/experiments/round13/runs'
            self.assertEqual(bounded_run(runs / 'new-run', root), runs / 'new-run')
            with self.assertRaises(ValueError):
                bounded_run(runs / 'old-run/develop/new-run', root)
            with self.assertRaises(ValueError):
                bounded_run(runs, root)

    @unittest.skipUnless(__import__('os').name == 'nt', 'Atomic rename fallback is Windows-specific.')
    def test_publication_permission_fallback_preserves_complete_source_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target = root / 'pointer.json', root / 'published.json'
            source.write_bytes(b'{"status":"passed"}')
            with patch('src.conditional_auxiliary_evidence.os.link', side_effect=PermissionError('denied')):
                publish_exclusive(source, target)
                self.assertEqual(source.read_bytes(), target.read_bytes())
                with self.assertRaises(FileExistsError):
                    publish_exclusive(source, target)
            self.assertEqual(target.read_bytes(), b'{"status":"passed"}')

    def test_completed_timing_block_survives_later_worker_failure(self):
        from scripts.benchmark_conditional_auxiliary_round13 import save_completed_block
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            save_completed_block(folder, 0, [{'milliseconds': 1., 'method': 'MSP'}], [],
                                 np.ones((4, 2, 3)), np.arange(3), np.arange(3))
            self.assertTrue((folder / 'completed-block-0/timing-raw.csv').is_file())
            self.assertTrue((folder / 'completed-block-0/receipt.json').is_file())
            with self.assertRaises(FileExistsError):
                save_completed_block(folder, 0, [], [], np.ones((4, 2, 3)), np.arange(3), np.arange(3))

    def test_finalization_resumes_same_completion_after_manifest_publication_failure(self):
        from src.conditional_auxiliary_evidence import RunTrajectory, read_events
        from scripts.run_conditional_auxiliary_round13 import finish
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'run'
            (run / 'develop').mkdir(parents=True)
            (run / 'develop/frozen-routing.json').write_text('{"selection":{"pass":false}}')
            RunTrajectory(run).add('prepared')
            with patch('scripts.run_conditional_auxiliary_round13.check_sources'), \
                    patch('scripts.run_conditional_auxiliary_round13.verify_stage', return_value={'pass': False}), \
                    patch('scripts.run_conditional_auxiliary_round13.verify_audit'):
                with patch('scripts.run_conditional_auxiliary_round13.publish_exclusive',
                           side_effect=OSError('interrupted publication')):
                    with self.assertRaises(OSError):
                        finish(run, 'development_quality_failed')
                self.assertEqual(read_events(run)[-1]['event'], 'completed')
                result = finish(run, 'development_quality_failed')
                self.assertEqual(result['status'], 'complete')
                self.assertEqual(sum(event['event'] == 'completed' for event in read_events(run)), 1)
                with self.assertRaises(FileExistsError):
                    finish(run, 'development_quality_failed')

    def test_cost_replay_rejects_tampered_auxiliary_call_flag(self):
        from scripts.benchmark_conditional_auxiliary_round13 import replay_timing_decisions
        class Runtime:
            def infer(self, images, method):
                return {'prediction': np.zeros(len(images), np.int64),
                        'accepted': np.ones(len(images), bool),
                        'called': np.full(len(images), method in ('R1-43', 'conditional'), bool)}
        pool = {'ids': np.array([7]), 'targets': np.array([0]),
                'clean': np.zeros((1, 3, 32, 32), np.uint8),
                'augmented': np.zeros((1, 3, 32, 32), np.uint8)}
        request = {'batch': '1', 'view': '0', 'method': 'conditional',
                   'original_image_id': '7', 'prediction': '0', 'accepted': '1', 'called': '0'}
        with self.assertRaisesRegex(ValueError, 'acceptance/calls'):
            replay_timing_decisions(Runtime(), pool, [(request, None)])

    def test_independent_timing_formula_matches_fractional_weighted_tail(self):
        from scripts.benchmark_conditional_auxiliary_round13 import independent_timing_bootstrap
        from src.early_exit_timing import timing_intervals
        values = np.array([1., 2., 4., 2.5])[:, None, None, None] * np.ones((4, 10, 2, 1024))
        labels = np.arange(1024) % 10
        with patch('scripts.benchmark_conditional_auxiliary_round13.range', side_effect=lambda n: range(2) if n == 10000 else range(n), create=True):
            actual = independent_timing_bootstrap(values, labels)
        expected = timing_intervals(values, labels, draws=2, seed=20261164)
        np.testing.assert_allclose(actual[0][:2], expected[0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual[1][:2], expected[1])
