import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from src.round14_data import connected_groups, grouped_split, STL_MAPPING
from src.round14_reliability import fit_bundles, validate_bundle, score_records, METHODS
from src.round14_statistics import hierarchical_draws, seed_interval
from src.cross_layer_reliability import ranked_acceptance
from src.round14_execution import finish_stage, start_stage, verify_completed


class Round14DataTests(unittest.TestCase):
    def test_whole_component_exclusion_detects_bridge_and_cross_class(self):
        # A--B--C, distances 4/4/8: C must be excluded even without a direct old edge.
        records = [{'dataset': dataset, 'label': label, 'pixel_sha256': str(i), 'phash64': f'{value:016x}'}
                   for i, (dataset, label, value) in enumerate([
                       ('old', 0, 0), ('STL10/test', 0, 15), ('STL10/test', 1, 255)])]
        groups, datasets, conflicts, _ = connected_groups(records)
        self.assertEqual(len(set(groups)), 1)
        self.assertEqual(datasets[int(groups[2])], {'old', 'STL10/test'})
        self.assertIn(int(groups[2]), conflicts)

    def test_split_is_reproducible_group_isolated_and_has_actual_sizes(self):
        ids = np.arange(1200)
        targets = np.repeat(np.arange(10), 120)
        groups = ids // 3
        result = grouped_split(ids, targets, groups)
        self.assertEqual(result, grouped_split(ids, targets, groups))
        self.assertEqual(sorted(i for values in result.values() for i in values), ids.tolist())
        owners = {}
        for name, values in result.items():
            for i in values:
                self.assertEqual(owners.setdefault(int(groups[i]), name), name)
        self.assertLess(abs(len(result['train']) / len(ids) - .8), .03)
        self.assertTrue(all(len(values) > 0 for values in result.values()))

    def test_stl_mapping_preserves_ten_class_output_and_removes_only_monkey(self):
        self.assertEqual(STL_MAPPING.tolist(), [0, 2, 1, 3, 4, 5, 7, -1, 8, 9])
        self.assertNotIn(6, STL_MAPPING)


class Round14ReliabilityTests(unittest.TestCase):
    def test_fit_uses_new_original_ids_and_correct_member_error_labels(self):
        rng = np.random.default_rng(19)
        records = {'ids': np.arange(53), 'targets': np.arange(53) % 10,
                   'logits': rng.normal(size=(3, 2, 53, 10)), 'pooled': rng.normal(size=(2, 53, 512))}
        bundles = fit_bundles(records, [142, 143, 144], 'source-split')
        for name, bundle in bundles.items():
            self.assertEqual(validate_bundle(bundle), name)
            self.assertEqual(bundle['train_samples'], 53)
            self.assertEqual(float(bundle['scaler'].n_samples_seen_), 53)
            self.assertEqual(bundle['primary_seed'], 142)
        scored = score_records(records, bundles, 1.)
        index = METHODS.index('Deep Ensemble')
        np.testing.assert_array_equal(scored['errors'][index], scored['predictions'][index] != records['targets'])
        main_index = METHODS.index('C25-A')
        np.testing.assert_array_equal(scored['predictions'][main_index], records['logits'][0].argmax(-1))
        called = scored['called']
        np.testing.assert_array_equal(scored['scores'][main_index][~called], scored['scores'][METHODS.index('R0')][~called])

    def test_independent_audit_formulas_recompute_fit_labels_and_scores(self):
        from scripts.audit_pipeline_round14 import audit_lr, independent_features, independent_scores
        rng = np.random.default_rng(39)
        records = {'ids': np.arange(77), 'targets': np.arange(77) % 10,
                   'logits': rng.normal(size=(3, 2, 77, 10)), 'pooled': rng.normal(size=(2, 77, 512))}
        bundles = fit_bundles(records, [242, 243, 244], 'split')
        features = independent_features(records)
        errors = (records['logits'][0].argmax(-1) != records['targets']).astype(np.uint8)
        for method, bundle in bundles.items():
            self.assertLess(audit_lr(bundle, features[method], errors, records['ids']), 2e-5)
        independent, own_errors, calls = independent_scores(records, bundles, 1.)
        production = score_records(records, bundles, 1.)
        np.testing.assert_allclose(independent, production['scores'], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(own_errors, production['errors'])
        np.testing.assert_array_equal(calls, production['called'])

    def test_hierarchical_shared_weights_match_explicit_exact_budget(self):
        rng = np.random.default_rng(18)
        ids = np.arange(50)
        targets = np.repeat(np.arange(10), 5)
        groups = ids.copy()
        scores = rng.integers(3, size=(5, len(METHODS), 2, 50)).astype(float)
        errors = rng.integers(2, size=scores.shape).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'draws'
            result = hierarchical_draws(ids, targets, groups, scores, errors, folder, draws=3)
            seed_weights = np.load(folder / 'seed-counts.npy')
            image_weights = np.load(folder / 'group-counts.npy').astype(np.int64)
            for draw in range(3):
                for method in (0, 1):
                    for view in range(2):
                        expected = 0.
                        keep = int(np.ceil(.9 * image_weights[draw].sum()))
                        for seed in range(5):
                            accepted = ranked_acceptance(ids, scores[seed, method, view], image_weights[draw])
                            expected += (accepted @ errors[seed, method, view]) / keep * seed_weights[draw, seed] / 5
                        self.assertAlmostEqual(result[draw, method, view], expected, places=14)
        point = seed_interval(np.array([-1., -1., -1., -1., 1.]))
        self.assertEqual(point['df'], 4)
        self.assertAlmostEqual(point['sd'], np.std([-1., -1., -1., -1., 1.], ddof=1))

    def test_execution_recovery_keeps_sequence_and_binds_child_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            output = root / 'outputs/experiments/round14/runs/test-stage'
            source = root / 'source.py'
            source.write_text('value = 1\n', encoding='utf-8')
            from src.cinic_confirmation import digest
            config = {'source_sha256': {'source.py': digest(source)}, 'split_sha256': 'frozen-split'}
            with patch('src.round14_execution.ROOT', root):
                first = start_stage(output, config)
                first.add('started')
                second = start_stage(output, config)
                self.assertEqual(second.sequence, 1)
                child = output / 'group-1'
                child.mkdir()
                (child / 'summary.json').write_text('{"pass": false}', encoding='utf-8')
                finish_stage(output, {'kind': 'test'}, second)
                self.assertEqual(verify_completed(output, config)['kind'], 'test')
                (child / 'summary.json').write_text('{"pass": true}', encoding='utf-8')
                with self.assertRaises(ValueError):
                    verify_completed(output, config)
                source.write_text('value = 2\n', encoding='utf-8')
                with self.assertRaises(ValueError):
                    start_stage(output, config)

    def test_independent_two_view_audit_accepts_raw_records_and_rejects_changed_errors(self):
        import joblib
        from scripts.audit_pipeline_round14 import audit_evaluation
        from src.evaluate_baselines import write_json
        from src.experiment_utils import finalize, Trajectory
        from src.round14_pipeline import save_records
        from src.round14_reliability import feature_matrices, lr_score, calibration
        from src.round14_statistics import point_metrics
        rng = np.random.default_rng(81)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base = root / 'outputs/experiments/round14'
            fitting, evaluation = base / 'runs/fit', base / 'runs/evaluation'
            fitting.mkdir(parents=True)
            evaluation.mkdir()
            entries = []
            for group in range(1, 6):
                n = 31
                records = {'ids': np.arange(n), 'targets': np.arange(n) % 10, 'groups': np.arange(n),
                           'logits': rng.normal(size=(3, 2, n, 10)).astype(np.float32),
                           'pooled': rng.normal(size=(2, n, 512)).astype(np.float32)}
                bundles = fit_bundles(records, [group * 100 + 42 + i for i in range(3)], 'split')
                threshold, cutoffs, first = calibration(records, bundles)
                records['conditional_called'] = first['called']
                records['conditional_logits'] = np.stack([np.where(first['called'][..., None], records['logits'][i], 0)
                                                           for i in (1, 2)])
                records['conditional_scores'] = first['scores'][[METHODS.index('C25-A'), METHODS.index('C25-B')]]
                records['metadata'] = {'schema': 'round14-three-member-paired-records-v1', 'samples': n,
                                       'actual_selected_auxiliary_forward': True}
                fit_group, group_dir = fitting / f'group-{group}', evaluation / f'stl/group-{group}'
                fit_group.mkdir()
                group_dir.mkdir(parents=True)
                for method, bundle in bundles.items():
                    joblib.dump(bundle, fit_group / f'{method}.joblib')
                write_json(fit_group / 'calibration.json', {'call_threshold': threshold, 'cutoffs': cutoffs})
                save_records(group_dir / 'records.npz', records)
                scored = score_records(records, bundles, threshold)
                metrics, classification, curves, accepted = point_metrics(records['ids'], records['targets'], scored, cutoffs)
                np.savez_compressed(group_dir / 'scores.npz', **scored, ids=records['ids'], targets=records['targets'],
                                    groups=records['groups'], methods=np.array(METHODS), ranked_accepted=accepted,
                                    frozen_accepted=scored['scores'] <= np.array([cutoffs[m] for m in METHODS])[:, None, None])
                np.savez_compressed(group_dir / 'risk-coverage.npz', risk=curves, methods=np.array(METHODS),
                                    coverage=np.arange(1, n + 1) / n)
                summary = {'metrics': metrics, 'classification': classification}
                finalize(group_dir, summary, Trajectory(group_dir))
                entries.append(summary)
            finalize(evaluation, {'domains': {'stl': entries}}, Trajectory(evaluation))
            finalize(fitting, {'kind': 'test-fit'}, Trajectory(fitting))
            with patch('src.round14_execution.ROOT', root), patch('src.round14_execution.execution_sources', return_value={}):
                result = audit_evaluation(evaluation, fitting, base / 'audits/valid')
                self.assertTrue(result['pass'])
                self.assertEqual(result['score_values'], 5 * len(METHODS) * 2 * 31)
                entries[0]['metrics']['MSP']['augmented']['accepted_errors'] += 1
                finalize(evaluation, {'domains': {'stl': entries}}, Trajectory(evaluation))
                with self.assertRaises(ValueError):
                    audit_evaluation(evaluation, fitting, base / 'audits/rejected')

    def test_existing_training_process_query_binds_relative_and_absolute_output_paths(self):
        import json
        from types import SimpleNamespace
        from scripts.continue_pipeline_round14 import training_processes
        root = Path(__file__).resolve().parents[1]
        training = root / 'outputs/experiments/round14/runs/pipelines-20261121'
        rows = [{'ProcessId': 11, 'CommandLine': 'python -m scripts.train_pipeline_round14 --output outputs/experiments/round14/runs/pipelines-20261121'},
                {'ProcessId': 12, 'CommandLine': f'python -m scripts.train_pipeline_member_round14 --output "{training / "group-3/main-342"}"'},
                {'ProcessId': 13, 'CommandLine': 'python -m scripts.train_pipeline_round14 --output outputs/experiments/round14/runs/another'}]
        with patch('scripts.continue_pipeline_round14.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(rows), stderr='')):
            self.assertEqual([row['pid'] for row in training_processes(training)], [11, 12])
        with patch('scripts.continue_pipeline_round14.subprocess.run', return_value=SimpleNamespace(returncode=1, stdout='', stderr='denied')):
            with self.assertRaises(RuntimeError):
                training_processes(training)

    def test_strict_route_equality_is_identical_for_full_and_chunked_lr_inference(self):
        from src.round14_reliability import feature_matrices, lr_score, calibration
        rng = np.random.default_rng(88)
        records = {'ids': np.arange(259), 'targets': np.arange(259) % 10,
                   'logits': rng.normal(size=(3, 2, 259, 10)).astype(np.float32),
                   'pooled': rng.normal(size=(2, 259, 512)).astype(np.float32)}
        bundles = fit_bundles(records, [342, 343, 344], 'split')
        values = feature_matrices(records['logits'], records['pooled'])['R0'].reshape(-1, 4)
        full = lr_score(bundles['R0'], values)[0]
        for size in (1, 16, 128):
            chunked = np.concatenate([lr_score(bundles['R0'], values[start:start + size])[0]
                                      for start in range(0, len(values), size)])
            np.testing.assert_array_equal(full, chunked)
        threshold, _, scored = calibration(records, bundles)
        np.testing.assert_array_equal(scored['called'], full.reshape(2, -1) > threshold)
        self.assertFalse(np.any(scored['called'][full.reshape(2, -1) == threshold]))

    def test_cost_seed_weights_match_explicit_pairing_for_all_methods(self):
        from scripts.benchmark_pipeline_round14 import seed_cost_draws
        from scripts.audit_pipeline_cost_round14 import bootstrap_cost
        from src.early_exit_timing import timing_intervals
        rng = np.random.default_rng(51)
        values = rng.uniform(1, 5, (3, 2, 2, 20))
        targets = np.repeat(np.arange(10), 2)
        independent = bootstrap_cost(values, targets, draws=7)
        production = timing_intervals(values, targets, draws=7, seed=20261173)
        for expected, actual in zip(independent, production):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
        means = rng.uniform(1, 5, (5, 7, 3))
        tails = means * 1.5
        actual_means, actual_tails, counts = seed_cost_draws(means, tails)
        expected = sum(means[seed] * counts[:, seed, None] / 5 for seed in range(5))
        np.testing.assert_allclose(actual_means, expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(actual_tails, expected * 1.5, rtol=0, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
