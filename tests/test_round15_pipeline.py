import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.round15_data import difficulty_weights, split_groups, verify_partition
from src.round15_training import build, weighted_ce
from src.round15_reliability import (fit_answer_models, matrices, score_lr, score_answer, calibrate_probe,
                                    route, anomaly, prototypes, exact_quota_route)
from src.round15_metrics import acceptance_migration
from src.round15_statistics import hierarchical
from src.cross_layer_reliability import ranked_acceptance


class Round15TrainingTests(unittest.TestCase):
    def test_three_fold_and_development_splits_keep_every_component_and_true_class(self):
        ids = np.arange(300)
        targets = np.repeat(np.arange(10), 30)
        groups = ids // 3
        folds = split_groups(ids, targets, groups, ('1', '2', '3'), [1/3] * 3, 20261181)
        self.assertEqual(folds, split_groups(ids, targets, groups, ('1', '2', '3'), [1/3] * 3, 20261181))
        verify_partition(ids, groups, folds)
        for fold in folds:
            predicted = np.asarray(folds[fold])
            teachers = np.asarray([i for name, values in folds.items() if name != fold for i in values])
            self.assertFalse(set(groups[predicted]) & set(groups[teachers]))
        bad = copy.deepcopy(folds)
        source = next(name for name, values in bad.items() if 0 in values)
        destination = next(name for name in bad if name != source)
        bad[source].remove(0)
        bad[destination].append(0)
        with self.assertRaises(ValueError):
            verify_partition(ids, groups, bad)

    def test_oof_difficulty_uses_true_probability_and_class_normalized_twenty_percent(self):
        rng = np.random.default_rng(13)
        ids, targets = np.arange(100), np.repeat(np.arange(10), 10)
        logits = rng.normal(size=(2, 100, 10))
        result = difficulty_weights(ids, targets, logits)
        from scipy.special import softmax
        expected = (1 - softmax(logits, axis=-1)[:, np.arange(100), targets]).mean(0)
        np.testing.assert_array_equal(expected, result['difficulty'])
        for label in range(10):
            rows = targets == label
            self.assertEqual(result['hard'][rows].sum(), 2)
            self.assertAlmostEqual(float(result['weights'][rows].mean()), 1, places=6)
            self.assertTrue(np.isin(result['raw_weights'][rows], [1, 3]).all())

    def test_weighted_loss_and_gradient_match_formula_and_unit_weights_match_ce(self):
        torch.manual_seed(81)
        values = torch.randn(9, 10, dtype=torch.float64, requires_grad=True)
        targets = torch.arange(9) % 10
        weights = torch.tensor([.5, 1, 2] * 3, dtype=torch.float64)
        loss = weighted_ce(values, targets, weights)
        loss.backward()
        gradient = values.grad.clone()
        second = values.detach().clone().requires_grad_(True)
        expected = sum(weights[i] * torch.nn.functional.cross_entropy(second[i:i+1], targets[i:i+1])
                       for i in range(9)) / 9
        expected.backward()
        torch.testing.assert_close(loss, expected, rtol=0, atol=1e-14)
        torch.testing.assert_close(gradient, second.grad, rtol=0, atol=1e-14)
        third = values.detach().clone().requires_grad_(True)
        unit = weighted_ce(third, targets, torch.ones(9, dtype=torch.float64))
        torch.testing.assert_close(unit, torch.nn.functional.cross_entropy(third, targets), rtol=0, atol=1e-14)
        unit.backward()
        fourth = values.detach().clone().requires_grad_(True)
        torch.nn.functional.cross_entropy(fourth, targets).backward()
        torch.testing.assert_close(third.grad, fourth.grad, rtol=0, atol=1e-14)

    def test_new_light_architecture_has_declared_stages_and_ten_class_logits(self):
        model = build('CIFAR-ResNet-20').eval()
        self.assertEqual(len(model.blocks), 9)
        self.assertEqual([model.blocks[i].conv1.out_channels for i in (0, 3, 6)], [16, 32, 64])
        with torch.inference_mode():
            self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 10))


class Round15ReliabilityTests(unittest.TestCase):
    def records(self, n=61):
        rng = np.random.default_rng(17)
        return rng.normal(size=(2, n, 10)), rng.normal(size=(2, n, 10)), rng.normal(size=(2, n, 512)), np.arange(n) % 10, np.arange(n)

    def test_average_answer_and_error_target_use_mean_probabilities(self):
        from scipy.special import softmax
        from src.round14_data import array_digest
        main, auxiliary, pooled, targets, ids = self.records()
        bundles = fit_answer_models(main, auxiliary, pooled, targets, ids, 1, {'fit': 'only'})
        expected = ((softmax(main, axis=-1) + softmax(auxiliary, axis=-1)) / 2).argmax(-1)
        self.assertEqual(bundles['average']['errors_sha256'], array_digest((expected != targets).astype(np.uint8)))
        self.assertEqual(float(bundles['average']['scaler'].n_samples_seen_), len(ids))
        prototype = prototypes(pooled[0], targets, ids, ids)['prototypes']
        answer = score_answer(main, auxiliary, pooled, bundles, {'gate': 'all'}, 'average', prototype, ids)
        np.testing.assert_array_equal(answer['predictions'], expected)
        zero = score_answer(main, auxiliary, pooled, bundles, {'gate': 'risk', 'risk_threshold': None}, 'average', prototype, ids)
        np.testing.assert_array_equal(zero['predictions'], main.argmax(-1))
        np.testing.assert_allclose(zero['class_probabilities'], softmax(main, axis=-1), rtol=0, atol=0)

    def test_probe_budget_equality_and_batch_permutation_use_only_main_inputs(self):
        rng = np.random.default_rng(26)
        risk = rng.normal(size=(2, 201))
        msp = np.ones((2, 201))
        signal = rng.normal(size=(2, 201))
        gate = calibrate_probe(risk, msp, signal)
        called, probes = route(risk, msp, signal, gate)
        self.assertTrue((called.sum(1) <= 50).all())
        self.assertTrue((probes.sum(1) <= 10).all())
        for view in range(2):
            np.testing.assert_array_equal(called[view], np.concatenate([
                route(risk[view, i:i+13], msp[view, i:i+13], signal[view, i:i+13], gate)[0]
                for i in range(0, 201, 13)]))
        equality = route(np.array([gate['risk_threshold']]), np.array([.5]), np.zeros(1), gate)[0]
        self.assertFalse(equality[0])
        probe_equal = route(np.array([-100.]), np.array([.99]), np.array([gate['probe_threshold']]), gate)[0]
        self.assertFalse(probe_equal[0])
        exact, exact_probe = exact_quota_route(np.arange(201), risk[0], msp[0], signal[0], True)
        self.assertEqual(exact.sum(), 50)
        self.assertEqual(exact_probe.sum(), 10)
        permutation = rng.permutation(201)
        new, _ = exact_quota_route(permutation, risk[0, permutation], msp[0, permutation], signal[0, permutation], True)
        np.testing.assert_array_equal(new[np.argsort(permutation)], exact)

    def test_prototype_boundary_and_anomaly_batch_equivalence(self):
        main, auxiliary, pooled, targets, ids = self.records()
        proto = prototypes(pooled[0], targets, ids, ids)['prototypes']
        with self.assertRaises(ValueError):
            prototypes(pooled[0], targets, ids, ids + 1)
        expected = anomaly(pooled[1], main[1].argmax(1), proto)
        individual = np.concatenate([anomaly(pooled[1, i:i+1], main[1, i:i+1].argmax(1), proto) for i in range(len(ids))])
        np.testing.assert_array_equal(expected, individual)

    def test_acceptance_migration_identity_includes_common_corrections_and_spoils(self):
        before = np.array([1, 1, 1, 1, 0, 0, 0], bool)
        after = np.array([1, 1, 1, 0, 1, 1, 0], bool)
        old_errors = np.array([1, 0, 1, 1, 0, 1, 1], bool)
        new_errors = np.array([0, 1, 1, 1, 1, 0, 1], bool)
        actual = acceptance_migration(before, after, old_errors, new_errors)
        self.assertTrue(actual['identity_verified'])
        self.assertEqual(actual['common_corrected'], 1)
        self.assertEqual(actual['common_spoiled'], 1)
        self.assertEqual(actual['exiting_errors'], 1)
        self.assertEqual(actual['entering_errors'], 1)
        self.assertEqual(actual['net_accepted_error_decrease'], 0)

    def test_hierarchical_risk_and_net_corrections_share_seed_and_whole_group_draws(self):
        rng = np.random.default_rng(63)
        ids = np.arange(60)
        targets = np.repeat(np.arange(10), 6)
        groups = ids // 2
        scores = rng.integers(4, size=(5, 3, 2, 60)).astype(float)
        errors = rng.integers(2, size=scores.shape).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            risk, accuracy = hierarchical(ids, targets, groups, scores, errors, folder, draws=4)
            seeds = np.load(folder / 'seed-counts.npy')
            group_counts = np.load(folder / 'group-counts.npy')
            _, inverse = np.unique(groups, return_inverse=True)
            for draw in range(4):
                count = group_counts[draw, inverse].astype(np.int64)
                n = count.sum()
                keep = int(np.ceil(.9 * n))
                for method in range(3):
                    for view in range(2):
                        expected_risk, expected_accuracy = 0., 0.
                        for seed in range(5):
                            accepted = ranked_acceptance(ids, scores[seed, method, view], count)
                            weight = int(seeds[draw, seed]) / 5
                            expected_risk += (accepted @ errors[seed, method, view]) / keep * weight
                            expected_accuracy += (1 - count @ errors[seed, method, view] / n) * weight
                        self.assertAlmostEqual(risk[draw, method, view], expected_risk, places=14)
                        self.assertAlmostEqual(accuracy[draw, method, view], expected_accuracy, places=14)

    def test_real_runtime_never_uses_auxiliary_for_the_gate_and_restores_selected_order(self):
        from src.round15_runtime import Runtime
        class Main(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.zeros(1))
                self.conv1 = torch.nn.Conv2d(3, 512, 1)
                self.bn1 = self.relu = self.maxpool = self.layer1 = self.layer2 = self.layer3 = self.layer4 = torch.nn.Identity()
                self.avgpool = torch.nn.AdaptiveAvgPool2d(1)
                self.fc = torch.nn.Linear(512, 10)
        class Auxiliary(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []
            def forward(self, x):
                self.calls.append(x.detach().clone())
                return torch.zeros(len(x), 10)
        main, aux, pooled, targets, ids = self.records()
        bundles = fit_answer_models(main, aux, pooled, targets, ids, 1, {})
        proto = prototypes(pooled[0], targets, ids, ids)['prototypes']
        m, a = Main().eval(), Auxiliary()
        images = torch.rand(11, 3, 32, 32)
        zero = Runtime(m, a, bundles, proto, {'gate':'risk','risk_threshold':None}, 'average', 0.)
        result = zero.infer(images, record=True)
        self.assertEqual(len(a.calls), 0)
        self.assertEqual(result['called'].sum(), 0)
        threshold = float(np.sort(result['main_risk'])[5])
        selected = Runtime(m, a, bundles, proto, {'gate':'risk','risk_threshold':threshold}, 'average', 0.)
        result = selected.infer(images, record=True)
        mask = result['main_risk'] > threshold
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(len(a.calls[0]), int(mask.sum()))
        torch.testing.assert_close(a.calls[0], ((images-.5)/.5)[mask])
        np.testing.assert_array_equal(result['auxiliary_logits'][~mask], np.zeros((int((~mask).sum()),10)))
        self.assertFalse(result['called'][result['main_risk']==threshold].any())

    def test_formal_scoring_requires_all_five_sealed_groups_before_any_source_is_read(self):
        from scripts.evaluate_pipeline_round15 import evaluate_group
        with self.assertRaisesRegex(ValueError,'all-five pre-scoring seal'):
            evaluate_group(Path('unused'),Path('unused'),Path('unused'),Path('unused'),1,'stl-new',seal=None)

    def test_independent_formulas_cover_fixed_and_offline_random_routes_and_actual_answers(self):
        from scripts.audit_pipeline_round15 import independent_new_answer,independent_gate
        from src.round15_reliability import random_probe_signal
        from scipy.special import softmax
        main,auxiliary,pooled,targets,ids=self.records(81)
        bundles=fit_answer_models(main,auxiliary,pooled,targets,ids,1,{})
        proto=prototypes(pooled[0],targets,ids,ids)['prototypes']
        base=matrices(main,auxiliary,pooled)[0]
        risk=score_lr(bundles['R0'],base.reshape(-1,4)).reshape(2,-1)
        msp=softmax(main,axis=-1).max(-1)
        signal=np.stack([anomaly(pooled[v],main[v].argmax(-1),proto) for v in range(2)])
        gate=calibrate_probe(risk,msp,signal)
        independent,called,probe=independent_gate(risk,msp,signal)
        for name,value in independent.items():
            self.assertEqual(gate[name],value)
        for route_name in ('risk','probe','all','offline-risk','offline-probe','offline-random-probe','random-probe'):
            actual_gate={'gate':'risk','risk_threshold':float(np.median(risk))} if route_name=='risk' else {'gate':'all'} if route_name=='all' else gate
            forced=None
            if route_name.startswith('offline'):
                masks=[exact_quota_route(ids,risk[v],msp[v],signal[v],route_name!='offline-risk',
                                        random=route_name=='offline-random-probe') for v in range(2)]
                forced=(np.stack([r[0] for r in masks]),np.stack([r[1] for r in masks]))
            elif route_name=='random-probe':
                random=np.stack([random_probe_signal(ids)]*2)
                actual_gate=calibrate_probe(risk,msp,random)
                forced=route(risk,msp,random,actual_gate)
            for output in ('main','average'):
                actual=score_answer(main,auxiliary,pooled,bundles,actual_gate,output,proto,ids,forced=forced)
                rebuilt=independent_new_answer(main,pooled,auxiliary,ids,bundles,proto,route_name,actual_gate,output)
                np.testing.assert_array_equal(actual['called'],rebuilt['called'])
                np.testing.assert_array_equal(actual['probe'],rebuilt['probe'])
                np.testing.assert_array_equal(actual['predictions'],rebuilt['predictions'])
                np.testing.assert_allclose(actual['scores'],rebuilt['scores'],rtol=0,atol=1e-12)

    def test_cost_bootstrap_and_independent_quantile_use_whole_batch_requests(self):
        from src.round15_timing import cost_draws
        from scripts.audit_cost_round15 import independent_quantile
        rng=np.random.default_rng(22)
        targets=np.arange(10)%2
        single=rng.uniform(1,2,size=(5,5,10,2,10))
        batched=rng.uniform(2,3,size=(5,5,10,2,2))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            mean,tail=cost_draws(single,batched,targets,np.array('membership'),folder,draws=2)
            seeds=np.load(folder/'seed-counts.npy')
            blocks=np.load(folder/'block-counts.npy')
            images=np.load(folder/'id-counts.npy')
            batches=np.load(folder/'batch-counts.npy')
            for draw in range(2):
                for batch,values,unit in ((0,single,images),(1,batched,batches)):
                    expected_mean=np.zeros(5);expected_tail=np.zeros(5)
                    for seed in range(5):
                        weights=np.broadcast_to(blocks[draw,seed,:,None,None].astype(np.int64)*unit[draw,None,None,:],
                                                (10,2,unit.shape[1])).reshape(-1)
                        for method in range(5):
                            flat=values[seed,method].reshape(-1)
                            explicit=np.repeat(flat,weights)
                            seed_weight=int(seeds[draw,seed])/5
                            expected_mean[method]+=explicit.mean()*seed_weight
                            expected_tail[method]+=np.quantile(explicit,.95)*seed_weight
                            order=np.argsort(flat,kind='stable')
                            self.assertAlmostEqual(independent_quantile(flat[order],weights[order]),np.quantile(explicit,.95),places=14)
                    np.testing.assert_allclose(mean[batch,draw],expected_mean,rtol=0,atol=1e-14)
                    np.testing.assert_allclose(tail[batch,draw],expected_tail,rtol=0,atol=1e-14)


if __name__ == '__main__':
    unittest.main()
