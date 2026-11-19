import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_cross_layer_round10 import fold_screen, select_policy, stage_policy, stage_check, check_sources
from src.cinic_confirmation import HammingIndex, phash, pixel_hash, test_member
from src.cross_layer_runtime import CrossLayerRuntime
from scripts.benchmark_cross_layer_round10 import worker as cost_worker


def point(clean_errors, perturbed_errors, accepted=540):
    return {'M': (clean_errors+perturbed_errors)/(2*accepted),
            'clean': {'at_90': {'accepted': accepted, 'accepted_errors': clean_errors, 'risk': clean_errors/accepted}},
            'augmented': {'at_90': {'accepted': accepted, 'accepted_errors': perturbed_errors, 'risk': perturbed_errors/accepted}}}


class RunnerTests(unittest.TestCase):
    def test_equal_integer_error_budgets_do_not_count_as_fold_gain(self):
        folds = [{'B0': [point(10, 58)], 'B1': [point(14, 54)]} for _ in range(5)]
        actual = fold_screen(folds, 'B1')
        self.assertEqual(actual['improved_folds'], 0)
        self.assertFalse(actual['pass'])
        improved = [{'B0': [point(10, 58)], 'B1': [point(10, 55)]} for _ in range(5)]
        self.assertTrue(fold_screen(improved, 'B1')['pass'])

    def test_policy_prefers_qualified_linear_when_mlp_increment_is_small(self):
        rows = [{'family':'B1', 'eligible':True, 'mean': {'M':.06}},
                {'family':'B3', 'eligible':True, 'mean': {'M':.059}}]
        self.assertEqual(select_policy(rows)['family'], 'B1')
        rows[1]['mean']['M'] = .057
        self.assertEqual(select_policy(rows)['family'], 'B3')
        self.assertIsNone(select_policy([{'family':'B1','eligible':False}]))

    def test_existing_quality_stage_never_repeats_model_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'policy').mkdir()
            with patch('scripts.run_cross_layer_round10.check_sources'), patch('scripts.run_cross_layer_round10.collect_partition') as collect:
                with self.assertRaises(FileExistsError):
                    stage_policy(root)
            collect.assert_not_called()
            (root/'check').mkdir()
            with patch('scripts.run_cross_layer_round10.check_sources'), patch('scripts.run_cross_layer_round10.collect_partition') as collect:
                with self.assertRaises(FileExistsError):
                    stage_check(root)
            collect.assert_not_called()

    def test_source_digest_change_cannot_bypass_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=root/'model.py'
            source.write_text('version one')
            from src.evaluate_baselines import file_sha256
            (root/'config.json').write_text(json.dumps({'input_sha256':{str(source):file_sha256(source)}}))
            source.write_text('version two')
            with self.assertRaises(ValueError):
                check_sources(root)

    def test_unfrozen_check_cannot_collect_holdout_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch('scripts.run_cross_layer_round10.check_sources'), patch('scripts.run_cross_layer_round10.collect_partition') as collect:
                with self.assertRaisesRegex(ValueError,'Policy'):
                    stage_check(root)
                collect.assert_not_called()
                self.assertFalse((root/'check').exists())

    def test_cost_worker_cannot_claim_quality_before_confirmation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch('scripts.run_cross_layer_round10.context') as setup:
                with self.assertRaisesRegex(ValueError,'confirmed'):
                    cost_worker(root,'dev',0)
                setup.assert_not_called()
            self.assertFalse((root/'timing').exists())

    def test_hamming_index_finds_four_bit_neighbors_and_not_five(self):
        index=HammingIndex()
        index.add(0)
        index.add((1<<63)|(1<<20))
        self.assertIn(0,index.neighbors(15))
        self.assertNotIn(0,index.neighbors(31))
        self.assertIn(1,index.neighbors((1<<63)))
        rng=np.random.default_rng(4)
        hashes=[int(v) for v in rng.integers(0,2**63,size=100,dtype=np.int64)]
        index=HammingIndex()
        for value in hashes:index.add(value)
        for value in hashes[:10]:
            query=value ^ ((1<<0)|(1<<13)|(1<<27)|(1<<53))
            expected=[i for i,v in enumerate(hashes) if (v^query).bit_count()<=4]
            self.assertEqual(index.neighbors(query),expected)

    def test_cinic_origin_and_archive_traversal_are_checked(self):
        member=tarfile.TarInfo('test/cat/n02124075_10.png')
        self.assertEqual(test_member(member)['source'],'imagenet')
        member=tarfile.TarInfo('test/cat/cifar-10-train-10.png')
        self.assertEqual(test_member(member)['source'],'cifar')
        with self.assertRaises(ValueError):test_member(tarfile.TarInfo('../test/cat/n02124075_10.png'))
        with self.assertRaises(ValueError):test_member(tarfile.TarInfo('test/cat/unknown.png'))
        pixels=np.zeros((32,32,3),dtype=np.uint8)
        self.assertEqual(pixel_hash(pixels),pixel_hash(pixels.copy()))
        self.assertEqual(phash(pixels),phash(pixels.copy()))

    def test_empty_runtime_and_pixel_units_do_not_require_classifier_execution(self):
        class Stub(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor=torch.nn.Parameter(torch.zeros(1))
        runtime=CrossLayerRuntime(Stub(),{'layer2':Stub(),'layer3':Stub()},None)
        result=runtime.infer(np.empty((0,3,32,32),dtype=np.uint8),method='RM-Clean')
        self.assertEqual(result['prediction'].shape,(0,))
        clean=np.zeros((2,3,32,32),dtype=np.uint8)
        np.testing.assert_array_equal(runtime.preprocess(clean).numpy(),runtime.preprocess(clean.astype(np.float32)/255).numpy())
        with self.assertRaises(ValueError):runtime.preprocess(clean.astype(np.float64))
        with self.assertRaises(ValueError):runtime.preprocess(np.empty((0,3,30,30),dtype=np.uint8))


if __name__=='__main__':
    unittest.main()
