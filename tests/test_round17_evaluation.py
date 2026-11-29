import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from scripts.audit_sure_round17 import independent_metrics, assert_metrics
from scripts.run_sure_round17 import require_full_gate
from src.round17_evaluation import enriched_metrics, gate
from src.round17_training import grouped_subset


class Round17EvaluationTests(unittest.TestCase):
    def test_own_answers_exact_budgets_ties_and_discrete_oracle(self):
        ids = np.arange(31, dtype=np.int64)
        labels = ids % 10
        logits = np.random.default_rng(142).normal(size=(2, 31, 10))
        probabilities = softmax(logits, axis=-1)
        result, arrays = enriched_metrics(ids, labels, probabilities, 1. - probabilities.max(-1))
        independently, expected = independent_metrics(ids, labels, logits=logits)
        assert_metrics(result, independently)
        for key in ('predictions', 'errors', 'ranked_accepted', 'risk_curves'):
            np.testing.assert_array_equal(arrays[key], expected[key])
        for view in ('clean', 'augmented'):
            self.assertEqual(result[view]['accepted_at_90'], 28)
            self.assertGreaterEqual(result[view]['excess_aurc'], -1e-15)
        logits[:, np.arange(len(ids)), labels] = 100.
        changed, _ = enriched_metrics(ids, labels, softmax(logits, axis=-1), np.ones((2, len(ids))))
        self.assertEqual(changed['M'], 0.)
        self.assertEqual(changed['clean']['oracle_aurc'], 0.)

    def test_pilot_and_full_gate_units_and_increment(self):
        def point(combined, ce, accuracy):
            return {'sure': {'M': .1, 'clean': {'accuracy': .9}}, 'SURE': {'M': .1, 'clean': {'accuracy': .9}},
                    'combined': {'M': combined, 'clean': {'accuracy': accuracy}}, 'ce': {'M': ce}}
        points = [point(.097, .099, .898), point(.097, .099, .898)]
        self.assertTrue(gate(points, 'pilot')['proceed'])
        self.assertFalse(gate(points, 'full')['proceed'])
        points = [point(.096, .0965, .9), point(.096, .0965, .9)]
        self.assertTrue(gate(points, 'pilot')['overall_pass'])
        self.assertFalse(gate(points, 'pilot')['ranking_increment_pass'])
        self.assertFalse(gate(points, 'pilot')['proceed'])

    def test_subset_preserves_complete_groups_and_class_budgets(self):
        ids = np.arange(200, dtype=np.int64)
        targets = ids // 20
        groups = ids // 2
        subset = grouped_subset(ids, targets, groups, 80)
        np.testing.assert_array_equal(np.bincount(targets[subset]), np.full(10, 8))
        np.testing.assert_array_equal(subset, grouped_subset(ids, targets, groups, 80))
        for group in np.unique(groups[subset]):
            self.assertEqual(int((groups[subset] == group).sum()), 2)

    def test_full_entry_requires_all_measured_pilot_conditions(self):
        receipt = {'independent_answer_audits_passed': True,
                   'gate': {'proceed': True, 'mean_M_delta': -.003,
                            'mean_clean_accuracy_delta': -.001,
                            'mean_ranking_increment_M_delta': -.002}}
        with patch('scripts.run_sure_round17.completed', return_value=receipt):
            self.assertEqual(require_full_gate('unused'), receipt)
            receipt['gate']['mean_ranking_increment_M_delta'] = .001
            with self.assertRaises(ValueError):
                require_full_gate('unused')


if __name__ == '__main__':
    unittest.main()
