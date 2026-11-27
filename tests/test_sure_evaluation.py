import unittest

import numpy as np
from scipy.special import softmax

from src.cross_layer_reliability import tie_keys
from src.round16_evaluation import answer_metrics, development_gate


class SUREEvaluationTests(unittest.TestCase):
    def test_final_answers_and_integer_risk_budgets(self):
        ids = np.arange(21)
        labels = ids % 10
        z = np.zeros((2, 21, 10))
        for v in range(2):
            z[v, np.arange(21), (labels + (ids % 3 == 0)) % 10] = 4 + ids / 10
        p = softmax(z, axis=-1)
        result, a = answer_metrics(ids, labels, p, 1 - p.max(-1))
        self.assertEqual(a['errors'].sum(), 14)
        for v, view in enumerate(('clean', 'augmented')):
            order = np.lexsort((tie_keys(ids), 1 - p[v].max(-1)))
            for j, coverage in enumerate((.8, .9, .95)):
                n = int(np.ceil(coverage * 21))
                self.assertEqual(a['ranked_accepted'][v, j].sum(), n)
                expected = (p[v].argmax(-1)[order[:n]] != labels[order[:n]]).mean()
                self.assertEqual(result[view][f'risk_at_{int(coverage*100)}'], expected)
        # Changing the final classifier also changes its error targets.
        fixed = np.zeros_like(z)
        fixed[:, np.arange(21), labels] = 8
        b, arrays = answer_metrics(ids, labels, softmax(fixed, axis=-1), np.ones((2, 21)))
        self.assertEqual(arrays['errors'].sum(), 0)
        self.assertEqual(b['M'], 0)

    def test_gate_uses_seed_matched_pp_and_clean_accuracy(self):
        def point(m, acc):
            return {'MSP': {'M': .1, 'clean': {'accuracy': .9}}, 'SURE': {'M': m, 'clean': {'accuracy': acc}}}
        self.assertTrue(development_gate([point(.097, .9), point(.098, .9)])['expand'])
        self.assertFalse(development_gate([point(.099, .9), point(.1, .9)])['expand'])
        self.assertFalse(development_gate([point(.096, .898), point(.096, .898)])['expand'])
        with self.assertRaises(ValueError):
            development_gate([point(.096, .9)])


if __name__ == '__main__':
    unittest.main()
