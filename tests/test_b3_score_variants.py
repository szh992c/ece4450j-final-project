import unittest
import numpy as np
from scripts.analyze_b3_score_variants import scores_for, bootstrap_risk


class ScoreVariantsTest(unittest.TestCase):
    def test_fixed_answer_external_and_competing_class(self):
        p = np.array([[[.9, .1, 0]], [[.1, .8, .1]], [[.2, .7, .1]]])
        answer, scores = scores_for(p, 0)
        np.testing.assert_array_equal(answer, [0])
        self.assertAlmostEqual(scores['B'][0], .85)
        self.assertAlmostEqual(scores['C'][0], (1.6 - 1.2) / 3)
        self.assertAlmostEqual(scores['D'][0], .6)

    def test_identical_members_make_variants_match(self):
        p = np.tile(np.array([[[.7, .2, .1]]]), (3, 1, 1))
        _, scores = scores_for(p, 2)
        np.testing.assert_allclose(scores['A'], scores['B'])
        np.testing.assert_allclose(scores['C'], scores['D'])

    def test_bootstrap_ties_and_repeated_ids(self):
        errors = np.array([1, 0, 1, 0], dtype=bool)
        scores = np.array([.2, .2, .1, .4])
        keys = np.array(['b', 'a', 'c', 'd'])
        counts = np.array([[3, 2, 1, 4], [0, 3, 3, 4]])
        actual = bootstrap_risk(errors, scores, keys, counts)
        expected = []
        for weights in counts:
            order = np.lexsort((keys, scores))
            expanded = np.repeat(order, weights[order])
            expected.append(errors[expanded[:9]].mean())
        np.testing.assert_allclose(actual, expected)
