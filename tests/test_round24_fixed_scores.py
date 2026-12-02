import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.round24_fixed_scores import (
    SCORE_METHODS, bootstrap_macro_risk, bootstrap_multiplicity,
    condition_analysis, interval_summary, load_aligned_pair, softmax64,
)


class Round24FixedScoreTests(unittest.TestCase):
    def test_interval_excludes_observed_row_and_preserves_observed_delta(self):
        draws = np.zeros((3, len(SCORE_METHODS), 2))
        draws[:, 1] = [[-.25, -.125], [.125, .125], [.125, .125]]
        result = interval_summary(draws, 'pair_fixed')
        self.assertEqual(result['delta_by_seed'], [-.25, -.125])
        self.assertEqual(result['mean_delta'], -.1875)
        self.assertEqual(result['interval95'], [.125, .125])

    @staticmethod
    def write_prediction(path, ids, logits, targets, seed=17):
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        probabilities = softmax64(logits)
        prediction = probabilities.argmax(axis=1)
        np.savez_compressed(
            path, ids=np.asarray(ids, dtype=np.int64), targets=targets,
            groups=np.asarray(ids, dtype=np.int64), logits=logits,
            prediction=prediction, msp=probabilities[np.arange(len(ids)), prediction],
            errors=prediction != targets,
        )
        return targets

    def test_softmax_is_finite_and_normalized(self):
        probabilities = softmax64(np.tile(np.arange(10, dtype=float), (2, 1)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-15)
        self.assertTrue(np.isfinite(probabilities).all())

    def test_load_aligned_pair_uses_sure_answers_and_scorer_probability(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            ids = np.arange(20)
            rng = np.random.default_rng(7)
            sure_logits = rng.normal(size=(20, 10))
            scorer_logits = rng.normal(size=(20, 10))
            targets = rng.integers(0, 10, len(ids))
            self.write_prediction(source / 'seed-142' / 'sure' / 'clean.npz', ids, sure_logits, targets, 1)
            self.write_prediction(source / 'seed-142' / 'ce' / 'clean.npz', ids, scorer_logits, targets, 2)
            record = load_aligned_pair(source, 142, 'clean', 'ce')
        sure_probability = softmax64(sure_logits)
        scorer_probability = softmax64(scorer_logits)
        np.testing.assert_array_equal(record['prediction'], sure_probability.argmax(axis=1))
        np.testing.assert_allclose(record['confidence'], scorer_probability[np.arange(20), record['prediction']],
                                   rtol=0, atol=1e-15)
        np.testing.assert_allclose(record['error_score'], 1 - record['confidence'], rtol=0, atol=1e-15)

    def test_condition_analysis_fixed_accepts_ninety_percent(self):
        ids = np.arange(100)
        targets = (ids >= 90).astype(np.int64)
        prediction = targets.copy()
        prediction[:18] = 1 - prediction[:18]
        errors = prediction != targets
        confidence = np.where(errors, .8, .2)
        record = {'ids': ids, 'targets': targets, 'prediction': prediction,
                  'errors': errors, 'confidence': confidence, 'error_score': 1-confidence}
        metrics, accepted, curve = condition_analysis(record)
        self.assertEqual(accepted.sum(), 90)
        self.assertEqual(metrics['risk_at_90'], .2)
        self.assertEqual(metrics['accepted_errors_at_90'], 18)
        self.assertEqual(len(curve), 100)

    def test_bootstrap_macro_risk_respects_group_multiplicity(self):
        ids = np.arange(10)
        targets = np.array([0] * 5 + [1] * 5)
        groups = np.array([0, 0, 1, 2, 3, 4, 5, 5, 6, 7])
        multiplicity, _, _, inverse = bootstrap_multiplicity(targets, groups, draws=1, seed=3)
        order = np.arange(10)
        errors = {method: {seed: [np.array([1, 0, 0, 0, 1, 0, 1, 0, 0, 0], dtype=bool)]
                           for seed in (142, 242)}
                  for method in SCORE_METHODS}
        orders = {method: {seed: [order] for seed in (142, 242)} for method in SCORE_METHODS}
        draws = bootstrap_macro_risk(orders, errors, multiplicity, inverse)
        counts = multiplicity[:, inverse]
        expanded = np.repeat(ids, counts[0])
        expanded_errors = np.repeat(errors['sure_msp'][142][0], counts[0])
        expected = expanded_errors[expanded[:9]].mean()
        self.assertEqual(draws.shape, (2, 3, 2))
        self.assertEqual(draws[0, 0, 0], expected)


