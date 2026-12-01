import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.analyze_b3_member_scaling import (
    GROUP_NAMES, condition_item, high_confidence_counts, observation_deltas,
    paired_bootstrap, summarize_intervals,
)
from src.rm_evaluation import weighted_metrics


class MemberScalingTests(unittest.TestCase):
    def test_scores_and_counts_follow_fixed_principal_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / 'test').mkdir()
            targets = np.array([0, 1, 0, 1])
            ids = np.array([8, 3, 5, 1])
            logits = np.full((3, 4, 10), .1)
            logits[0, :, 0] = [0.8, 12.0, 0.4, 12.0]
            logits[1, :, 0] = [0.8, 0.6, 0.4, 0.1]
            logits[2, :, 0] = [1.0, 0.2, 0.9, 0.2]
            logits[2, 1, 1] = .9
            probabilities = np.exp(logits - logits.max(axis=2, keepdims=True))
            probabilities /= probabilities.sum(axis=2, keepdims=True)
            np.savez_compressed(run / 'test' / 'records.npz',
                original_image_id=ids, targets=targets, member_logits=logits,
                mean_probabilities=probabilities.mean(axis=0),
                predicted_by_method=np.column_stack([
                    probabilities.argmax(axis=2).T[:, 0],
                    np.zeros(4, dtype=int), np.zeros(4, dtype=int),
                    np.zeros(4, dtype=int), probabilities.mean(axis=0).argmax(axis=1)]))
            items = condition_item('test', run)
            principal = items[42]
            positions = np.arange(4)
            np.testing.assert_array_equal(principal['prediction'], [0, 0, 0, 0])
            np.testing.assert_allclose(principal['scores']['single'],
                1. - probabilities[0, positions, principal['prediction']])
            np.testing.assert_allclose(principal['scores']['pair-first'],
                1. - (probabilities[0, positions, principal['prediction']]
                      + probabilities[1, positions, principal['prediction']]) / 2.)
            np.testing.assert_allclose(principal['scores']['triple'],
                1. - probabilities[:, positions, principal['prediction']].mean(axis=0))
            self.assertEqual(principal['high_confidence']['consensus_wrong']['errors'], 1)
            self.assertEqual(principal['high_confidence']['dissenting_member']['errors'], 1)
            self.assertEqual(principal['high_confidence']['pair-first']['triple_new_intercepted'], 0)

    def test_weighted_risk_matches_expanded_distinct_scores(self):
        targets = np.arange(20) % 10
        correct = (targets % 2).astype(np.int64)
        scores = np.linspace(0., 1., 20)
        rng = np.random.default_rng(23)
        counts = rng.multinomial(20, np.full(20, 1 / 20), size=30)
        expected = []
        for row in counts:
            sampled = np.repeat(np.arange(20), row)
            keep = int(np.ceil(.9 * len(sampled)))
            order = np.argsort(scores[sampled], kind='stable')
            expected.append(1 - correct[sampled[order[:keep]]].mean())
        actual = weighted_metrics(correct, scores, counts)[:, 2]
        np.testing.assert_allclose(actual, expected)

    def test_bootstrap_intervals_use_shared_draws_and_expected_risk(self):
        targets = np.arange(40) % 10
        rng = np.random.default_rng(7)
        base = rng.random(40)
        items = {}
        for condition in ('clean', 'gaussian_noise-1'):
            principal_items = {}
            for seed in (42, 43, 44):
                offsets = {'single': 0., 'pair-first': .01, 'pair-second': .02, 'triple': .03} \
                    if seed == 42 else {name: 0. for name in GROUP_NAMES}
                scores = {group: base + offsets[group] + .001 * index
                          for index, group in enumerate(GROUP_NAMES)}
                prediction = (targets + 1) % 10
                item = {'condition': condition, 'principal': seed, 'ids': np.arange(40),
                        'targets': targets, 'prediction': prediction,
                        'errors': prediction != targets,
                        'principal_probability': np.ones(40), 'scores': scores,
                        'consensus_wrong': np.zeros(40, dtype=bool)}
                item['metrics'], item['accepted'] = (
                    {name: {'risk_at_90': .1} for name in GROUP_NAMES},
                    {name: np.ones(40, dtype=bool) for name in GROUP_NAMES})
                item['accepted']['triple'][-1] = False
                item['high_confidence'] = high_confidence_counts(item)
                principal_items[seed] = item
            items[condition] = principal_items
        comparisons = paired_bootstrap(items, repeats=6, seed=11)
        intervals = summarize_intervals(comparisons)
        for seed in (42, 43, 44):
            np.testing.assert_allclose(
                comparisons[seed]['pair_minus_single']['clean'][:, 0],
                comparisons[seed]['pair_minus_single']['corruption'][:, 0], atol=1e-14)
            self.assertTrue(all(np.isfinite(row['ci95']).all()
                                for comparison in intervals[str(seed)].values()
                                for row in comparison.values()))
        self.assertEqual(len(intervals['principal_mean']), 2)
        self.assertEqual(
            items['clean'][42]['high_confidence']['pair-first']['triple_new_intercepted'], 1,
            msg=str(items['clean'][42]['high_confidence']['pair-first']))

    def test_observed_deltas_match_macro_metrics(self):
        items = {}
        for condition in ('clean', 'fog-1'):
            principal_items = {}
            for seed in (42, 43, 44):
                risk = {'single': .2, 'pair-first': .18, 'pair-second': .16, 'triple': .14}
                metrics = {group: {'risk_at_90': risk[group]}
                           for group in ('single', 'pair-first', 'pair-second', 'triple')}
                principal_items[seed] = {'metrics': metrics}
            items[condition] = principal_items
        deltas = observation_deltas(items)
        self.assertAlmostEqual(deltas['42']['pair_minus_single']['corruption'], -.03)
        self.assertAlmostEqual(deltas['42']['triple_minus_pair']['corruption'], -.03)


if __name__ == '__main__':
    unittest.main()
