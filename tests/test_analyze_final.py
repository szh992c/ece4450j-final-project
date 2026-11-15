import unittest

import numpy as np

from src.analyze_final import select_cases, validate_corruption_macro
from src.final_protocol import POLICIES


class FailureCaseTests(unittest.TestCase):
    def test_report_rejects_summary_macro_inconsistent_with_replayed_predictions(self):
        methods = {'RM-Clean': {'error_auroc': .5, 'aurc': .125, 'ece_15_bins': .25,
                                'frozen_coverage': .75, 'frozen_risk': .5}}
        metrics = {name: {'accuracy': .5, 'methods': methods} for name in POLICIES['conditions']}
        summary = {'corruption_macro': {'conditions': POLICIES['conditions'][1:],
                                        'weight_per_condition': 1/12, 'accuracy': .5,
                                        'methods': {'RM-Clean': dict(methods['RM-Clean'])}}}
        self.assertEqual(validate_corruption_macro(metrics, summary), summary['corruption_macro'])
        summary['corruption_macro']['methods']['RM-Clean']['error_auroc'] = .99
        with self.assertRaises(ValueError):
            validate_corruption_macro(metrics, summary)

    def test_case_selection_uses_declared_order_and_unique_original_ids(self):
        item = {'original_image_id': np.array([7, 3, 9]), 'targets': np.array([0, 1, 0]),
                'predicted_labels': np.array([1, 0, 1]), 'correct': np.zeros(3, dtype=np.uint8),
                'scores': {'MSP': np.array([.001, .005, .2]), 'Margin': np.array([-7., -5., -1.]),
                           'RM-Clean': np.array([.05, .05, .8]), 'RM-Augmented': np.array([.3, .3, .1])}}
        conditions = {name: item for name in POLICIES['conditions']}
        thresholds = {method: {'error_score_max': .1} for method in ('MSP', 'RM-Clean', 'RM-Augmented')}
        cases = select_cases(conditions, thresholds, POLICIES)
        self.assertEqual(cases[0]['condition'], 'clean')
        self.assertEqual(cases[0]['original_image_id'], 3)
        found = [case['original_image_id'] for case in cases if case['found']]
        self.assertEqual(len(found), len(set(found)))
        self.assertFalse(cases[3]['found'])  # No correct prediction exists in this fixture.
        self.assertEqual(cases[3]['category'], 'correct_RMClean_reject')


if __name__ == '__main__':
    unittest.main()
