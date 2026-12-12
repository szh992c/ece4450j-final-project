"""Check ECE denominators/bin boundaries and separation from risk ranking."""

import unittest

import numpy as np

from scripts.remeasure_round27 import independent_metrics


class TestMainRemeasurement(unittest.TestCase):
    @staticmethod
    def fixture(confidence):
        confidence = np.asarray(confidence, dtype=np.float64)
        probability = np.repeat(((1-confidence)/9)[:,None],10,axis=1)
        probability[:,0] = confidence
        return np.arange(len(confidence)), np.array([0,1,0,1]), probability

    def test_full_population_top_label_ece_and_probability_one(self):
        ids,targets,probability = self.fixture([.2,.4,.8,1.])
        measured,bins = independent_metrics(ids,targets,probability,1-probability.max(1))
        # Four separate bins: |1-.2| + |0-.4| + |1-.8| + |0-1|, divided by four.
        self.assertAlmostEqual(measured['ece_15_bins'],.6)
        self.assertEqual(sum(b['count'] for b in bins),4)
        self.assertEqual(bins[14]['count'],1)
        self.assertAlmostEqual(sum(b['ece_contribution'] for b in bins),.6)
        self.assertEqual(measured['accepted_at_90'],4)

    def test_exact_boundary_enters_upper_bin_and_empty_bins_contribute_zero(self):
        ids,targets,probability = self.fixture([2/15,.4,.8,1.])
        _,bins = independent_metrics(ids,targets,probability,1-probability.max(1))
        self.assertEqual(bins[1]['count'],0)
        self.assertEqual(bins[2]['count'],1)
        self.assertEqual(bins[1]['ece_contribution'],0)
        self.assertIsNone(bins[1]['accuracy'])

    def test_risk_score_changes_ranking_but_not_classification_calibration(self):
        ids,targets,probability = self.fixture([.2,.4,.8,1.])
        a,_ = independent_metrics(ids,targets,probability,np.array([0.,1.,2.,3.]))
        b,_ = independent_metrics(ids,targets,probability,np.array([3.,2.,1.,0.]))
        for metric in ('accuracy','ece_15_bins','nll','class_brier'):
            self.assertEqual(a[metric],b[metric])
        self.assertNotEqual(a['aurc'],b['aurc'])
        self.assertNotEqual(a['error_auroc'],b['error_auroc'])


if __name__ == '__main__':
    unittest.main()
