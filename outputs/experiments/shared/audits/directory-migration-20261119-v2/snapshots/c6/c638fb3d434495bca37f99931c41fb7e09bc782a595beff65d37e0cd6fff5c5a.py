import unittest

import numpy as np

from src.geometry_reliability import (
    build_reference, feature_matrix, fit_models, geometry_signals, predict_models,
    retention_at_coverage,
)
from src.reliability_model import fit_clean_models, predict_reliability


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        self.labels = np.array([0, 1, 1, 0])
        self.ids = np.array([40, 10, 30, 20])

    def test_exact_neighbors_use_original_id_ties_and_original_prediction(self):
        bank = build_reference(self.vectors, self.labels, self.ids)
        values = geometry_signals(bank, [[1., 0.]], [0], [99], k=1, device='cpu')
        self.assertEqual(values['neighbor_ids'].tolist(), [[10]])
        self.assertEqual(values['knn_agreement'].tolist(), [0.])
        self.assertEqual(values['boundary_ties'], 1)
        self.assertAlmostEqual(values['prototype_margin'][0], 0.)

    def test_prototype_margin_has_correct_sign_and_is_scale_invariant(self):
        bank = build_reference([[4., 0.], [0., 3.]], [0, 1], [1, 2])
        result = geometry_signals(bank, [[2., 0.], [2., 0.]], [0, 1], [8, 9], k=1)
        np.testing.assert_allclose(result['prototype_margin'], [1., -1.])
        np.testing.assert_array_equal(result['knn_agreement'], [1., 0.])

    def test_rejects_self_neighbors_duplicates_nonfinite_and_zero_vectors(self):
        bank = build_reference(self.vectors, self.labels, self.ids)
        with self.assertRaises(ValueError):
            geometry_signals(bank, [[1., 0.]], [0], [10], k=1)
        for vectors in ([[0., 0.], [1., 0.]], [[np.nan, 0.], [1., 0.]]):
            with self.assertRaises(ValueError):
                build_reference(vectors, [0, 1], [1, 2])
        with self.assertRaises(ValueError):
            build_reference(self.vectors, self.labels, [10, 10, 20, 30])
        with self.assertRaises(ValueError):
            geometry_signals(bank, [[1., 0.]], [0], [99], k=5)

    def test_coverage_ties_use_expected_acceptance_without_label_order(self):
        probabilities = retention_at_coverage([0., 1., 1., 2.], coverage=.5)
        np.testing.assert_array_equal(probabilities, [1., .5, .5, 0.])
        self.assertEqual(probabilities.sum(), 2.)

    def test_geometry_models_preserve_clean_baseline_and_training_scaler(self):
        rng = np.random.default_rng(47)
        raw = rng.normal(size=(80, 4))
        correct = (raw[:, 2] + rng.normal(size=80) > 0).astype(int)
        signals = {'prototype_margin': rng.normal(size=80),
                   'knn_agreement': np.ones(80)}
        x = feature_matrix(raw, signals)
        bundle = fit_models(x, correct)
        old = fit_clean_models(raw, correct)
        np.testing.assert_allclose(predict_models(bundle, x)['RM-3'],
                                   predict_reliability(old, raw)['RM-NoNorm'], atol=1e-10, rtol=0)
        # A saturated geometry feature cannot supply information beyond RM-3.
        predictions = predict_models(bundle, x)
        np.testing.assert_allclose(predictions['RM-3+kNN'], predictions['RM-3'], atol=1e-10, rtol=0)
        mean = bundle['scaler'].mean_.copy()
        shifted = x + 10
        predict_models(bundle, shifted)
        np.testing.assert_array_equal(bundle['scaler'].mean_, mean)
        self.assertEqual(bundle['scaler'].n_samples_seen_, len(x))


if __name__ == '__main__':
    unittest.main()
