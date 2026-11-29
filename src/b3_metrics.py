"""B3 classification, calibration and error-detection metrics for saved answers."""

import numpy as np

from .rm_evaluation import calibration_ece
from .round16_evaluation import VIEWS, answer_metrics


ECE_BINS = 15
PROTOCOL = {
    'accuracy': 'Fraction of own final class predictions matching the true label.',
    'calibration': 'ECE15 of own classification MSP, 15 equal-width bins in [0, 1].',
    'ece_bin_assignment': 'min(floor(MSP * 15), 14), including MSP=1 in the last bin.',
    'error_auroc': 'Classifier error is positive, larger method-specific scores mean greater risk.',
    'undefined_auroc': 'null when the view has only correct predictions or only errors.',
    'risk_coverage': 'Accept increasing risk score, cumulative own errors / accepted predictions.',
    'tie_policy': 'round10-v1 original ID SHA256, independent of labels.',
    'high_confidence_errors': 'Count own final errors with classification MSP >= 0.99.',
    'aggregation': 'Equal-weight per-seed metric means, integer high-confidence event totals.',
    'units': 'Accuracy, ECE, AUROC and risk stored as fractions, counts stored as integers.',
}


def b3_answer_metrics(ids, targets, probabilities, error_scores):
    """Reuse the established answer-specific ranking and calibration definitions."""
    labels = np.asarray(targets)
    probability = np.asarray(probabilities, dtype=np.float64)
    if (labels.ndim != 1 or not len(labels) or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels < 0) or np.any(labels >= 10)
            or np.any(probability < 0) or np.any(probability > 1)):
        raise ValueError('B3 metrics require nonempty ten-class labels and probabilities in [0, 1].')
    metrics, decisions = answer_metrics(ids, labels, probability, error_scores)
    for index, view in enumerate(VIEWS):
        confidence = probability[index].max(1)
        metrics[view]['ece_15_bins'] = calibration_ece(~decisions['errors'][index], confidence, bins=ECE_BINS)
    return metrics, decisions
