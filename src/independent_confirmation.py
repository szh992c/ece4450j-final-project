"""Fixed metrics and gates for evaluating the already frozen round-eleven R1."""

import numpy as np
from scipy.special import expit

from .baselines import risk_coverage_curve
from .cross_layer_reliability import pair_metrics
from .independent_model_reliability import evaluation_gate


MODEL_METHODS = ('R0', 'R1-43', 'R1-44')
SCORE_METHODS = (*MODEL_METHODS, 'formal_rm', 'MSP', 'Margin', 'Entropy')
VIEWS = ('clean', 'augmented')
SELECTION = {'selected': 'R1', 'primary': 'R1-43', 'replication': 'R1-44', 'continue_check': True}
BOOTSTRAP_SEED = 20261153
AUGMENTATION_SEED = 20261155


def fixed_metrics(data, scores, cutoffs):
    if set(scores) != set(SCORE_METHODS) or any(name not in cutoffs for name in SCORE_METHODS):
        raise ValueError('The fixed primary, replication and reference scores must all be retained.')
    result = {}
    for name, score in scores.items():
        probabilities = expit(score) if name in MODEL_METHODS else score if name in ('formal_rm', 'MSP') else None
        point = pair_metrics(data['ids'], data['errors'], score, cutoff=cutoffs[name], probabilities=probabilities)
        for j, view in enumerate(VIEWS):
            point[view]['accuracy'] = float(1 - data['errors'][j].mean())
            _, risks = risk_coverage_curve(1 - data['errors'][j], score[j])
            point[view]['aurc'] = float(risks.mean())
            point[view]['aurc_tie_policy'] = 'expected ordering within exact score ties; risk@90 uses fixed ID hash'
            point[view]['total_errors'] = int(data['errors'][j].sum())
        result[name] = point
    return result


def comparisons(metrics, bootstrap):
    if set(bootstrap) != set(SCORE_METHODS) or any(value.shape != (2000, 3) for value in bootstrap.values()):
        raise ValueError('Require all fixed methods and exactly 2000 paired bootstrap draws.')
    result = {}
    for name in ('R1-43', 'R1-44'):
        for reference in ('R0', 'formal_rm'):
            delta = bootstrap[name] - bootstrap[reference]
            result[name + ' minus ' + reference] = {
                'point': {**{v: metrics[name][v]['at_90']['risk'] - metrics[reference][v]['at_90']['risk'] for v in VIEWS},
                          'M': metrics[name]['M'] - metrics[reference]['M']},
                'intervals': {v: np.quantile(delta[:, j], [.025, .975]).tolist()
                              for j, v in enumerate((*VIEWS, 'M'))}}
    return result


def confirmation_gate(metrics, differences):
    expected = {name + ' minus ' + ref for name in ('R1-43', 'R1-44') for ref in ('R0', 'formal_rm')}
    if set(metrics) != set(SCORE_METHODS) or set(differences) != expected:
        raise ValueError('Incomplete frozen comparator or replication evidence.')
    return evaluation_gate(metrics, SELECTION, differences, independent=True)
