"""Risk, actual-answer correction, gate complementarity and acceptance migration."""

import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from .cross_layer_reliability import tie_keys
from .rm_evaluation import calibration_ece


VIEWS = ('clean', 'augmented')


def ratio(numerator, denominator):
    return int(numerator) / int(denominator) if denominator else None


def binary_calibration(errors, probability):
    p = np.clip(np.asarray(probability, np.float64), 0, 1)
    y = np.asarray(errors)
    return {'ece15': calibration_ece(y, p), 'nll': float(-(y * np.log(np.clip(p, 1e-15, 1))
            + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1))).mean()), 'brier': float(np.square(p - y).mean())}


def class_calibration(targets, probability):
    p, y = np.asarray(probability), np.asarray(targets)
    prediction = p.argmax(1)
    return {'accuracy': float((prediction == y).mean()),
            'ece15': calibration_ece((prediction == y).astype(np.uint8), p.max(1)),
            'nll': float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()),
            'multiclass_brier': float(np.square(p - np.eye(10)[y]).sum(1).mean()), 'output_classes': 10}


def acceptance_migration(before, after, before_errors, after_errors):
    common, exits, entries = before & after, before & ~after, ~before & after
    corrected = int((common & before_errors & ~after_errors).sum())
    spoiled = int((common & ~before_errors & after_errors).sum())
    exiting_errors, entering_errors = int((exits & before_errors).sum()), int((entries & after_errors).sum())
    decrease = int((before & before_errors).sum()) - int((after & after_errors).sum())
    decomposed = corrected - spoiled + exiting_errors - entering_errors
    if decrease != decomposed:
        raise ValueError('Accepted-error migration identity failed; labels or acceptance sets are inconsistent.')
    return {'common_accepted': int(common.sum()), 'common_corrected': corrected, 'common_spoiled': spoiled,
            'exiting_errors': exiting_errors, 'entering_errors': entering_errors,
            'additional_rejected_correct': int((exits & ~before_errors).sum()),
            'newly_accepted_correct': int((entries & ~after_errors).sum()),
            'net_accepted_error_decrease': decrease, 'identity_verified': True}


def complementarity(main_prediction, auxiliary_prediction, targets, called):
    main_wrong, aux_wrong = main_prediction != targets, auxiliary_prediction != targets
    result = {}
    for name, subset in (('all', np.ones(len(targets), bool)), ('called', called), ('not_called', ~called)):
        n = int(subset.sum())
        main_errors, main_correct = subset & main_wrong, subset & ~main_wrong
        result[name] = {'samples': n, 'disagreement_count': int((subset & (main_prediction != auxiliary_prediction)).sum()),
                        'disagreement_rate': ratio((subset & (main_prediction != auxiliary_prediction)).sum(), n),
                        'common_error_count': int((subset & main_wrong & aux_wrong).sum()),
                        'common_error_rate': ratio((subset & main_wrong & aux_wrong).sum(), n),
                        'main_errors': int(main_errors.sum()), 'main_correct': int(main_correct.sum()),
                        'aux_correct_given_main_wrong': ratio((main_errors & ~aux_wrong).sum(), main_errors.sum()),
                        'aux_wrong_given_main_correct': ratio((main_correct & aux_wrong).sum(), main_correct.sum())}
    return result


def method_metrics(ids, targets, answer, cutoff, main_logits, auxiliary_logits=None, reference=None):
    n, keys = len(ids), tie_keys(ids)
    errors = answer['predictions'] != targets[None, :]
    accepted, curves, result = [], [], {}
    main_prediction, main_probability = main_logits.argmax(-1), softmax(main_logits.astype(np.float64), axis=-1)
    for view, name in enumerate(VIEWS):
        scores, own_errors = answer['scores'][view], errors[view]
        order = np.lexsort((keys, scores))
        curve = np.cumsum(own_errors[order], dtype=np.int64) / np.arange(1, n + 1)
        masks = {}
        risk = {}
        for coverage in (.8, .9, .95):
            keep = int(np.ceil(coverage * n))
            mask = np.zeros(n, bool)
            mask[order[:keep]] = True
            masks[coverage] = mask
            risk[f'risk_at_{int(coverage * 100)}'] = float(own_errors[mask].sum() / keep)
            risk[f'accepted_errors_at_{int(coverage * 100)}'] = int(own_errors[mask].sum())
            risk[f'accepted_at_{int(coverage * 100)}'] = keep
        mask, frozen = masks[.9], scores <= cutoff
        called, probe = answer['called'][view], answer['probe'][view]
        main_wrong = main_prediction[view] != targets
        own_correct = ~own_errors
        corrected, spoiled = main_wrong & own_correct, ~main_wrong & own_errors
        high_error = (main_probability[view].max(1) >= .99) & main_wrong
        both = len(np.unique(own_errors)) == 2
        row = {**risk, 'samples': n, 'total_errors': int(own_errors.sum()), 'accuracy': float(own_correct.mean()),
               'error_auroc': float(roc_auc_score(own_errors, scores)) if both else None,
               'error_ap': float(average_precision_score(own_errors, scores)) if both else None,
               'aurc': float(curve.mean()), 'error_calibration': binary_calibration(own_errors, answer['error_probabilities'][view]),
               'classification': class_calibration(targets, answer['class_probabilities'][view]),
               'confusion_matrix': confusion_matrix(targets, answer['predictions'][view], labels=range(10)).tolist(),
               'correction': {'wrong_to_correct': int(corrected.sum()), 'correct_to_wrong': int(spoiled.sum()),
                              'still_wrong': int((main_wrong & own_errors).sum()),
                              'still_correct': int((~main_wrong & own_correct).sum()),
                              'net_correction': int(corrected.sum()) - int(spoiled.sum()),
                              'net_correction_rate': float((corrected.sum() - spoiled.sum()) / n)},
               'gate': {'calls': int(called.sum()), 'call_rate': float(called.mean()),
                        'probe_calls': int(probe.sum()), 'probe_call_rate': float(probe.mean()),
                        'called_main_errors': int((called & main_wrong).sum()),
                        'called_main_error_rate': ratio((called & main_wrong).sum(), called.sum()),
                        'main_errors_called_fraction': ratio((called & main_wrong).sum(), main_wrong.sum())},
               'high_confidence_error': {'denominator': int(high_error.sum()), 'called': int((high_error & called).sum()),
                   'called_fraction': ratio((high_error & called).sum(), high_error.sum()),
                   'corrected': int((high_error & own_correct).sum()),
                   'corrected_fraction': ratio((high_error & own_correct).sum(), high_error.sum()),
                   'rejected_at_90': int((high_error & ~mask).sum()),
                   'rejected_fraction_at_90': ratio((high_error & ~mask).sum(), high_error.sum()),
                   'accepted_wrong_at_90': int((high_error & mask & own_errors).sum()),
                   'accepted_wrong_fraction_at_90': ratio((high_error & mask & own_errors).sum(), high_error.sum()),
                   'frozen_rejected': int((high_error & ~frozen).sum()),
                   'frozen_accepted_wrong': int((high_error & frozen & own_errors).sum())},
               'frozen': {'threshold': cutoff, 'accepted': int(frozen.sum()), 'coverage': float(frozen.mean()),
                          'accepted_errors': int((frozen & own_errors).sum()),
                          'risk': ratio((frozen & own_errors).sum(), frozen.sum())}}
        if auxiliary_logits is not None:
            row['complementarity'] = complementarity(main_prediction[view], auxiliary_logits[view].argmax(-1), targets, called)
        if reference is not None:
            old_errors = reference['predictions'][view] != targets
            old_order = np.lexsort((keys, reference['scores'][view]))
            old_mask = np.zeros(n, bool)
            old_mask[old_order[:int(np.ceil(.9 * n))]] = True
            row['acceptance_migration'] = acceptance_migration(old_mask, mask, old_errors, own_errors)
        result[name] = row
        accepted.append(mask)
        curves.append(curve)
    result['M'] = (result['clean']['risk_at_90'] + result['augmented']['risk_at_90']) / 2
    result['net_correction_rate'] = (result['clean']['correction']['net_correction_rate']
                                   + result['augmented']['correction']['net_correction_rate']) / 2
    return result, np.stack(accepted), np.stack(curves)


def screen(points, latencies=None):
    if len(points) != 2:
        raise ValueError('Screening must retain both predeclared groups, without seed substitution.')
    from .round15_reliability import COMBINATIONS
    rows = {}
    for method in COMBINATIONS:
        delta_m = np.asarray([p[method]['M'] - p['Current']['M'] for p in points])
        delta_clean = np.asarray([p[method]['clean']['risk_at_90'] - p['Current']['clean']['risk_at_90'] for p in points])
        delta_accuracy = np.asarray([p[method]['clean']['accuracy'] - p['Current']['clean']['accuracy'] for p in points])
        net = np.asarray([p[method]['net_correction_rate'] for p in points])
        changes = method.endswith('/average')
        eligible = bool(delta_m.mean() <= -.001 and delta_clean.mean() <= .001
                        and (not changes or net.mean() > 0 and delta_accuracy.mean() >= -.001))
        rows[method] = {'per_group_delta_M': delta_m.tolist(), 'mean_delta_M': float(delta_m.mean()),
                        'mean_M': float(np.mean([p[method]['M'] for p in points])),
                        'mean_delta_clean_risk': float(delta_clean.mean()),
                        'mean_delta_clean_accuracy': float(delta_accuracy.mean()),
                        'mean_net_correction_rate': float(net.mean()), 'eligible': eligible}
    eligible = [name for name, value in rows.items() if value['eligible']]
    if not eligible:
        return {'selected': None, 'reason': 'No candidate passed the fixed two-group screening criteria.',
                'candidates': rows, 'point_estimates_only': True, 'additional_search_allowed': False}
    best = min(rows[name]['mean_M'] for name in eligible)
    tied = [name for name in eligible if rows[name]['mean_M'] <= best + .0005]
    if len(tied) > 1 and (latencies is None or any(name not in latencies for name in tied)):
        return {'selected': None, 'needs_timing': tied, 'candidates': rows, 'point_estimates_only': True}
    selected = min(tied, key=lambda name: (latencies[name], rows[name]['mean_M'], name)) if len(tied) > 1 else tied[0]
    return {'selected': selected, 'near_tied': tied, 'candidates': rows, 'point_estimates_only': True,
            'selection_rule': 'minimum mean M; within 0.05pp choose lower measured batch1 mean latency',
            'additional_search_allowed': False}
