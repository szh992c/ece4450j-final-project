"""Grouped nested selection of shallow fusion models and original-level gate."""

import warnings

import numpy as np
from scipy.special import rel_entr, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .baselines import score_metrics
from .geometry_reliability import retention_at_coverage
from .reliability_model import FIT_SETTINGS
from .rm_evaluation import weighted_metrics
from .round3_reliability import fixed_decisions, interval, stratified_counts
from .train_reliability import metrics_table


SEED = 20261117
C_COLUMNS = [0, 1, 2, 3, 6, 7]
GRID = [{'max_depth': depth, 'min_samples_leaf': leaf, 'max_iter': iterations}
        for depth in (2, 3) for leaf in (30, 100) for iterations in (100, 200)]


def checked_pairs(clean, augmented):
    for key in ('original_image_id', 'targets'):
        if not np.array_equal(clean[key], augmented[key]):
            raise ValueError('Clean/augmented original IDs and targets must align exactly.')
    ids = np.asarray(clean['original_image_id'])
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Each clean original must appear once.')
    for records in (clean, augmented):
        x, y = records['features'], records['correct']
        if x.ndim != 2 or x.shape[0] != len(ids) or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('Require aligned finite features and binary correctness.')


def grouped_folds(records, folds, seed):
    ids = records['original_image_id']
    strata = records['targets']*2+records['correct']
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    result = list(splitter.split(records['features'], strata, groups=ids))
    covered = np.zeros(len(ids), dtype=int)
    for train, held in result:
        if np.intersect1d(ids[train], ids[held]).size:
            raise ValueError('An original occurs in both training and held-out fold.')
        covered[held] += 1
    if not np.all(covered == 1):
        raise ValueError('Every original must have exactly one held-out prediction.')
    return result


def subset(records, indices):
    return {key: value[indices] for key, value in records.items()
            if isinstance(value, np.ndarray) and value.ndim and len(value) == len(records['correct'])}


def fit_fusion(x, y, columns, tree=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if not np.isfinite(x).all() or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Fusion needs finite training data with both correctness classes.')
    scaler = StandardScaler().fit(x)
    if tree is None:
        estimator = LogisticRegression(**FIT_SETTINGS)
    else:
        estimator = HistGradientBoostingClassifier(learning_rate=.05, l2_regularization=1,
            early_stopping=False, random_state=SEED, **tree)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        estimator.fit(scaler.transform(x)[:, columns], y)
    return {'scaler': scaler, 'estimator': estimator, 'columns': columns,
            'tree': tree, 'train_samples': len(y)}


def predict_fusion(model, x):
    return model['estimator'].predict_proba(model['scaler'].transform(x)[:, model['columns']])[:, 1]


def select_tree(clean, augmented, columns, seed=SEED, grid=None):
    checked_pairs(clean, augmented)
    grid = GRID if grid is None else grid
    folds = grouped_folds(clean, 3, seed)
    results = []
    for candidate in grid:
        metrics = []
        for train, held in folds:
            model = fit_fusion(clean['features'][train], clean['correct'][train], columns, candidate)
            for records in (clean, augmented):
                score = 1-predict_fusion(model, records['features'][held])
                m = score_metrics(records['correct'][held], score)
                metrics.append([m['risk_at_90pct_coverage'], m['aurc'], m['error_auroc']])
        mean = np.mean(metrics, axis=0)
        results.append({'parameters': candidate, 'mean_risk90': float(mean[0]), 'mean_aurc': float(mean[1]),
                        'mean_auroc': float(mean[2]), 'fold_domain_metrics': metrics})
    best = min(range(len(results)), key=lambda i: (results[i]['mean_risk90'], results[i]['mean_aurc'],
               -results[i]['mean_auroc'], grid[i]['max_depth'], grid[i]['max_iter'], -grid[i]['min_samples_leaf']))
    return grid[best], {'selected_index': best, 'candidates': results,
                       'folds': [{'train_ids': clean['original_image_id'][a].tolist(),
                                  'held_ids': clean['original_image_id'][b].tolist()} for a, b in folds]}


def nested_cv(clean, augmented, columns=C_COLUMNS, progress=None):
    checked_pairs(clean, augmented)
    predictions = {domain: {name: np.full(len(clean['correct']), np.nan) for name in ('LR', 'HGB')}
                   for domain in ('clean', 'augmented')}
    fold_index = np.full(len(clean['correct']), -1, dtype=int)
    selections = []
    for fold, (train, held) in enumerate(grouped_folds(clean, 5, SEED)):
        selected, search = select_tree(subset(clean, train), subset(augmented, train), columns, SEED+fold+1)
        fitted = {'LR': fit_fusion(clean['features'][train], clean['correct'][train], columns),
                  'HGB': fit_fusion(clean['features'][train], clean['correct'][train], columns, selected)}
        for domain, records in (('clean', clean), ('augmented', augmented)):
            for name, model in fitted.items():
                predictions[domain][name][held] = 1-predict_fusion(model, records['features'][held])
        fold_index[held] = fold
        selections.append({'fold': fold, 'train_ids': clean['original_image_id'][train].tolist(),
                           'held_ids': clean['original_image_id'][held].tolist(), 'search': search})
        if progress:
            progress(fold+1, selected)
    for scores in predictions.values():
        if not all(np.isfinite(score).all() for score in scores.values()):
            raise ValueError('Missing OOF prediction.')
    return predictions, fold_index, selections


def cv_gate(clean, augmented, predictions, fold_index, repeats=2000):
    counts = stratified_counts(clean['targets']+10*fold_index, repeats, SEED)
    methods = ('LR', 'HGB', 'Margin', 'MSP', 'Prototype-only')
    draws = np.zeros((repeats, 2, len(methods), 3))
    point = np.zeros((2, 5, len(methods), 3))
    for domain_index, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
        scores = {**predictions[domain], 'Margin': -records['features'][:, 2],
                  'MSP': 1-records['features'][:, 0], 'Prototype-only': -records['features'][:, 3]}
        for fold in range(5):
            mask = fold_index == fold
            for j, name in enumerate(methods):
                y, score = records['correct'][mask], scores[name][mask]
                m = score_metrics(y, score)
                point[domain_index, fold, j] = [m['error_auroc'], m['aurc'], m['risk_at_90pct_coverage']]
                for start in range(0, repeats, 100):
                    draws[start:start+100, domain_index, j] += weighted_metrics(y, score, counts[start:start+100, mask])/5
    macro = draws.mean(axis=1)
    comparisons = {name: interval(macro[:, 1, 2]-macro[:, methods.index(name), 2]) for name in ('LR', 'Margin')}
    fold_improvements = int(np.sum(point[:, :, 1, 2].mean(axis=0) < point[:, :, 0, 2].mean(axis=0)))
    domain_not_worse = bool(np.all(point[:, :, 1, 2].mean(axis=1) <= point[:, :, 0, 2].mean(axis=1)))
    stable = (all(v['ci95'] is not None and v['ci95'][1] < 0 for v in comparisons.values())
              and fold_improvements >= 4 and domain_not_worse)
    return {'stable_improvement': stable, 'auxiliary_required': not stable,
            'risk90_comparisons_HGB_minus': comparisons, 'folds_improved_over_LR': fold_improvements,
            'both_domains_not_worse_than_LR': domain_not_worse, 'methods': methods,
            'mean_metrics_by_domain': point.mean(axis=1).tolist(), 'fold_metrics': point.tolist()}, counts, draws


def auxiliary_signals(main_logits, auxiliary_logits):
    main, auxiliary = np.asarray(main_logits, float), np.asarray(auxiliary_logits, float)
    if main.ndim != 2 or main.shape != auxiliary.shape or not np.isfinite(main).all() or not np.isfinite(auxiliary).all():
        raise ValueError('Main/auxiliary logits must be aligned and finite.')
    p, q = softmax(main, axis=1), softmax(auxiliary, axis=1)
    predicted = main.argmax(axis=1)
    midpoint = (p+q)/2
    return np.column_stack([q[np.arange(len(main)), predicted], (predicted != auxiliary.argmax(axis=1)).astype(float),
                            .5*(rel_entr(p, midpoint).sum(axis=1)+rel_entr(q, midpoint).sum(axis=1))])


def evaluate_scores(records, scores, probabilities, thresholds, counts, pairs):
    y, x = records['correct'], records['features']
    metrics = metrics_table(y, scores, probabilities)
    from sklearn.metrics import average_precision_score
    for name, score in scores.items():
        accept90 = retention_at_coverage(score)
        metrics[name].update(fixed_decisions(y, score, thresholds[name], x[:, 0]))
        metrics[name].update(accepted_errors_at_90pct=float(accept90@(1-y)),
            high_msp_errors_rejected_at_90pct=float((1-accept90)@((x[:, 0] >= .99)&(y == 0))),
            error_average_precision=float(average_precision_score(1-y, score)))
    draws = np.empty((len(counts), len(scores), 5))
    for j, (name, score) in enumerate(scores.items()):
        accept = score <= thresholds[name]
        for start in range(0, len(counts), 100):
            c = counts[start:start+100]
            n, errors = c@accept.astype(float), c@(accept*(1-y)).astype(float)
            risk = np.divide(errors, n, out=np.full(len(c), np.nan), where=n != 0)
            draws[start:start+len(c), j] = np.column_stack([weighted_metrics(y, score, c), n/c.sum(axis=1), risk])
    keys = ('error_auroc', 'aurc', 'risk_at_90pct_coverage', 'frozen_coverage', 'frozen_risk')
    comparisons = {}
    for a, b in pairs:
        comparisons[f'{a} minus {b}'] = {key: {
            'delta': metrics[a][key]-metrics[b][key] if metrics[a][key] is not None and metrics[b][key] is not None else None,
            **interval(draws[:, list(scores).index(a), j]-draws[:, list(scores).index(b), j])} for j, key in enumerate(keys)}
    return metrics, comparisons, draws
