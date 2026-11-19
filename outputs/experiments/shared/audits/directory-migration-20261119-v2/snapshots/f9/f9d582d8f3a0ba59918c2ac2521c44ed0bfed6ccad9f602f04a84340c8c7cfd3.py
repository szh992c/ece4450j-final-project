"""Diagnose RM headroom and run two fixed, development-only feature probes."""

from datetime import datetime
import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import rel_entr, softmax
from scipy.stats import rankdata, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.audit_geometry_round1 import independent_metrics, replay_counts
from scripts.run_confidence_heads import RUNS, cache_paths, load_records, verify_dependencies
from scripts.run_reliability_round3 import hashes, read_arrays, verify_hashes
from src.augmentation import make_augmentation_plan
from src.baselines import risk_coverage_curve, score_metrics
from src.evaluate_baselines import write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import retention_at_coverage
from src.reliability_model import FIT_SETTINGS
from src.rm_evaluation import weighted_metrics
from src.round2_reliability import FEATURE_NAMES, MODEL_COLUMNS, VIEW_NAMES
from src.round3_reliability import interval, stratified_counts
from src.round4_reliability import grouped_folds


ROOT = Path(__file__).resolve().parent.parent
EVALUATION = ROOT/'outputs/confidnet-r18-evaluation-20261115-204509-932949'
PROBES = ('RM-C', 'RM-SeparateViews', 'RM-LogStability')
METRICS = ('error_auroc', 'aurc', 'risk_at_90pct_coverage')
SEED, REPEATS = 20261120, 2000
CLASS_NAMES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


def checked_records(name, paths):
    records = load_records(name, paths)
    if name in ('reliability_train', 'validation_clean', 'validation_augmented'):
        stable = read_arrays(RUNS['round2']/name/'stability.npz')
        np.testing.assert_array_equal(stable['original_image_id'], records['original_image_id'])
    else:
        stable = read_arrays(paths[name])
    p = softmax(records['logits'].astype(float), axis=1)
    q = softmax(stable['transformed_logits'].astype(float), axis=2)
    rows = np.arange(len(p))
    drop = p[rows, records['predicted_labels']][:, None]-q[rows[:, None], np.arange(4)[None, :], records['predicted_labels'][:, None]]
    midpoint = (p[:, None]+q)/2
    js = np.maximum(.5*(rel_entr(p[:, None], midpoint).sum(2)+rel_entr(q, midpoint).sum(2)), 0)
    np.testing.assert_allclose(drop.mean(1), records['features'][:, 6], rtol=0, atol=1e-12)
    np.testing.assert_allclose(js.mean(1), records['features'][:, 7], rtol=0, atol=1e-12)
    records['view_drop'], records['view_js'] = drop, js
    return records


def take(records, idx):
    return {k: v[idx] for k, v in records.items()}


def probe_features(records, family, scales=None):
    x = records['features']
    if family == 'RM-C':
        return x[:, MODEL_COLUMNS['C']]
    if family == 'RM-SeparateViews':
        return np.column_stack([x[:, :4], records['view_drop'], records['view_js']])
    if family == 'RM-LogStability':
        return np.column_stack([x[:, :4], np.arcsinh(x[:, 6]/scales[0]), np.log1p(x[:, 7]/scales[1])])
    raise ValueError('Unknown diagnostic family.')


def fit_probe(records, family):
    # Transformation scales are fixed by a rule, fit on the current clean train fold.
    scales = np.maximum(np.quantile(np.abs(records['features'][:, 6:8]), .75, axis=0), 1e-12)
    raw = probe_features(records, family, scales)
    scaler = StandardScaler().fit(raw)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(**FIT_SETTINGS).fit(scaler.transform(raw), records['correct'])
    if model.n_iter_.max() >= FIT_SETTINGS['max_iter']:
        raise ValueError('Diagnostic fit did not converge.')
    return {'family': family, 'scales': scales, 'scaler': scaler, 'model': model,
            'train_ids': records['original_image_id'].copy()}


def predict_probe(bundle, records):
    x = probe_features(records, bundle['family'], bundle['scales'])
    return 1-bundle['model'].predict_proba(bundle['scaler'].transform(x))[:, 1]


def simple_auc(correct, score):
    return float(roc_auc_score(1-correct, score)) if len(np.unique(correct)) == 2 else None


def verify_point_metrics(y, scores):
    for score in scores.values():
        expected, _ = independent_metrics(y, score)
        actual = score_metrics(y, score)
        np.testing.assert_allclose(expected, [actual[k] for k in METRICS], rtol=0, atol=1e-14)


def describe(output, training, trajectory):
    bundle = joblib.load(RUNS['round2']/'models.joblib')
    cols = MODEL_COLUMNS['C']
    coef = bundle['models']['C'].coef_[0]
    write_json(output/'rm-coefficients.json', {'features': [FEATURE_NAMES[i] for i in cols],
        'standardized_coefficients_for_correctness': coef.tolist(), 'intercept': float(bundle['models']['C'].intercept_[0]),
        'note': 'Correlated predictors: coefficient size is not causal importance.'})
    train_high = (training['features'][:, 0] >= .99)&(training['correct'] == 1)
    cut = {'prototype_low': float(np.quantile(training['features'][train_high, 3], .05)),
           'drop_high': float(np.quantile(training['features'][train_high, 6], .95)),
           'js_high': float(np.quantile(training['features'][train_high, 7], .95))}
    write_json(output/'training-anomaly-cutoffs.json', cut)
    totals, overlap, high_rows, slices, contribution_rows, examples = [], [], [], [], [], []
    curves, val_blends, all_records = {}, {}, {}
    for prefix in ('validation', 'cifar10_1', 'cifar10_2'):
        for view in ('clean', 'augmented'):
            name = prefix+'_'+view
            r = read_arrays(EVALUATION/name/'records.npz')
            cached = read_arrays(EVALUATION/name/'scores.npz')
            np.testing.assert_array_equal(r['original_image_id'], cached['original_image_id'])
            s = dict(zip(cached['methods'].tolist(), cached['error_scores'].T))
            y, x, n = r['correct'], r['features'], len(r['correct'])
            errors = 1-y
            p = bundle['models']['C'].predict_proba(bundle['scaler'].transform(x)[:, cols])[:, 1]
            np.testing.assert_array_equal(1-p, s['C-LR'])
            weights = retention_at_coverage(s['C-LR'])
            other = retention_at_coverage(s['ConfidNet-Head'])
            # These actual comparisons have no ties across the 90% acceptance boundary.
            assert np.isin(weights, [0, 1]).all() and np.isin(other, [0, 1]).all()
            accepted, head_accepted = weights.astype(bool), other.astype(bool)
            k = int(np.ceil(.9*n)); reject = n-k; e = int(errors.sum())
            ideal = max(0, e-reject); actual = int(errors[accepted].sum())
            high = x[:, 0] >= .99
            total = {'condition': name, 'samples': n, 'classifier_errors': e, 'reject_budget90': reject,
                'accepted90': k, 'rm_accepted_errors90': actual, 'oracle_min_errors90': ideal,
                'ranking_gap_errors90': actual-ideal, 'rm_risk90': actual/k, 'oracle_risk90': ideal/k,
                'high_msp_errors': int((high&(y == 0)).sum()), 'high_msp_errors_accepted90': int((high&accepted&(y == 0)).sum()),
                'oracle_max_coverage_at_5pct_risk': min(n, int(np.floor((n-e)/.95)))/n}
            totals.append(total)
            curves[name] = {'RM-C': risk_coverage_curve(y, s['C-LR'])[1],
                            'MSP': risk_coverage_curve(y, s['MSP'])[1],
                            'ConfidNet': risk_coverage_curve(y, s['ConfidNet-Head'])[1],
                            'oracle': np.maximum(np.arange(1, n+1)-(n-e), 0)/np.arange(1, n+1)}
            np.testing.assert_allclose(curves[name]['oracle'], risk_coverage_curve(y, errors)[1], rtol=0, atol=1e-15)
            assert abs(curves[name]['RM-C'][k-1]*k-actual) < 1e-12
            for coverage in (.5, .6, .7, .8, .9, .95):
                keep = int(np.ceil(n*coverage))
                write_row = {'condition': name, 'slice_kind': 'coverage', 'slice': str(coverage),
                    'samples': n, 'errors': e, 'accepted': keep,
                    'accepted_errors': float(curves[name]['RM-C'][keep-1]*keep),
                    'coverage': keep/n, 'accepted_risk': float(curves[name]['RM-C'][keep-1]),
                    'error_auroc': None}
                slices.append(write_row)
            overlap.append({'condition': name, 'both_miss_errors': int((accepted&head_accepted&(y == 0)).sum()),
                'rm_misses_head_catches': int((accepted&~head_accepted&(y == 0)).sum()),
                'head_misses_rm_catches': int((~accepted&head_accepted&(y == 0)).sum()),
                'both_catch_errors': int((~accepted&~head_accepted&(y == 0)).sum()),
                'exchanged_samples_each_way': int((accepted&~head_accepted).sum()),
                'score_spearman': float(spearmanr(s['C-LR'], s['ConfidNet-Head']).statistic)})
            last = overlap[-1]
            assert sum(last[key] for key in ('both_miss_errors', 'rm_misses_head_catches', 'head_misses_rm_catches', 'both_catch_errors')) == e
            assert last['both_miss_errors']+last['rm_misses_head_catches'] == actual
            abnormal = (x[:, 3] <= cut['prototype_low'])|(x[:, 6] >= cut['drop_high'])|(x[:, 7] >= cut['js_high'])
            signals = {'RM-C': s['C-LR'], 'ConfidNet': s['ConfidNet-Head'], 'MSP': 1-x[:, 0],
                       'Prototype': -x[:, 3], 'ProbabilityDrop': x[:, 6], 'MeanJS': x[:, 7]}
            for method, score in signals.items():
                high_rows.append({'condition': name, 'signal': method, 'samples': int(high.sum()),
                    'errors': int((high&(y == 0)).sum()), 'error_auroc': simple_auc(y[high], score[high]),
                    'flagged_errors': int((high&abnormal&(y == 0)).sum()),
                    'flagged_correct': int((high&abnormal&(y == 1)).sum()),
                    'total_correct': int((high&(y == 1)).sum())})
            masks = [('predicted_class', label, r['predicted_labels'] == i) for i, label in enumerate(CLASS_NAMES)]
            if view == 'augmented':
                seed = {'validation': 20261115, 'cifar10_1': 20261116, 'cifar10_2': 20261117}[prefix]
                kinds = np.array([make_augmentation_plan(int(idx), seed)['kind'] for idx in r['original_image_id']])
                masks += [('corruption', kind, kinds == kind) for kind in ('gaussian_noise', 'gaussian_blur', 'brightness')]
            for kind, label, mask in masks:
                accepted_group = mask&accepted
                count = int(accepted_group.sum())
                slices.append({'condition': name, 'slice_kind': kind, 'slice': label, 'samples': int(mask.sum()),
                    'errors': int(errors[mask].sum()), 'accepted': count, 'accepted_errors': int(errors[accepted_group].sum()),
                    'coverage': count/int(mask.sum()) if mask.any() else None,
                    'accepted_risk': float(errors[accepted_group].mean()) if count else None,
                    'error_auroc': simple_auc(y[mask], s['C-LR'][mask])})
            contributions = bundle['scaler'].transform(x)[:, cols]*coef
            for group, mask in [('accepted_errors', accepted&(y == 0)), ('accepted_high_msp_errors', accepted&high&(y == 0)),
                                ('accepted_correct', accepted&(y == 1))]:
                for j, column in enumerate(cols):
                    contribution_rows.append({'condition': name, 'group': group, 'feature': FEATURE_NAMES[column],
                        'samples': int(mask.sum()), 'mean_standardized_logodds_contribution': float(contributions[mask, j].mean()),
                        'raw_median': float(np.median(x[mask, column]))})
            if prefix == 'validation':
                blended = (rankdata(s['C-LR'])+rankdata(s['ConfidNet-Head']))/(2*n)
                val_blends[name] = {m: score_metrics(y, score) for m, score in
                                   [('RM-C', s['C-LR']), ('ConfidNet', s['ConfidNet-Head']), ('FixedRankMean', blended)]}
                counts = read_arrays(EVALUATION/'validation-bootstrap-counts.npz')['counts']
                draw = np.empty((len(counts), 3))
                for start in range(0, len(counts), 100):
                    c = counts[start:start+100]
                    draw[start:start+len(c)] = weighted_metrics(y, blended, c)-weighted_metrics(y, s['C-LR'], c)
                val_blends[name]['rank_mean_minus_rm_ci'] = {key: interval(draw[:, j]) for j, key in enumerate(METRICS)}
                verify_point_metrics(y, {'FixedRankMean': blended})
                for repeat in (0, 77, len(counts)-1):
                    idx = np.repeat(np.arange(n), counts[repeat])
                    explicit = independent_metrics(y[idx], blended[idx])[0]-independent_metrics(y[idx], s['C-LR'][idx])[0]
                    np.testing.assert_allclose(draw[repeat], explicit, rtol=0, atol=1e-13)
                np.savez_compressed(output/(name+'-rank-mean.npz'), original_image_id=r['original_image_id'],
                                    scores=blended, delta_draws=draw)
                for group, mask in [('RM_miss_ConfidNet_catch', accepted&~head_accepted&(y == 0)),
                                    ('ConfidNet_miss_RM_catch', ~accepted&head_accepted&(y == 0)),
                                    ('both_miss_high_msp', accepted&head_accepted&high&(y == 0))]:
                    for idx in np.flatnonzero(mask):
                        examples.append({'condition': name, 'group': group, 'original_image_id': int(r['original_image_id'][idx]),
                            'target': CLASS_NAMES[int(r['targets'][idx])], 'prediction': CLASS_NAMES[int(r['predicted_labels'][idx])],
                            'msp': float(x[idx, 0]), 'prototype_margin': float(x[idx, 3]), 'mean_js': float(x[idx, 7]),
                            'rm_error_score': float(s['C-LR'][idx]), 'confidnet_error_score': float(s['ConfidNet-Head'][idx])})
            all_records[name] = r
            trajectory.add('existing_condition_described', condition=name)
    for filename, rows in [('headroom.csv', totals), ('complementarity.csv', overlap), ('high-confidence.csv', high_rows),
                           ('slices.csv', slices), ('contributions.csv', contribution_rows), ('development-error-cases.csv', examples)]:
        write_csv(output/filename, rows)
    write_json(output/'development-rank-blend.json', val_blends)
    # Pair transitions distinguish errors caused by perturbation from persistent errors.
    transitions = {}
    for prefix in ('validation', 'cifar10_1', 'cifar10_2'):
        clean, aug = all_records[prefix+'_clean'], all_records[prefix+'_augmented']
        np.testing.assert_array_equal(clean['original_image_id'], aug['original_image_id'])
        a, b = clean['correct'], aug['correct']
        transitions[prefix] = {'new_errors': int(((a == 1)&(b == 0)).sum()),
            'recovered_errors': int(((a == 0)&(b == 1)).sum()), 'persistent_errors': int(((a == 0)&(b == 0)).sum())}
    write_json(output/'error-transitions.json', transitions)
    return totals, overlap, curves, val_blends


def feature_probes(output, trajectory, paths):
    clean = checked_records('reliability_train', paths)
    augmented = checked_records('reliability_augmented', paths)
    for key in ('original_image_id', 'targets'):
        np.testing.assert_array_equal(clean[key], augmented[key])
    folds = grouped_folds(clean, 5, 20261117)  # Same partition as the fourth-round LR control.
    fold_index = np.full(len(clean['correct']), -1)
    oof = {domain: {family: np.full(len(clean['correct']), np.nan) for family in PROBES} for domain in ('clean', 'augmented')}
    models, selections = {}, []
    points = np.empty((2, 5, len(PROBES), 3))
    for fold, (train, held) in enumerate(folds):
        fold_index[held] = fold
        assert not set(clean['original_image_id'][train])&set(clean['original_image_id'][held])
        selections.append({'fold': fold, 'train_ids': clean['original_image_id'][train].tolist(),
                           'held_ids': clean['original_image_id'][held].tolist()})
        for j, family in enumerate(PROBES):
            fitted = fit_probe(take(clean, train), family)
            models[f'{fold}/{family}'] = fitted
            for d, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
                score = predict_probe(fitted, take(records, held))
                oof[domain][family][held] = score
                metrics = score_metrics(records['correct'][held], score)
                points[d, fold, j] = [metrics[k] for k in METRICS]
                expected, _ = independent_metrics(records['correct'][held], score)
                np.testing.assert_allclose(points[d, fold, j], expected, rtol=0, atol=1e-14)
        trajectory.add('probe_fold_completed', fold=fold)
    assert np.all(fold_index >= 0)
    counts = stratified_counts(clean['targets']+10*fold_index, REPEATS, SEED)
    np.testing.assert_array_equal(counts, replay_counts(clean['targets']+10*fold_index, REPEATS, SEED))
    draws = np.zeros((REPEATS, 2, len(PROBES), 3))
    for fold, (_, held) in enumerate(folds):
        for d, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
            for j, family in enumerate(PROBES):
                for start in range(0, REPEATS, 100):
                    draws[start:start+100, d, j] += weighted_metrics(records['correct'][held], oof[domain][family][held], counts[start:start+100, held])/5
    for repeat in (0, 77, REPEATS-1):
        explicit = np.zeros_like(draws[repeat])
        for _, held in folds:
            idx = np.repeat(held, counts[repeat, held])
            for d, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
                for j, family in enumerate(PROBES):
                    explicit[d, j] += independent_metrics(records['correct'][idx], oof[domain][family][idx])[0]/5
        np.testing.assert_allclose(explicit, draws[repeat], rtol=0, atol=1e-13)
    result = {'method_order': PROBES, 'fold_points': points.tolist(), 'domain_order': ['clean', 'augmented'],
              'metric_order': METRICS, 'mean_metrics': points.mean(1).tolist(), 'comparisons': {}}
    for j, family in enumerate(PROBES[1:], 1):
        item = {}
        for d, domain in enumerate(('clean', 'augmented')):
            item[domain] = {key: {'delta': float(points[d, :, j, k].mean()-points[d, :, 0, k].mean()),
                **interval(draws[:, d, j, k]-draws[:, d, 0, k])} for k, key in enumerate(METRICS)}
        item['macro_risk90'] = {'delta': float((points[:, :, j, 2]-points[:, :, 0, 2]).mean()),
            **interval((draws[:, :, j, 2]-draws[:, :, 0, 2]).mean(1)),
            'folds_improved': int(((points[:, :, j, 2]-points[:, :, 0, 2]).mean(0) < 0).sum())}
        result['comparisons'][family+' minus RM-C'] = item
    np.savez_compressed(output/'probe-oof.npz', original_image_id=clean['original_image_id'], fold_index=fold_index,
                        **{domain+'/'+name: score for domain, items in oof.items() for name, score in items.items()})
    np.savez_compressed(output/'probe-bootstrap.npz', counts=counts, draws=draws, points=points)
    write_json(output/'probe-folds.json', selections)
    write_json(output/'probe-cv.json', result)
    joblib.dump(models, output/'probe-outer-models.joblib')
    reloaded = joblib.load(output/'probe-outer-models.joblib')
    for fold, (_, held) in enumerate(folds):
        for domain, records in (('clean', clean), ('augmented', augmented)):
            for family in PROBES:
                np.testing.assert_array_equal(predict_probe(reloaded[f'{fold}/{family}'], take(records, held)), oof[domain][family][held])
    # All families are reported; no choosing a winner or evaluating them on external data.
    full_models = {family: fit_probe(clean, family) for family in PROBES}
    joblib.dump(full_models, output/'probe-full-models.joblib')
    validation = {}
    for name in ('validation_clean', 'validation_augmented'):
        records = checked_records(name, paths)
        scores = {family: predict_probe(full_models[family], records) for family in PROBES}
        baseline = read_arrays(EVALUATION/name/'scores.npz')
        original = baseline['error_scores'][:, baseline['methods'].tolist().index('C-LR')]
        np.testing.assert_allclose(scores['RM-C'], original, rtol=0, atol=1e-12)
        validation[name] = {family: score_metrics(records['correct'], score) for family, score in scores.items()}
        counts_val = read_arrays(EVALUATION/'validation-bootstrap-counts.npz')['counts']
        delta_draws = np.empty((len(counts_val), 2, 3))
        for j, family in enumerate(PROBES[1:]):
            for start in range(0, len(counts_val), 100):
                c = counts_val[start:start+100]
                delta_draws[start:start+len(c), j] = weighted_metrics(records['correct'], scores[family], c)-weighted_metrics(records['correct'], scores['RM-C'], c)
            validation[name][family]['delta_ci'] = {key: interval(delta_draws[:, j, k]) for k, key in enumerate(METRICS)}
            for repeat in (0, 77, len(counts_val)-1):
                idx = np.repeat(np.arange(len(records['correct'])), counts_val[repeat])
                explicit = independent_metrics(records['correct'][idx], scores[family][idx])[0]-independent_metrics(records['correct'][idx], scores['RM-C'][idx])[0]
                np.testing.assert_allclose(delta_draws[repeat, j], explicit, rtol=0, atol=1e-13)
        verify_point_metrics(records['correct'], scores)
        np.savez_compressed(output/(name+'-probes.npz'), scores=np.column_stack(list(scores.values())),
                            methods=np.array(PROBES), original_image_id=records['original_image_id'], delta_draws=delta_draws)
    write_json(output/'probe-validation.json', validation)
    return result, validation


def figures(output, totals, overlap, curves):
    labels = ['Val clean', 'Val perturbed', 'C10.1 clean', 'C10.1 perturbed', 'C10.2 clean', 'C10.2 perturbed']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout='constrained')
    x = np.arange(len(totals))
    floor = np.array([r['oracle_risk90']*100 for r in totals])
    actual = np.array([r['rm_risk90']*100 for r in totals])
    axes[0].bar(x, floor, color='#8192a5', label='Unavoidable at 90%, fixed classifier')
    axes[0].bar(x, actual-floor, bottom=floor, color='#de8c3c', label='Gap to perfect error ranking')
    axes[0].set_xticks(x, labels, rotation=30, ha='right')
    axes[0].set_ylabel('Accepted risk (%)')
    axes[0].set_title('Current RM risk and label-informed lower bound')
    axes[0].legend(fontsize=8)
    for method, color in [('MSP', '#8192a5'), ('RM-C', '#168497'), ('ConfidNet', '#b4516a'), ('oracle', '#111111')]:
        y = curves['cifar10_2_augmented'][method]
        axes[1].plot(np.arange(1, len(y)+1)/len(y), y*100, label=method, color=color)
    axes[1].set(xlim=(.5, 1), ylim=(0, 32), xlabel='Coverage', ylabel='Accepted risk (%)', title='CIFAR-10.2 perturbed: coverage trade-off')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    fig.savefig(output/'rm-headroom.png', dpi=170)
    fig.savefig(output/'rm-headroom.svg')
    plt.close(fig)


def main():
    output = ROOT/'outputs'/f'rm-improvement-diagnosis-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    trajectory.add('started')
    try:
        verify_dependencies(include_posthoc=True)
        verify_run(EVALUATION)
        paths = cache_paths()
        inputs = [EVALUATION/'summary.json', EVALUATION/'manifest.json', RUNS['round2']/'models.joblib',
                  paths['reliability_train'], paths['reliability_augmented']]
        inputs += [RUNS['round2']/name/'stability.npz' for name in ('reliability_train', 'validation_clean', 'validation_augmented')]
        inputs += [RUNS['round2']/name/'features.npz' for name in ('reliability_train', 'validation_clean', 'validation_augmented')]
        inputs += [paths[name] for name in ('validation_clean', 'validation_augmented')]
        config = {'kind': 'rm-improvement-development-diagnosis-v1', 'created_at': datetime.now().astimezone().isoformat(),
            'bootstrap_repeats': REPEATS, 'seed': SEED, 'cv_split_seed': 20261117,
            'probe_families': PROBES, 'fit': FIT_SETTINGS, 'probe_training': 'clean reliability train only; five original-group folds',
            'probe_selection': 'No hyperparameter search or winner selection. All fixed families reported.',
            'probe_external_evaluation': False, 'external_description': 'Previously used frozen predictions only.',
            'log_scales': 'q75(abs(drop)), q75(JS), each computed on clean training fold, floor 1e-12',
            'rank_blend': 'Equal mean of score ranks, validation only; no tuned weight or fitted stacking.',
            'source_sha256': hashes([Path(__file__), ROOT/'scripts/audit_geometry_round1.py', ROOT/'scripts/run_confidence_heads.py',
                ROOT/'scripts/run_reliability_round3.py', *sorted((ROOT/'src').glob('*.py'))]),
            'input_sha256': hashes(inputs)}
        write_json(output/'config.json', config)
        with threadpool_limits(limits=4):
            clean = checked_records('reliability_train', paths)
            totals, overlap, curves, blends = describe(output, clean, trajectory)
            cv, validation = feature_probes(output, trajectory, paths)
            figures(output, totals, overlap, curves)
        for key in ('source_sha256', 'input_sha256'): verify_hashes(config[key])
        verify_run(EVALUATION)
        finalize(output, {'headroom': totals, 'complementarity': overlap, 'probe_cv': cv,
            'probe_validation': validation, 'validation_rank_blend': blends,
            'checks': {'same_prediction_and_id_alignment': True, 'original_rm_scores_reproduced': True,
                'independent_point_metrics': True, 'original_group_folds_disjoint': True,
                'all_outer_model_predictions_reload_identical': True, 'bootstrap_counts_reproduced': True,
                'explicit_resamples_verified': 3, 'probe_external_data_used': False}}, trajectory)
        print(json.dumps({'output': str(output), 'headroom': totals, 'complementarity': overlap,
                          'cv_means': cv['mean_metrics'], 'cv_comparisons': cv['comparisons'],
                          'probe_validation': validation, 'rank_blend': blends}), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
