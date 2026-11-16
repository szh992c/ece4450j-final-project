"""Independent formulas for the supplemental metrics and paired RM comparisons."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from scripts.audit_early_exit_round7 import independent_risk
from scripts.audit_early_exit_round8 import point_mask
from scripts.run_early_exit_round8 import ROOT, arrays, read_json
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_protocol import load_protocol


def independent_ranking(wrong, scores):
    # Rank-sum ROC with exact tie averaging; AP integrates at score tie groups.
    order = np.argsort(scores, kind='stable')
    y, z = wrong[order], scores[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(z))]
    ends = np.r_[starts[1:], len(z)]
    ranks = np.empty(len(z), float)
    for a, b in zip(starts, ends):
        ranks[a:b] = (a + 1 + b) / 2
    positive, negative = int(y.sum()), int((~y).sum())
    if not positive or not negative:
        return None, None
    auc = (ranks[y].sum() - positive * (positive + 1) / 2) / (positive * negative)
    cumulative = np.r_[0, np.cumsum(y)]
    ap = sum((cumulative[b] - cumulative[a]) / positive *
             (positive - cumulative[a]) / (len(z) - a) for a, b in zip(starts, ends))
    return auc, ap


def verify_record(record, metrics, common_lower):
    wrong = record['prediction'] != record['targets']
    n = len(wrong)
    survivors = np.flatnonzero(~record['early'])
    order = sorted(survivors, key=lambda i: (record['final_score'][i], record['ids'][i]))
    protected = list(np.flatnonzero(record['early']))
    masks = {'fixed_threshold': record['accepted']}
    if len(protected) <= .9 * n:
        mask = np.zeros(n, bool)
        mask[protected + order[:int(np.ceil(.9 * n))-len(protected)]] = True
        masks['at_90'] = mask
    else:
        assert metrics['at_90'] is None
    for key, accepted in masks.items():
        expected = metrics[key]
        wrong_kept = sum(bool(wrong[i]) for i in np.flatnonzero(accepted))
        wrong_rejected = int(wrong.sum()) - wrong_kept
        correct_rejected = int((~accepted).sum()) - wrong_rejected
        assert expected['accepted'] == int(accepted.sum())
        assert expected['accepted_errors'] == wrong_kept
        assert expected['rejected_errors'] == wrong_rejected
        assert expected['rejected_correct'] == correct_rejected
        denominators = {'risk': (wrong_kept, int(accepted.sum())),
            'error_detection_precision': (wrong_rejected, int((~accepted).sum())),
            'error_detection_recall': (wrong_rejected, int(wrong.sum())),
            'error_detection_f1': (2*wrong_rejected, 2*wrong_rejected + correct_rejected + wrong_kept)}
        for k, (a, b) in denominators.items():
            if b:
                np.testing.assert_allclose(expected[k], a/b, atol=1e-14, rtol=0)
            else:
                assert expected[k] is None
    auc, ap = independent_ranking(wrong[survivors], record['final_score'][survivors])
    if auc is not None:
        np.testing.assert_allclose([auc, ap], [metrics['ranking']['error_auroc'],
                                             metrics['ranking']['error_average_precision']], atol=1e-14, rtol=0)
    z = record['logits'].astype(float)
    logp = z - logsumexp(z, axis=1, keepdims=True)
    p = np.exp(logp)
    confidence = p.max(1)
    ece = 0
    for b in range(15):
        rows = (confidence >= b/15) & ((confidence < (b+1)/15) if b < 14 else confidence <= 1)
        if rows.any():
            ece += rows.sum()/n * abs(confidence[rows].mean() - (~wrong[rows]).mean())
    one_hot = np.eye(10)[record['targets']]
    brier = np.mean(np.sum((p-one_hot)**2, axis=1))
    np.testing.assert_allclose([ece, brier], [metrics['classifier_calibration']['ece_15_equal_width'],
        metrics['classifier_calibration']['multiclass_brier_sum']], atol=1e-12, rtol=0)
    accumulated = int(wrong[protected].sum())
    expected_risks = []
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and record['final_score'][order[end]] == record['final_score'][order[cursor]]:
            end += 1
        group_errors = int(wrong[order[cursor:end]].sum())
        for offset in range(1, end-cursor+1):
            count = len(protected) + cursor + offset
            expected_error_count = accumulated + offset * group_errors / (end-cursor)
            expected_risks.append((count/n, expected_error_count/count))
        accumulated += group_errors
        cursor = end
    risk_sum = sum(r/n for coverage, r in expected_risks if coverage > common_lower + 1e-12)
    np.testing.assert_allclose(risk_sum, metrics['risk_curve']['common_area'], atol=1e-12, rtol=0)
    if not protected:
        np.testing.assert_allclose(sum(r for _, r in expected_risks)/n,
                                   metrics['risk_curve']['full_aurc'], atol=1e-12, rtol=0)


def interval_with_count(values):
    values = np.asarray(values)
    valid = np.isfinite(values)
    return {'ci95': np.quantile(values[valid], [.025, .975]).tolist() if valid.any() else None,
            'valid_draws': int(valid.sum()), 'undefined_draws': int((~valid).sum())}


def independent_full_scores(diagnostic, a_bundle, prototypes, rm_bundle):
    z, h = diagnostic['final_logits'].astype(float), diagnostic['pooled'].astype(float)
    shifted = z-z.max(1, keepdims=True)
    logp = shifted-logsumexp(shifted, axis=1, keepdims=True)
    p = np.exp(logp)
    top = np.partition(z, -2, axis=1)[:, -2:]
    margin = top.max(1)-top.min(1)
    base = np.column_stack([p.max(1), -(p*logp).sum(1), margin])
    norm = np.sqrt((h*h).sum(1))
    similarity = (h/norm[:, None]) @ prototypes.T
    predicted = z.argmax(1)
    own = similarity[np.arange(len(z)), predicted].copy()
    similarity[np.arange(len(z)), predicted] = -np.inf
    a_features = np.column_stack([base, own-similarity.max(1)])
    a_columns = a_bundle['columns']['A']
    standardized_a = (a_features-a_bundle['scaler'].mean_[a_columns])/a_bundle['scaler'].scale_[a_columns]
    a_model = a_bundle['models']['A']
    a_score = 1-expit(standardized_a @ a_model.coef_[0] + a_model.intercept_[0])
    rm_features = np.column_stack([base, norm])
    rm_model = rm_bundle['models']['RM-Clean']
    rm_z = (rm_features-rm_bundle['scaler'].mean_)/rm_bundle['scaler'].scale_
    columns = rm_bundle['feature_indices']['RM-Clean']
    rm_score = 1-expit(rm_z[:, columns] @ rm_model.coef_[0] + rm_model.intercept_[0])
    return {'F-A': a_score, 'RM-Clean': rm_score, 'F-MSP': 1-p.max(1), 'F-Margin': -margin}


def paired_bootstrap(records, draws=2000):
    names = ('F-A', 'RM-Clean', 'E-A-seed42')
    n = len(records['F-A'][0]['targets'])
    targets = records['F-A'][0]['targets']
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    rng = np.random.default_rng(20261116)
    risk = np.zeros((draws, len(names), 3))
    fixed = np.zeros((draws, len(names), 2, 5))
    for draw in range(draws):
        counts = np.zeros(n, int)
        for group in groups:
            sampled = rng.choice(group, len(group), replace=True)
            counts += np.bincount(sampled, minlength=n)
        for j, name in enumerate(names):
            for v, record in enumerate(records[name]):
                value = independent_risk(record['prediction'], targets, record['early'], record['final_score'], counts)
                risk[draw, j, v] = np.nan if value is None else value
                wrong = record['prediction'] != targets
                accepted = record['accepted']
                tp = counts[wrong & ~accepted].sum()
                fp = counts[~wrong & ~accepted].sum()
                fn = counts[wrong & accepted].sum()
                def divide(a, b):
                    return a/b if b else np.nan
                fixed[draw, j, v] = [counts[accepted].sum()/n, fn/n,
                                    divide(tp, tp+fp), divide(tp, tp+fn), divide(2*tp, 2*tp+fp+fn)]
            risk[draw, j, 2] = risk[draw, j, :2].mean()
    summary = {'draws': draws, 'seed': 20261116,
               'unit': 'class-stratified original image; paired clean/augmented views and methods',
               'interval_policy': '95% percentile over finite draws; validity counts reported; zero valid draws means null',
               'risk90': {}, 'fixed_threshold_ci95': {}, 'validity': {'risk90': {}, 'fixed_threshold': {}}}
    for j, name in enumerate(names):
        summary['fixed_threshold_ci95'][name] = {}
        summary['validity']['fixed_threshold'][name] = {}
        for v, view in enumerate(('clean', 'augmented')):
            summaries = {k: interval_with_count(fixed[:, j, v, c])
                         for c, k in enumerate(('coverage', 'leaked_error_fraction', 'precision', 'recall', 'f1'))}
            summary['fixed_threshold_ci95'][name][view] = {k: d['ci95'] for k, d in summaries.items()}
            summary['validity']['fixed_threshold'][name][view] = summaries
    for reference in ('F-A', 'RM-Clean'):
        delta = risk[:, 2] - risk[:, names.index(reference)]
        summaries = {k: interval_with_count(delta[:, v]) for v, k in enumerate(('clean', 'augmented', 'M'))}
        key = f'E-A-seed42-minus-{reference}'
        summary['risk90'][key] = {k: d['ci95'] for k, d in summaries.items()}
        summary['validity']['risk90'][key] = summaries
    return summary, {'methods': np.array(names), 'risk90': risk, 'fixed': fixed}


def run(source, confirmation, output):
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(confirmation):
        raise ValueError('Use a fresh independent audit directory.')
    verify_run(source)
    verify_run(confirmation)
    quality = read_json(confirmation / 'quality-metrics.json')
    cutoffs = read_json(source / 'cutoffs.json')
    a_bundle = joblib.load(ROOT / 'outputs/reliability-round2-20261115-135444-151748/models.joblib')
    prototypes = arrays(ROOT / 'outputs/geometry-round1-20261115-123353-109561/prototypes.npz')['prototypes']
    protocol = load_protocol(ROOT / 'outputs/final-protocol-v1.json')
    rm_bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
    checked = 0
    historical = {}
    score_validation = {}
    for condition, views in quality.items():
        for view, methods in views.items():
            diagnostic = arrays(source / 'quality' / (f'historical-{view}-diagnostic.npz'
                if condition == 'historical-confirmation' else f'reliability-{view}-diagnostic.npz'))
            expected_scores = independent_full_scores(diagnostic, a_bundle, prototypes, rm_bundle)
            for name, metrics in methods.items():
                path = (confirmation / 'rm-clean' / condition if name == 'RM-Clean'
                        else source / 'quality' / condition / name) / f'{view}.npz'
                record = arrays(path)
                rows = np.searchsorted(diagnostic['ids'], record['ids'])
                np.testing.assert_array_equal(diagnostic['ids'][rows], record['ids'])
                np.testing.assert_array_equal(diagnostic['targets'][rows], record['targets'])
                survivor = ~record['early']
                score_key = 'F-A' if name.startswith('E-A') else 'F-Margin' if name.startswith('E-Margin') else name
                reconstructed = expected_scores[score_key][rows].copy()
                # The independent pooled diagnostic uses complete batches. The conditional
                # suffix can use a different batch shape; only development E-A records
                # require a bounded tolerance, with every decision checked below.
                tolerance = 1e-6 if name.startswith('E-A') and condition != 'historical-confirmation' else 1e-12
                if name.startswith('E-Margin'):
                    top = np.partition(record['logits'].astype(float), -2, axis=1)[:, -2:]
                    reconstructed = -(top.max(1)-top.min(1))
                np.testing.assert_allclose(record['final_score'][survivor], reconstructed[survivor],
                                           atol=tolerance, rtol=0)
                if name.startswith('E-'):
                    np.testing.assert_allclose(record['logits'][survivor], diagnostic['final_logits'][rows][survivor],
                                               atol=1e-5, rtol=0)
                    np.testing.assert_array_equal(record['prediction'][survivor],
                                                  diagnostic['final_logits'][rows][survivor].argmax(1))
                score_validation[f'{condition}/{view}/{name}'] = {
                    'score_max_absolute_difference': float(np.max(np.abs(record['final_score'][survivor]-reconstructed[survivor]))),
                    'tolerance': tolerance,
                    'pooled_source': 'complete_diagnostic' if score_key in ('F-A', 'RM-Clean') else 'not_used',
                    'logits_max_absolute_difference': float(np.max(np.abs(record['logits'][survivor]-diagnostic['final_logits'][rows][survivor])))}
                if name != 'RM-Clean':
                    base, _, seed = name.partition('-seed')
                    cutoff = cutoffs[f'{base}:{seed}'] if seed else cutoffs[base]
                    np.testing.assert_array_equal(record['accepted'], record['early'] | (record['final_score'] <= cutoff))
                else:
                    np.testing.assert_array_equal(record['accepted'], record['final_score'] <=
                                                  protocol['thresholds']['RM-Clean']['error_score_max'])
                    cutoff = protocol['thresholds']['RM-Clean']['error_score_max']
                np.testing.assert_array_equal(record['accepted'][survivor], reconstructed[survivor] <= cutoff)
                if metrics['at_90'] is not None:
                    alternate = {**record, 'final_score': np.where(record['early'], np.nan, reconstructed)}
                    np.testing.assert_array_equal(point_mask(record), point_mask(alternate))
                score_validation[f'{condition}/{view}/{name}']['fixed_and_at90_decisions_unchanged'] = True
                verify_record(record, metrics, metrics['risk_curve']['common_lower_coverage'])
                if condition == 'historical-confirmation':
                    historical.setdefault(name, []).append(record)
                checked += len(record['ids'])
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    trajectory.add('independent_metrics_verified', records=checked)
    write_json(output / 'score-validation.json', score_validation)
    summary, draws = paired_bootstrap(historical)
    write_json(output / 'paired-bootstrap.json', summary)
    np.savez_compressed(output / 'paired-bootstrap.npz', **draws)
    write_json(output / 'input-sources.json', {str(p): file_sha256(p) for p in
               (source / 'manifest.json', confirmation / 'manifest.json',
                confirmation / 'summary.json', Path(__file__).resolve())})
    (output / 'audit-source.py').write_bytes(Path(__file__).read_bytes())
    verify_run(source)
    verify_run(confirmation)
    finalize(output, {'status': 'complete', 'phase': 'independent-metric-audit',
                      'quality_records_recomputed': checked, 'ranking_formula': 'rank-sum ROC; tie-group AP',
                      'calibration_formula': 'independent bin loops; one-hot Brier',
                      'full_and_historical_score_tolerance': 1e-12,
                      'development_conditional_A_diagnostic_tolerance': 1e-6,
                      'paired_bootstrap_draws': 2000, 'new_independent_confirmation': False}, trajectory)
    verify_run(output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT / 'outputs/early-exit-round8-20261116-111742-084042')
    parser.add_argument('--confirmation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.source.resolve(), args.confirmation.resolve(), args.output.resolve())
