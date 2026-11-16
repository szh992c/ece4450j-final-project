"""Read-only round-eight replay and extended metrics; write to a new run only."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.audit_early_exit_round8 import (
    audit_calibration, audit_latency_draws, audit_quality, audit_worker, point_mask,
)
from scripts.run_early_exit_round8 import DEVELOPMENT, ROOT, arrays, read_json
from src.baselines import risk_coverage_curve
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_protocol import load_protocol, verify_assets
from src.reliability_features import make_reliability_features
from src.reliability_model import predict_reliability


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def acceptance_metrics(wrong, accepted):
    wrong, accepted = np.asarray(wrong, bool), np.asarray(accepted, bool)
    if wrong.shape != accepted.shape or wrong.ndim != 1 or not len(wrong):
        raise ValueError('Expected aligned nonempty error and acceptance masks.')
    tp = int((wrong & ~accepted).sum())
    fp = int((~wrong & ~accepted).sum())
    fn = int((wrong & accepted).sum())
    tn = int((~wrong & accepted).sum())
    return {'accepted': tn + fn, 'accepted_errors': fn, 'rejected_errors': tp,
            'rejected_correct': fp, 'accepted_correct': tn,
            'coverage': float(accepted.mean()), 'risk': ratio(fn, tn + fn),
            'leaked_errors_per_1000': 1000 * fn / len(wrong),
            'takeovers_per_1000': 1000 * (tp + fp) / len(wrong),
            'error_detection_precision': ratio(tp, tp + fp),
            'error_detection_recall': ratio(tp, tp + fn),
            'error_detection_f1': ratio(2 * tp, 2 * tp + fp + fn),
            'rejected_correct_fraction': ratio(fp, tp + fp),
            'correct_rejection_rate': ratio(fp, tn + fp)}


def calibration(probability, correct, bins=15):
    probability, correct = np.asarray(probability), np.asarray(correct)
    bucket = np.minimum((probability * bins).astype(int), bins - 1)
    counts = np.bincount(bucket, minlength=bins)
    confidence_sum = np.bincount(bucket, weights=probability, minlength=bins)
    correct_sum = np.bincount(bucket, weights=correct, minlength=bins)
    return {'ece_15_equal_width': float(np.abs(confidence_sum - correct_sum).sum() / len(correct)),
            'binary_brier': float(np.mean((probability - correct) ** 2)),
            'mean_confidence': float(probability.mean()), 'accuracy': float(correct.mean()),
            'bucket_counts': counts.tolist()}


def reachable_curve(record):
    """Protect every early answer; only survivors may be ranked or rejected."""
    early, ids, score = record['early'], record['ids'], record['final_score']
    wrong = record['prediction'] != record['targets']
    survivors = np.flatnonzero(~early)
    order = survivors[np.lexsort((ids[survivors], score[survivors]))]
    e = int(early.sum())
    count = np.arange(e, len(ids) + 1)
    _, survivor_risk = risk_coverage_curve(~wrong[order], score[order]) if len(order) else ([], np.array([]))
    expected_errors = survivor_risk * np.arange(1, len(order) + 1)
    mistakes = np.r_[int(wrong[early].sum()), int(wrong[early].sum()) + expected_errors]
    valid = count > 0
    return count[valid] / len(ids), mistakes[valid] / count[valid]


def ranking_metrics(record):
    survivors = ~record['early']
    wrong = record['prediction'][survivors] != record['targets'][survivors]
    score = record['final_score'][survivors]
    if not np.isfinite(score).all():
        raise ValueError('Only early records may lack a final error score.')
    both = len(np.unique(wrong)) == 2
    return {'scope': 'survivors_only' if record['early'].any() else 'all_samples',
            'samples': len(wrong), 'error_prevalence': ratio(int(wrong.sum()), len(wrong)),
            'error_auroc': float(roc_auc_score(wrong, score)) if both else None,
            'error_average_precision': float(average_precision_score(wrong, score)) if both else None}


def quality_metrics(record, common_lower):
    wrong = record['prediction'] != record['targets']
    p = softmax(record['logits'].astype(np.float64), axis=1)
    quality = {'samples': len(wrong), 'errors': int(wrong.sum()), 'accuracy': float((~wrong).mean()),
               'early_count': int(record['early'].sum()), 'early_rate': float(record['early'].mean()),
               'fixed_threshold': acceptance_metrics(wrong, record['accepted']),
               'ranking': ranking_metrics(record),
               'classifier_calibration': calibration(p.max(1), ~wrong)}
    quality['classifier_calibration']['multiclass_brier_sum'] = float(
        np.mean(np.sum(p * p, axis=1) - 2 * p[np.arange(len(p)), record['targets']] + 1))
    mask = point_mask(record)
    quality['at_90'] = acceptance_metrics(wrong, mask) if mask is not None else None
    coverage, risk = reachable_curve(record)
    quality['risk_curve'] = {'minimum_reachable_coverage': float(coverage[0]),
                            'common_lower_coverage': common_lower,
                            'tie_policy': 'uniform expected ordering within survivor score ties; early answers protected',
                            'common_area': float(risk[coverage > common_lower + 1e-12].sum() / len(wrong)),
                            'full_aurc': float(risk.sum() / len(wrong)) if not record['early'].any() else None}
    quality['per_class'] = {}
    for c in np.unique(record['targets']):
        rows = record['targets'] == c
        quality['per_class'][str(c)] = {
            'samples': int(rows.sum()), 'accuracy': float((~wrong[rows]).mean()),
            'early_rate': float(record['early'][rows].mean()),
            'fixed_threshold': acceptance_metrics(wrong[rows], record['accepted'][rows]),
            'at_global_90': acceptance_metrics(wrong[rows], mask[rows]) if mask is not None else None}
    return quality, (coverage, risk)


def route_metrics(record, diagnostic, seed):
    z = diagnostic[f'layer3-seed{seed}']
    head_wrong = z.argmax(1) != diagnostic['targets']
    final_wrong = diagnostic['final_logits'].argmax(1) != diagnostic['targets']
    early = record['early']
    np.testing.assert_array_equal(early, softmax(z.astype(np.float64), axis=1).max(1) >= .975)
    np.testing.assert_array_equal(record['prediction'][early], z[early].argmax(1))
    np.testing.assert_array_equal(record['prediction'][~early], diagnostic['final_logits'][~early].argmax(1))
    result = {'early_samples': int(early.sum()), 'early_errors': int((early & head_wrong).sum()),
              'early_wrong_final_correct': int((early & head_wrong & ~final_wrong).sum()),
              'early_correct_final_wrong': int((early & ~head_wrong & final_wrong).sum()),
              'early_both_wrong': int((early & head_wrong & final_wrong).sum()),
              'early_both_correct': int((early & ~head_wrong & ~final_wrong).sum()),
              'survivor_samples': int((~early).sum()),
              'survivor_final_errors': int((~early & final_wrong).sum())}
    p = softmax(z.astype(np.float64), axis=1).max(1)
    result['early_calibration'] = calibration(p[early], ~head_wrong[early]) if early.any() else None
    # Here a low-confidence gate is treated as a flag for an incorrect head prediction,
    # not as a flag for a final-backbone error or as an immediate reject decision.
    result['gate_as_head_error_detector'] = acceptance_metrics(head_wrong, early)
    return result


def timing_metrics(source, dataset):
    folder = source / 'timing' / f'{dataset}-seed42-aggregate'
    raw, boot = arrays(folder / 'paired-timing.npz'), arrays(folder / 'bootstrap.npz')
    result = {}
    rows = []
    for start in (0, 5):
        worker = source / 'timing' / f'{dataset}-seed42-blocks{start}-{start+4}'
        with (worker / 'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
            rows.extend(csv.DictReader(handle))
    for i, name in enumerate(raw['methods']):
        values = raw['values'][i]
        result[name] = {'mean_ms': float(values.mean()),
                        'mean_ms_ci95': np.quantile(boot['means'][:, i], [.025, .975]).tolist(),
                        **{f'p{int(q*100)}_ms': float(np.quantile(values, q)) for q in (.5, .95, .99)},
                        'p95_ms_ci95': np.quantile(boot['p95'][:, i], [.025, .975]).tolist(),
                        'serial_images_per_second': float(1000 / values.mean()), 'per_view': {}}
        for v, view in enumerate(('clean', 'augmented')):
            x = values[:, v]
            result[name]['per_view'][view] = {'mean_ms': float(x.mean()),
                'p50_ms': float(np.median(x)), 'p95_ms': float(np.quantile(x, .95)),
                'p99_ms': float(np.quantile(x, .99))}
        selected = [r for r in rows if r['method'] == name]
        for batch in (1, 128):
            cases = [r for r in selected if int(r['batch']) == batch]
            times = np.array([float(r['milliseconds']) for r in cases])
            memory = np.array([float(r['peak_allocated_mib']) for r in cases])
            result[name][f'batch{batch}'] = {'samples': len(times), 'mean_ms': float(times.mean()),
                'images_per_second': float(batch * 1000 / times.mean()),
                'peak_total_allocated_mib': float(memory.max())}
            if batch == 1:
                np.testing.assert_allclose(times.mean(), values.mean(), atol=1e-12, rtol=0)
        if name.startswith('E-'):
            j = list(raw['methods']).index('F-A' if name == 'E-A' else 'F-Margin')
            early = raw['early'][i].astype(bool)
            saving = raw['values'][j] - values
            early_saving = float(saving[early].mean())
            survivor_overhead = float(-saving[~early].mean())
            e = float(early.mean())
            net = e * early_saving - (1-e) * survivor_overhead
            np.testing.assert_allclose(net, saving.mean(), atol=1e-12, rtol=0)
            result[name]['paired_cost_decomposition'] = {
                'exit_rate': e, 'early_request_mean_saving_ms': early_saving,
                'survivor_request_mean_overhead_ms': survivor_overhead, 'net_saving_ms': net,
                'empirical_break_even_exit_rate': ratio(survivor_overhead, early_saving + survivor_overhead),
                'p95_tail_survivor_fraction': float((~early)[values >= np.quantile(values, .95)].mean()),
                'per_view': {}}
            for v, view in enumerate(('clean', 'augmented')):
                mask, delta = early[:, v], saving[:, v]
                result[name]['paired_cost_decomposition']['per_view'][view] = {
                    'exit_rate': float(mask.mean()), 'early_saving_ms': float(delta[mask].mean()),
                    'survivor_overhead_ms': float(-delta[~mask].mean()), 'net_saving_ms': float(delta.mean())}
    return result


def demo_record(record, diagnostic, bundle, cutoff):
    np.testing.assert_array_equal(record['logits'], diagnostic['final_logits'])
    features = make_reliability_features(diagnostic['final_logits'], diagnostic['pooled'])
    probability = predict_reliability(bundle, features)['RM-Clean']
    model = bundle['models']['RM-Clean']
    standardized = (features - bundle['scaler'].mean_) / bundle['scaler'].scale_
    linear = standardized[:, bundle['feature_indices']['RM-Clean']] @ model.coef_[0] + model.intercept_[0]
    from scipy.special import expit
    np.testing.assert_allclose(probability, expit(linear), atol=1e-14, rtol=0)
    return {**record, 'final_score': 1-probability, 'accepted': 1-probability <= cutoff}


def run(source, output, full_replay):
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Use a new output directory outside the frozen source run.')
    verify_run(source)
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    sources = {str(source / 'manifest.json'): file_sha256(source / 'manifest.json'),
               str(source / 'summary.json'): file_sha256(source / 'summary.json')}
    input_count = 0
    for group in (read_json(source / 'input-sources.json'),
                  read_json(source / 'frozen-implementation.json')['frozen_input_sha256']):
        for name, expected in group.items():
            path = Path(name)
            candidates = [path]
            if path.is_relative_to(ROOT):
                candidates += [source / prefix / path.relative_to(ROOT) for prefix in ('source', 'frozen/source')]
            assert any(p.is_file() and file_sha256(p) == expected for p in candidates), name
            input_count += 1
    protocol_path = ROOT / 'outputs/final-protocol-v1.json'
    protocol = load_protocol(protocol_path)
    verify_assets(protocol)
    bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
    sources[str(protocol_path)] = file_sha256(protocol_path)
    sources.update(protocol['input_sha256'])
    for name in ('scripts/confirm_early_exit_metrics.py', 'scripts/audit_early_exit_round8.py',
                 'src/early_exit_runtime.py', 'src/early_exit.py', 'src/reliability_features.py',
                 'src/reliability_model.py'):
        path = ROOT / name
        sources[str(path)] = file_sha256(path)
        snapshot = output / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    write_json(output / 'input-sources.json', sources)
    partitions = arrays(DEVELOPMENT / 'split-ids.npz')
    quality, curves = {}, {}
    for condition in ('fit', 'policy', 'check', 'historical-confirmation'):
        quality[condition] = {}
        for view in ('clean', 'augmented'):
            diagnostic = arrays(source / 'quality' / (
                f'historical-{view}-diagnostic.npz' if condition == 'historical-confirmation'
                else f'reliability-{view}-diagnostic.npz'))
            if condition != 'historical-confirmation':
                rows = np.flatnonzero(np.isin(diagnostic['ids'], partitions[condition]))
                diagnostic = {k: v[rows] for k, v in diagnostic.items()}
            records = {p.name: arrays(p / f'{view}.npz') for p in (source / 'quality' / condition).iterdir()
                       if p.is_dir() and (p / f'{view}.npz').is_file()}
            records['RM-Clean'] = demo_record(records['F-A'], diagnostic, bundle,
                                            protocol['thresholds']['RM-Clean']['error_score_max'])
            rm_output = output / 'rm-clean' / condition
            rm_output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rm_output / f'{view}.npz', **records['RM-Clean'])
            common = max(max(float(r['early'].mean()), 1/len(r['ids'])) for r in records.values())
            quality[condition][view] = {}
            for name, record in records.items():
                np.testing.assert_array_equal(record['ids'], diagnostic['ids'])
                np.testing.assert_array_equal(record['targets'], diagnostic['targets'])
                np.testing.assert_array_equal(record['prediction'], record['logits'].argmax(1))
                assert np.isnan(record['final_score'][record['early']]).all()
                assert not (record['early'] & ~record['accepted']).any()
                metrics, curve = quality_metrics(record, common)
                if name.startswith('E-'):
                    seed = name.split('seed')[1]
                    metrics['route'] = route_metrics(record, diagnostic, seed)
                if name in ('F-A', 'RM-Clean') or name.startswith('E-A'):
                    survivors = ~record['early']
                    metrics['correctness_score_calibration'] = calibration(
                        1-record['final_score'][survivors],
                        record['prediction'][survivors] == record['targets'][survivors])
                quality[condition][view][name] = metrics
                curves[f'{condition}/{view}/{name}'] = np.column_stack(curve)
        trajectory.add('quality_extended', condition=condition)
    write_json(output / 'quality-metrics.json', quality)
    np.savez_compressed(output / 'reachable-risk-curves.npz', **curves)
    timing = {dataset: timing_metrics(source, dataset) for dataset in ('dev', 'historical')}
    write_json(output / 'timing-metrics.json', timing)
    replay = {'frozen_manifest_verified': True, 'source_checks': input_count,
              'demo_protocol_and_assets_verified': True, 'new_independent_confirmation': False,
              'raw_timing_records': {}, 'calibration': audit_calibration(source),
              'quality_full_bootstrap_replay': {}, 'latency_full_bootstrap_replay': {}}
    for folder in sorted((source / 'timing').iterdir()):
        if folder.name.endswith('aggregate'):
            if full_replay:
                replay['latency_full_bootstrap_replay'][folder.name] = audit_latency_draws(folder)
        else:
            replay['raw_timing_records'][folder.name] = audit_worker(folder)
    if full_replay:
        for condition in quality:
            replay['quality_full_bootstrap_replay'][condition] = audit_quality(source / 'quality' / condition)
    verify_run(source)
    write_json(output / 'verification.json', replay)
    finalize(output, {'phase': 'round8-metric-confirmation', 'status': 'complete',
                      'source': str(source), 'full_replay': full_replay,
                      'new_inference': False, 'new_training': False,
                      'new_independent_confirmation': False, 'demo_changed': False}, trajectory)
    verify_run(output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT / 'outputs/early-exit-round8-20261116-111742-084042')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--full-replay', action='store_true')
    args = parser.parse_args()
    output = args.output or ROOT / 'outputs' / ('early-exit-metric-confirmation-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    with threadpool_limits(limits=1):
        run(args.source.resolve(), output.resolve(), args.full_replay)
