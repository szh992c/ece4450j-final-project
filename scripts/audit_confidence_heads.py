"""Audit frozen head inputs, seed summaries, OOF models, scores and bootstrap."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_geometry_round1 import independent_metrics, replay_counts
from scripts.run_confidence_heads import (
    METRIC_ORDER, RUNS, all_scores, load_records, summarize_cv, verify_dependencies,
)
from scripts.run_reliability_round3 import hashes, read_arrays, verify_hashes
from src.confidence_heads import EPOCHS, FAMILIES, SEEDS, SPLIT_SEED, family_metrics, predict_head, targets_from_logits, train_head
from src.evaluate_baselines import file_sha256
from src.experiment_utils import Trajectory, finalize, verify_run
from src.reliability_model import FIT_SETTINGS
from src.round4_reliability import C_COLUMNS, evaluate_scores


def manual_logits(bundle, features):
    x = ((features.astype(float)-bundle['mean'].numpy())/bundle['scale'].numpy()).astype(np.float32).astype(float)
    state = {k: v.numpy().astype(float) for k, v in bundle['state'].items()}
    y = x @ state['net.0.weight'].T+state['net.0.bias']
    if bundle['family'] != 'Linear-BCE':
        y = np.maximum(y, 0) @ state['net.3.weight'].T+state['net.3.bias']
    return y[:, 0]


def check_selection(search, permitted_ids):
    assert len(search['candidates']) == len(FAMILIES)*len(EPOCHS)
    assert set(search['selected_epochs']) == set(FAMILIES)
    held_ids = []
    for fold in search['folds']:
        assert not set(fold['train_ids'])&set(fold['held_ids'])
        assert set(fold['train_ids'])|set(fold['held_ids']) == set(permitted_ids)
        held_ids.extend(fold['held_ids'])
    assert sorted(held_ids) == sorted(permitted_ids)
    for family in FAMILIES:
        candidates = [row for row in search['candidates'] if row['family'] == family]
        assert len(candidates) == len(EPOCHS) and {row['epoch'] for row in candidates} == set(EPOCHS)
        for candidate in candidates:
            observations = candidate['fold_seed_domain_metrics']
            assert len(observations) == 18
            assert {(r['fold'], r['seed'], r['domain']) for r in observations} == {
                (fold, seed, domain) for fold in range(3) for seed in SEEDS for domain in ('clean', 'augmented')}
            for key in ('risk90', 'aurc', 'auroc'):
                assert float(np.mean([r[key] for r in observations])) == candidate['mean_'+key]
        best = min(candidates, key=lambda r: (r['mean_risk90'], r['mean_aurc'], -r['mean_auroc'], r['epoch']))
        assert search['selected_epochs'][family] == best['epoch']


def check_cv(development, clean, augmented, device):
    oof = read_arrays(development/'oof.npz')
    models = torch.load(development/'outer-heads.pt', map_location='cpu', weights_only=True)
    selections = json.loads((development/'nested-selection.json').read_text(encoding='utf-8'))
    ids = clean['original_image_id']; lookup = {int(idx): row for row, idx in enumerate(ids)}
    covered = []
    for fold in selections:
        train = np.array([lookup[idx] for idx in fold['train_ids']])
        held = np.array([lookup[idx] for idx in fold['held_ids']])
        assert not set(fold['train_ids'])&set(fold['held_ids'])
        assert set(fold['train_ids'])|set(fold['held_ids']) == set(ids.tolist())
        check_selection(fold['search'], fold['train_ids'])
        covered.extend(held.tolist())
        np.testing.assert_array_equal(oof['folds'][held], fold['fold'])
        scaler = StandardScaler().fit(clean['features'][train])
        baseline = LogisticRegression(**FIT_SETTINGS).fit(scaler.transform(clean['features'][train])[:, C_COLUMNS], clean['correct'][train])
        for domain, records in (('clean', clean), ('augmented', augmented)):
            score = 1-baseline.predict_proba(scaler.transform(records['features'][held])[:, C_COLUMNS])[:, 1]
            np.testing.assert_array_equal(score, oof[domain+'/C-LR'][held])
        for family in FAMILIES:
            for seed in SEEDS:
                name = f'{family}-s{seed}'
                bundle = models[f"{fold['fold']}/{name}"]
                assert bundle['epoch'] == fold['search']['selected_epochs'][family]
                assert bundle['seed'] == seed and bundle['family'] == family
                expected_scaler = StandardScaler().fit(clean['pooled_features'][train].astype(float))
                np.testing.assert_allclose(bundle['mean'].numpy(), expected_scaler.mean_, atol=1e-12, rtol=0)
                np.testing.assert_allclose(bundle['scale'].numpy(), expected_scaler.scale_, atol=1e-12, rtol=0)
                assert bundle['train_samples'] == len(train) and bundle['input_dim'] == 512
                for domain, records in (('clean', clean), ('augmented', augmented)):
                    score = -predict_head(bundle, records['pooled_features'][held], device)
                    np.testing.assert_array_equal(score, oof[domain+'/'+name][held])
                    np.testing.assert_allclose(-manual_logits(bundle, records['pooled_features'][held]), score, rtol=1e-5, atol=3e-5)
                if fold['fold'] == 0 and seed == 42:
                    _, tcp = targets_from_logits(clean['logits'][train], clean['targets'][train])
                    repeated = train_head(clean['pooled_features'][train], clean['correct'][train], tcp,
                                          family, seed, (bundle['epoch'],), device)[bundle['epoch']]
                    for key in bundle['state']:
                        torch.testing.assert_close(repeated['state'][key], bundle['state'][key], rtol=0, atol=0)
    np.testing.assert_array_equal(np.sort(covered), np.arange(len(ids)))
    check_selection(json.loads((development/'final-selection.json').read_text(encoding='utf-8')), ids.tolist())
    predictions = {domain: {name.split('/', 1)[1]: values for name, values in oof.items() if name.startswith(domain+'/')}
                   for domain in ('clean', 'augmented')}
    stored = read_arrays(development/'cv-bootstrap.npz')
    counts = replay_counts(clean['targets']+10*oof['folds'], len(stored['counts']), SPLIT_SEED)
    np.testing.assert_array_equal(counts, stored['counts'])
    result, _, draws, _, methods = summarize_cv(clean, augmented, predictions, oof['folds'], len(counts))
    assert result == json.loads((development/'cv-summary.json').read_text(encoding='utf-8'))
    np.testing.assert_array_equal(draws, stored['draws'])
    for d, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
        scores = {**predictions[domain], 'MSP': 1-records['features'][:, 0],
                  'Margin': -records['features'][:, 2], 'Prototype-only': -records['features'][:, 3]}
        for rep in range(20):
            independent = np.zeros((len(methods), 3))
            for fold in range(5):
                rows = np.flatnonzero(oof['folds'] == fold)
                indices = np.repeat(rows, counts[rep, rows])
                for j, method in enumerate(methods):
                    independent[j] += independent_metrics(records['correct'][indices], scores[method][indices])[0]/5
            np.testing.assert_allclose(independent, draws[rep, d], atol=1e-12, rtol=0)
    return {'outer_folds': 5, 'outer_heads_replayed': len(models), 'training_refits_exact': 3,
            'inner_partition_and_selection_records_checked': True, 'cv_bootstrap_replayed': len(counts),
            'independent_expanded_cv_replicates_per_domain': 20}


def audit(args, output, trajectory):
    run = args.run.resolve(); summary = verify_run(run)
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    is_followup = config['kind'] == 'full-representation-head-followup-v1'
    if config['kind'] not in ('full-representation-head-development-v1', 'full-representation-head-followup-v1'):
        raise ValueError('Unsupported head-audit run type.')
    expected_conditions = ({'cifar10_1_clean', 'cifar10_1_augmented', 'cifar10_2_clean', 'cifar10_2_augmented'}
                           if is_followup else {'validation_clean', 'validation_augmented'})
    if set(summary.get('results', {})) != expected_conditions:
        raise ValueError('Result condition set is incomplete or contains undeclared conditions.')
    development = Path(config['development_run']) if is_followup else run
    dev_summary = verify_run(development)
    dev_config = json.loads((development/'config.json').read_text(encoding='utf-8'))
    if dev_config['device'] != args.device:
        raise ValueError('Exact head replay requires the original device type.')
    verify_dependencies(include_posthoc=is_followup)
    for cfg in (config, dev_config):
        for key in ('source_sha256', 'input_sha256'):
            verify_hashes(cfg[key])
    protocol = json.loads((development/'frozen-protocol.json').read_text(encoding='utf-8'))
    assert file_sha256(development/'heads.pt') == protocol['heads_sha256']
    assert file_sha256(development/'config.json') == protocol['config_sha256']
    assert file_sha256(development/'frozen-protocol.json') == dev_summary['protocol_sha256'] == summary['protocol_sha256']
    paths = {name: Path(path) for name, path in dev_config['cache_paths'].items()}
    clean, augmented = load_records('reliability_train', paths), load_records('reliability_augmented', paths)
    heads = torch.load(development/'heads.pt', map_location='cpu', weights_only=True)
    assert set(heads) == {f'{family}-s{seed}' for family in FAMILIES for seed in SEEDS}
    for name, bundle in heads.items():
        assert bundle['train_samples'] == 6000 and bundle['train_errors'] == 296
        assert name == f"{bundle['family']}-s{bundle['seed']}" and bundle['input_dim'] == 512
        assert bundle['epoch'] == protocol['selected_epochs'][bundle['family']]
        expected_scaler = StandardScaler().fit(clean['pooled_features'].astype(float))
        np.testing.assert_allclose(bundle['mean'].numpy(), expected_scaler.mean_, atol=1e-12, rtol=0)
        np.testing.assert_allclose(bundle['scale'].numpy(), expected_scaler.scale_, atol=1e-12, rtol=0)
    prior = joblib.load(RUNS['round2']/'models.joblib'); tree = joblib.load(RUNS['nonlinear']/'tree.joblib')
    validation = load_records('validation_clean', paths)
    validation_scores, _ = all_scores(validation, heads, prior, tree, protocol['constant_probability'], args.device)
    for name, values in validation_scores.items():
        assert np.sort(values)[3599] == protocol['thresholds'][name]
    checks = {} if is_followup else {'cv': check_cv(development, clean, augmented, args.device)}
    checkpoint = torch.load(dev_config['checkpoint'], map_location='cpu', weights_only=True)
    fc = checkpoint['model_state_dict']
    for name, result in summary['results'].items():
        records = load_records(name, paths)
        assert len(records['correct']) == (2000 if is_followup else 4000)
        assert result['samples'] == len(records['correct'])
        assert result['errors'] == int((1-records['correct']).sum())
        assert result == json.loads((run/name/'metrics.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose(records['pooled_features'][:256].astype(float)@fc['fc.weight'].numpy().astype(float).T
                                   +fc['fc.bias'].numpy(), records['logits'][:256], rtol=1e-5, atol=3e-5)
        counts_path = run/((name.rsplit('_', 1)[0]+'-bootstrap-counts.npz') if is_followup else 'bootstrap-counts.npz')
        counts_data = read_arrays(counts_path)
        np.testing.assert_array_equal(counts_data['original_image_id'], records['original_image_id'])
        counts = replay_counts(records['targets'], len(counts_data['counts']), SPLIT_SEED)
        np.testing.assert_array_equal(counts, counts_data['counts'])
        scores, probabilities = all_scores(records, heads, prior, tree, protocol['constant_probability'], args.device)
        saved = read_arrays(run/name/'scores.npz')
        np.testing.assert_array_equal(saved['methods'], list(scores))
        np.testing.assert_array_equal(saved['scores'], np.column_stack(list(scores.values())))
        np.testing.assert_array_equal(saved['original_image_id'], records['original_image_id'])
        for key in ('targets', 'correct', 'predicted_labels'):
            np.testing.assert_array_equal(saved[key], records[key])
        metrics, _, draws = evaluate_scores(records, scores, probabilities, protocol['thresholds'], counts, [])
        p = np.exp(records['logits'].astype(float)-records['logits'].max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        tcp = p[np.arange(len(p)), records['targets']]
        for method, bundle in heads.items():
            np.testing.assert_allclose(-manual_logits(bundle, records['pooled_features']), scores[method], rtol=1e-5, atol=3e-5)
            if bundle['family'] == 'MLP-TCP':
                metrics[method]['tcp_mse'] = float(np.mean((expit(-scores[method])-tcp)**2))
                assert metrics[method]['ece_15_bins'] is None and metrics[method]['binary_log_loss'] is None
        # TCP reconstructed via an independent normalization can differ by roundoff.
        for method in heads:
            if 'tcp_mse' in metrics[method]:
                np.testing.assert_allclose(metrics[method]['tcp_mse'], result['metrics'][method]['tcp_mse'], atol=1e-15, rtol=0)
                metrics[method]['tcp_mse'] = result['metrics'][method]['tcp_mse']
        families, comparisons = family_metrics(metrics, draws, METRIC_ORDER)
        assert metrics == result['metrics'] and families == result['families'] and comparisons == result['comparisons']
        np.testing.assert_array_equal(draws, read_arrays(run/name/'bootstrap.npz')['draws'])
        curves = np.genfromtxt(run/name/'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        with (run/name/'predictions.csv').open(encoding='utf-8', newline='') as handle:
            csv_rows = list(csv.DictReader(handle))
        for field, key in [('original_image_id', 'original_image_id'), ('target', 'targets'),
                           ('prediction', 'predicted_labels'), ('correct', 'correct')]:
            np.testing.assert_array_equal([int(row[field]) for row in csv_rows], records[key])
        for j, (method, score) in enumerate(scores.items()):
            point, curve = independent_metrics(records['correct'], score)
            np.testing.assert_allclose(point, [metrics[method][key] for key in METRIC_ORDER[:3]], atol=1e-12, rtol=0)
            np.testing.assert_allclose(curves[curves['method'] == method]['risk'], curve, atol=1e-14, rtol=0)
            np.testing.assert_array_equal([float(row[method]) for row in csv_rows], score)
            accept = score <= protocol['thresholds'][method]
            np.testing.assert_array_equal([row[method+'_accepted'] == 'True' for row in csv_rows], accept)
            assert metrics[method]['frozen_accepted_errors'] == int((1-records['correct'][accept]).sum())
            for rep in range(20):
                ids = np.repeat(np.arange(len(score)), counts[rep])
                point, _ = independent_metrics(records['correct'][ids], score[ids])
                kept = accept[ids]
                risk = float((1-records['correct'][ids][kept]).mean()) if kept.any() else np.nan
                np.testing.assert_allclose(draws[rep, j], np.r_[point, kept.mean(), risk], atol=1e-12, rtol=0, equal_nan=True)
        checks[name] = {'samples': len(records['correct']), 'methods': len(scores), 'heads_replayed_exactly': len(heads),
                        'numpy_head_forward_checked': True, 'bootstrap_replayed': len(counts),
                        'independent_expanded_replicates_per_method': 20, 'frozen_thresholds_checked': True}
    finalize(output, {'run': str(run), 'run_manifest_sha256': summary['manifest_sha256'], 'checks': checks,
                      'audit_sources_sha256': hashes([Path(__file__), Path(__file__).with_name('audit_geometry_round1.py')]),
                      'main_classifier_retrained': False}, trajectory)
    print(json.dumps({'audit_passed': str(output), 'checks': checks}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False
    output = Path('outputs')/f'reliability-round5-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output); trajectory.add('started', run=str(args.run))
    with threadpool_limits(limits=4):
        audit(args, output, trajectory)


if __name__ == '__main__':
    main()
