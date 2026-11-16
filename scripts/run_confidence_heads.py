"""Train complete-representation controls, then compare on previously used datasets."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from scripts.run_reliability_round3 import hashes, read_arrays, verify_hashes
from src.baselines import risk_coverage_curve, score_metrics
from src.confidence_heads import (
    EPOCHS, FAMILIES, FIT, SEEDS, SPLIT_SEED, family_metrics, head_probabilities,
    nested_heads, predict_head, select_epochs, targets_from_logits, train_head,
)
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.reliability_features import load_reliability_cache
from src.rm_evaluation import weighted_metrics
from src.round2_reliability import predict_models as predict_round2
from src.round3_reliability import freeze_cutoffs, stratified_counts
from src.round4_reliability import evaluate_scores, predict_fusion


ROOT = Path(__file__).resolve().parent.parent
RUNS = {
    'round1': ROOT/'outputs/geometry-round1-20261115-123353-109561',
    'round2': ROOT/'outputs/reliability-round2-20261115-135444-151748',
    'augmented': ROOT/'outputs/rm-augmented-20261114-230651-475966',
    'round3': ROOT/'outputs/reliability-round3-development-20261115-144608-113741',
    'external1': ROOT/'outputs/reliability-round3-external-20261115-144901-075313',
    'nonlinear': ROOT/'outputs/reliability-round4-nonlinear-20261115-152224-905566',
    'external2': ROOT/'outputs/reliability-round4-external-20261115-153734-369950',
}
METRIC_ORDER = ('error_auroc', 'aurc', 'risk_at_90pct_coverage', 'frozen_coverage', 'frozen_risk')


def verify_dependencies(include_posthoc=False):
    keys = ('round1', 'round2', 'augmented', 'round3', 'nonlinear')
    if include_posthoc:
        keys += ('external1', 'external2')
    for key in keys:
        verify_run(RUNS[key])
    for key in ('round2', 'round3', 'nonlinear'):
        config = json.loads((RUNS[key]/'config.json').read_text(encoding='utf-8'))
        for group in ('source_sha256', 'input_sha256'):
            verify_hashes(config[group])


def cache_paths():
    config = json.loads((RUNS['round2']/'config.json').read_text(encoding='utf-8'))
    result = {name: Path(path) for name, path in config['query_caches'].items()}
    result['reliability_augmented'] = RUNS['round3']/'train-augmented.npz'
    for key, prefix in [('external1', 'cifar10_1'), ('external2', 'cifar10_2')]:
        for view in ('clean', 'augmented'):
            result[prefix+'_'+view] = RUNS[key]/(prefix+'_'+view)/'records.npz'
    return result


def load_records(name, paths):
    if name == 'reliability_train':
        records, _ = load_reliability_cache(paths[name])
    else:
        records = read_arrays(paths[name])
    if name in ('reliability_train', 'validation_clean', 'validation_augmented'):
        expanded = read_arrays(RUNS['round2']/name/'features.npz')
        for key in ('original_image_id', 'targets', 'correct', 'predicted_labels'):
            np.testing.assert_array_equal(records[key], expanded[key])
        records['features'] = expanded['features']
    records['features'] = records['features'][:, :8]
    n = len(records['correct'])
    if records['pooled_features'].shape != (n, 512) or records['logits'].shape != (n, 10):
        raise ValueError('Expected full cached representations and classifier logits.')
    if not np.isfinite(records['pooled_features']).all() or len(np.unique(records['original_image_id'])) != n:
        raise ValueError('Representations must be finite with unique original IDs.')
    correct, _ = targets_from_logits(records['logits'], records['targets'])
    np.testing.assert_array_equal(correct, records['correct'])
    np.testing.assert_array_equal(records['predicted_labels'], records['logits'].argmax(axis=1))
    return {key: records[key] for key in ('original_image_id', 'targets', 'correct', 'predicted_labels',
                                         'pooled_features', 'logits', 'features')}


def all_scores(records, heads, prior, tree, constant, device):
    x = records['features']
    previous = predict_round2(prior, x)
    probabilities = {'Constant': np.full(len(x), constant), 'MSP': x[:, 0], 'C-LR': previous['C'],
                      'D-LR': previous['D'], 'C-HGB': predict_fusion(tree, x)}
    p = softmax(records['logits'].astype(float), axis=1)
    g = np.square(p).sum(axis=1)
    scores = {'Constant': 1-probabilities['Constant'], 'MSP': 1-x[:, 0], 'Margin': -x[:, 2],
              'Entropy': x[:, 1], 'DOCTOR': (1-g)/g, 'Prototype-only': -x[:, 3],
              **{name: 1-probabilities[name] for name in ('C-LR', 'D-LR', 'C-HGB')}}
    for name, model in heads.items():
        logits = predict_head(model, records['pooled_features'], device)
        scores[name] = -logits
        if model['family'] != 'MLP-TCP':
            probabilities[name] = head_probabilities(logits)
    return scores, probabilities


def summarize_cv(clean, augmented, oof, folds, repeats):
    methods = list(oof['clean'])+['MSP', 'Margin', 'Prototype-only']
    counts = stratified_counts(clean['targets']+10*folds, repeats, SPLIT_SEED)
    draws = np.zeros((repeats, 2, len(methods), 3))
    points = np.zeros((2, 5, len(methods), 3))
    keys = METRIC_ORDER[:3]
    result = {}
    for d, (domain, records) in enumerate((('clean', clean), ('augmented', augmented))):
        scores = {**oof[domain], 'MSP': 1-records['features'][:, 0], 'Margin': -records['features'][:, 2],
                  'Prototype-only': -records['features'][:, 3]}
        for fold in range(5):
            mask = folds == fold
            y = records['correct'][mask]
            for j, method in enumerate(methods):
                score = scores[method][mask]
                m = score_metrics(y, score)
                points[d, fold, j] = [m[key] for key in keys]
                for start in range(0, repeats, 100):
                    draws[start:start+100, d, j] += weighted_metrics(y, score, counts[start:start+100, mask])/5
        mean = points[d].mean(axis=0)
        metrics = {method: dict(zip(keys, mean[j].tolist())) for j, method in enumerate(methods)}
        families, comparisons = family_metrics(metrics, draws[:, d], keys)
        result[domain] = {'models': metrics, 'families': families, 'comparisons': comparisons}
    return result, counts, draws, points, methods


def export_condition(output, name, records, heads, prior, tree, constant, thresholds, counts, device):
    directory = output/name
    directory.mkdir()
    scores, probabilities = all_scores(records, heads, prior, tree, constant, device)
    metrics, _, draws = evaluate_scores(records, scores, probabilities, thresholds, counts, [])
    _, tcp = targets_from_logits(records['logits'], records['targets'])
    for method, model in heads.items():
        if model['family'] == 'MLP-TCP':
            metrics[method]['tcp_mse'] = float(np.mean((head_probabilities(-scores[method])-tcp)**2))
            assert metrics[method]['ece_15_bins'] is None and metrics[method]['binary_log_loss'] is None
    families, comparisons = family_metrics(metrics, draws, METRIC_ORDER)
    result = {'samples': len(records['correct']), 'errors': int((1-records['correct']).sum()),
              'metrics': metrics, 'families': families, 'comparisons': comparisons,
              'family_aggregation': 'mean of metrics across three fixed seeds; not an ensemble'}
    np.savez_compressed(directory/'scores.npz', scores=np.column_stack(list(scores.values())), methods=np.array(list(scores)),
                        original_image_id=records['original_image_id'], targets=records['targets'],
                        correct=records['correct'], predicted_labels=records['predicted_labels'])
    np.savez_compressed(directory/'bootstrap.npz', draws=draws, metric_order=np.array(METRIC_ORDER))
    write_json(directory/'metrics.json', result)
    curves = []
    for method, values in scores.items():
        coverage, risk = risk_coverage_curve(records['correct'], values)
        curves += [{'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk)]
    write_csv(directory/'risk-coverage.csv', curves)
    write_csv(directory/'predictions.csv', [{'original_image_id': int(idx), 'target': int(records['targets'][i]),
        'prediction': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
        **{method: float(score[i]) for method, score in scores.items()},
        **{method+'_accepted': bool(score[i] <= thresholds[method]) for method, score in scores.items()}}
        for i, idx in enumerate(records['original_image_id'])])
    print(json.dumps({'condition': name, 'families': {family: {key: families[family][key]['mean']
          for key in ('error_auroc', 'aurc', 'accepted_errors_at_90pct', 'frozen_coverage', 'frozen_risk')}
          for family in ('MSP', 'Margin', 'C-LR', *FAMILIES)}}), flush=True)
    return result


def export_tables(output, results):
    model_rows, family_rows = [], []
    for condition, result in results.items():
        for method, metrics in result['metrics'].items():
            model_rows.append({'condition': condition, 'method': method,
                               **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
                               'tcp_mse': metrics.get('tcp_mse')})
        for family, metrics in result['families'].items():
            row = {'condition': condition, 'method': family}
            for key, value in metrics.items():
                row[key+'_mean'], row[key+'_seed_std'] = value['mean'], value['seed_std']
            row.setdefault('tcp_mse_mean', None); row.setdefault('tcp_mse_seed_std', None)
            # All families use the same CSV columns, including undefined TCP calibration fields.
            for key in ('ece_15_bins', 'binary_log_loss'):
                row.setdefault(key+'_mean', None); row.setdefault(key+'_seed_std', None)
            family_rows.append(row)
    # Different undefined metrics require the union of keys for CSV writing.
    for rows, name in [(model_rows, 'all-model-metrics.csv'), (family_rows, 'family-metrics.csv')]:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        write_csv(output/name, [{key: row.get(key) for key in keys} for row in rows])


def development(args, output, trajectory):
    verify_dependencies()
    paths = cache_paths()
    source_files = [Path(__file__), ROOT/'scripts/run_reliability_round3.py', *sorted((ROOT/'src').glob('*.py')), ROOT/'requirements.txt']
    inputs = [ROOT/'docs/experiments/round5-plan.md', RUNS['round2']/'models.joblib', RUNS['nonlinear']/'tree.joblib']
    inputs += [paths[name] for name in ('reliability_train', 'reliability_augmented', 'validation_clean', 'validation_augmented')]
    inputs += [RUNS['round2']/name/'features.npz' for name in ('reliability_train', 'validation_clean', 'validation_augmented')]
    inputs += [RUNS[key]/file for key in ('round1', 'round2', 'augmented', 'round3', 'nonlinear')
               for file in ('summary.json', 'manifest.json', 'config.json')]
    cfg2 = json.loads((RUNS['round2']/'config.json').read_text(encoding='utf-8'))
    inputs.append(Path(cfg2['checkpoint']))
    config = {'kind': 'full-representation-head-development-v1', 'created_at': datetime.now().astimezone().isoformat(),
              'source_sha256': hashes(source_files), 'input_sha256': hashes(inputs),
              'cache_paths': {name: str(path.resolve()) for name, path in paths.items()},
              'runs': {key: str(path) for key, path in RUNS.items()}, 'checkpoint': cfg2['checkpoint'],
              'families': FAMILIES, 'seeds': SEEDS, 'epoch_candidates': EPOCHS, 'training_settings': FIT,
              'split_seed': SPLIT_SEED, 'bootstrap_repeats': args.bootstrap, 'device': args.device,
              'classifier_retrained': False, 'external_data_previously_evaluated': True}
    write_json(output/'config.json', config)
    clean, augmented = load_records('reliability_train', paths), load_records('reliability_augmented', paths)
    oof, folds, searches, outer_models = nested_heads(clean, augmented, args.device, progress=lambda event, fold, value: (
        trajectory.add(event, fold=fold, detail=value), print(json.dumps({'stage': event, 'fold': fold, 'detail': value}), flush=True)))
    write_json(output/'nested-selection.json', searches)
    torch.save(outer_models, output/'outer-heads.pt')
    np.savez_compressed(output/'oof.npz', folds=folds, original_image_id=clean['original_image_id'],
                        **{domain+'/'+method: score for domain, methods in oof.items() for method, score in methods.items()})
    cv, counts, draws, points, methods = summarize_cv(clean, augmented, oof, folds, args.bootstrap)
    write_json(output/'cv-summary.json', cv)
    np.savez_compressed(output/'cv-bootstrap.npz', counts=counts, draws=draws, fold_points=points, methods=np.array(methods))
    chosen, search = select_epochs(clean, augmented, SPLIT_SEED, args.device,
                                  lambda n: print(json.dumps({'stage': 'final_inner_fold', 'fold': n}), flush=True))
    write_json(output/'final-selection.json', search)
    _, tcp = targets_from_logits(clean['logits'], clean['targets'])
    heads = {f'{family}-s{seed}': train_head(clean['pooled_features'], clean['correct'], tcp, family, seed,
                                           (chosen[family],), args.device)[chosen[family]] for family in FAMILIES for seed in SEEDS}
    torch.save(heads, output/'heads.pt')
    heads = torch.load(output/'heads.pt', map_location='cpu', weights_only=True)
    trajectory.add('models_selected_before_validation', epochs=chosen, model_sha256=file_sha256(output/'heads.pt'))
    prior, tree = joblib.load(RUNS['round2']/'models.joblib'), joblib.load(RUNS['nonlinear']/'tree.joblib')
    validation = {name: load_records(name, paths) for name in ('validation_clean', 'validation_augmented')}
    thresholds = freeze_cutoffs(all_scores(validation['validation_clean'], heads, prior, tree, float(clean['correct'].mean()), args.device)[0])
    protocol = {'kind': 'full-representation-head-followup-v1', 'created_at': datetime.now().astimezone().isoformat(),
                'heads_sha256': file_sha256(output/'heads.pt'), 'config_sha256': file_sha256(output/'config.json'),
                'thresholds': thresholds, 'constant_probability': float(clean['correct'].mean()), 'selected_epochs': chosen,
                'dataset_status': 'CIFAR-10.1 and CIFAR-10.2 have already been evaluated in prior rounds; follow-up comparison only',
                'followup_selection_or_fitting': False}
    write_json(output/'frozen-protocol.json', protocol)
    counts = stratified_counts(validation['validation_clean']['targets'], args.bootstrap, SPLIT_SEED)
    np.savez_compressed(output/'bootstrap-counts.npz', counts=counts, original_image_id=validation['validation_clean']['original_image_id'])
    results = {name: export_condition(output, name, records, heads, prior, tree, protocol['constant_probability'],
                                      thresholds, counts, args.device) for name, records in validation.items()}
    export_tables(output, results)
    for mapping in ('input_sha256', 'source_sha256'):
        verify_hashes(config[mapping])
    finalize(output, {'results': results, 'selected_epochs': chosen, 'cv': cv,
                      'protocol_sha256': file_sha256(output/'frozen-protocol.json'),
                      'classifier_checkpoint_unchanged': True, 'followup_datasets_loaded': False}, trajectory)
    print(json.dumps({'development_completed': str(output)}), flush=True)


def followup(args, output, trajectory):
    if args.development_run is None:
        raise ValueError('--development-run required for follow-up comparison.')
    run = args.development_run.resolve()
    summary = verify_run(run)
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    protocol = json.loads((run/'frozen-protocol.json').read_text(encoding='utf-8'))
    if (protocol['kind'] != 'full-representation-head-followup-v1'
            or file_sha256(run/'heads.pt') != protocol['heads_sha256']
            or file_sha256(run/'config.json') != protocol['config_sha256']
            or file_sha256(run/'frozen-protocol.json') != summary['protocol_sha256']):
        raise ValueError('Frozen head models or protocol changed.')
    if config['device'] != args.device:
        raise ValueError('Use the original head inference device.')
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(config[group])
    verify_dependencies(include_posthoc=True)
    paths = {name: Path(path) for name, path in config['cache_paths'].items()}
    names = ('cifar10_1_clean', 'cifar10_1_augmented', 'cifar10_2_clean', 'cifar10_2_augmented')
    followup_config = {'kind': 'full-representation-head-followup-v1', 'development_run': str(run),
        'device': args.device, 'bootstrap_repeats': config['bootstrap_repeats'],
        'source_sha256': config['source_sha256'], 'input_sha256': hashes([
            run/'summary.json', run/'manifest.json', *[paths[name] for name in names],
            RUNS['external1']/'manifest.json', RUNS['external1']/'summary.json',
            RUNS['external2']/'manifest.json', RUNS['external2']/'summary.json']),
        'dataset_status': protocol['dataset_status'], 'fitting_performed': False}
    write_json(output/'config.json', followup_config)
    heads = torch.load(run/'heads.pt', map_location='cpu', weights_only=True)
    prior, tree = joblib.load(RUNS['round2']/'models.joblib'), joblib.load(RUNS['nonlinear']/'tree.joblib')
    results = {}
    for dataset in ('cifar10_1', 'cifar10_2'):
        clean = load_records(dataset+'_clean', paths)
        counts = stratified_counts(clean['targets'], config['bootstrap_repeats'], SPLIT_SEED)
        np.savez_compressed(output/(dataset+'-bootstrap-counts.npz'), counts=counts, original_image_id=clean['original_image_id'])
        for view in ('clean', 'augmented'):
            name = dataset+'_'+view
            records = clean if view == 'clean' else load_records(name, paths)
            np.testing.assert_array_equal(records['original_image_id'], clean['original_image_id'])
            np.testing.assert_array_equal(records['targets'], clean['targets'])
            results[name] = export_condition(output, name, records, heads, prior, tree,
                protocol['constant_probability'], protocol['thresholds'], counts, args.device)
            trajectory.add('followup_condition_completed', condition=name)
    export_tables(output, results)
    verify_run(run)
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(followup_config[group])
    finalize(output, {'results': results, 'protocol_sha256': summary['protocol_sha256'],
                      'fitting_performed': False, 'new_independent_test_claimed': False}, trajectory)
    print(json.dumps({'followup_completed': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('development', 'followup'), required=True)
    parser.add_argument('--development-run', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('bootstrap must be positive')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = ROOT/'outputs'/f'reliability-round5-{args.stage}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', stage=args.stage)
    try:
        with threadpool_limits(limits=4):
            (development if args.stage == 'development' else followup)(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
