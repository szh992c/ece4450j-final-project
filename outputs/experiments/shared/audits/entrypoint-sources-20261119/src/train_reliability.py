"""RM-Clean MVP and the no-Feature-Norm ablation; development Validation only."""

import argparse
import importlib.metadata
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import log_loss

from .baselines import baseline_error_scores, risk_coverage_curve, score_metrics
from .data import load_or_create_splits
from .evaluate_baselines import file_sha256, write_csv, write_json
from .models import build_classifier
from .prepare_reliability_data import collect_reliability_records
from .reliability_features import FEATURE_NAMES, load_reliability_cache, make_reliability_features
from .reliability_model import FIT_SETTINGS, fit_clean_models, predict_reliability
from .rm_evaluation import BOOTSTRAP_METRICS, calibration_ece, feature_diagnostics, paired_bootstrap
from .validation_cache import array_sha256, load_validation_cache


def validation_features(args, reference, provenance, record):
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    ids, targets, old_logits = reference
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    training = checkpoint['config']
    if training['normalization'] != {'mean': [0.5] * 3, 'std': [0.5] * 3}:
        raise ValueError('Unexpected checkpoint preprocessing.')
    split_path = args.data_dir / 'splits' / f"cifar10-seed{training['seed']}.json"
    if file_sha256(split_path) != provenance['split_manifest_sha256']:
        raise ValueError('Validation split differs from baseline provenance.')
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    dataset = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transform)
    splits = load_or_create_splits(split_path, dataset.targets, training['seed'])
    if ids.tolist() != splits['validation'] or not np.array_equal(np.asarray(dataset.targets)[ids], targets):
        raise ValueError('Validation IDs or true classes differ from the fixed manifest.')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    torch.set_num_threads(4)
    torch.manual_seed(training['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_classifier()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device)
    loader = DataLoader(Subset(dataset, ids.tolist()), batch_size=128, shuffle=False,
                        num_workers=0, pin_memory=device.type == 'cuda')
    logits, pooled, labels = collect_reliability_records(
        model, loader, device, lambda batch: record('validation_batch', **batch),
    )
    if not np.array_equal(logits, old_logits) or not np.array_equal(labels, targets):
        raise RuntimeError('Fresh Validation predictions differ from the baseline. Use the same device/settings.')
    for name, value in model.state_dict().items():
        if not torch.equal(value.cpu(), checkpoint['model_state_dict'][name]):
            raise RuntimeError(f'Classifier state changed: {name}')
    with torch.inference_mode():
        projected = torch.nn.functional.linear(torch.from_numpy(pooled),
                                              checkpoint['model_state_dict']['fc.weight'],
                                              checkpoint['model_state_dict']['fc.bias'])
    torch.testing.assert_close(projected, torch.from_numpy(logits), rtol=1e-5, atol=1e-5)
    x = make_reliability_features(logits, pooled)
    record('validation_features_verified', samples=len(ids), classifier_unchanged=True,
           logits_identical_to_baseline=True, fc_projection_verified=True)
    return x, pooled


def metrics_table(correct, scores, probabilities):
    return {name: {**score_metrics(correct, values),
                   'ece_15_bins': calibration_ece(correct, probabilities[name]) if name in probabilities else None,
                   'binary_log_loss': float(log_loss(correct, probabilities[name], labels=[0, 1]))
                   if name in probabilities else None}
            for name, values in scores.items()}


def plot_results(output, correct, scores, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#111111', '#8B6508']
    styles = ['-', '--', '-.', ':', '-', '--']
    for (name, score), color, style in zip(scores.items(), colors, styles):
        coverage, risk = risk_coverage_curve(correct, score)
        for ax in axes:
            ax.plot(coverage, risk, color=color, linestyle=style,
                    linewidth=2.3 if name.startswith('RM-') else 1.4,
                    label=f"{name} ({metrics[name]['aurc']:.5f})")
    for ax in axes:
        ax.axhline(1 - np.mean(correct), color='gray', linestyle=':', linewidth=1)
        ax.set_xlabel('Coverage (fraction retained)')
        ax.set_ylabel('Risk (error rate among retained)')
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=0)
    axes[0].set_xlim(0, 1)
    axes[0].set_title('All coverage levels | legend: AURC')
    axes[0].legend(fontsize=8, loc='upper left')
    axes[1].set_xlim(0.8, 1)
    zoom_max = max(risk_coverage_curve(correct, score)[1][int(0.8 * len(correct)) - 1:].max()
                   for score in scores.values())
    axes[1].set_ylim(0, max(float(zoom_max), 0.01) * 1.1)
    axes[1].set_title('High coverage (80-100%)')
    fig.suptitle('RM-Clean MVP | Fixed ResNet-18 | 4,000 Validation images\n'
                 'Logistic regression: 4 features vs 3 features (without Feature Norm)')
    fig.savefig(output / 'risk-coverage.png', dpi=180)
    fig.savefig(output / 'risk-coverage.svg')
    plt.close(fig)


def run_mvp(args, output, record):
    train, train_source = load_reliability_cache(args.train_cache)
    ids, targets, logits, val_source, _ = load_validation_cache(args.validation_cache)
    input_hashes = {str(path.resolve()): file_sha256(path) for path in
                    [args.train_cache, args.validation_cache, args.checkpoint]}
    checkpoint_hash = input_hashes[str(args.checkpoint.resolve())]
    if (train_source['checkpoint_sha256'] != checkpoint_hash
            or val_source['checkpoint_sha256'] != checkpoint_hash
            or train_source['split_manifest_sha256'] != val_source['split_manifest_sha256']
            or np.intersect1d(train['original_image_id'], ids).size):
        raise ValueError('Training and Validation must be disjoint and share the frozen classifier/split.')
    for name, expected in train_source['source_sha256'].items():
        if file_sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f'Training feature extraction source changed: {name}')
    record('inputs_verified', train_samples=6000, train_errors=int((1 - train['correct']).sum()),
           validation_samples=4000, checkpoint_sha256=checkpoint_hash)
    config = {
        'created_at': datetime.now().astimezone().isoformat(), 'scope': 'RM-Clean MVP; Validation development only',
        'input_sha256': input_hashes, 'checkpoint_sha256': checkpoint_hash,
        'feature_names': FEATURE_NAMES, 'fit_settings': FIT_SETTINGS, 'regularization': 'L2 (l1_ratio=0)',
        'sample_weight': 1.0, 'scaler_fit_split': 'reliability_train', 'scaler_fit_samples': 6000,
        'ablation': 'Drop Feature Norm; keep the shared scaler and same regularization.',
        'augmentation_policy': 'Light-to-moderate approved; augmentation not applied in this MVP.',
        'ece': '15 equal-width bins; [left,right), with p=1 included in the final bin.',
        'development_coverage_target': 0.9, 'final_thresholds_frozen': False,
        'bootstrap_replicates': args.bootstrap, 'bootstrap_seed': 20261114,
        'versions': {name: importlib.metadata.version(name) for name in
                     ['torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn', 'joblib']},
        'source_sha256': {name: file_sha256(Path(__file__).with_name(name)) for name in
                          ['train_reliability.py', 'reliability_model.py', 'rm_evaluation.py',
                           'baselines.py', 'reliability_features.py', 'prepare_reliability_data.py',
                           'validation_cache.py', 'models.py', 'data.py', 'evaluate_baselines.py']},
    }
    write_json(output / 'config.json', config)
    val_x, pooled = validation_features(args, (ids, targets, logits), val_source, record)
    val_y = (logits.argmax(axis=1) == targets).astype(np.uint8)
    train_x, train_y = train['features'], train['correct']
    bundle = fit_clean_models(train_x, train_y)
    bundle['input_sha256'] = input_hashes
    record('models_fitted', settings=FIT_SETTINGS,
           iterations={name: model.n_iter_.tolist() for name, model in bundle['models'].items()},
           scaler_samples=int(bundle['scaler'].n_samples_seen_))
    before_scaler = (bundle['scaler'].mean_.copy(), bundle['scaler'].scale_.copy())
    train_p = predict_reliability(bundle, train_x)
    val_p = predict_reliability(bundle, val_x)
    if not all(np.array_equal(old, new) for old, new in zip(before_scaler,
               [bundle['scaler'].mean_, bundle['scaler'].scale_])):
        raise RuntimeError('Validation prediction changed scaler statistics.')
    model_data = {'feature_names': FEATURE_NAMES, 'fit_settings': FIT_SETTINGS,
                  'scaler': {'mean': bundle['scaler'].mean_.tolist(), 'scale': bundle['scaler'].scale_.tolist(),
                             'variance': bundle['scaler'].var_.tolist(), 'samples': int(bundle['scaler'].n_samples_seen_)},
                  'models': {name: {'feature_indices': bundle['feature_indices'][name],
                                    'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
                                    'classes': model.classes_.tolist(), 'iterations': model.n_iter_.tolist()}
                             for name, model in bundle['models'].items()}}
    write_json(output / 'models.json', model_data)
    joblib.dump(bundle, output / 'models.joblib')
    reloaded = predict_reliability(joblib.load(output / 'models.joblib'), val_x)
    for name, probabilities in val_p.items():
        if not np.array_equal(probabilities, reloaded[name]):
            raise RuntimeError('Serialized model probabilities differ.')
        params = model_data['models'][name]
        z = (val_x - np.asarray(model_data['scaler']['mean'])) / np.asarray(model_data['scaler']['scale'])
        portable = expit(z[:, params['feature_indices']] @ np.asarray(params['coef']) + params['intercept'])
        np.testing.assert_allclose(portable, probabilities, rtol=1e-13, atol=1e-15)
    record('model_reload_verified', joblib_probabilities_identical=True, json_predictions_match=True)
    scores = baseline_error_scores(logits)
    train_scores = baseline_error_scores(train['logits'])
    probabilities = {'MSP': 1 - scores['MSP'], **val_p}
    train_probabilities = {'MSP': 1 - train_scores['MSP'], **train_p}
    scores.update({name: 1 - values for name, values in val_p.items()})
    train_scores.update({name: 1 - values for name, values in train_p.items()})
    metrics = metrics_table(val_y, scores, probabilities)
    train_metrics = metrics_table(train_y, train_scores, train_probabilities)
    write_csv(output / 'metrics.csv', [{'method': name, **values} for name, values in metrics.items()])
    write_csv(output / 'training-metrics.csv', [{'method': name, **values} for name, values in train_metrics.items()])
    thresholds = {}
    for name, p in probabilities.items():
        keep = int(np.ceil(0.9 * len(p)))
        threshold = float(np.sort(p)[len(p) - keep])
        accepted = p >= threshold
        thresholds[name] = {'threshold': threshold, 'status': 'development_only',
                            'accepted': int(accepted.sum()), 'errors': int((1 - val_y[accepted]).sum()),
                            'coverage': float(accepted.mean()), 'risk': float((1 - val_y[accepted]).mean())}
    write_json(output / 'development-thresholds.json', thresholds)
    write_csv(output / 'validation.csv', [
        {'original_image_id': int(ids[i]), 'true_label': int(targets[i]),
         'predicted_label': int(logits[i].argmax()), 'correct': int(val_y[i]),
         **{name: float(val_x[i, j]) for j, name in enumerate(FEATURE_NAMES)},
         **{f'{name}_error_score': float(value[i]) for name, value in scores.items()},
         **{f'{name}_accept': int(p[i] >= thresholds[name]['threshold']) for name, p in probabilities.items()}}
        for i in range(len(ids))
    ])
    np.savez_compressed(output / 'validation-features.npz', original_image_id=ids, targets=targets,
                        logits=logits, pooled_features=pooled, features=val_x, correct=val_y,
                        feature_names=np.array(FEATURE_NAMES))
    with np.load(output / 'validation-features.npz', allow_pickle=False) as saved:
        for name, values in [('features', val_x), ('pooled_features', pooled), ('logits', logits)]:
            np.testing.assert_array_equal(saved[name], values)
    write_json(output / 'validation-array-hashes.json', {name: array_sha256(value) for name, value in
               [('original_image_id', ids), ('targets', targets), ('logits', logits), ('pooled_features', pooled),
                ('features', val_x), ('correct', val_y)]})
    curves = {name: risk_coverage_curve(val_y, values) for name, values in scores.items()}
    write_csv(output / 'risk-coverage.csv', [
        {'method': name, 'accepted': i + 1, 'coverage': float(c[i]), 'risk': float(r[i])}
        for name, (c, r) in curves.items() for i in range(len(ids))
    ])
    plot_results(output, val_y, scores, metrics)
    record('validation_evaluated', methods=list(scores), validation_errors=int((1 - val_y).sum()))
    draws, bootstrap_info = paired_bootstrap(val_y, scores, targets, repeats=args.bootstrap,
                                             on_progress=lambda count: record('bootstrap_progress', completed=count))
    method_order = list(scores)
    comparisons = {}
    for candidate, reference in [('RM-Clean', 'MSP'), ('RM-Clean', 'Margin'), ('RM-Clean', 'RM-NoNorm'),
                                 ('RM-NoNorm', 'MSP'), ('RM-NoNorm', 'Margin')]:
        i, j = method_order.index(candidate), method_order.index(reference)
        comparisons[f'{candidate} vs {reference}'] = {
            metric: {'delta': metrics[candidate][metric] - metrics[reference][metric],
                     'paired_ci95': np.quantile(draws[:, i, k] - draws[:, j, k], [0.025, 0.975]).tolist()}
            for k, metric in enumerate(BOOTSTRAP_METRICS)}
    absolute_ci = {name: {metric: np.quantile(draws[:, i, k], [0.025, 0.975]).tolist()
                          for k, metric in enumerate(BOOTSTRAP_METRICS)}
                   for i, name in enumerate(method_order)}
    write_json(output / 'comparisons.json', {'bootstrap': bootstrap_info, 'comparisons': comparisons,
                                            'absolute_ci95': absolute_ci})
    np.savez_compressed(output / 'bootstrap-draws.npz', draws=draws, methods=np.array(method_order),
                        metrics=np.array(BOOTSTRAP_METRICS))
    z = bundle['scaler'].transform(train_x)
    prior = float(train_y.mean())
    diagnostics = {'train_samples': len(train_y), 'train_correct': int(train_y.sum()),
                   'train_errors': int((1 - train_y).sum()), 'validation_errors': int((1 - val_y).sum()),
                   'missing_or_nonfinite': 0, **feature_diagnostics(train_x, z, FEATURE_NAMES),
                   'constant_prior_baseline': {**score_metrics(val_y, np.full(len(val_y), 1 - prior)),
                                               'probability': prior,
                                               'ece_15_bins': calibration_ece(val_y, np.full(len(val_y), prior))},
                   'coefficient_warning': 'Correlated-feature coefficients are not causal feature importance.'}
    write_json(output / 'signal-diagnostics.json', diagnostics)
    for path, expected in input_hashes.items():
        if file_sha256(Path(path)) != expected:
            raise RuntimeError(f'Input artifact changed: {path}')
    record('artifacts_verified', input_hashes_unchanged=True, fitted_only_reliability_train=True,
           final_test_evaluated=False, augmented_rm_trained=False)
    return {'train_samples': 6000, 'train_correct': int(train_y.sum()), 'train_errors': int((1 - train_y).sum()),
            'validation_samples': 4000, 'validation_correct': int(val_y.sum()),
            'classifier_accuracy': float(val_y.mean()), 'metrics': metrics,
            'comparisons': comparisons, 'development_thresholds': thresholds,
            'model_reload_verified': True, 'final_test_evaluated': False, 'augmented_rm_trained': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--validation-cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error('Use at least 100 bootstrap replicates.')
    output = args.output_dir or Path('outputs') / f'rm-clean-mvp-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = output / 'trajectory.jsonl'
    started = time.perf_counter()
    sequence = 0

    def record(event, **details):
        nonlocal sequence
        sequence += 1
        with trajectory.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'sequence': sequence, 'timestamp': datetime.now().astimezone().isoformat(),
                                     'elapsed_seconds': time.perf_counter() - started,
                                     'event': event, **details}, allow_nan=False) + '\n')

    record('started', scope='Four-feature RM-Clean plus three-feature ablation; Validation only.')
    try:
        summary = run_mvp(args, output, record)
        record('completed', methods=list(summary['metrics']))
        write_json(output / 'manifest.json', {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()})
        summary.update({'trajectory_events': sequence, 'seconds': time.perf_counter() - started,
                        'manifest_sha256': file_sha256(output / 'manifest.json')})
        write_json(output / 'summary.json', summary)
    except Exception as error:
        record('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), **summary}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
