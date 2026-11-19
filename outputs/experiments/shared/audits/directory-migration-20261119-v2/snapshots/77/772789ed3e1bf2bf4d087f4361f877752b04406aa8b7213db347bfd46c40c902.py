"""Run development first, then a frozen CIFAR-10.1 evaluation in a separate invocation."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from src.augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from src.baselines import risk_coverage_curve
from src.data import load_or_create_splits
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import build_reference
from src.models import build_classifier
from src.reliability_model import FIT_SETTINGS
from src.round2_reliability import FEATURE_NAMES, predict_models as predict_round2
from src.round3_reliability import (
    BOOTSTRAP_SEED, DRAW_METRICS, METHODS, collect_features, evaluate, fit_augmented,
    freeze_cutoffs, score_features, stratified_counts,
)


ROOT = Path(__file__).resolve().parent.parent
ROUND2 = ROOT / 'outputs/reliability-round2-20261115-135444-151748'
EXTERNAL_COMMIT = 'd9982abb0bfc4846b8d13a11e66b887d946205d0'
EXTERNAL_RAW = f'https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/{EXTERNAL_COMMIT}/'
EXTERNAL_SEED = 20261116


def read_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def hashes(paths):
    return {str(path.resolve()): file_sha256(path) for path in paths}


def verify_hashes(mapping):
    for path, digest in mapping.items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f'Frozen file changed: {path}')


def augmented_pixels(images, ids, seed):
    return torch.stack([apply_augmentation(image, make_augmentation_plan(int(idx), seed))
                        for image, idx in zip(images, ids)])


def setup_model(config, device):
    state = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    if state['epoch'] != 194 or state['config']['normalization'] != {'mean': [.5]*3, 'std': [.5]*3}:
        raise ValueError('Expected the frozen classifier and normalization.')
    model = build_classifier().to(device).eval().requires_grad_(False)
    model.load_state_dict(state['model_state_dict'], strict=True)
    reference = read_arrays(Path(config['round1']) / 'reference-records.npz')
    bank = build_reference(reference['pooled_features'], reference['targets'], reference['original_image_id'])
    return model, state, bank


def assert_classifier_unchanged(model, state):
    for name, value in model.state_dict().items():
        if not torch.equal(value.cpu(), state['model_state_dict'][name]):
            raise ValueError(f'Classifier/BatchNorm changed: {name}')


def save_evaluation(output, name, records, bundle, thresholds, counts, trajectory):
    folder = output / name
    folder.mkdir(exist_ok=False)
    np.savez_compressed(folder / 'records.npz', **records)
    scores, metrics, comparisons, draws = evaluate(records, bundle, thresholds, counts)
    np.savez_compressed(folder / 'scores.npz', error_scores=np.column_stack(list(scores.values())),
                        methods=np.array(METHODS), original_image_id=records['original_image_id'])
    np.savez_compressed(folder / 'bootstrap.npz', draws=draws, metrics=np.array(DRAW_METRICS), methods=np.array(METHODS))
    write_json(folder / 'metrics.json', metrics)
    write_json(folder / 'comparisons.json', comparisons)
    curves = []
    for method, values in scores.items():
        coverage, risk = risk_coverage_curve(records['correct'], values)
        curves.extend({'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk))
    write_csv(folder / 'risk-coverage.csv', curves)
    write_csv(folder / 'predictions.csv', [
        {'original_image_id': int(idx), 'true_label': int(records['targets'][i]),
         'predicted_label': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
         **{feature: float(records['features'][i, j]) for j, feature in enumerate(FEATURE_NAMES)},
         **{method: float(score[i]) for method, score in scores.items()},
         **{method+'_accepted_frozen': bool(score[i] <= thresholds[method]) for method, score in scores.items()}}
        for i, idx in enumerate(records['original_image_id'])])
    trajectory.add('evaluation_completed', condition=name, samples=len(records['correct']))
    print(json.dumps({'condition': name, 'errors': int((1-records['correct']).sum()),
                      'methods': {m: {k: metrics[m][k] for k in ('error_auroc', 'aurc', 'frozen_coverage',
                        'frozen_risk', 'frozen_accepted_errors')} for m in ('C-Clean', 'C-Augmented', 'D-Clean', 'Prototype-only')}}), flush=True)
    return {'samples': len(records['correct']), 'errors': int((1-records['correct']).sum()),
            'metrics': metrics, 'comparisons': comparisons}


def save_overview(output, results):
    rows = []
    for condition, result in results.items():
        for method, values in result['metrics'].items():
            rows.append({'condition': condition, 'method': method,
                         **{k: v for k, v in values.items() if not isinstance(v, dict)}})
    write_csv(output / 'metrics.csv', rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(12, 4.5), squeeze=False, layout='constrained')
    for ax, (name, result) in zip(axes[0], results.items()):
        with (output / name / 'risk-coverage.csv').open(encoding='utf-8', newline='') as handle:
            curves = list(csv.DictReader(handle))
        for method in ('C-Clean', 'C-Augmented', 'D-Clean', 'Prototype-only'):
            group = [row for row in curves if row['method'] == method]
            ax.plot([float(r['coverage']) for r in group], [float(r['risk']) for r in group], label=method)
            m = result['metrics'][method]
            ax.scatter(m['frozen_coverage'], m['frozen_risk'], s=30)
        ax.set(title=name.replace('_', ' '), xlabel='Coverage', ylabel='Risk', xlim=(.5, 1), ylim=(0, None))
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Curves: ranking | dots: thresholds frozen on clean Validation')
    fig.savefig(output / 'risk-coverage.png', dpi=180)
    fig.savefig(output / 'risk-coverage.svg')
    plt.close(fig)


def run_development(args, output, trajectory):
    previous_summary = verify_run(args.round2)
    previous = json.loads((args.round2 / 'config.json').read_text())
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(previous[group])
    round1, augmented_run = Path(previous['round1']), Path(previous['augmented_run'])
    verify_run(round1)
    verify_run(augmented_run)
    sources = [Path(__file__), *sorted((ROOT / 'src').glob('*.py')), ROOT / 'requirements.txt']
    inputs = [args.round2 / 'manifest.json', args.round2 / 'summary.json', args.round2 / 'config.json',
              augmented_run / 'manifest.json', augmented_run / 'summary.json',
              round1 / 'manifest.json', round1 / 'summary.json', ROOT / 'docs/reliability-round3-plan.md']
    config = {'kind': 'round3-development-v1', 'created_at': datetime.now().astimezone().isoformat(),
              'round2': str(args.round2.resolve()), 'round1': str(round1), 'augmented_run': str(augmented_run),
              'checkpoint': previous['checkpoint'], 'data_dir': previous['data_dir'], 'device': args.device,
              'source_sha256': hashes(sources), 'input_sha256': {**previous['input_sha256'], **hashes(inputs)},
              'bootstrap_repeats': args.bootstrap, 'bootstrap_seed': BOOTSTRAP_SEED,
              'augmentation': AUGMENTATION_SETTINGS, 'external_seed': EXTERNAL_SEED,
              'external_commit': EXTERNAL_COMMIT, 'classifier_retrained': False,
              'scaler_refit': False, 'fit_settings': FIT_SETTINGS}
    write_json(output / 'config.json', config)
    dataset = CIFAR10(previous['data_dir'], train=True, download=False)
    splits = load_or_create_splits(Path(previous['data_dir'])/'splits/cifar10-seed42.json', dataset.targets, 42)
    records = {name: read_arrays(args.round2/name/'features.npz')
               for name in ('reliability_train', 'validation_clean', 'validation_augmented')}
    for name, values in records.items():
        expected = np.asarray(splits['reliability_train' if name == 'reliability_train' else 'validation'])
        np.testing.assert_array_equal(values['original_image_id'], expected)
        np.testing.assert_array_equal(values['targets'], np.asarray(dataset.targets)[expected])
    model, state, bank = setup_model(config, args.device)
    ids = records['reliability_train']['original_image_id']
    pixels = augmented_pixels(dataset.data[ids], ids, AUGMENTATION_SETTINGS['train_seed'])
    augmented = collect_features(model, bank, pixels, ids, records['reliability_train']['targets'], args.device,
                                 lambda n, total: trajectory.add('augmented_training_batch', completed=n, total=total))
    previous_augmented = read_arrays(augmented_run / 'train-augmented.npz')
    for key in ('original_image_id', 'targets', 'logits', 'pooled_features', 'predicted_labels', 'correct'):
        np.testing.assert_array_equal(augmented[key], previous_augmented[key])
    with (augmented_run/'train-augmentations.csv').open(encoding='utf-8', newline='') as handle:
        expected_hashes = {int(row['original_image_id']): row['pixels_sha256'] for row in csv.DictReader(handle)}
    np.testing.assert_array_equal(augmented['base_pixel_sha256'], [expected_hashes[int(idx)] for idx in ids])
    np.savez_compressed(output / 'train-augmented.npz', **augmented)
    prior = joblib.load(args.round2/'models.joblib')
    bundle = fit_augmented(prior, records['reliability_train'], augmented)
    joblib.dump(bundle, output/'models.joblib')
    params = {'scaler_mean': bundle['scaler'].mean_.tolist(), 'scaler_scale': bundle['scaler'].scale_.tolist(),
              'columns': bundle['columns'], 'feature_names': FEATURE_NAMES, 'settings': FIT_SETTINGS,
              'models': {name: {'coef': m.coef_[0].tolist(), 'intercept': float(m.intercept_[0]),
                                 'iterations': m.n_iter_.tolist()} for name, m in bundle['models'].items()},
              **{key: bundle[key] for key in ('constant_probability', 'train_originals', 'train_rows', 'weight_sum',
                                             'clean_errors', 'augmented_errors')}}
    write_json(output/'models.json', params)
    for name, values in records.items():
        scores, _ = score_features(bundle, values['features'])
        old = predict_round2(prior, values['features'])
        for new, original in (('C-Clean', 'C'), ('D-Clean', 'D')):
            np.testing.assert_array_equal(scores[new], 1-old[original])
        reloaded, _ = score_features(joblib.load(output/'models.joblib'), values['features'])
        for method in METHODS:
            np.testing.assert_array_equal(scores[method], reloaded[method])
    thresholds = freeze_cutoffs(score_features(bundle, records['validation_clean']['features'])[0])
    protocol = {'kind': 'round3-external-frozen-v1', 'created_at': datetime.now().astimezone().isoformat(),
                'thresholds': thresholds, 'threshold_source': 'validation_clean',
                'acceptance_rule': 'error_score <= cutoff; accept all exact ties', 'target_coverage': .9,
                'models_sha256': file_sha256(output/'models.joblib'), 'config_sha256': file_sha256(output/'config.json'),
                'external_dataset': 'CIFAR-10.1 v6', 'external_commit': EXTERNAL_COMMIT,
                'external_augmentation_seed': EXTERNAL_SEED, 'external_data_loaded': False,
                'methods': METHODS, 'bootstrap_repeats': args.bootstrap, 'source_sha256': config['source_sha256']}
    write_json(output/'frozen-protocol.json', protocol)
    trajectory.add('models_and_thresholds_frozen', protocol_sha256=file_sha256(output/'frozen-protocol.json'),
                   external_data_loaded=False)
    counts = stratified_counts(records['validation_clean']['targets'], args.bootstrap)
    np.savez_compressed(output/'bootstrap-counts.npz', counts=counts,
                        original_image_id=records['validation_clean']['original_image_id'])
    results = {name: save_evaluation(output, name, records[name], bundle, thresholds, counts, trajectory)
               for name in ('validation_clean', 'validation_augmented')}
    for condition, result in results.items():
        for method, old in (('C-Clean', 'C'), ('D-Clean', 'D')):
            for key in ('error_auroc', 'aurc', 'risk_at_90pct_coverage'):
                np.testing.assert_equal(result['metrics'][method][key], previous_summary['metrics'][condition][old][key])
    save_overview(output, results)
    assert_classifier_unchanged(model, state)
    verify_hashes(config['source_sha256'])
    verify_hashes(config['input_sha256'])
    finalize(output, {'results': results, 'classifier_unchanged': True, 'external_data_loaded': False,
                      'baseline_scores_identical': True, 'augmented_base_matches_previous_cache': True,
                      'training': params, 'frozen_protocol_sha256': file_sha256(output/'frozen-protocol.json')}, trajectory)


def fetch_external(directory):
    """Pin downloads to Git objects; reject tampering even when reusing local files."""
    directory.mkdir(parents=True, exist_ok=True)
    tree_url = f'https://api.github.com/repos/modestyachts/CIFAR-10.1/git/trees/{EXTERNAL_COMMIT}?recursive=1'
    with urllib.request.urlopen(tree_url, timeout=60) as response:
        tree = json.load(response)
    git_hashes = {item['path']: item['sha'] for item in tree['tree'] if item['type'] == 'blob'}
    metadata = {'commit': EXTERNAL_COMMIT, 'tree_url': tree_url, 'files': {}}
    for name in ('cifar10.1_v6_data.npy', 'cifar10.1_v6_labels.npy'):
        relative = 'datasets/'+name
        path = directory/name
        if not path.exists():
            last_error = None
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(EXTERNAL_RAW+relative, timeout=60) as response:
                        content = response.read()
                    break
                except (TimeoutError, OSError) as error:
                    last_error = error
                    print(json.dumps({'download_retry': name, 'attempt': attempt+1, 'error': str(error)}), flush=True)
            else:
                raise last_error
        else:
            content = path.read_bytes()
        blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if blob != git_hashes[relative]:
            raise ValueError(f'External Git blob mismatch: {name}')
        if not path.exists():
            with path.open('xb') as handle:
                handle.write(content)
        metadata['files'][name] = {'url': EXTERNAL_RAW+relative, 'git_blob_sha1': blob,
                                  'sha256': file_sha256(path), 'bytes': len(content)}
    return metadata


def run_external(args, output, trajectory):
    if args.development_run is None:
        raise ValueError('External evaluation requires a completed --development-run.')
    development = args.development_run.resolve()
    summary = verify_run(development)
    config = json.loads((development/'config.json').read_text())
    protocol = json.loads((development/'frozen-protocol.json').read_text())
    if (protocol['kind'] != 'round3-external-frozen-v1' or protocol['external_data_loaded'] is not False
            or file_sha256(development/'frozen-protocol.json') != summary['frozen_protocol_sha256']
            or file_sha256(development/'models.joblib') != protocol['models_sha256']
            or file_sha256(development/'config.json') != protocol['config_sha256']
            or protocol['external_commit'] != EXTERNAL_COMMIT
            or protocol['external_augmentation_seed'] != EXTERNAL_SEED):
        raise ValueError('Missing or inconsistent pre-external protocol.')
    verify_hashes(protocol['source_sha256'])
    verify_hashes(config['input_sha256'])
    for prior_run in (config['round1'], config['round2'], config['augmented_run']):
        verify_run(Path(prior_run))
    if args.device != config['device']:
        raise ValueError('Use the development inference device.')
    trajectory.add('frozen_protocol_verified_before_download', development=str(development),
                   protocol_sha256=file_sha256(development/'frozen-protocol.json'))
    dataset_dir = Path(config['data_dir'])/'cifar10.1-v6'
    metadata = fetch_external(dataset_dir)
    images = np.load(dataset_dir/'cifar10.1_v6_data.npy', allow_pickle=False)
    targets = np.load(dataset_dir/'cifar10.1_v6_labels.npy', allow_pickle=False)
    if (images.dtype != np.uint8 or images.shape != (2000, 32, 32, 3)
            or targets.shape != (2000,) or not np.issubdtype(targets.dtype, np.integer)
            or np.any(targets < 0) or np.any(targets > 9) or not np.array_equal(np.bincount(targets), [200]*10)):
        raise ValueError('Unexpected CIFAR-10.1 v6 layout/classes.')
    known = set()
    for train in (True, False):
        dataset = CIFAR10(config['data_dir'], train=train, download=False)
        known.update(hashlib.sha256(image.tobytes()).hexdigest() for image in dataset.data)
    new_hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    overlap = known.intersection(new_hashes)
    if overlap or len(set(new_hashes)) != len(images):
        raise ValueError('External pixels overlap existing CIFAR-10 or contain duplicates; evaluation stopped.')
    metadata.update(samples=2000, class_counts=np.bincount(targets).tolist(),
                    exact_overlap_with_60000_cifar10_images=0, internal_exact_duplicates=0,
                    near_duplicates='Author screening; local exact hashes do not exclude near-duplicates.')
    write_json(output/'external-source.json', metadata)
    external_config = {'kind': 'round3-external-v1', 'created_at': datetime.now().astimezone().isoformat(),
                       'development_run': str(development), 'development_manifest_sha256': file_sha256(development/'manifest.json'),
                       'protocol_sha256': file_sha256(development/'frozen-protocol.json'), 'device': args.device,
                       'bootstrap_repeats': protocol['bootstrap_repeats'], 'source_sha256': protocol['source_sha256'],
                       'input_sha256': hashes([development/'summary.json', development/'manifest.json',
                                              *[dataset_dir/name for name in metadata['files']]])}
    write_json(output/'config.json', external_config)
    trajectory.add('external_data_loaded', samples=2000, exact_overlap=0)
    model, state, bank = setup_model(config, args.device)
    bundle = joblib.load(development/'models.joblib')
    ids = np.arange(100000, 102000, dtype=np.int64)
    counts = stratified_counts(targets, protocol['bootstrap_repeats'])
    np.savez_compressed(output/'bootstrap-counts.npz', counts=counts, original_image_id=ids)
    results = {}
    for name in ('cifar10_1_clean', 'cifar10_1_augmented'):
        pixels = (torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean')
                  else augmented_pixels(images, ids, EXTERNAL_SEED))
        started = time.perf_counter()
        records = collect_features(model, bank, pixels, ids, targets, args.device,
                                   lambda n, total: trajectory.add('external_batch', condition=name, completed=n, total=total))
        trajectory.add('external_features_completed', condition=name, seconds=time.perf_counter()-started)
        results[name] = save_evaluation(output, name, records, bundle, protocol['thresholds'], counts, trajectory)
    save_overview(output, results)
    assert_classifier_unchanged(model, state)
    verify_run(development)
    verify_hashes(external_config['source_sha256'])
    verify_hashes(external_config['input_sha256'])
    finalize(output, {'results': results, 'classifier_unchanged': True, 'external_data_loaded': True,
                      'frozen_protocol_sha256': external_config['protocol_sha256'],
                      'no_post_external_fitting_or_threshold_changes': True, 'external_source': metadata}, trajectory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('development', 'external'), required=True)
    parser.add_argument('--round2', type=Path, default=ROUND2)
    parser.add_argument('--development-run', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = args.output_dir or ROOT/'outputs'/f'reliability-round3-{args.stage}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', stage=args.stage)
    try:
        with threadpool_limits(limits=4):
            (run_development if args.stage == 'development' else run_external)(args, output, trajectory)
        print(json.dumps({'stage': 'completed', 'output_dir': str(output)}), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
