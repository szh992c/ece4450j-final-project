"""Freeze development decisions before final test images are loaded."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch

from .augmentation import AUGMENTATION_SETTINGS
from .asset_paths import AssetResolver
from .evaluate_baselines import file_sha256
from .experiment_utils import freeze_thresholds, score_records, verify_run
from .final_data import CONDITIONS
from .reliability_features import FEATURE_NAMES, load_reliability_cache, make_reliability_features
from .reliability_model import FIT_SETTINGS


PRIMARY_METHODS = ('MSP', 'Margin', 'RM-Clean', 'RM-Augmented')
ABLATIONS = ('RM-NoNorm', 'RM-Augmented-NoNorm')
BOOTSTRAP_METHODS = ('MSP', 'Margin', 'RM-Clean', 'RM-Augmented', *ABLATIONS)
COMPARISONS = (('RM-Clean', 'MSP'), ('RM-Clean', 'Margin'), ('RM-Augmented', 'RM-Clean'),
               ('RM-Augmented-NoNorm', 'RM-NoNorm'), ('RM-Augmented', 'RM-Augmented-NoNorm'))
SOURCE_NAMES = ('final_protocol.py', 'final_data.py', 'evaluate_final.py', 'experiment_utils.py', 'baselines.py',
                'reliability_features.py', 'reliability_model.py', 'rm_evaluation.py', 'train_reliability.py',
                'prepare_reliability_data.py', 'models.py', 'evaluate_baselines.py', 'validation_cache.py', 'data.py')
POLICIES = {
    'conditions': list(CONDITIONS), 'samples_per_condition': 10000,
    'primary_methods': list(PRIMARY_METHODS), 'ablations': list(ABLATIONS),
    'primary_metric': 'error_auroc', 'correctness_label_for_error': 0, 'auroc_positive_target': 1,
    'error_scores': {'MSP': '1-MSP', 'Margin': '-margin', 'RM': '1-P(correct)'},
    'rq2': 'Equal-weight mean of AUROC(RM-Augmented)-AUROC(RM-Clean) over the 12 corruption conditions.',
    'macro_undefined': 'If any condition metric is undefined, its complete macro-average is undefined; never omit silently.',
    'aurc': 'Right-endpoint mean of prefix risk at k/n, k=1..n; uniform expected ordering within exact score ties.',
    'ece': '15 equal-width bins on [0,1], left-inclusive; probability 1 in last bin; empty bins skipped.',
    'threshold': 'Clean Validation only; accept error_score <= frozen cutoff; target coverage .90; exact ties all accepted.',
    'zero_acceptance': 'Risk is null with an explicit reason.',
    'bootstrap': {'repeats': 2000, 'seed': 20261114, 'method_order': list(BOOTSTRAP_METHODS),
                  'sampling': 'Paired original IDs with replacement within true-class strata; identical counts across all conditions and methods.',
                  'ci': '95% percentile; fixed trained classifier and RMs; no multiple-comparison correction.'},
    'representative_rc': ['clean', 'gaussian_noise-3', 'motion_blur-3', 'fog-3'],
    'case_selection': {'order': 'Declared condition order, then ascending original ID; skip previously selected original IDs.',
                       'categories': ['wrong_MSP_at_least_099', 'wrong_MSP_accept_RMClean_reject',
                                      'wrong_MSP_accept_RMClean_accept', 'correct_RMClean_reject',
                                      'wrong_RMClean_accept_RMAugmented_reject', 'wrong_RMClean_reject_RMAugmented_accept'],
                       'empty_category': 'Report no matching case; do not replace the predicate.'},
    'demo_default': 'RM-Clean', 'normalization': {'mean': [.5] * 3, 'std': [.5] * 3},
}


def payload_digest(content):
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def save_protocol(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump({**content, 'payload_sha256': payload_digest(content)}, handle, indent=2, allow_nan=False)
        handle.write('\n')


def load_protocol(path):
    content = json.loads(path.read_text(encoding='utf-8'))
    digest = content.pop('payload_sha256', None)
    if content.get('kind') != 'frozen-final-v1' or payload_digest(content) != digest:
        raise ValueError('Frozen protocol is unsupported or its content changed.')
    return content


def verify_assets(protocol):
    if protocol.get('policies') != POLICIES or protocol.get('final_test_data_used') is not False:
        raise ValueError('Final evaluation must use the predeclared policies.')
    headers = ('checkpoint', 'checkpoint_sha256', 'model_run', 'train_cache', 'split_manifest',
               'thresholds', 'input_sha256', 'source_sha256', 'fit_settings', 'augmentation', 'feature_names')
    if any(key not in protocol for key in headers):
        raise ValueError('The protocol is missing required frozen assets or settings.')
    run = Path(protocol['model_run'])
    checkpoint = Path(protocol['checkpoint'])
    resolver = AssetResolver(protocol.get('relocation', {}).get('new_root', Path(__file__).absolute().parent.parent))
    logical_bindings = protocol.get('relocation', {})
    inputs = logical_bindings.get('logical_input_sha256', protocol['input_sha256'])
    sources = logical_bindings.get('logical_source_sha256', protocol['source_sha256'])
    required_inputs = [checkpoint, checkpoint.parent/'source-hashes.json', Path(protocol['train_cache']),
                       Path(protocol['split_manifest']), run/'models.joblib', run/'models.json', run/'manifest.json',
                       run/'thresholds.json', run/'validation_clean'/'records.npz']
    required_sources = [resolver.root / 'src' / name for name in SOURCE_NAMES]
    required_sources.append(resolver.root / 'requirements.txt')
    try:
        for path in required_inputs:
            resolver.expected(inputs, path)
        for path in required_sources:
            resolver.expected(sources, path)
        checkpoint_bound = resolver.expected(inputs, checkpoint)
    except ValueError as error:
        raise ValueError('The classifier, model files or required sources are not bound to frozen hashes.') from error
    if checkpoint_bound != protocol['checkpoint_sha256']:
        raise ValueError('The classifier, model files or required sources are not bound to frozen hashes.')
    if (protocol['fit_settings'] != FIT_SETTINGS or protocol['augmentation'] != AUGMENTATION_SETTINGS
            or tuple(protocol['feature_names']) != FEATURE_NAMES):
        raise ValueError('The frozen feature or training settings changed.')
    for group in ('input_sha256', 'source_sha256'):
        for path, expected in protocol[group].items():
            resolver.resolve(path, expected, source_snapshot=group == 'source_sha256')
        old = inputs if group == 'input_sha256' else sources
        for path, expected in old.items():
            original = resolver.resolve(path, expected, source_snapshot=group == 'source_sha256')
            matched = [(name, checksum) for name, checksum in protocol[group].items()
                       if checksum == expected and resolver.resolve(name, checksum, source_snapshot=group == 'source_sha256').samefile(original)]
            if len(matched) != 1:
                raise ValueError('A rebound path/digest does not match its original logical binding.')
        if len(protocol[group]) != len(old):
            raise ValueError('Path rebinding added or removed historical asset bindings.')
    if protocol['thresholds'] != json.loads((run/'thresholds.json').read_text(encoding='utf-8')):
        raise ValueError('Inline thresholds differ from the frozen clean Validation cutoffs.')
    resolver.verify_execution(sources)


def freeze(args):
    summary = verify_run(args.model_run)
    config = json.loads((args.model_run / 'config.json').read_text(encoding='utf-8'))
    if config['settings'] != AUGMENTATION_SETTINGS or summary.get('final_test_evaluated') is not False:
        raise ValueError('Expected the pre-test light/moderate augmented development run.')
    for path, expected in config['input_sha256'].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f'Development input changed: {path}')
    train, provenance = load_reliability_cache(args.train_cache)
    checkpoint_sha = file_sha256(args.checkpoint)
    if checkpoint_sha != provenance['checkpoint_sha256'] or config['input_sha256'].get(str(args.checkpoint.resolve())) != checkpoint_sha:
        raise ValueError('Development models and final evaluation must share the classifier.')
    if config['input_sha256'].get(str(args.train_cache.resolve())) != file_sha256(args.train_cache):
        raise ValueError('Unexpected Reliability Train cache.')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    training = checkpoint['config']
    if (training['mode'] != 'train' or training['train_samples'] != 40000 or training['validation_samples'] != 4000
            or training['normalization'] != POLICIES['normalization']):
        raise ValueError('Expected the full CIFAR-adapted classifier and frozen preprocessing.')
    split_path = args.data_dir / 'splits' / f"cifar10-seed{training['seed']}.json"
    split = json.loads(split_path.read_text(encoding='utf-8'))['indices']
    if not np.array_equal(train['original_image_id'], split['reliability_train']):
        raise ValueError('RM training originals do not match the saved split.')
    source_manifest = args.checkpoint.parent / 'source-hashes.json'
    for entry in json.loads(source_manifest.read_text(encoding='utf-8-sig')):
        source = Path(entry['Path'])
        if file_sha256(source).lower() != entry['Hash'].lower():
            raise ValueError(f'Classifier source or split changed: {source}')
    bundle = joblib.load(args.model_run / 'models.joblib')
    if (bundle['settings'] != FIT_SETTINGS or tuple(bundle['feature_names']) != FEATURE_NAMES
            or set(bundle['models']) != set(BOOTSTRAP_METHODS[2:])
            or bundle['scaler'].n_samples_seen_ != 6000
            or bundle['augmented_training']['weight_sum'] != 6000
            or bundle['augmented_training']['per_original_total_weight'] != 1):
        raise ValueError('Model, scaler or controlled weighting differs from the approved plan.')
    np.testing.assert_allclose(bundle['scaler'].mean_, train['features'].mean(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(bundle['scaler'].scale_, train['features'].std(axis=0), rtol=0, atol=1e-12)
    for name, model in bundle['models'].items():
        expected_columns = [0, 1, 2] if name.endswith('NoNorm') else [0, 1, 2, 3]
        if (any(model.get_params()[key] != value for key, value in FIT_SETTINGS.items())
                or bundle['feature_indices'][name] != expected_columns or not np.array_equal(model.classes_, [0, 1])
                or model.n_iter_.max() >= FIT_SETTINGS['max_iter']):
            raise ValueError(f'Invalid or unconverged model: {name}')
    for key, expected in {'clean_records': 6000, 'augmented_records': 6000, 'per_record_weight': .5,
                          'scaler_refitted': False, 'clean_errors': int((1 - train['correct']).sum())}.items():
        if bundle['augmented_training'][key] != expected:
            raise ValueError(f'Uncontrolled augmented training setting: {key}')
    validation_path = args.model_run / 'validation_clean' / 'records.npz'
    with np.load(validation_path, allow_pickle=False) as saved:
        validation = {key: saved[key].copy() for key in ('original_image_id', 'targets', 'logits', 'pooled_features', 'features', 'correct')}
        cached_scores, cached_names = saved['error_scores'].copy(), list(saved['score_names'])
    if (not np.array_equal(validation['original_image_id'], split['validation'])
            or len(validation['correct']) != 4000
            or np.intersect1d(train['original_image_id'], validation['original_image_id']).size
            or float(validation['correct'].mean()) != checkpoint['validation']['accuracy']):
        raise ValueError('Wrong Validation originals or classifier predictions.')
    np.testing.assert_array_equal(validation['correct'], validation['logits'].argmax(axis=1) == validation['targets'])
    np.testing.assert_array_equal(validation['features'], make_reliability_features(validation['logits'], validation['pooled_features']))
    scores, _, _ = score_records(bundle, validation)
    np.testing.assert_array_equal(np.column_stack([scores[name] for name in cached_names]), cached_scores)
    thresholds = freeze_thresholds(scores, validation['correct'])
    if thresholds != json.loads((args.model_run / 'thresholds.json').read_text(encoding='utf-8')):
        raise ValueError('Stored cutoffs do not reproduce clean Validation selection.')
    inputs = [args.checkpoint, args.train_cache, split_path, source_manifest,
              args.model_run / 'models.joblib', args.model_run / 'models.json', args.model_run / 'manifest.json',
              args.model_run / 'thresholds.json', validation_path]
    source_paths = [Path(__file__).with_name(name) for name in SOURCE_NAMES]
    source_paths.append(Path(__file__).resolve().parent.parent/'requirements.txt')
    protocol = {'kind': 'frozen-final-v1', 'created_at': datetime.now().astimezone().isoformat(),
                'final_test_data_used': False, 'policies': POLICIES, 'thresholds': thresholds,
                'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': checkpoint_sha,
                'checkpoint_epoch': checkpoint['epoch'], 'model_run': str(args.model_run.resolve()),
                'train_cache': str(args.train_cache.resolve()), 'split_manifest': str(split_path.resolve()),
                'feature_names': FEATURE_NAMES, 'fit_settings': FIT_SETTINGS, 'augmentation': AUGMENTATION_SETTINGS,
                'input_sha256': {str(path.resolve()): file_sha256(path) for path in inputs},
                'source_sha256': {str(path.resolve()): file_sha256(path) for path in source_paths},
                'environment': {'python': sys.version, **{name: importlib.metadata.version(name) for name in
                                ('numpy', 'scipy', 'scikit-learn', 'torch', 'torchvision', 'joblib', 'matplotlib')}}}
    verify_assets(protocol)
    save_protocol(args.output, protocol)
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-run', type=Path, required=True)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = freeze(args)
    print(json.dumps({'protocol': str(args.output), 'conditions': protocol['policies']['conditions'],
                      'checkpoint_epoch': protocol['checkpoint_epoch'], 'final_test_data_used': False}, indent=2))


if __name__ == '__main__':
    main()
