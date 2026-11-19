"""Prepare seeded light/moderate views, train weighted RM, and evaluate development data."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from .augmented_model import fit_augmented_models
from .evaluate_baselines import file_sha256, write_csv, write_json
from .experiment_utils import Trajectory, export_condition, export_models, finalize, freeze_thresholds, infer_records, verify_run
from .models import build_classifier
from .reliability_features import load_reliability_cache
from .rm_evaluation import BOOTSTRAP_METRICS, paired_bootstrap
from .validation_cache import array_sha256


class AugmentedDataset:
    def __init__(self, dataset, ids, seed):
        self.dataset, self.ids = dataset, np.asarray(ids)
        self.plans = [make_augmentation_plan(int(idx), seed) for idx in ids]
        self.pixel_hashes = [None] * len(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        idx = int(self.ids[index])
        pixels = apply_augmentation(self.dataset.data[idx], self.plans[index])
        self.pixel_hashes[index] = array_sha256(pixels.numpy())
        return pixels * 2 - 1, self.dataset.targets[idx]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-run', type=Path, required=True)
    parser.add_argument('--train-cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--design', type=Path, required=True, help='Visually checked augmentation design directory.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args(argv)
    output = args.output_dir or Path('outputs') / f'rm-augmented-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Augmented RM training and development; no final test data.')
    try:
        verify_run(args.clean_run)
        design = json.loads((args.design / 'settings.json').read_text())
        if design['settings'] != AUGMENTATION_SETTINGS or not (args.design / 'visual-check.json').is_file():
            raise ValueError('Augmentation settings must match the visually checked design.')
        clean, provenance = load_reliability_cache(args.train_cache)
        bundle = joblib.load(args.clean_run / 'models.joblib')
        checkpoint_hash = file_sha256(args.checkpoint)
        if checkpoint_hash != provenance['checkpoint_sha256'] or bundle['scaler'].n_samples_seen_ != 6000:
            raise ValueError('Wrong classifier or clean scaler.')
        if bundle['input_sha256'].get(str(args.train_cache.resolve())) != file_sha256(args.train_cache):
            raise ValueError('Clean RM was not trained on this feature cache.')
        with np.load(args.clean_run / 'validation-features.npz', allow_pickle=False) as saved:
            validation = {name: saved[name].copy() for name in saved.files if name != 'feature_names'}
        validation['predicted_labels'] = validation['logits'].argmax(axis=1)
        if np.intersect1d(clean['original_image_id'], validation['original_image_id']).size:
            raise ValueError('Reliability Train and Validation overlap.')
        inputs = {str(p.resolve()): file_sha256(p) for p in
                  [args.train_cache, args.checkpoint, args.clean_run / 'models.joblib', args.design / 'settings.json']}
        config = {'created_at': datetime.now().astimezone().isoformat(), 'input_sha256': inputs,
                  'settings': AUGMENTATION_SETTINGS, 'per_record_weight': .5, 'weight_sum': 6000,
                  'scaler_refitted': False, 'final_test_evaluated': False,
                  'design_path': str(args.design.resolve()),
                  'source_sha256': {name: file_sha256(Path(__file__).with_name(name)) for name in
                                   ['augmentation.py', 'augmented_model.py', 'train_augmented.py', 'experiment_utils.py']}}
        write_json(output / 'config.json', config)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model = build_classifier()
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.to(device)
        dataset = CIFAR10(args.data_dir, train=True, download=False)
        augmented = {}
        for split, original, seed in [('train', clean, AUGMENTATION_SETTINGS['train_seed']),
                                      ('validation', validation, AUGMENTATION_SETTINGS['validation_seed'])]:
            ids = original['original_image_id']
            if not np.array_equal(np.asarray(dataset.targets)[ids], original['targets']):
                raise ValueError('Augmentation original labels mismatch.')
            views = AugmentedDataset(dataset, ids, seed)
            arrays = infer_records(model, checkpoint['model_state_dict'], views, ids, original['targets'],
                                    device, trajectory, f'{split}_augmented')
            augmented[split] = arrays
            np.savez_compressed(output / f'{split}-augmented.npz', **arrays)
            write_csv(output / f'{split}-augmentations.csv', [
                {'row': i, 'original_image_id': int(ids[i]), 'kind': plan['kind'],
                 'parameters_json': json.dumps(plan, sort_keys=True), 'pixels_sha256': views.pixel_hashes[i],
                 'clean_correct': int(original['correct'][i]), 'augmented_correct': int(arrays['correct'][i])}
                for i, plan in enumerate(views.plans)])
            trajectory.add('augmented_records_ready', split=split, samples=len(ids),
                           errors=int((1 - arrays['correct']).sum()), kinds=dict(Counter(p['kind'] for p in views.plans)))
        fitted = fit_augmented_models(bundle, clean, augmented['train'])
        np.testing.assert_array_equal(fitted['scaler'].mean_, bundle['scaler'].mean_)
        np.testing.assert_array_equal(fitted['scaler'].scale_, bundle['scaler'].scale_)
        export_models(fitted, output, validation['features'])
        trajectory.add('models_fitted', **fitted['augmented_training'])
        clean_scores, clean_metrics = export_condition(output, 'validation_clean', fitted, validation)
        thresholds = freeze_thresholds(clean_scores, validation['correct'])
        write_json(output / 'thresholds.json', thresholds)
        shifted_scores, shifted_metrics = export_condition(output, 'validation_augmented', fitted, augmented['validation'], thresholds)
        comparisons = {}
        for condition, arrays, scores in [('clean', validation, clean_scores),
                                          ('augmented', augmented['validation'], shifted_scores)]:
            pair = {name: scores[name] for name in ['RM-Clean', 'RM-Augmented']}
            draws, info = paired_bootstrap(arrays['correct'], pair, arrays['targets'], repeats=args.bootstrap)
            comparisons[condition] = {'bootstrap': info,
                                      'delta_augmented_minus_clean': {metric: {
                                          'delta': (clean_metrics if condition == 'clean' else shifted_metrics)['methods']['RM-Augmented'][metric]
                                                   - (clean_metrics if condition == 'clean' else shifted_metrics)['methods']['RM-Clean'][metric],
                                          'ci95': np.quantile(draws[:, 1, i] - draws[:, 0, i], [.025, .975]).tolist()}
                                          for i, metric in enumerate(BOOTSTRAP_METRICS)}}
        write_json(output / 'development-comparisons.json', comparisons)
        for path, expected in inputs.items():
            if file_sha256(Path(path)) != expected:
                raise RuntimeError('An input changed during augmented training.')
        summary = {'training': fitted['augmented_training'], 'clean_validation': clean_metrics,
                   'augmented_validation': shifted_metrics, 'comparisons': comparisons,
                   'models': list(fitted['models']), 'final_test_evaluated': False}
        finalize(output, summary, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), 'training': summary['training'],
                      'clean_validation_accuracy': clean_metrics['accuracy'],
                      'augmented_validation_accuracy': shifted_metrics['accuracy'],
                      'comparisons': comparisons}, indent=2), flush=True)


if __name__ == '__main__':
    main()
