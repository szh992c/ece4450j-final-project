"""Serial round15 teachers and auxiliaries, with verified OOF predictions and weights."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import array_digest, read_json
from src.round14_execution import gpu_settings
from src.round14_pipeline import paired_images
from src.round15_data import difficulty_weights
from src.round15_execution import (ROOT, BASE, SOURCES, bindings, completed, start, complete, load_npz,
                                   save_npz, run_child, WakeGuard)
from src.round15_training import build, predict


def teacher_path(training, group, fold):
    return training / f'group-{group}/teacher-fold-{fold}-{10000 * group + 100 * fold + 42}'


def auxiliary_path(training, group, role):
    return training / f'group-{group}/{role}-{100 * group + 43}'


def member(preparation, training, group, role, fold=0, weights=None):
    seed = 10000 * group + 100 * fold + 42 if role == 'teacher' else 100 * group + 43
    output = teacher_path(training, group, fold) if role == 'teacher' else auxiliary_path(training, group, role)
    if (output / 'summary.json').exists():
        summary = completed(output)
        if (summary['group'] != group or summary['seed'] != seed or summary['role'] != role
                or summary['epochs'] != 200 or summary['kind'] != 'round15-trained-member-v1'):
            raise ValueError('Completed teacher/auxiliary is not an approved formal round15 member.')
        return summary
    arguments = ['--group', group, '--seed', seed, '--role', role, '--fold', fold,
                 '--preparation', preparation, '--output', output]
    if weights is not None:
        arguments += ['--weights', weights]
    if output.exists():
        arguments += ['--resume']
    run_child('scripts.train_member_round15', arguments,
              BASE / f'audits/commands/training/group-{group}-{role}-{fold}')
    return completed(output)


def cross_predict(preparation, training, group):
    output = training / f'group-{group}/oof-weights'
    summaries = {fold: completed(teacher_path(training, group, fold)) for fold in (1, 2, 3)}
    config = {'kind': 'round15-OOF-difficulty-v1', 'group': group,
              'split_sha256': digest(SOURCES / 'split-manifest.json'),
              'fold_manifest_sha256': digest(preparation / 'partition-manifest.json'),
              'teacher_checkpoints_sha256': {str(fold): summary['checkpoint_sha256'] for fold, summary in summaries.items()},
              'source_sha256': bindings([ROOT / 'scripts/train_pipeline_round15.py', ROOT / 'src/round15_training.py',
                                        ROOT / 'src/round15_data.py', ROOT / 'src/round14_pipeline.py',
                                        ROOT / 'src/augmentation.py', ROOT / 'src/round15_execution.py'])}
    if (output / 'summary.json').exists():
        completed(output, config)
        return output / 'sample-weights.npz'
    trajectory = start(output, config)
    with np.load(preparation / 'train-folds.npz', allow_pickle=False) as saved:
        ids, targets, groups, folds = [saved[name].copy() for name in ('ids', 'targets', 'groups', 'folds')]
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    if not np.array_equal(np.asarray(data.targets)[ids], targets):
        raise ValueError('OOF prediction true labels differ from the folded original labels.')
    result = np.empty((2, len(ids), 10), np.float32)
    records = []
    gpu_settings()
    for fold in (1, 2, 3):
        directory = teacher_path(training, group, fold)
        summary = summaries[fold]
        if (summary['fold'] != fold or summary['selected_epoch'] != 200
                or summary['validation_samples'] != 0 or summary['predicted_fold_used_for_selection']):
            raise ValueError('Teacher selected a checkpoint using a held-out fold or did not finish epoch 200.')
        rows = np.flatnonzero(folds == fold)
        train_rows = np.flatnonzero(folds != fold)
        with np.load(directory / 'training-ids.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['train'], ids[train_rows])
            np.testing.assert_array_equal(saved['excluded_fold'], ids[rows])
            if saved['validation'].size:
                raise ValueError('OOF teacher must not use any checkpoint validation fold.')
        if set(map(int, groups[rows])) & set(map(int, groups[train_rows])):
            raise ValueError('An OOF teacher has seen the held-out near-duplicate component.')
        checkpoint = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
        model = build('ResNet-18').to('cuda')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        images = paired_images(data.data[ids[rows]], ids[rows])
        for view in range(2):
            result[view, rows], _ = predict(model, images[view])
        records.append({'fold': fold, 'seed': summary['seed'], 'epoch': 200, 'predicted_originals': len(rows),
                        'train_originals': len(train_rows), 'predicted_ids_sha256': array_digest(ids[rows]),
                        'train_ids_sha256': array_digest(ids[train_rows]), 'groups_disjoint': True})
        trajectory.add('fold_predicted', **records[-1])
        print({'event': 'OOF_predicted', 'group': group, **records[-1]}, flush=True)
        del model, images
        torch.cuda.empty_cache()
    save_npz(output / 'teacher-predictions.npz', {'ids': ids, 'targets': targets, 'groups': groups,
             'folds': folds, 'logits': result}, {'group': group, 'out_of_fold_verified': True,
                                               'teacher_checkpoints_sha256': config['teacher_checkpoints_sha256']})
    weights = difficulty_weights(ids, targets, result)
    metadata = {'group': group, 'split_sha256': config['split_sha256'], 'out_of_fold_verified': True,
                'teacher_checkpoints_sha256': config['teacher_checkpoints_sha256'],
                'teacher_prediction_sha256': digest(output / 'teacher-predictions.npz'),
                'difficulty': 'mean(two views 1-p_true); top ceil(20% class) raw 3 vs 1; class mean 1',
                'augmentation_seed': 20261155, 'fold_records': records}
    save_npz(output / 'sample-weights.npz', {**weights, 'groups': groups, 'folds': folds}, metadata)
    loaded, _ = load_npz(output / 'sample-weights.npz')
    np.testing.assert_array_equal(loaded['weights'], weights['weights'])
    summary = {'kind': config['kind'], 'group': group, 'train_samples': len(ids),
               'out_of_fold_verified': True, 'teacher_checkpoints_sha256': config['teacher_checkpoints_sha256'],
               'sample_weights_sha256': digest(output / 'sample-weights.npz'), 'fold_records': records,
               'hard_per_class': [int(weights['hard'][targets == c].sum()) for c in range(10)],
               'mean_weight_per_class': [float(weights['weights'][targets == c].mean()) for c in range(10)]}
    complete(output, summary, trajectory)
    return output / 'sample-weights.npz'


def train_groups(preparation, training, groups, variant='both'):
    completed(preparation)
    results = {}
    with WakeGuard():
        for group in groups:
            if variant in ('both', 'weighted'):
                teachers = [member(preparation, training, group, 'teacher', fold) for fold in (1, 2, 3)]
                weights = cross_predict(preparation, training, group)
                weighted = member(preparation, training, group, 'weighted', weights=weights)
                results[f'group-{group}-weighted'] = {'teachers': teachers, 'auxiliary': weighted}
            if variant in ('both', 'light'):
                results[f'group-{group}-light'] = member(preparation, training, group, 'light')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--groups', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--variant', choices=('both', 'weighted', 'light'), default='both')
    args = parser.parse_args()
    train_groups(args.preparation.resolve(), args.training.resolve(), args.groups, args.variant)
