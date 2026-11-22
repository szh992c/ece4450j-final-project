"""Independently check all fifteen configurations, histories, IDs and best states."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.models import build_classifier
from src.round14_data import array_digest, read_json, verify_split
from src.round14_execution import bounded_round_directory, finish_stage, start_audit


ROOT = Path(__file__).resolve().parents[1]


def audit(sources, training, output):
    output = bounded_round_directory(output)
    summary = verify_run(training)
    source = verify_run(sources)
    split = read_json(sources / 'split-manifest.json')
    partitions = verify_split(split)
    if (summary['complete_members'] != 15 or summary['total_epochs'] != 3000
            or summary['split_sha256'] != digest(sources / 'split-manifest.json')
            or summary['sources_summary_sha256'] != digest(sources / 'summary.json')):
        raise ValueError('Complete declared training scope is required.')
    trajectory = start_audit(output, 'round14-independent-training-audit-execution-v1',
                             {'sources': sources, 'training': training})
    members, original_summaries = [], []
    for group in range(1, 6):
        for offset, role in enumerate(('main', 'aux-A', 'aux-B')):
            seed = 100 * group + 42 + offset
            folder = training / f'group-{group}/{role}-{seed}'
            point = verify_run(folder)
            original_summaries.append(point)
            config = read_json(folder / 'config.json')
            required = {'kind': 'round14-trained-member-v1', 'group': group, 'role': role, 'seed': seed,
                        'epochs': 200, 'batch_size': 128, 'precision': 'float32', 'split_seed': 20261171,
                        'train_samples': source['split_counts']['train'],
                        'validation_samples': source['split_counts']['validation'],
                        'optimizer': {'name': 'SGD', 'lr': .1, 'momentum': .9, 'weight_decay': .0005},
                        'scheduler': {'name': 'CosineAnnealingLR', 'T_max': 200},
                        'normalization': {'mean': [.5] * 3, 'std': [.5] * 3},
                        'augmentation': {'implementation': 'GPU uint8 padding/crop/flip', 'padding': 4, 'crop': 32, 'flip': .5},
                        'test_data_used': False, 'fit_data_used': False, 'autocast': False,
                        'checkpoint_selection': 'highest clean Validation accuracy; earliest epoch on ties',
                        'cudnn_deterministic': True, 'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
                        'split_sha256': digest(sources / 'split-manifest.json')}
            if any(config.get(name) != value for name, value in required.items()):
                raise ValueError(f'Member {seed} differs from the fixed training recipe.')
            for filename, expected in config['source_sha256'].items():
                path = Path(filename)
                if not path.is_absolute():
                    path = ROOT / path
                if (not path.resolve().is_relative_to(ROOT) or digest(path) != expected
                        or digest(folder / 'source' / path.relative_to(ROOT)) != expected):
                    raise ValueError('Bound training source/current source/snapshot mismatch.')
            with np.load(folder / 'training-ids.npz', allow_pickle=False) as ids:
                for partition in ('train', 'validation'):
                    np.testing.assert_array_equal(ids[partition], partitions[partition])
                    if config[partition + '_ids_sha256'] != array_digest(ids[partition]):
                        raise ValueError('Actual training/validation IDs differ from recorded hash.')
            history = read_json(folder / 'history.json')
            if len(history) != 200 or [row['epoch'] for row in history] != list(range(1, 201)):
                raise ValueError('A completed member is missing an epoch.')
            for row in history:
                expected_lr = .1 * (1 + np.cos(np.pi * (row['epoch'] - 1) / 200)) / 2
                if abs(row['lr'] - expected_lr) > 1e-14:
                    raise ValueError('Actual learning-rate trajectory differs from Cosine200.')
                for name, count in [('train', required['train_samples']), ('validation', required['validation_samples'])]:
                    if (row[name]['samples'] != count or not np.isfinite(row[name]['loss'])
                            or not 0 <= row[name]['accuracy'] <= 1):
                        raise ValueError('Epoch metrics/sample cardinality are invalid.')
            best_index = max(range(200), key=lambda i: history[i]['validation']['accuracy'])
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            recovery = torch.load(folder / 'resume.pt', map_location='cpu', weights_only=False)
            if (checkpoint['config'] != config or checkpoint['epoch'] != best_index + 1
                    or checkpoint['validation'] != history[best_index]['validation']
                    or point['best_epoch'] != checkpoint['epoch'] or point['validation'] != checkpoint['validation']
                    or digest(folder / 'best.pt') != point['checkpoint_sha256']
                    or recovery['epoch'] != 200 or recovery['history'] != history or recovery['config'] != config):
                raise ValueError('Checkpoint/recovery state does not match earliest best clean validation.')
            if (recovery['best']['epoch'] != checkpoint['epoch']
                    or recovery['best']['config'] != config or recovery['best']['validation'] != checkpoint['validation']
                    or set(recovery['best']['model_state_dict']) != set(checkpoint['model_state_dict'])
                    or recovery['scheduler']['last_epoch'] != 200
                    or abs(recovery['optimizer']['param_groups'][0]['lr']) > 1e-14):
                raise ValueError('Recovery best identity or final optimizer/scheduler configuration changed.')
            model = build_classifier()
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            for name, value in checkpoint['model_state_dict'].items():
                if value.is_floating_point() and (value.dtype != torch.float32 or not torch.isfinite(value).all()):
                    raise ValueError('Checkpoint contains non-float32 or nonfinite model tensors.')
                if not torch.equal(value, recovery['best']['model_state_dict'][name]):
                    raise ValueError('Recovery best snapshot differs from the published best model.')
            members.append({'group': group, 'role': role, 'seed': seed, 'best_epoch': best_index + 1,
                            'validation_accuracy': point['validation']['accuracy'],
                            'member_summary_sha256': digest(folder / 'summary.json'),
                            'checkpoint_sha256': point['checkpoint_sha256'], 'training_seconds': point['training_seconds']})
            trajectory.add('member_audited', seed=seed)
            print({'training_audit': seed, 'best_epoch': best_index + 1}, flush=True)
            del recovery, checkpoint, model
    if (summary['members'] != original_summaries
            or summary['total_training_seconds'] != sum(point['training_seconds'] for point in original_summaries)):
        raise ValueError('Top-level training member list or total differs from the fifteen original summaries.')
    result = {'kind': 'round14-independent-training-audit-v1', 'pass': True, 'members': members,
              'complete_members': 15, 'total_epochs': 3000, 'actual_ids_and_configuration_verified': True,
              'earliest_clean_validation_best_verified': True, 'recovery_best_state_verified': True,
              'training_summary_sha256': digest(training / 'summary.json'),
              'source_summary_sha256': digest(sources / 'summary.json'), 'auditor_sha256': digest(Path(__file__))}
    finish_stage(output, result, trajectory)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(args.sources.resolve(), args.training.resolve(), args.output.resolve())
