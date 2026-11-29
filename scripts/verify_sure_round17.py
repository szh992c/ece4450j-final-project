"""Reverify actual weights, paired inputs, random sampling and delivery receipts."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.audit_sure_round17 import independent_metrics, assert_metrics
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import gpu_settings
from src.round15_execution import verify_bindings
from src.round15_training import predict
from src.round17_execution import ROOT, DOCS, SOURCES, bindings, bounded, start, complete, completed, load_npz, WakeGuard
from src.sure_training import build_sure
from src.sure_extensions import VARIANTS


def verify(run_root, output):
    run_root, output = Path(run_root), bounded(output)
    pilot_gate = completed(run_root / 'pilot-gate')
    full_done = (run_root / 'full-gate/summary.json').exists()
    if pilot_gate['gate']['proceed'] and not full_done:
        raise ValueError('Verification requires the complete full phase selected by the fixed pilot gate.')
    config = {'kind': 'round17-actual-weights-and-sampling-verification-v1',
              'pilot_gate_sha256': digest(run_root / 'pilot-gate/summary.json'), 'full_done': full_done,
              'source_sha256': bindings([Path(__file__), ROOT / 'scripts/audit_sure_round17.py',
                                         ROOT / 'src/augmentation.py', ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    all_receipts, state_checks, replay_checks = [], [], []
    bn_controls = []
    for summary_path in sorted(run_root.rglob('summary.json')):
        if 'source' in summary_path.relative_to(run_root).parts:
            continue
        completed(summary_path.parent)
        all_receipts.append(summary_path.parent.relative_to(ROOT).as_posix())
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as original:
        true_labels = original['targets']
    source_pixels = np.load(SOURCES / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False)
    gpu_settings()
    phases = ['pilot', 'full'] if full_done else ['pilot']
    with WakeGuard():
        for phase in phases:
            variants = list(VARIANTS) if phase == 'pilot' else ['ce', 'combined']
            for seed in (142, 242):
                history_reference = None
                configuration_reference = None
                for variant in variants:
                    training = run_root / phase / 'training' / variant / f'seed-{seed}'
                    summary = completed(training)
                    actual_config = read_json(training / 'config.json')
                    identifiers, _ = load_npz(training / 'training-ids.npz')
                    history = read_json(training / 'history.json')
                    if phase == 'pilot':
                        np.testing.assert_array_equal(np.bincount(identifiers['train_targets'], minlength=10),
                                                      np.full(10, actual_config['train_samples'] // 10))
                    for key in ('train', 'validation'):
                        np.testing.assert_array_equal(identifiers[f'{key}_targets'], true_labels[identifiers[key]])
                    if history_reference is None:
                        history_reference = history
                        configuration_reference = actual_config
                    else:
                        for key in ('initial_state_sha256', 'train_ids_sha256', 'validation_ids_sha256'):
                            assert actual_config[key] == configuration_reference[key]
                        for row, reference in zip(history, history_reference):
                            for key in ('rng_before', 'rng_after', 'first_batch_sha256'):
                                assert row['train'][key] == reference['train'][key]
                            assert row['rng_after_epoch'] == reference['rng_after_epoch']
                    online = torch.load(training / 'last-online.pt', map_location='cpu', weights_only=True)
                    swa = torch.load(training / 'last-swa.pt', map_location='cpu', weights_only=True)
                    model = build_sure().to('cuda')
                    batches = math.ceil(actual_config['train_samples'] / actual_config['recipe']['batch_size'])
                    bn_names = [name for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)]
                    for name in bn_names:
                        key = name + '.num_batches_tracked'
                        assert int(online['model_state_dict'][key]) == batches * actual_config['sam_bn_forwards_per_batch'] * actual_config['recipe']['epochs']
                        assert int(swa['model_state_dict']['module.' + key]) == batches
                    assert int(swa['model_state_dict']['n_averaged']) == actual_config['recipe']['epochs'] - actual_config['recipe']['swa_start']
                    selected = torch.load(training / 'best.pt', map_location='cpu', weights_only=True)
                    model.load_state_dict(selected['model_state_dict'], strict=True)
                    model.eval().requires_grad_(False)
                    state_before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    state_checks.append({'phase': phase, 'variant': variant, 'seed': seed, 'bn_layers': len(bn_names),
                                         'online_bn_forward_count': batches * actual_config['sam_bn_forwards_per_batch'] * actual_config['recipe']['epochs'],
                                         'swa_bn_batches': batches, 'selected_epoch': selected['epoch'],
                                         'checkpoint_sha256': digest(training / 'best.pt')})
                    if phase == 'pilot':
                        evaluation = run_root / 'pilot/evaluation' / variant / f'seed-{seed}'
                        saved, metadata = load_npz(evaluation / 'logits.npz')
                        expected, _ = independent_metrics(saved['ids'], saved['targets'], logits=saved['logits'])
                        assert_metrics(completed(evaluation)['metrics'], expected)
                        ids = saved['ids'][:128]
                        clean = np.ascontiguousarray(source_pixels[ids].transpose(0, 3, 1, 2), dtype=np.float32) / 255.
                        augmented = np.stack([apply_augmentation(image, make_augmentation_plan(int(original_id), 20261196)).numpy()
                                              for image, original_id in zip(source_pixels[ids], ids)])
                        for view, inputs in enumerate((clean, augmented)):
                            actual, _ = predict(model, torch.from_numpy(inputs), batch_size=128)
                            np.testing.assert_array_equal(actual, saved['logits'][view, :len(ids)])
                        replay_checks.append({'phase': phase, 'variant': variant, 'seed': seed, 'prediction_events': 2 * len(ids),
                                              'saved_logits_bitwise_equal': True, 'paired_seed': 20261196})
                    for name, tensor in model.state_dict().items():
                        assert torch.equal(tensor.cpu(), state_before[name])
                    del model, selected, online, swa
        for seed in (142, 242):
            sure_directory = run_root / 'pilot/training/sure' / f'seed-{seed}'
            bn_directory = run_root / 'pilot/training/bn' / f'seed-{seed}'
            sure_online = torch.load(sure_directory / 'last-online.pt', map_location='cpu', weights_only=True)['model_state_dict']
            bn_online = torch.load(bn_directory / 'last-online.pt', map_location='cpu', weights_only=True)['model_state_dict']
            sure_swa = torch.load(sure_directory / 'last-swa.pt', map_location='cpu', weights_only=True)['model_state_dict']
            bn_swa = torch.load(bn_directory / 'last-swa.pt', map_location='cpu', weights_only=True)['model_state_dict']
            names = dict(build_sure().named_parameters())
            if any(not torch.equal(sure_online[name], bn_online[name]) for name in names):
                raise ValueError('BN-only control changed trainable parameter updates relative to SURE.')
            if any(not torch.equal(value, bn_swa[name]) for name, value in sure_swa.items()):
                raise ValueError('Train-only SWA BN control should retain the identical SURE SWA state.')
            bn_controls.append({'seed': seed, 'trainable_parameter_tensors_bitwise_equal': len(names),
                                'entire_swa_state_bitwise_equal': True,
                                'online_extra_bn_forward_count': int(bn_online['bn1.num_batches_tracked']) - int(sure_online['bn1.num_batches_tracked'])})
    frozen = read_json(ROOT / 'outputs/experiments/round14/runs/continuation-20261121/config.json')
    verify_bindings(frozen['source_sha256'])
    write_json(output / 'state-checks.json', state_checks)
    write_json(output / 'weight-replays.json', replay_checks)
    write_json(output / 'bn-controls.json', bn_controls)
    write_json(output / 'verified-receipts.json', all_receipts)
    return complete(output, {'kind': config['kind'], 'pass': True, 'verified_receipts': len(all_receipts),
                             'training_runs_checked': len(state_checks),
                             'actual_selected_weight_prediction_events_replayed': sum(row['prediction_events'] for row in replay_checks),
                             'all_ablation_initializations_ids_sampling_and_rng_match': True,
                             'actual_online_and_swa_bn_states_verified': True,
                             'replayed_saved_logits_bitwise_equal': True,
                             'historical_frozen_source_bindings_verified': len(frozen['source_sha256'])}, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.run, args.output)
