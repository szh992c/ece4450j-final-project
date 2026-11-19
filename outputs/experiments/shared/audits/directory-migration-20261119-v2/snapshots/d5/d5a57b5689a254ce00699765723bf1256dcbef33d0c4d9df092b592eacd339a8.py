"""Train the preregistered ConfidNet-R18 head and independent encoder adaptation."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torchvision.datasets import CIFAR10

from scripts.run_confidence_heads import RUNS, cache_paths, load_records, verify_dependencies
from scripts.run_reliability_round3 import assert_classifier_unchanged, hashes, verify_hashes
from src.confidnet_baseline import (ConfidNetHead, clone_encoder, confidence_train_mode,
    frozen_teacher_forward, geometric_augmentation, normalize_pixels, tcp_loss)
from src.data import load_or_create_splits
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize
from src.models import build_classifier


ROOT = Path(__file__).resolve().parent.parent


def configure_torch():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path, head, encoder, epoch, ap, config):
    temp = path.with_suffix('.tmp.pt')
    torch.save({'head': cpu_state(head), 'encoder': cpu_state(encoder) if encoder is not None else None,
                'epoch': epoch, 'validation_ap_error': ap, 'config': config}, temp)
    temp.replace(path)


def restore_checkpoint(path, teacher, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    head = ConfidNetHead().to(device).eval()
    head.load_state_dict(checkpoint['head'], strict=True)
    encoder = None
    if checkpoint['encoder'] is not None:
        encoder = clone_encoder(teacher).to(device).eval()
        encoder.load_state_dict(checkpoint['encoder'], strict=True)
    return head, encoder, checkpoint


@torch.no_grad()
def predict(head, features, device, encoder=None, pixels=None):
    head.eval()
    if encoder is not None:
        encoder.eval()
    outputs = []
    n = len(features) if encoder is None else len(pixels)
    for start in range(0, n, 128):
        z = features[start:start+128].to(device) if encoder is None else encoder(normalize_pixels(pixels[start:start+128].to(device)))
        outputs.append(head(z).sigmoid().flatten().cpu().numpy())
    return np.concatenate(outputs)


def train(args, output, trajectory):
    verify_dependencies()
    prior = json.loads((RUNS['round2']/'config.json').read_text(encoding='utf-8'))
    checkpoint_path = Path(prior['checkpoint'])
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert state['epoch'] == 194
    assert state['config']['normalization'] == {'mean': [.5]*3, 'std': [.5]*3}
    dataset = CIFAR10(prior['data_dir'], train=True, download=False)
    split_path = Path(prior['data_dir'])/'splits/cifar10-seed42.json'
    splits = load_or_create_splits(split_path, dataset.targets, 42)
    train_ids, val_ids = np.asarray(splits['reliability_train']), np.asarray(splits['validation'])
    assert len(train_ids) == 6000 and len(val_ids) == 4000
    assert not set(train_ids)&set(val_ids) and not set(train_ids)&set(splits['classifier_train'])
    paths = cache_paths()
    records = load_records('validation_clean', paths)
    np.testing.assert_array_equal(records['original_image_id'], val_ids)
    np.testing.assert_array_equal(records['targets'], np.asarray(dataset.targets)[val_ids])
    config = {'kind': 'confidnet-r18-adaptation-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'seed': 42, 'head_epochs': 1 if args.smoke else 500, 'finetune_epochs': 1 if args.smoke else 20,
        'batch_size': 128, 'head_lr': 1e-4, 'finetune_lr': 1e-7, 'optimizer': 'Adam default betas/eps, weight_decay=0',
        'selection': 'maximum clean-validation AP-Error; strict improvement, earliest tie; FT includes epoch 0',
        'augmentation': 'online flip p=.5 followed by uniform rotation +/-15 degrees, nearest, zero fill',
        'checkpoint': str(checkpoint_path), 'data_dir': prior['data_dir'], 'device': args.device,
        'torch': str(torch.__version__), 'smoke': args.smoke, 'amp': False, 'tf32': False,
        'cudnn_deterministic': True, 'train_originals': 6000, 'validation_originals': 4000,
        'test_access_during_training': False,
        'source_sha256': hashes([Path(__file__), ROOT/'src/confidnet_baseline.py', ROOT/'src/confidnet_upstream.py',
            ROOT/'src/models.py', ROOT/'src/data.py', ROOT/'scripts/run_confidence_heads.py', ROOT/'requirements.txt']),
        'input_sha256': hashes([checkpoint_path, split_path, paths['validation_clean'], ROOT/'docs/experiments/round6-plan.md',
            *sorted((ROOT/'data/cifar-10-batches-py').glob('data_batch_*'))])}
    write_json(output/'config.json', config)
    np.savez_compressed(output/'split-ids.npz', train_ids=train_ids, validation_ids=val_ids)
    teacher = build_classifier().to(args.device).eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    pixels = torch.from_numpy(dataset.data[train_ids].transpose(0, 3, 1, 2).copy()).to(args.device)
    labels = torch.tensor(np.asarray(dataset.targets)[train_ids], device=args.device)
    val_pixels = torch.from_numpy(dataset.data[val_ids].transpose(0, 3, 1, 2).copy()).float()/255
    # Recompute clean validation features once with the exact current frozen teacher.
    val_logits, val_features = [], []
    for start in range(0, len(val_pixels), 128):
        a, b = frozen_teacher_forward(teacher, normalize_pixels(val_pixels[start:start+128].to(args.device)))
        val_logits.append(a.cpu()); val_features.append(b.cpu())
    val_logits, val_features = torch.cat(val_logits), torch.cat(val_features)
    np.testing.assert_array_equal(val_logits.argmax(1).numpy(), records['predicted_labels'])
    delta = float(np.abs(val_logits.numpy()-records['logits']).max())
    # Prior rounds used the default cuDNN TF32 setting. Class decisions must still match.
    trajectory.add('validation_reinferred', classifier_predictions_identical=True, logits_max_delta_vs_cache=delta)
    np.savez_compressed(output/'validation-teacher.npz', logits=val_logits.numpy(), pooled_features=val_features.numpy(),
                        original_image_id=val_ids, targets=records['targets'], correct=records['correct'])
    val_features = val_features.to(args.device)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    head = ConfidNetHead().to(args.device)
    encoder = None
    history = []
    for stage in ('head', 'finetune'):
        if stage == 'finetune':
            best = torch.load(output/'head-best.pt', map_location='cpu', weights_only=True)
            head.load_state_dict(best['head'], strict=True)
            encoder = clone_encoder(teacher).to(args.device)
        params = list(head.parameters())+(list(encoder.parameters()) if encoder is not None else [])
        optimizer = torch.optim.Adam(params, lr=config['head_lr' if stage == 'head' else 'finetune_lr'])
        best_ap = -1.
        epochs = config['head_epochs' if stage == 'head' else 'finetune_epochs']
        for epoch in range(0 if stage == 'finetune' else 1, epochs+1):
            started = time.perf_counter()
            loss_sum, correct_sum, seen = 0., 0, 0
            if epoch:
                confidence_train_mode(teacher, head, encoder)
                order = torch.randperm(len(pixels), device=args.device)
                for start in range(0, len(order), 128):
                    idx = order[start:start+128]
                    x = normalize_pixels(geometric_augmentation(pixels[idx]))
                    logits, z = frozen_teacher_forward(teacher, x)
                    if encoder is not None:
                        z = encoder(x)
                    optimizer.zero_grad(set_to_none=True)
                    loss = tcp_loss(logits, head(z), labels[idx])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite TCP loss.')
                    loss.backward(); optimizer.step()
                    loss_sum += loss.item()*len(idx)
                    correct_sum += int((logits.argmax(1) == labels[idx]).sum())
                    seen += len(idx)
            prob = predict(head, val_features, args.device, encoder, val_pixels)
            ap = float(average_precision_score(1-records['correct'], -prob))
            improved = ap > best_ap
            if improved:
                best_ap = ap
                save_checkpoint(output/(stage+'-best.pt'), head, encoder, epoch, ap, config)
            row = {'stage': stage, 'epoch': epoch, 'validation_ap_error': ap, 'selected': improved,
                   'train_tcp_mse': loss_sum/seen if seen else None, 'augmented_train_errors': seen-correct_sum if seen else None,
                   'seconds': time.perf_counter()-started}
            history.append(row)
            write_json(output/'history.json', history)
            trajectory.add('epoch', **row)
            if epoch <= 1 or epoch % 10 == 0 or epoch == epochs:
                print(json.dumps(row), flush=True)
            if epoch % 25 == 0 or epoch == epochs:
                save_checkpoint(output/(stage+'-last.pt'), head, encoder, epoch, ap, config)
        restored_head, restored_encoder, checkpoint = restore_checkpoint(output/(stage+'-best.pt'), teacher, args.device)
        prob = predict(restored_head, val_features, args.device, restored_encoder, val_pixels)
        assert float(average_precision_score(1-records['correct'], -prob)) == checkpoint['validation_ap_error']
        np.save(output/(stage+'-validation-confidence.npy'), prob, allow_pickle=False)
        assert_classifier_unchanged(teacher, state)
        assert all(p.grad is None for p in teacher.parameters())
        if encoder is not None:
            for key, value in encoder.state_dict().items():
                if 'running_' in key or 'num_batches_tracked' in key:
                    assert torch.equal(value.cpu(), state['model_state_dict'][key]), key
            assert any(not torch.equal(v.cpu(), state['model_state_dict'][k]) for k, v in encoder.state_dict().items())
        trajectory.add('stage_completed', stage=stage, selected_epoch=checkpoint['epoch'], best_ap=checkpoint['validation_ap_error'])
    verify_hashes(config['source_sha256']); verify_hashes(config['input_sha256'])
    selected = {stage: {k: torch.load(output/(stage+'-best.pt'), map_location='cpu', weights_only=True)[k]
                        for k in ('epoch', 'validation_ap_error')} for stage in ('head', 'finetune')}
    finalize(output, {'selected': selected, 'teacher_unchanged': True, 'batchnorm_statistics_unchanged': True,
        'checkpoint_reload_ap_identical': True, 'smoke': args.smoke, 'test_used': False,
        'validation_predictions_identical_to_prior': True, 'validation_logits_max_delta_vs_cache': delta}, trajectory)
    print(json.dumps({'training_completed': str(output), 'selected': selected}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    configure_torch()
    output = ROOT/'outputs'/f'confidnet-r18-{"smoke" if args.smoke else "train"}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    trajectory.add('started', smoke=args.smoke)
    try:
        train(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
