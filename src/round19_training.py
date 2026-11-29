"""Round19 checkpoint training and sealed round17 baseline reuse."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, SWALR

from scripts.train_ensemble_member import run_batches, state_digest
from .cinic_confirmation import digest
from .deep_ensemble import normalize_cifar
from .evaluate_baselines import write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .round14_data import array_digest, read_json
from .round15_execution import ROOT, SOURCES, WakeGuard, bindings, load_npz, save_npz, verify_bindings
from .round17_evaluation import model_from_training
from .round17_training import configure_gpu, training_data, training_sources
from .sure_extensions import RandomStreams, phase_recipe, restore_resume, save_resume, update_swa_bn
from .sure_round19 import HIGH_THRESHOLDS, SETTINGS, build_variant, train_epoch
from .sure_training import CorrectnessHistory


BASE = ROOT / 'outputs/experiments/round19'
ROUND17 = ROOT / 'outputs/experiments/round17/runs/experiment-20261129/pilot'
PLAN = ROOT / 'docs/experiments/round19/plan.md'


def training_bindings():
    return bindings([*training_sources(), PLAN, Path(__file__), ROOT / 'src/sure_round19.py',
                     ROOT / 'src/round17_evaluation.py', ROOT / 'scripts/run_sure_round19.py',
                     ROOT / 'requirements.txt'])


def stage(output, config, resume=False):
    verify_bindings(config['source_sha256'])
    if resume:
        if read_json(output / 'config.json') != config or (output / 'summary.json').exists():
            raise ValueError('Resume requires the original configuration and an incomplete stage.')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        for name, expected in config['source_sha256'].items():
            target = output / 'source' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
            if digest(target) != expected:
                raise ValueError(f'Execution snapshot changed: {name}')
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        trajectory.sequence = max(json.loads(line)['sequence']
                                  for line in trajectory.path.read_text(encoding='utf-8').splitlines())
    return trajectory


def finish(output, config, summary, trajectory):
    verify_bindings(config['source_sha256'])
    finalize(output, summary, trajectory)
    return verify_run(output)


def device_arrays(data, targets, ids):
    pixels = np.ascontiguousarray(data.data[ids].transpose(0, 3, 1, 2))
    return torch.as_tensor(pixels, device='cuda'), torch.as_tensor(targets[ids], device='cuda')


def data_arrays(_data, targets, groups, train_ids, val_ids):
    return {'train': train_ids, 'validation': val_ids,
            'train_targets': targets[train_ids], 'validation_targets': targets[val_ids],
            'train_groups': groups[train_ids], 'validation_groups': groups[val_ids]}


def baseline_config(seed, arrays):
    path = ROUND17 / f'training/sure/seed-{seed}'
    config = read_json(path / 'config.json')
    if (config['recipe'] != phase_recipe('pilot') or config['seed'] != seed or config['variant'] != 'sure'
            or config['split_sha256'] != digest(SOURCES / 'split-manifest.json')):
        raise ValueError('The round17 baseline has a different training protocol.')
    saved, _ = load_npz(path / 'training-ids.npz')
    for name, values in arrays.items():
        np.testing.assert_array_equal(values, saved[name], err_msg=name)
    return path, config


def check_baseline(seed, data_info):
    data, targets, _, _, val_ids = data_info
    path, cfg = baseline_config(seed, data_arrays(*data_info))
    configure_gpu(seed)
    if state_digest(build_variant('sure', seed).state_dict()) != cfg['initial_state_sha256']:
        raise ValueError('Baseline initialization cannot be reproduced.')
    model, summary = model_from_training(path, 'pilot', 'sure', seed)
    history = read_json(path / 'history.json')
    earliest_best = max(history, key=lambda row: row['validation']['accuracy'])
    pixels, labels = device_arrays(data, targets, val_ids)
    replay = run_batches(model, pixels, labels, cfg['recipe']['batch_size'], None)
    if (summary['selected_epoch'] != earliest_best['epoch'] or replay != summary['validation']
            or replay != earliest_best['validation']):
        raise ValueError(f'Round17 seed {seed} does not exactly replay its selected checkpoint.')
    return {'directory': path.relative_to(ROOT).as_posix(), 'checkpoint_sha256': summary['checkpoint_sha256'],
            'summary_sha256': digest(path / 'summary.json'), 'validation': replay,
            'selected_epoch': summary['selected_epoch'], 'history_seconds': summary['training_seconds']}


@torch.inference_mode()
def validate(model, pixels, targets, batch_size):
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=pixels.device)
    logits = []
    for begin in range(0, len(pixels), batch_size):
        labels = targets[begin:begin + batch_size]
        z = model(normalize_cifar(pixels[begin:begin + batch_size]))
        total += F.cross_entropy(z, labels).double() * len(labels)
        logits.append(z.cpu().numpy())
    logits = np.concatenate(logits)
    error = logits.argmax(1) != targets.cpu().numpy()
    msp = softmax(logits.astype(np.float64), axis=1).max(1)
    return {'loss': float(total / len(pixels)), 'accuracy': int((~error).sum()) / len(error), 'samples': len(error),
            'high_confidence': {str(t): {'predictions': int((msp >= t).sum()),
                                          'errors': int(((msp >= t) & error).sum())}
                                for t in HIGH_THRESHOLDS}}, logits


def train(output, variant, seed, data_info, smoke=False, stop_after=None):
    recipe = phase_recipe('smoke' if smoke else 'pilot')
    data, targets, _, train_ids, val_ids = data_info
    arrays = data_arrays(*data_info)
    configure_gpu(seed)
    model = build_variant(variant, seed).to('cuda')
    initial = state_digest(model.state_dict())
    backbone_initial = state_digest({k: v for k, v in model.state_dict().items() if not k.startswith('selection.')})
    if not smoke:
        _, reference = baseline_config(seed, arrays)
        if reference['initial_state_sha256'] != backbone_initial:
            raise ValueError(f'{variant} seed {seed} initialized differently from the baseline.')
    config = {'kind': 'round19-smoke-training-v1' if smoke else 'round19-pilot-training-v1',
              'variant': variant, 'seed': seed, 'recipe': recipe, 'settings': SETTINGS,
              'split_sha256': digest(SOURCES / 'split-manifest.json'), 'source_sha256': training_bindings(),
              'inputs': {name: array_digest(arr) for name, arr in arrays.items()},
              'initial_state_sha256': initial, 'shared_initial_state_sha256': backbone_initial,
              'precision': {'dtype': 'float32', 'cudnn_tf32': True, 'matmul_tf32': False},
              'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'numpy': np.__version__}
    if (output / 'summary.json').exists():
        if read_json(output / 'config.json') != config:
            raise ValueError(f'Completed training configuration changed: {output}')
        return verify_run(output)
    resume = (output / 'resume.pt').exists()
    trajectory = stage(output, config, resume)
    streams = RandomStreams(seed, 'cuda')
    correctness = CorrectnessHistory(len(train_ids), 'cuda')
    optim = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'],
                            weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=recipe['cosine_T_max'])
    swa = AveragedModel(model)
    swa_lr = SWALR(optim, swa_lr=recipe['swa_lr'], anneal_epochs=recipe['swa_anneal_epochs'],
                   anneal_strategy=recipe['swa_anneal_strategy'])
    train_pixels, train_targets = device_arrays(data, targets, train_ids)
    val_pixels, val_targets = device_arrays(data, targets, val_ids)
    epoch, history, best = 0, [], None
    if resume:
        epoch, history, best = restore_resume(output / 'resume.pt', model, optim, cosine, swa, swa_lr,
                                              streams, correctness, config)
        observed = read_json(output / 'history.json')
        if len(observed) > epoch:
            write_json(output / f'history-before-resume-{trajectory.sequence}.json', observed)
    else:
        save_npz(output / 'training-ids.npz', arrays, {'split_sha256': config['split_sha256']})
    trajectory.add('resumed' if resume else 'started', variant=variant, seed=seed, completed_epoch=epoch)
    torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(epoch + 1, recipe['epochs'] + 1):
            start = time.perf_counter()
            result = train_epoch(model, train_pixels, train_targets, streams, optim, correctness,
                                 epoch, recipe, variant)
            if epoch > recipe['swa_start']:
                swa.update_parameters(model)
                swa_lr.step()
                bn = update_swa_bn(swa, train_pixels, streams, recipe['batch_size'])
                candidate, model_type = swa.module, 'SWA'
            else:
                cosine.step()
                bn, candidate, model_type = None, model, 'online'
            val, _ = validate(candidate, val_pixels, val_targets, recipe['batch_size'])
            record = {'epoch': epoch, 'train': result, 'validation': val, 'swa_bn': bn,
                      'model_type': model_type, 'n_averaged': int(swa.n_averaged),
                      'seconds': time.perf_counter() - start, 'rng_after_epoch': streams.digests()}
            history.append(record)
            if best is None or val['accuracy'] > best['validation']['accuracy']:
                best = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()},
                        'epoch': epoch, 'validation': val, 'model_type': model_type, 'config': config}
            write_json(output / 'history.json', history)
            trajectory.add('epoch', **record)
            if epoch % 5 == 0 or epoch == recipe['epochs'] or epoch == stop_after:
                save_resume(output / 'resume.pt', model, optim, cosine, swa, swa_lr, streams, correctness,
                            epoch, history, best, config)
            print(f'{variant}/{seed} epoch {epoch}/{recipe["epochs"]} val={val["accuracy"]:.5f}', flush=True)
            if epoch == stop_after and epoch < recipe['epochs']:
                trajectory.add('intentional_stop', epoch=epoch)
                return None
        torch.save(best, output / 'best.pt')
        torch.save(model.state_dict(), output / 'last-online.pt')
        torch.save(swa.state_dict(), output / 'last-swa.pt')
        loaded = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(loaded['model_state_dict'], strict=True)
        replay, logits = validate(model, val_pixels, val_targets, recipe['batch_size'])
        if replay != loaded['validation'] or loaded['epoch'] != max(
                history, key=lambda row: row['validation']['accuracy'])['epoch']:
            raise ValueError('Selected checkpoint or clean validation replay differs.')
        save_npz(output / 'validation-logits.npz', {'ids': val_ids, 'targets': targets[val_ids], 'logits': logits},
                 {'checkpoint_sha256': digest(output / 'best.pt'), 'cudnn_tf32': True})
        return finish(output, config, {'kind': config['kind'], 'variant': variant, 'seed': seed,
                     'checkpoint_sha256': digest(output / 'best.pt'), 'epoch': loaded['epoch'],
                     'model_type': loaded['model_type'], 'validation': replay, 'epochs': len(history),
                     'training_seconds': sum(row['seconds'] for row in history),
                     'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()}, trajectory)
    except Exception as exc:
        trajectory.add('failed', epoch=epoch, error_type=type(exc).__name__, message=str(exc))
        raise


def same_nested(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError('Recovery state has different keys.')
        for key in left:
            same_nested(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for litem, ritem in zip(left, right, strict=True):
            same_nested(litem, ritem)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif left != right:
        raise ValueError('Recovery state scalar differs.')


def smoke_matrix(root):
    data_info = training_data('smoke', 1024)
    for variant in ('no_crl', 'coverage_rank', 'soft_aurc', 'selective'):
        train(root / variant, variant, 142, data_info, smoke=True)
    for variant in ('coverage_rank', 'selective'):
        stopped = root / f'{variant}-resumed'
        if not (stopped / 'resume.pt').exists():
            train(stopped, variant, 142, data_info, smoke=True, stop_after=2)
        train(stopped, variant, 142, data_info, smoke=True)
        continued = torch.load(root / variant / 'resume.pt', map_location='cpu', weights_only=False)
        resumed = torch.load(stopped / 'resume.pt', map_location='cpu', weights_only=False)
        for name in ('model', 'sgd', 'cosine', 'swa', 'swa_scheduler', 'streams', 'correctness',
                     'cpu_rng', 'cuda_rng', 'python_rng', 'numpy_rng', 'epoch', 'best'):
            same_nested(continued[name], resumed[name])
    write_json(root / 'verification.json', {'real_cifar': True, 'variants': 4,
               'recovery_exact': ['coverage_rank', 'selective'], 'incl_swa_sgd_correctness_rng': True})
