"""Compare the saved pre-optimization implementation with current training on real Train/Val."""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, SWALR

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round29_data import NoisyDataset, verify_prepared
import src.round29_training as current


def load_legacy(transition):
    path = transition / 'legacy-source/src/round29_training.py'
    binding = json.loads((transition / 'transition.json').read_text())
    if digest(path) != binding['legacy_source_sha256']['src/round29_training.py']:
        raise ValueError('Saved original implementation changed.')
    spec = importlib.util.spec_from_file_location('src.round29_training_legacy', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, binding


def setup(method, data_size, seed=142, replay_config=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = current.build_model('cifar10n', method).cuda()
    recipe = current.RECIPE
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'],
                                weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 200)
    swa = None if method == 'ce' else AveragedModel(model)
    scheduler = None if swa is None else SWALR(optimizer, swa_lr=.05, anneal_epochs=10, anneal_strategy='cos')
    correctness = None if method == 'ce' else current.CorrectnessHistory(data_size, 'cuda')
    streams = {'order': torch.Generator().manual_seed(seed),
               'augment': torch.Generator(device='cuda').manual_seed(seed + 100000),
               'method': torch.Generator(device='cuda').manual_seed(seed + 200000),
               'swa_bn': torch.Generator(device='cuda').manual_seed(seed + 300000)}
    return model, optimizer, cosine, swa, scheduler, correctness, streams, np.random.default_rng(seed + 400000)


def verify_formal_next_epoch(legacy_output, output, transition):
    """Compare full epoch 67 from the real persisted SURE-242 state."""
    old, binding = load_legacy(transition)
    run = legacy_output / 'training/cifar10n/sure-242'
    saved = torch.load(run / 'resume.pt', map_location='cpu', weights_only=False)
    config = saved['config']
    if config['source_sha256'] != binding['legacy_source_sha256'] or config['batch_size'] != 128:
        raise ValueError('Formal legacy checkpoint does not match captured sources/batch.')
    prepared = legacy_output / 'prepared/cifar10n'
    manifest = verify_prepared(prepared)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    results, timings = {}, {}
    for kind, module in [('legacy', old), ('optimized', current)]:
        train, val = NoisyDataset(prepared, 'train'), NoisyDataset(prepared, 'validation')
        train.dataset = val.dataset = 'cifar10n'
        if kind == 'optimized':
            train.cache_device('cuda')
            val.cache_device('cuda')
        state = setup('sure', len(train), 242)
        module.restore_checkpoint(saved, config, *state)
        model, opt, cosine, swa, scheduler, history, streams, beta = state
        torch.cuda.synchronize()
        sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu',
            '--format=csv,noheader,nounits', '-lms', '500'], stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        started = time.perf_counter()
        metrics = module.train_epoch(model, train, opt, history, saved['epoch'] + 1, 'sure', config['recipe'],
            manifest['normalization'], streams['order'], streams['augment'], streams['method'], beta, 128, 'cuda')
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        sampler.terminate()
        sample_output, sample_errors = sampler.communicate(timeout=10)
        utilization = [float(value.strip()) for value in sample_output.splitlines() if value.strip().isdigit()]
        cosine.step()
        validation, predictions, labels = module.predict(model, val, manifest['normalization'], 128, 'cuda')
        payload = snapshot(state, saved['epoch'] + 1, [{'train': metrics, 'validation': validation,
                                                     'predictions': predictions.tolist(), 'labels': labels.tolist()}])
        results[kind] = payload
        timings[kind] = {'train_seconds': duration, 'gpu_utilization_samples': len(utilization),
                        'gpu_utilization_mean_pct': statistics.mean(utilization) if utilization else None,
                        'gpu_utilization_median_pct': statistics.median(utilization) if utilization else None,
                        'gpu_sampling_error': sample_errors}
        print(json.dumps({'formal_next_epoch': saved['epoch'] + 1, 'kind': kind, 'seconds': duration}, ensure_ascii=False), flush=True)
        del state, train, val, model, opt, cosine, swa, scheduler, history, streams, beta
        torch.cuda.empty_cache()
    if not current.same_nested(results['legacy'], results['optimized']):
        raise RuntimeError('Actual full next epoch legacy/optimized mismatch.')
    result = {'schema': 'round29-formal-next-epoch-equivalence-v1', 'seed': 242, 'method': 'sure',
              'from_epoch': saved['epoch'], 'compared_epoch': saved['epoch'] + 1, 'batch_size': 128,
              'train_samples': len(manifest['partitions']['train']), 'validation_samples': len(manifest['partitions']['validation']),
              'legacy_resume_sha256': digest(run / 'resume.pt'), 'exact_state_rng_metrics_predictions': True,
              'measurements': timings, 'speedup': timings['legacy']['train_seconds'] / timings['optimized']['train_seconds'],
              'current_source_sha256': current.source_hashes(), 'legacy_source_sha256': binding['legacy_source_sha256'],
              'test_evaluated': False, 'gpu_measurement_scope': 'whole GPU sampled every 500 ms during train; includes other GPU processes'}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'formal-next-epoch.json', result)
    return result


def epoch(module, state, train, val, normalization, number, method):
    model, optimizer, cosine, swa, scheduler, history, streams, beta = state
    torch.cuda.synchronize()
    started = time.perf_counter()
    metric = module.train_epoch(model, train, optimizer, history, number, method, current.RECIPE,
        normalization, streams['order'], streams['augment'], streams['method'], beta, 128, 'cuda')
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    bn = None
    if swa is not None and number > 1:
        swa.update_parameters(model)
        bn = module.update_bn(swa, train, normalization, streams['swa_bn'], 128, 'cuda')
        scheduler.step()
        candidate = swa.module
    else:
        cosine.step()
        candidate = model
    validation, predictions, labels = module.predict(candidate, val, normalization, 128, 'cuda')
    return {'train': metric, 'validation': validation, 'bn': bn,
            'predictions': predictions.tolist(), 'labels': labels.tolist()}, seconds


def snapshot(state, number, curves):
    payload = current.resume_payload({'verification': True}, number, *state[:6], state[6], state[7], curves, None)
    # Serialize to CPU so later optimizer updates cannot mutate the reference.
    import io
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    return torch.load(stream, map_location='cpu', weights_only=False)


def verify(legacy_output, output, transition, samples=1024):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for result-equivalence and speed measurement.')
    old, binding = load_legacy(transition)
    prepared = legacy_output / 'prepared/cifar10n'
    manifest = verify_prepared(prepared)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for method in current.METHODS:
        direct = {}
        for kind, module in [('legacy', old), ('optimized', current)]:
            train, val = NoisyDataset(prepared, 'train'), NoisyDataset(prepared, 'validation')
            train.dataset = val.dataset = 'cifar10n'
            train.indices = train.indices[:samples]
            val.indices = val.indices[:128]
            if kind == 'optimized':
                train.cache_device('cuda')
                val.cache_device('cuda')
            state, curves, durations = setup(method, len(train)), [], []
            for number in range(1, 4):
                curve, duration = epoch(module, state, train, val, manifest['normalization'], number, method)
                curves.append(curve)
                durations.append(duration)
                if number == 1 and kind == 'optimized':
                    atomic = snapshot(state, number, curves)
                    torch.save(atomic, output / f'{method}-epoch1.pt')
            direct[kind] = snapshot(state, 3, curves)
            runs.setdefault(method, {})[kind] = {'train_seconds': durations, 'median_warm_train_seconds': statistics.median(durations[1:])}
            del state, train, val
            torch.cuda.empty_cache()
        if not current.same_nested(direct['legacy'], direct['optimized']):
            mismatches = [key for key in direct['legacy'] if not current.same_nested(direct['legacy'][key], direct['optimized'][key])]
            raise RuntimeError(f'Legacy/optimized exact state or metrics mismatch: {method}: {mismatches}')
        train, val = NoisyDataset(prepared, 'train'), NoisyDataset(prepared, 'validation')
        train.dataset = val.dataset = 'cifar10n'
        train.indices, val.indices = train.indices[:samples], val.indices[:128]
        train.cache_device('cuda')
        val.cache_device('cuda')
        restored = setup(method, len(train))
        saved = torch.load(output / f'{method}-epoch1.pt', map_location='cpu', weights_only=False)
        current.restore_checkpoint(saved, {'verification': True}, *restored)
        curves = saved['curves']
        for number in (2, 3):
            curve, _ = epoch(current, restored, train, val, manifest['normalization'], number, method)
            curves.append(curve)
        if not current.same_nested(direct['optimized'], snapshot(restored, 3, curves)):
            raise RuntimeError(f'Optimized continuous/resumed mismatch: {method}')
        runs[method].update(exact_legacy_equivalence=True, exact_resume_equivalence=True,
            warm_speedup=runs[method]['legacy']['median_warm_train_seconds'] / runs[method]['optimized']['median_warm_train_seconds'])
        print(json.dumps({'method': method, **runs[method]}, ensure_ascii=False), flush=True)
        del restored, direct, train, val, saved
        torch.cuda.empty_cache()
    result = {'schema': 'round29-speed-equivalence-v1', 'samples': samples, 'batch_size': 128,
              'gpu': torch.cuda.get_device_name(), 'current_source_sha256': current.source_hashes(),
              'legacy_source_sha256': binding['legacy_source_sha256'],
              'manifest_sha256': digest(prepared / 'manifest.json'), 'runs': runs,
              'test_evaluated': False, 'scope': 'three real-Train epochs, all methods, Train-only SWA and noisy Val; exact tensor/metrics/RNG equality'}
    write_json(output / 'speed-verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--transition', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=1024)
    parser.add_argument('--formal-next-epoch', action='store_true')
    args = parser.parse_args()
    if args.formal_next_epoch:
        verify_formal_next_epoch(args.legacy_output, args.output, args.transition)
    else:
        verify(args.legacy_output, args.output, args.transition, args.samples)
