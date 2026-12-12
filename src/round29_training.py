"""Round 29 paired CE/SURE/APR training, memory probe and epoch-boundary recovery."""

import gc
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, SWALR

from .cinic_confirmation import digest
from .deep_ensemble import gpu_cifar_augmentation
from .evaluate_baselines import write_json
from .models import build_classifier
from .round14_data import array_digest, read_json
from .round27_mechanisms import hybrid_mixup_apr_batch
from .round29_data import BASE, DATASETS, NoisyDataset, ROOT, verify_prepared
from .sure_training import AUTHOR_COMMIT, CosineClassifier, CorrectnessHistory, SAM, ranking_loss


METHODS = ('ce', 'sure', 'sure_apr')
SEEDS = (142, 242)
RECIPE = {'epochs': 200, 'lr': .1, 'momentum': .9, 'weight_decay': 5e-4,
          'mixup_weight': 1., 'crl_weight': .2, 'mixup_beta': 10., 'cosine_scale': 8.,
          'sam_rho': .05, 'swa_start': 120, 'swa_lr': .05, 'swa_anneal_epochs': 10,
          'swa_anneal_strategy': 'cos', 'batch_candidates': [128, 64, 32]}
SOURCE_NAMES = ('src/models.py', 'src/round29_data.py', 'src/round29_training.py',
                'src/sure_training.py', 'src/round27_mechanisms.py', 'src/deep_ensemble.py',
                'src/cinic_confirmation.py', 'src/round14_data.py',
                'src/round29_evaluation.py', 'src/round15_execution.py',
                'scripts/rounds/round29/run_noise_round29.py',
                'scripts/rounds/round29/verify_training_speed.py',
                'scripts/rounds/round29/migrate_verified_training.py', 'docs/experiments/round29/plan.md')


class Round29SAM(SAM):
    """Group independent parameter operations without changing SAM arithmetic."""

    @torch.no_grad()
    def first_step(self):
        if self.original:
            raise RuntimeError('A preceding SAM perturbation was not restored.')
        parameters = [p for group in self.optimizer.param_groups for p in group['params'] if p.grad is not None]
        gradients = [p.grad for p in parameters]
        # Preserve the original reduction kernels: foreach_norm changes rounding.
        norm = torch.stack([gradient.norm(2) for gradient in gradients]).norm(2)
        originals = [torch.empty_like(p) for p in parameters]
        torch._foreach_copy_(originals, parameters)
        self.original.update(zip(parameters, originals))
        perturbations = torch._foreach_mul(gradients, self.rho / (norm + 1e-12))
        torch._foreach_add_(parameters, perturbations)
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    @torch.no_grad()
    def second_step(self):
        if not self.original:
            raise RuntimeError('SAM second step requires a preceding first step.')
        torch._foreach_copy_(list(self.original), list(self.original.values()))
        self.original.clear()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCE_NAMES}


def state_hash(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        result.update(name.encode())
        result.update(str(tensor.dtype).encode())
        result.update(str(tuple(tensor.shape)).encode())
        result.update(tensor.numpy().tobytes())
    return result.hexdigest()


def build_model(dataset, method, scale=8.):
    if dataset not in DATASETS or method not in METHODS:
        raise ValueError('Unknown Round 29 dataset or method.')
    model = build_classifier('author_vgg19_bn' if dataset == 'animal10n' else 'cifar_resnet18')
    if method != 'ce':
        if dataset == 'animal10n':
            model.classifier[-1] = CosineClassifier(model.classifier[-1], scale)
        else:
            model.fc = CosineClassifier(model.fc, scale)
    return model


def backbone_hash(model, dataset):
    head_prefix = 'classifier.6.' if dataset == 'animal10n' else 'fc.'
    return state_hash({key: value for key, value in model.state_dict().items() if not key.startswith(head_prefix)})


def normalize(pixels, normalization):
    values = pixels.float() / 255.
    mean = values.new_tensor(normalization['mean']).reshape(1, 3, 1, 1)
    std = values.new_tensor(normalization['std']).reshape(1, 3, 1, 1)
    return (values - mean) / std


def transform(pixels, dataset, normalization, generator, training):
    if training and dataset == 'cifar10n':
        return gpu_cifar_augmentation(pixels, generator)
    return normalize(pixels, normalization)


def auxiliary_loss(model, images, labels, method, method_rng, beta_rng, recipe, normalization):
    if method == 'sure':
        lam = float(beta_rng.beta(recipe['mixup_beta'], recipe['mixup_beta']))
        permutation = torch.randperm(len(images), device=images.device, generator=method_rng)
        logits = model(lam * images + (1 - lam) * images[permutation])
        return lam * F.cross_entropy(logits, labels) + (1 - lam) * F.cross_entropy(logits, labels[permutation])
    auxiliary, meta = hybrid_mixup_apr_batch(
        images, labels, generator=method_rng, mixup_beta=recipe['mixup_beta'],
        beta_rng=beta_rng, **normalization)
    logits = model(auxiliary)
    split, lam = meta['split'], meta['lam']
    if split == 0:
        return F.cross_entropy(logits, labels)
    mixed = (lam * F.cross_entropy(logits[:split], labels[:split], reduction='sum')
             + (1 - lam) * F.cross_entropy(logits[:split], meta['other_targets'], reduction='sum'))
    # The second half inherits the noisy label of its own phase source.
    apr = F.cross_entropy(logits[split:], labels[split:], reduction='sum')
    return (mixed + apr) / len(labels)


def loss_step(model, images, labels, indices, history, method, method_rng, beta_rng, recipe, normalization):
    logits = model(images)
    ce = F.cross_entropy(logits, labels)
    if method == 'ce':
        zero = ce.new_zeros(())
        return ce, (ce, zero, zero), logits
    auxiliary = auxiliary_loss(model, images, labels, method, method_rng, beta_rng, recipe, normalization)
    crl = ranking_loss(logits, indices, history)
    return ce + recipe['mixup_weight'] * auxiliary + recipe['crl_weight'] * crl, (ce, auxiliary, crl), logits


def train_epoch(model, data, optimizer, history, epoch, method, recipe, normalization,
                order_rng, augment_rng, method_rng, beta_rng, batch_size, device):
    model.train()
    order = torch.randperm(len(data), generator=order_rng)
    device_order = order.to(device)
    first_bn = next(layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d))
    before = int(first_bn.num_batches_tracked)
    sam = None if method == 'ce' else Round29SAM(optimizer, recipe['sam_rho'])
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    steps = 0
    for begin in range(0, len(order), batch_size):
        indices = order[begin:begin + batch_size]
        local_indices = device_order[begin:begin + batch_size]
        pixels, labels = data.batch(local_indices if hasattr(data, 'device_pixels') else indices.numpy(), device)
        images = transform(pixels, data.dataset, normalization, augment_rng, True)
        optimizer.zero_grad(set_to_none=True)
        loss, components, logits = loss_step(model, images, labels, local_indices, history, method,
                                             method_rng, beta_rng, recipe, normalization)
        finite.logical_and_(torch.isfinite(loss.detach()))
        loss.backward()
        if sam is not None:
            sam.first_step()
            try:
                second, _, _ = loss_step(model, images, labels, local_indices, history, method,
                                         method_rng, beta_rng, recipe, normalization)
                finite.logical_and_(torch.isfinite(second.detach()))
                second.backward()
            except BaseException:
                with torch.no_grad():
                    for parameter, original in sam.original.items():
                        parameter.copy_(original)
                sam.original.clear()
                optimizer.zero_grad(set_to_none=True)
                raise
            sam.second_step()
        else:
            optimizer.step()
        accurate = logits.detach().argmax(1) == labels
        if history is not None:
            history.update(local_indices, accurate)
        totals += torch.stack((loss.detach(), *[component.detach() for component in components])).double() * len(indices)
        correct += accurate.sum()
        steps += 1
    if history is not None:
        history.finish_epoch(epoch)
        if history.max_correctness != epoch:
            raise RuntimeError('CRL history is not epoch-aligned.')
    expected = (1 if method == 'ce' else 4) * steps
    if int(first_bn.num_batches_tracked) - before != expected or (sam is not None and sam.original):
        raise RuntimeError('SAM restoration/four-forward BN invariant failed.')
    if not bool(finite):
        raise FloatingPointError('Non-finite training/SAM loss; previous epoch checkpoint retained.')
    # Match historical float64 accumulation and CPU division, including rounding.
    values = totals.cpu().numpy() / len(data)
    return {**dict(zip(('loss', 'ce', 'auxiliary', 'crl'), values.tolist())),
            'accuracy': int(correct) / len(data), 'samples': len(data), 'steps': steps,
            'bn_forward_updates': expected, 'order_sha256': array_digest(order.numpy())}


@torch.no_grad()
def update_bn(swa, train, normalization, generator, batch_size, device):
    layers = [m for m in swa.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta, was_training = {m: m.momentum for m in layers}, swa.training
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    swa.train()
    try:
        for begin in range(0, len(train), batch_size):
            pixels, _ = train.batch(np.arange(begin, min(begin + batch_size, len(train))), device)
            swa(transform(pixels, train.dataset, normalization, generator, True))
    finally:
        for layer, momentum in momenta.items():
            layer.momentum = momentum
        swa.train(was_training)
    batches = (len(train) + batch_size - 1) // batch_size
    if any(int(layer.num_batches_tracked) != batches for layer in layers):
        raise RuntimeError('SWA BN did not see every retained Train sample exactly once.')
    return {'samples': len(train), 'batches': batches, 'source': 'Train only',
            'ids_sha256': array_digest(train.ids[train.indices])}


@torch.inference_mode()
def predict(model, data, normalization, batch_size, device):
    model.eval()
    predictions, labels = [], []
    loss = torch.zeros((), dtype=torch.float64, device=device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for begin in range(0, len(data), batch_size):
        pixels, target = data.batch(np.arange(begin, min(begin + batch_size, len(data))), device)
        logits = model(normalize(pixels, normalization))
        finite.logical_and_(torch.isfinite(logits).all())
        predictions.append(logits.argmax(1))
        labels.append(target)
        loss += F.cross_entropy(logits, target, reduction='sum').double()
    if not bool(finite):
        raise FloatingPointError('Non-finite evaluation logits.')
    predictions = torch.cat(predictions).cpu().numpy()
    labels = torch.cat(labels).cpu().numpy()
    return {'accuracy': float(np.mean(predictions == labels)), 'loss': float(loss) / len(data), 'samples': len(data)}, predictions, labels


def atomic_save(value, path):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    torch.save(value, pending)
    pending.replace(path)


def rng_state(streams, beta_rng):
    return {'streams': {name: stream.get_state() for name, stream in streams.items()},
            'beta': beta_rng.bit_generator.state, 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'python': random.getstate(), 'numpy': np.random.get_state()}


def restore_rng(state, streams, beta_rng):
    for name, stream in streams.items():
        stream.set_state(state['streams'][name].cpu())
    beta_rng.bit_generator.state = state['beta']
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])


def resume_payload(config, epoch, model, optimizer, cosine, swa, swa_scheduler,
                   history, streams, beta_rng, curves, best):
    return {'config': config, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'cosine': cosine.state_dict(), 'swa': None if swa is None else swa.state_dict(),
            'swa_scheduler': None if swa_scheduler is None else swa_scheduler.state_dict(),
            'correctness': None if history is None else history.state_dict(),
            'rng': rng_state(streams, beta_rng), 'curves': curves, 'best': best}


def restore_checkpoint(saved, config, model, optimizer, cosine, swa, swa_scheduler, history, streams, beta_rng):
    if saved['config'] != config:
        raise ValueError('Resume config, source, data, split, recipe or memory freeze changed.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    cosine.load_state_dict(saved['cosine'])
    if swa is not None:
        swa.load_state_dict(saved['swa'], strict=True)
        swa_scheduler.load_state_dict(saved['swa_scheduler'])
        history.load_state_dict(saved['correctness'])
    restore_rng(saved['rng'], streams, beta_rng)


def select_checkpoint(accuracy, epoch, best):
    # Strict comparison preserves the earliest checkpoint on tied accuracy.
    return best is None or accuracy > best['accuracy']


def train_one(dataset, method, seed, output=BASE, smoke=False, batch_size=None,
              resume=False, stop_after_epoch=None, device='cuda', smoke_samples=512,
              smoke_run_tag=None, config_only=False):
    if dataset not in DATASETS or method not in METHODS or seed not in SEEDS:
        raise ValueError('Round 29 permits two datasets, three methods and seeds 142/242.')
    if device != 'cuda' and not smoke:
        raise ValueError('Formal Round 29 training requires CUDA.')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; formal training and memory freeze are blocked.')
    output = Path(output)
    prepared = output / 'prepared' / dataset
    manifest = verify_prepared(prepared)
    frozen_path = output / 'smoke' / dataset / 'batch-freeze.json'
    if not smoke:
        frozen = read_json(frozen_path)
        if frozen['manifest_sha256'] != digest(prepared / 'manifest.json') or frozen['source_sha256'] != source_hashes():
            raise ValueError('Data or training sources changed after memory smoke; rerun smoke in a new output.')
        if batch_size is not None and batch_size != frozen['batch_size']:
            raise ValueError('Formal methods must share the frozen dataset batch size.')
        batch_size = frozen['batch_size']
    elif batch_size not in RECIPE['batch_candidates']:
        raise ValueError('Smoke batch must be 128, 64 or 32.')
    recipe = dict(RECIPE)
    if smoke:
        recipe.update(epochs=3, swa_start=1)
    train, val = NoisyDataset(prepared, 'train'), NoisyDataset(prepared, 'validation')
    train.dataset = val.dataset = dataset
    if smoke:
        train.indices = train.indices[:min(smoke_samples, len(train))]
        val.indices = val.indices[:min(128, len(val))]
    cache = None
    if device == 'cuda':
        cache = {'train': train.cache_device(device), 'validation': val.cache_device(device)}
    run = output / ('smoke' if smoke else 'training') / dataset / f'{method}-{seed}'
    if smoke:
        run = run / f'batch-{batch_size}'
        if smoke_run_tag is not None:
            if Path(smoke_run_tag).name != smoke_run_tag:
                raise ValueError('Smoke run tag must be a single directory name.')
            run = run / smoke_run_tag
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    model = build_model(dataset, method, recipe['cosine_scale'])
    initial = backbone_hash(model, dataset)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe['lr'], momentum=recipe['momentum'], weight_decay=recipe['weight_decay'])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe['epochs'])
    swa = None if method == 'ce' else AveragedModel(model)
    swa_scheduler = None if swa is None else SWALR(optimizer, swa_lr=recipe['swa_lr'],
        anneal_epochs=recipe['swa_anneal_epochs'], anneal_strategy=recipe['swa_anneal_strategy'])
    history = None if method == 'ce' else CorrectnessHistory(len(train), device)
    streams = {'order': torch.Generator().manual_seed(seed),
               'augment': torch.Generator(device=device).manual_seed(seed + 100000),
               'method': torch.Generator(device=device).manual_seed(seed + 200000),
               'swa_bn': torch.Generator(device=device).manual_seed(seed + 300000)}
    beta_rng = np.random.default_rng(seed + 400000)
    config = {'schema': 'round29-smoke-v1' if smoke else 'round29-training-v1',
              'dataset': dataset, 'method': method, 'seed': seed, 'recipe': recipe,
              'batch_size': batch_size, 'device': device, 'dtype': 'float32',
              'backbone': 'author_vgg19_bn' if dataset == 'animal10n' else 'cifar_resnet18',
              'author_commit': AUTHOR_COMMIT, 'normalization': manifest['normalization'],
              'manifest_sha256': digest(prepared / 'manifest.json'), 'source_sha256': source_hashes(),
              'initial_backbone_sha256': initial, 'train_samples': len(train), 'validation_samples': len(val),
              'train_ids_sha256': array_digest(train.ids[train.indices]),
              'validation_ids_sha256': array_digest(val.ids[val.indices]),
              'selection': f'earliest highest noisy Validation accuracy; online through epoch {recipe["swa_start"]}, SWA afterwards',
              'swa_bn': 'Train only, separate RNG stream', 'augmentation': 'crop/flip only CIFAR; no Animal crop/flip',
              'sam': 'four forwards, auxiliary redrawn at second step; all four update online BN',
              'rng_streams': 'separate order/augmentation/method/SWA-BN/Beta/dropout',
              'drop_last': False, 'batch_freeze_sha256': None if smoke else digest(frozen_path),
              'execution': {'version': 'gpu-cache-epoch-stats-foreach-sam-v1', 'cache': cache,
                            'finite_check': 'epoch end before checkpoint; invalid epoch never published'}}
    if config_only:
        return config
    if (run / 'config.json').exists() and read_json(run / 'config.json') != config:
        raise ValueError('Existing run configuration differs; choose a new output directory.')
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / 'config.json', config)
    curves, best, completed = [], None, 0
    if resume:
        saved = torch.load(run / 'resume.pt', map_location='cpu', weights_only=False)
        restore_checkpoint(saved, config, model, optimizer, cosine, swa, swa_scheduler, history, streams, beta_rng)
        completed, curves, best = saved['epoch'], saved['curves'], saved['best']
        del saved
    elif (run / 'resume.pt').exists():
        raise ValueError('Existing epoch checkpoint requires --resume.')
    if (run / 'summary.json').exists():
        summary = read_json(run / 'summary.json')
        if summary['checkpoint_sha256'] != digest(run / 'best.pt'):
            raise ValueError('Completed checkpoint hash changed.')
        return summary
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(completed + 1, recipe['epochs'] + 1):
        if source_hashes() != config['source_sha256']:
            raise ValueError('Bound source changed while training; stop and retain the last epoch checkpoint.')
        if device == 'cuda':
            torch.cuda.synchronize()
        started, learning_rate = time.perf_counter(), optimizer.param_groups[0]['lr']
        metrics = train_epoch(model, train, optimizer, history, epoch, method, recipe, manifest['normalization'],
                              streams['order'], streams['augment'], streams['method'], beta_rng, batch_size, device)
        if device == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - started
        bn_receipt, bn_seconds = None, 0.
        if swa is not None and epoch > recipe['swa_start']:
            swa.update_parameters(model)
            bn_started = time.perf_counter()
            bn_receipt = update_bn(swa, train, manifest['normalization'], streams['swa_bn'], batch_size, device)
            if device == 'cuda':
                torch.cuda.synchronize()
            bn_seconds = time.perf_counter() - bn_started
            candidate, candidate_kind = swa.module, 'swa'
            swa_scheduler.step()
        else:
            candidate, candidate_kind = model, 'online'
            cosine.step()
        validation, _, _ = predict(candidate, val, manifest['normalization'], batch_size, device)
        if select_checkpoint(validation['accuracy'], epoch, best):
            best = {'epoch': epoch, 'accuracy': validation['accuracy'], 'candidate': candidate_kind}
            atomic_save({'model': candidate.state_dict(), 'config': config, 'selection': best}, run / 'best.pt')
        if device == 'cuda':
            torch.cuda.synchronize()
        curve = {'epoch': epoch, 'lr': learning_rate, 'train': metrics, 'validation': validation,
                 'candidate': candidate_kind, 'swa_n_averaged': 0 if swa is None else int(swa.n_averaged),
                 'swa_bn': bn_receipt, 'train_seconds': train_seconds, 'swa_bn_seconds': bn_seconds,
                 'epoch_seconds': time.perf_counter() - started,
                 'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                 'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved() if device == 'cuda' else None}
        curves.append(curve)
        atomic_save(resume_payload(config, epoch, model, optimizer, cosine, swa, swa_scheduler,
                                  history, streams, beta_rng, curves, best), run / 'resume.pt')
        write_json(run / 'curves.json', curves)
        print(json.dumps({'dataset': dataset, 'method': method, 'seed': seed, 'epoch': epoch,
                          'validation': validation, 'seconds': curve['epoch_seconds']}, ensure_ascii=False), flush=True)
        if stop_after_epoch is not None and epoch >= stop_after_epoch and epoch < recipe['epochs']:
            return {'status': 'paused', 'epoch': epoch, 'run': str(run)}
    summary = {'status': 'smoke_completed' if smoke else 'training_completed', 'config': config, 'best': best,
               'epochs': len(curves), 'checkpoint_sha256': digest(run / 'best.pt'),
               'resume_sha256': digest(run / 'resume.pt'), 'curves_sha256': digest(run / 'curves.json'),
               'training_seconds': float(sum(row['train_seconds'] for row in curves)),
               'swa_bn_seconds': float(sum(row['swa_bn_seconds'] for row in curves)),
               'total_epoch_seconds': float(sum(row['epoch_seconds'] for row in curves)),
               'peak_memory_allocated_bytes': max((row['peak_memory_allocated_bytes'] or 0) for row in curves),
               'peak_memory_reserved_bytes': max((row['peak_memory_reserved_bytes'] or 0) for row in curves),
               'test_evaluated': False}
    write_json(run / 'summary.json', summary)
    return summary


def same_nested(left, right):
    """Exact recovery comparison of state, excluding measured wall-clock durations."""
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_nested(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(same_nested(a, b) for a, b in zip(left, right))
    return left == right


def verify_smoke_recovery(dataset, method, batch_size, output, device):
    destination = Path(output) / 'smoke' / dataset / f'{method}-{SEEDS[0]}' / f'batch-{batch_size}'
    branch = destination / 'resume-check'
    if not (branch / 'resume.pt').exists():
        train_one(dataset, method, SEEDS[0], output, smoke=True, batch_size=batch_size,
                  stop_after_epoch=1, device=device, smoke_run_tag='resume-check')
    train_one(dataset, method, SEEDS[0], output, smoke=True, batch_size=batch_size,
              resume=True, device=device, smoke_run_tag='resume-check')
    uninterrupted = torch.load(destination / 'resume.pt', map_location='cpu', weights_only=False)
    recovered = torch.load(branch / 'resume.pt', map_location='cpu', weights_only=False)
    keys = ('config', 'epoch', 'model', 'optimizer', 'cosine', 'swa', 'swa_scheduler', 'correctness', 'rng', 'best')
    for key in keys:
        if not same_nested(uninterrupted[key], recovered[key]):
            raise RuntimeError(f'Continuous versus resumed real-image smoke differs: {dataset}/{method}/{key}')
    for left, right in zip(uninterrupted['curves'], recovered['curves']):
        for key in ('epoch', 'lr', 'train', 'validation', 'candidate', 'swa_n_averaged', 'swa_bn'):
            if not same_nested(left[key], right[key]):
                raise RuntimeError(f'Recovered smoke curve differs: {dataset}/{method}/{key}')
    receipt = {'continuous_vs_resumed_exact': True, 'compared': list(keys),
               'continuous_resume_sha256': digest(destination / 'resume.pt'),
               'recovered_resume_sha256': digest(branch / 'resume.pt')}
    write_json(destination / 'recovery-check.json', receipt)
    return receipt


def smoke(dataset, output=BASE, device='cuda'):
    output = Path(output)
    prepared = output / 'prepared' / dataset
    manifest = verify_prepared(prepared)
    destination = output / 'smoke' / dataset
    destination.mkdir(parents=True, exist_ok=True)
    attempts = []
    for batch_size in RECIPE['batch_candidates']:
        summaries, failed = {}, False
        for method in ('sure', 'sure_apr'):
            try:
                summaries[method] = train_one(dataset, method, SEEDS[0], output, smoke=True,
                    batch_size=batch_size, device=device,
                    resume=(destination / f'{method}-{SEEDS[0]}' / f'batch-{batch_size}' / 'resume.pt').exists())
            except torch.cuda.OutOfMemoryError as error:
                attempts.append({'batch_size': batch_size, 'method': method, 'status': 'OOM', 'error': str(error)})
                failed = True
                break
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if failed:
            write_json(destination / 'memory-attempts.json', attempts)
            continue
        summaries['ce'] = train_one(dataset, 'ce', SEEDS[0], output, smoke=True,
            batch_size=batch_size, device=device,
            resume=(destination / f'ce-{SEEDS[0]}' / f'batch-{batch_size}' / 'resume.pt').exists())
        if any(summary['config']['source_sha256'] != source_hashes() for summary in summaries.values()):
            raise ValueError('Training source changed during smoke; use a fresh output directory.')
        recoveries = {method: verify_smoke_recovery(dataset, method, batch_size, output, device)
                      for method in ('sure', 'sure_apr')}
        attempts.append({'batch_size': batch_size, 'status': 'both_sure_methods_passed', 'summaries': summaries})
        write_json(destination / 'memory-attempts.json', attempts)
        if device != 'cuda':
            return {'status': 'CPU smoke only; no GPU batch freeze', 'attempts': attempts}
        # Compare all three shared backbones and orders; method RNG cannot perturb sample order.
        configs = [summary['config'] for summary in summaries.values()]
        if len({config['initial_backbone_sha256'] for config in configs}) != 1:
            raise RuntimeError('Same-seed initial backbone differs across CE/SURE/APR.')
        curves = [read_json(destination / f'{method}-{SEEDS[0]}' / f'batch-{batch_size}' / 'curves.json')
                  for method in ('sure', 'sure_apr')]
        if [row['train']['order_sha256'] for row in curves[0]] != [row['train']['order_sha256'] for row in curves[1]]:
            raise RuntimeError('Paired sample order differs across SURE methods.')
        ce_curves = read_json(destination / f'ce-{SEEDS[0]}' / f'batch-{batch_size}' / 'curves.json')
        if [row['train']['order_sha256'] for row in ce_curves] != [row['train']['order_sha256'] for row in curves[0]]:
            raise RuntimeError('CE paired sample order differs from SURE.')
        full_steps = (len(manifest['partitions']['train']) + batch_size - 1) // batch_size
        estimates = {}
        for method in ('sure', 'sure_apr'):
            summary = summaries[method]
            rows = curves[0 if method == 'sure' else 1]
            seconds_per_step = np.median([row['train_seconds'] / row['train']['steps'] for row in rows[1:]])
            bn_per_step = np.median([row['swa_bn_seconds'] / row['swa_bn']['batches'] for row in rows if row['swa_bn']])
            estimates[method] = {'estimated_train_plus_bn_hours_per_seed': float(
                (200 * seconds_per_step + 80 * bn_per_step) * full_steps / 3600),
                'scope': 'short subset per-step extrapolation; excludes validation, checkpoint I/O, startup and thermal changes'}
        ce_seconds_per_step = np.median([row['train_seconds'] / row['train']['steps'] for row in ce_curves[1:]])
        estimates['ce'] = {'estimated_train_plus_bn_hours_per_seed': float(200 * ce_seconds_per_step * full_steps / 3600),
                           'scope': 'short subset per-step extrapolation; no SWA; excludes validation and checkpoint I/O'}
        frozen = {'schema': 'round29-batch-freeze-v1', 'dataset': dataset, 'batch_size': batch_size,
                  'manifest_sha256': digest(prepared / 'manifest.json'), 'source_sha256': source_hashes(),
                  'gpu': torch.cuda.get_device_name(), 'attempts_sha256': digest(destination / 'memory-attempts.json'),
                  'paired_backbone_and_order_verified': True, 'recoveries': recoveries, 'estimates': estimates}
        path = destination / 'batch-freeze.json'
        if path.exists() and read_json(path) != frozen:
            raise ValueError('Existing memory freeze differs; use a new output directory.')
        write_json(path, frozen)
        return frozen
    raise RuntimeError(f'{dataset}: batch 32 still OOM; formal training blocked. Attempts retained in {destination}')
