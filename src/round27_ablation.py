"""Paired, Validation-only six-cell APR sensitivity experiment for Round 27."""

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import pickle
import platform
import random
import subprocess
import time

import numpy as np
from scipy.special import logsumexp, softmax
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, SWALR

from .b3_metrics import b3_answer_metrics
from .cinic_confirmation import digest
from .deep_ensemble import gpu_cifar_augmentation, normalize_cifar
from .evaluate_baselines import write_json
from .round14_data import array_digest, read_json, verify_split
from .round15_execution import ROOT, SOURCES, WakeGuard
from .round27_mechanisms import clean_apr_mix
from .sure_training import build_sure, CorrectnessHistory, ranking_loss, RECIPE, SAM, update_swa_bn


MATRIX = {'A': (0., .5), 'B': (.5, .5), 'C': (1., .5),
          'D': (0., 1.), 'E': (.5, 1.), 'F': (1., 1.)}
PLAN = 'docs/experiments/round27/apr-ratio-aux-weight-pilot.md'
SOURCES_BOUND = ('src/round27_ablation.py', 'src/sure_training.py', 'src/models.py',
                 'src/round27_mechanisms.py', 'src/deep_ensemble.py', 'src/round14_data.py',
                 'src/b3_metrics.py', 'src/round16_evaluation.py', 'src/rm_evaluation.py',
                 'src/cross_layer_reliability.py', 'src/round15_execution.py',
                 'src/cinic_confirmation.py', 'src/evaluate_baselines.py',
                 'scripts/rounds/round27/run_apr_ablation.py', PLAN)
STREAM_NAMES = ('order', 'augment', 'mix_partner', 'beta', 'apr_partner', 'alpha', 'swa_bn')
BASE = ROOT / 'outputs/experiments/round27/runs'


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def source_hashes():
    return {name: digest(ROOT / name) for name in SOURCES_BOUND}


def runtime_environment():
    return {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'platform': platform.platform(), 'cudnn_tf32': True, 'matmul_tf32': False,
        'cudnn_deterministic': True, 'cudnn_benchmark': False}


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(array_digest(value.detach().cpu().numpy()).encode())
    return h.hexdigest()


class Streams:
    """Configuration-independent, separately persisted streams; Beta uses NumPy."""
    def __init__(self, device='cuda', seed=142):
        self.device = torch.device(device)
        self.seeds = {name: int.from_bytes(hashlib.sha256(
            f'round27-apr-stream-v1:{seed}:{name}'.encode()).digest()[:8], 'little') % (2**63 - 1)
            for name in STREAM_NAMES}
        self.generators = {name: torch.Generator(device='cpu' if name == 'order' else device)
                           .manual_seed(value) for name, value in self.seeds.items() if name != 'beta'}
        self.beta = np.random.Generator(np.random.PCG64(self.seeds['beta']))

    def __getitem__(self, name):
        return self.generators[name]

    def state_dict(self):
        return {'generators': {n: g.get_state().cpu() for n, g in self.generators.items()},
                'beta': copy.deepcopy(self.beta.bit_generator.state)}

    def load_state_dict(self, state):
        for name, value in state['generators'].items():
            self[name].set_state(value.cpu())
        self.beta.bit_generator.state = copy.deepcopy(state['beta'])


def augmentation(pixels, generator):
    """Reuse the original augmentation; independently record its crop/flip draws."""
    recorder = torch.Generator(device=pixels.device)
    recorder.set_state(generator.get_state())
    n = len(pixels)
    top = torch.randint(9, (n, 1, 1), generator=recorder, device=pixels.device)
    left = torch.randint(9, (n, 1, 1), generator=recorder, device=pixels.device)
    flip = torch.rand(n, 1, 1, 1, generator=recorder, device=pixels.device) < .5
    parameters = torch.stack((top.flatten(), left.flatten(), flip.flatten().long()), dim=1)
    images = gpu_cifar_augmentation(pixels, generator)
    return images, parameters


def auxiliary_batch(images, labels, fraction, streams):
    if fraction not in (0., .5, 1.) or not len(images):
        raise ValueError('APR fraction must be 0, 0.5 or 1 with a nonempty batch.')
    n = len(images)
    m = n - int(n * fraction)
    mix_partner = torch.randperm(n, generator=streams['mix_partner'], device=images.device)
    apr_partner = torch.randperm(n, generator=streams['apr_partner'], device=images.device)
    lam = float(streams.beta.beta(10., 10.))
    mixed = lam * images[:m] + (1. - lam) * images[mix_partner[:m]]
    # Full-position draws guarantee shared alpha for overlapping APR positions.
    # Reuse the frozen APR implementation on the complete batch before slicing.
    alpha_recorder = torch.Generator(device=images.device)
    alpha_recorder.set_state(streams['alpha'].get_state())
    alpha = torch.rand((n, 1, 1, 1), generator=alpha_recorder, device=images.device,
                       dtype=images.dtype)
    if m < n:
        apr = clean_apr_mix(images, generator=streams['alpha'], partner_images=images[apr_partner])[m:]
    else:
        torch.rand((n, 1, 1, 1), generator=streams['alpha'], device=images.device, dtype=images.dtype)
        apr = images[:0]
    return torch.cat((mixed, apr)), {'split': m, 'lam': lam,
        'other_targets': labels[mix_partner[:m]], 'mix_partner': mix_partner,
        'apr_partner': apr_partner, 'alpha': alpha}


def auxiliary_loss(logits, labels, meta):
    m, n = meta['split'], len(labels)
    zero = logits.sum() * 0.
    mix = (meta['lam'] * F.cross_entropy(logits[:m], labels[:m], reduction='sum')
           + (1. - meta['lam']) * F.cross_entropy(logits[:m], meta['other_targets'], reduction='sum')) if m else zero
    apr = F.cross_entropy(logits[m:], labels[m:], reduction='sum') if m < n else zero
    return (mix + apr) / n, torch.stack((mix, apr))


def loss_step(model, images, labels, indices, correctness, streams, cell):
    fraction, weight = MATRIX[cell]
    logits = model(images)
    ce = F.cross_entropy(logits, labels)
    auxiliary, meta = auxiliary_batch(images, labels, fraction, streams)
    aux, branch_sums = auxiliary_loss(model(auxiliary), labels, meta)
    crl = ranking_loss(logits, indices, correctness)
    return ce + weight * aux + .5 * crl, torch.stack((ce, aux, crl)), logits, branch_sums


def train_epoch(model, pixels, labels, ids, optimizer, correctness, streams, cell, epoch, batch_size=128):
    model.train()
    order = torch.randperm(len(pixels), generator=streams['order'])
    device_order = order.to(pixels.device)
    first_bn = next(layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d))
    before_bn = int(first_bn.num_batches_tracked)
    before_counts = correctness.counts.clone()
    totals = torch.zeros((2, 4), dtype=torch.float64, device=pixels.device)
    branches = torch.zeros((2, 2), dtype=torch.float64, device=pixels.device)
    norms = torch.zeros((), dtype=torch.float64, device=pixels.device)
    correct = torch.zeros((), dtype=torch.int64, device=pixels.device)
    parameters = []
    sam = SAM(optimizer, .05)
    steps = 0
    for begin in range(0, len(order), batch_size):
        indices = device_order[begin:begin + batch_size]
        images, draws = augmentation(pixels[indices], streams['augment'])
        parameters.append(draws)
        targets = labels[indices]
        optimizer.zero_grad(set_to_none=True)
        loss, components, logits, sums = loss_step(model, images, targets, indices, correctness, streams, cell)
        loss.backward()
        norms += sam.first_step().double() * len(indices)
        second, second_components, _, second_sums = loss_step(model, images, targets, indices, correctness, streams, cell)
        second.backward()
        sam.second_step()
        accurate = logits.detach().argmax(1) == targets
        correctness.update(indices, accurate)
        correct += accurate.sum()
        totals[0] += torch.cat((loss.detach().reshape(1), components.detach())).double() * len(indices)
        totals[1] += torch.cat((second.detach().reshape(1), second_components.detach())).double() * len(indices)
        branches += torch.stack((sums.detach(), second_sums.detach())).double()
        steps += 1
    correctness.finish_epoch(epoch)
    updates = int(first_bn.num_batches_tracked) - before_bn
    increment = correctness.counts - before_counts
    if updates != 4 * steps or sam.original or not bool(((increment >= 0) & (increment <= 1)).all()):
        raise RuntimeError('SAM restoration, four-forward BN count or local CRL indexing failed.')
    values, sums = (totals / len(pixels)).cpu().numpy(), branches.cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(sums).all():
        raise FloatingPointError('Nonfinite training loss.')
    a = sum(int(len(order[b:b + batch_size]) * MATRIX[cell][0]) for b in range(0, len(order), batch_size))
    counts = (len(pixels) - a, a)
    return {'samples': len(pixels), 'steps': steps, 'training_forwards': 4 * steps,
        'bn_forward_updates': updates, 'accuracy': int(correct) / len(pixels),
        'sam_gradient_norm': float(norms / len(pixels)),
        'train_order_sha256': array_digest(np.asarray(ids)[order.numpy()]),
        'augmentation_sha256': array_digest(torch.cat(parameters).cpu().numpy()),
        'sam_passes': [{'loss': float(values[p, 0]), 'ce': float(values[p, 1]),
            'aux': float(values[p, 2]), 'crl': float(values[p, 3]),
            'branches': {name: {'samples': counts[j], 'loss_sum': float(sums[p, j]),
                'loss_mean': float(sums[p, j] / counts[j]) if counts[j] else None,
                'effective_coefficient': MATRIX[cell][1] * counts[j] / len(pixels)}
                for j, name in enumerate(('regmixup', 'apr'))}} for p in range(2)],
        'max_correctness': correctness.max_correctness}


@torch.inference_mode()
def validation(model, pixels, labels, normalized=False, batch_size=128):
    model.eval()
    batches = []
    for begin in range(0, len(pixels), batch_size):
        values = pixels[begin:begin + batch_size]
        batches.append(model(values if normalized else normalize_cifar(values)).cpu().numpy())
    logits = np.concatenate(batches)
    targets = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    # The same exported scores define both live selection and independent CE audit.
    z = logits.astype(np.float64)
    loss = float((logsumexp(z, axis=1) - z[np.arange(len(z)), targets]).mean())
    correct = int((z.argmax(1) == targets).sum())
    if not np.isfinite(z).all() or not np.isfinite(loss):
        raise FloatingPointError('Nonfinite Validation output.')
    return {'loss': loss, 'correct': correct, 'accuracy': correct / len(z), 'samples': len(z)}, logits


def metrics(ids, labels, logits):
    probability = softmax(np.asarray(logits, np.float64), axis=1)
    result, _ = b3_answer_metrics(ids, labels, np.stack((probability, probability)),
                                np.stack((1. - probability.max(1),) * 2))
    return result['clean']


def atomic_save(value, path):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    torch.save(value, pending)
    pending.replace(path)


def save_resume(path, model, optimizer, cosine, swa, swa_scheduler, correctness, streams, epoch, history, best, config):
    atomic_save({'model': model.state_dict(), 'sgd': optimizer.state_dict(), 'cosine': cosine.state_dict(),
        'swa': swa.state_dict(), 'swa_scheduler': swa_scheduler.state_dict(),
        'correctness': correctness.state_dict(), 'streams': streams.state_dict(),
        'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'epoch': epoch, 'history': history, 'best': best, 'config': config}, path)


def restore_resume(path, model, optimizer, cosine, swa, swa_scheduler, correctness, streams, config):
    saved = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    if saved['config'] != config:
        raise ValueError('Resume cell, weight, stage, source, data, environment or streams changed.')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['sgd'])
    cosine.load_state_dict(saved['cosine'])
    swa.load_state_dict(saved['swa'], strict=True)
    swa_scheduler.load_state_dict(saved['swa_scheduler'])
    correctness.load_state_dict(saved['correctness'])
    streams.load_state_dict(saved['streams'])
    torch.set_rng_state(saved['cpu_rng'].cpu())
    if saved['cuda_rng']:
        torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])
    return saved['epoch'], saved['history'], saved['best']


def load_training_data():
    # Read ONLY the five original training files. CIFAR10's constructor also
    # checks the official test file, which this experiment must not access.
    data, labels = [], []
    for number in range(1, 6):
        with (ROOT / f'data/cifar-10-batches-py/data_batch_{number}').open('rb') as stream:
            batch = pickle.load(stream, encoding='latin1')
        data.append(batch['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        labels.extend(batch['labels'])
    data, labels = np.concatenate(data), np.asarray(labels, np.int64)
    split = read_json(SOURCES / 'split-manifest.json')
    partitions = verify_split(split)
    if array_digest(data) != split['all_training_pixels_sha256'] or array_digest(labels) != split['all_training_targets_sha256']:
        raise ValueError('Original training pixels or labels changed.')
    train, val = (np.asarray(partitions[name], np.int64) for name in ('train', 'validation'))
    if (len(train), len(val)) != (38992, 3901):
        raise ValueError('Frozen Train/Validation cardinalities changed.')
    return data, labels, train, val


def prepare(output):
    output = Path(output).resolve()
    if output.parent != BASE.resolve() or not output.name.startswith('apr-ablation-v1-'):
        raise ValueError('Use an independent apr-ablation-v1-* directory under Round 27 runs.')
    data, labels, train, val = load_training_data()
    hashes = source_hashes()
    output.mkdir(exist_ok=False)
    inputs = output / 'inputs'
    inputs.mkdir()
    np.savez_compressed(inputs / 'split-labels.npz', train=train, validation=val,
                        train_targets=labels[train], validation_targets=labels[val])
    noise = np.random.Generator(np.random.PCG64(20261212)).standard_normal(
        (len(val), 32, 32, 3), dtype=np.float32)
    gaussian = np.clip(data[val].astype(np.float32) / np.float32(255.) + np.float32(.10) * noise, 0., 1.)
    np.savez_compressed(inputs / 'gaussian-validation.npz', ids=val, targets=labels[val], pixels=gaussian)
    for name in SOURCES_BOUND:
        target = inputs / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    environment = runtime_environment()
    write_json(inputs / 'environment.json', environment)
    protocol = {'kind': 'round27-apr-ablation-v1', 'created': now(),
        'base_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'seed': 142, 'matrix': {cell: {'apr_fraction': r, 'aux_weight': w} for cell, (r, w) in MATRIX.items()},
        'epochs': 40, 'cosine_T_max': 200, 'swa_start': 120, 'train_samples': len(train), 'validation_samples': len(val),
        'selection': 'earliest highest clean Validation correct count; online only',
        'primary_development_metric': 'Gaussian Validation risk@90; descriptive only',
        'metric_definitions': {'probabilities': 'own logits; float64 softmax; one forward per image',
            'risk_score': '1-MSP', 'risk90': 'ceil(0.9*N) accepted; errors/accepted; ascending risk then round10-v1 original ID SHA256',
            'accuracy': 'correct/N', 'error_auroc': 'error is positive', 'ece': '15 equal-width confidence bins',
            'aurc': 'mean cumulative errors/accepted over all N coverages',
            'differences': 'raw fractions; convert to pp only for display'},
        'official_test_accessed': False, 'source_sha256': hashes, 'environment': environment,
        'split_sha256': digest(SOURCES / 'split-manifest.json'),
        'train_ids_sha256': array_digest(train), 'validation_ids_sha256': array_digest(val),
        'train_targets_sha256': array_digest(labels[train]), 'validation_targets_sha256': array_digest(labels[val]),
        'stream_version': 'round27-apr-stream-v1', 'stream_seeds': Streams('cpu').seeds,
        'stream_devices': {name: 'numpy-cpu' if name == 'beta' else 'cpu' if name == 'order' else 'cuda'
                           for name in STREAM_NAMES},
        'gaussian': {'seed': 20261212, 'generator': 'NumPy PCG64', 'sigma_pixel_units': .10,
            'noise_shape': list(noise.shape), 'noise_dtype': 'float32', 'noise_sha256': array_digest(noise),
            'pixels_sha256': array_digest(gaussian), 'numpy': np.__version__},
        'inputs_sha256': {p.name: digest(p) for p in inputs.iterdir() if p.is_file()}}
    write_json(output / 'protocol.json', protocol)
    return protocol


def verify_prepared(output):
    output = Path(output)
    protocol = read_json(output / 'protocol.json')
    if source_hashes() != protocol['source_sha256']:
        raise ValueError('Experiment source changed after preparation.')
    if runtime_environment() != protocol['environment']:
        raise ValueError('Actual Python, NumPy, Torch, CUDA, cuDNN, GPU or platform changed.')
    for name, expected in protocol['inputs_sha256'].items():
        if digest(output / 'inputs' / name) != expected:
            raise ValueError(f'Frozen experiment input changed: {name}')
    return protocol


def train_cell(root, cell, stage='pilot', resume=False, stop_after_epoch=None, smoke_replay=False):
    if cell not in MATRIX or stage not in ('pilot', 'smoke'):
        raise ValueError('Only six approved cells and pilot/smoke stages are supported.')
    protocol = verify_prepared(root)
    data, labels, train, val = load_training_data()
    recipe = {**RECIPE, 'epochs': 40}
    if stage == 'smoke':
        train = np.concatenate([train[labels[train] == c][:103 if c < 4 else 102] for c in range(10)])
        val = np.concatenate([val[labels[val] == c][:26 if c < 6 else 25] for c in range(10)])
        recipe.update(epochs=3, swa_start=1)
    if not torch.cuda.is_available():
        raise RuntimeError('The approved experiment requires CUDA FP32.')
    torch.set_num_threads(4)
    random.seed(142)
    np.random.seed(142)
    torch.manual_seed(142)
    torch.cuda.manual_seed_all(142)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_sure().to('cuda')
    streams = Streams('cuda')
    initial = state_hash(model.state_dict())
    config = {'cell': cell, 'seed': 142, 'stage': stage, 'recipe': recipe,
        'apr_fraction': MATRIX[cell][0], 'aux_weight': MATRIX[cell][1], 'source_sha256': protocol['source_sha256'],
        'environment': protocol['environment'], 'protocol_sha256': digest(Path(root) / 'protocol.json'),
        'initial_state_sha256': initial, 'train_ids_sha256': array_digest(train),
        'validation_ids_sha256': array_digest(val), 'train_targets_sha256': array_digest(labels[train]),
        'validation_targets_sha256': array_digest(labels[val]), 'stream_version': protocol['stream_version'],
        'stream_seeds': streams.seeds, 'test_data_used': False}
    if smoke_replay and stage != 'smoke':
        raise ValueError('Replay is only available for the isolated smoke check.')
    output = Path(root) / ('smoke-replay' if smoke_replay else stage) / cell / 'seed-142'
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        np.savez_compressed(output / 'training-ids.npz', train=train, validation=val,
                            train_targets=labels[train], validation_targets=labels[val])
    elif (output / 'summary.json').exists():
        raise FileExistsError('Completed cells cannot be resumed or overwritten.')
    train_pixels, val_pixels = [torch.as_tensor(np.ascontiguousarray(data[ix].transpose(0, 3, 1, 2)), device='cuda')
                               for ix in (train, val)]
    train_labels, val_labels = [torch.as_tensor(labels[ix], device='cuda') for ix in (train, val)]
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    swa = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=.05, anneal_epochs=10, anneal_strategy='cos')
    correctness = CorrectnessHistory(len(train), 'cuda')
    first, history, best = 1, [], None
    if resume:
        finished, history, best = restore_resume(output / 'resume.pt', model, optimizer, cosine,
            swa, swa_scheduler, correctness, streams, config)
        first = finished + 1
        if best is not None:
            atomic_save(best, output / 'best.pt')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(json.dumps({'event': 'cell_started', 'cell': cell, 'stage': stage, 'first_epoch': first, 'time': now()}), flush=True)
    with WakeGuard():
        for epoch in range(first, recipe['epochs'] + 1):
            t0 = time.perf_counter()
            lr = optimizer.param_groups[0]['lr']
            train_stats = train_epoch(model, train_pixels, train_labels, train, optimizer, correctness,
                                      streams, cell, epoch)
            bn_pass = None
            if epoch > recipe['swa_start']:
                swa.update_parameters(model)
                swa_scheduler.step()
                bn_before = array_digest(streams['swa_bn'].get_state().cpu().numpy())
                bn_pass = update_swa_bn(swa, train_pixels, streams['swa_bn'])
                bn_pass['rng_before_sha256'] = bn_before
                bn_pass['rng_after_sha256'] = array_digest(streams['swa_bn'].get_state().cpu().numpy())
                candidate, kind = swa.module, 'SWA'
            else:
                cosine.step()
                candidate, kind = model, 'online'
            val_stats, logits = validation(candidate, val_pixels, val_labels)
            record = {'epoch': epoch, 'lr': lr, 'train': train_stats, 'validation': val_stats,
                'validation_model': kind, 'swa_n_averaged': int(swa.n_averaged), 'swa_bn': bn_pass,
                'seconds': time.perf_counter() - t0}
            history.append(record)
            if best is None or val_stats['correct'] > best['validation']['correct']:
                best = {'model_state_dict': {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()},
                    'epoch': epoch, 'model_type': kind, 'swa_n_averaged': int(swa.n_averaged),
                    'validation': val_stats, 'validation_logits': logits, 'config': config}
                atomic_save(best, output / 'best.pt')
            write_json(output / 'history.json', history)
            # Every complete epoch is recoverable; SAM has already restored parameters.
            save_resume(output / 'resume.pt', model, optimizer, cosine, swa, swa_scheduler, correctness,
                        streams, epoch, history, best, config)
            print(json.dumps({'cell': cell, 'stage': stage, 'epoch': epoch, 'val_correct': val_stats['correct'],
                              'val_acc': val_stats['accuracy'], 'seconds': record['seconds'], 'time': now()}), flush=True)
            if stop_after_epoch == epoch and epoch < recipe['epochs']:
                return {'complete': False, 'epoch': epoch, 'cell': cell}
    verify_prepared(root)
    selected = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    expected = max(history, key=lambda row: row['validation']['correct'])
    if selected['epoch'] != expected['epoch'] or selected['model_type'] != expected['validation_model']:
        raise RuntimeError('Earliest-best selection failed.')
    model.load_state_dict(selected['model_state_dict'], strict=True)
    before = state_hash(model.state_dict())
    rng_before = streams.state_dict()
    counts_before = correctness.counts.clone()
    replay, logits = validation(model, val_pixels, val_labels)
    independent_ce = float(-np.log(softmax(logits.astype(np.float64), axis=1)[np.arange(len(val)), labels[val]]).mean())
    if (replay['correct'] != selected['validation']['correct'] or
        abs(replay['loss'] - selected['validation']['loss']) > 1e-7 or
        abs(independent_ce - replay['loss']) > 1e-7 or
        not np.array_equal(logits, selected['validation_logits'])):
        raise RuntimeError('Same-device reload/logits/float64 CE audit failed.')
    np.savez_compressed(output / 'validation-logits.npz', ids=val, targets=labels[val], logits=logits)
    gaussian_metrics = None
    if stage == 'pilot':
        with np.load(Path(root) / 'inputs/gaussian-validation.npz') as view:
            np.testing.assert_array_equal(view['ids'], val)
            np.testing.assert_array_equal(view['targets'], labels[val])
            gaussian = torch.as_tensor(np.ascontiguousarray(view['pixels'].transpose(0, 3, 1, 2)), device='cuda')
        _, gaussian_logits = validation(model, (gaussian - .5) / .5, val_labels, normalized=True)
        np.savez_compressed(output / 'gaussian-logits.npz', ids=val, targets=labels[val], logits=gaussian_logits)
        gaussian_metrics = metrics(val, labels[val], gaussian_logits)
    if state_hash(model.state_dict()) != before or not torch.equal(counts_before, correctness.counts):
        raise RuntimeError('Validation mutated parameters, BN or CRL.')
    after_streams = streams.state_dict()
    if any(not torch.equal(v, after_streams['generators'][k]) for k, v in rng_before['generators'].items()) or rng_before['beta'] != after_streams['beta']:
        raise RuntimeError('Validation consumed training RNG.')
    receipt = {'earliest_best_verified': True, 'strict_reload_verified': True,
        'logits_exact': True, 'correct_count_equal': True, 'ce_absolute_difference': abs(replay['loss'] - selected['validation']['loss']),
        'independent_ce_absolute_difference': abs(independent_ce - replay['loss']), 'parameters_bn_crl_rng_unchanged': True,
        'selected_state_sha256': before, 'checkpoint_sha256': digest(output / 'best.pt')}
    write_json(output / 'reload-verification.json', receipt)
    summary = {'complete': True, 'cell': cell, 'stage': stage, 'seed': 142, 'epochs': recipe['epochs'],
        'apr_fraction': MATRIX[cell][0], 'aux_weight': MATRIX[cell][1], 'selected_epoch': selected['epoch'],
        'selected_model': selected['model_type'], 'selected_validation': replay,
        'clean': metrics(val, labels[val], logits), 'gaussian': gaussian_metrics,
        'epoch40_accuracy': history[-1]['validation']['accuracy'],
        'last10_mean_accuracy': float(np.mean([r['validation']['accuracy'] for r in history[-10:]])),
        'training_validation_seconds': float(sum(r['seconds'] for r in history)),
        'this_invocation_wall_seconds': time.perf_counter() - started,
        'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
        'total_sgd_steps': sum(r['train']['steps'] for r in history),
        'total_training_forwards': sum(r['train']['training_forwards'] for r in history),
        'swa_n_averaged': int(swa.n_averaged), 'initial_state_sha256': initial,
        'checkpoint_sha256': receipt['checkpoint_sha256'], 'test_data_used': False}
    write_json(output / 'summary.json', summary)
    print(json.dumps({'event': 'cell_complete', 'cell': cell, 'stage': stage, 'selected_epoch': selected['epoch'], 'time': now()}), flush=True)
    return summary
