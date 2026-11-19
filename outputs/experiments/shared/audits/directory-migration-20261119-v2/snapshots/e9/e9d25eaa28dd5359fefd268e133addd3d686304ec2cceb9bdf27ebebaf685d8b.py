"""Execute the approved, bounded SDN experiment; each phase has fresh artifacts."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import shutil
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

from scripts import benchmark_reliability_cost as cost
from scripts.run_reliability_round3 import assert_classifier_unchanged, hashes, verify_hashes
from scripts.train_confidnet import configure_torch, cpu_state
from src.confidnet_baseline import ConfidNetHead, frozen_teacher_forward
from src.early_exit import FrozenEarlyExit, SDNInternalClassifier
from src.early_exit_reliability import (SEEDS, THRESHOLDS, SPLIT_SEED, BOOTSTRAP_SEED,
    a_features, confusion, cutoff_at_90, fit_lr, metrics, output_features,
    paired_bootstrap, probability, simulate, split_reliability)
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.models import build_classifier
from src.reliability_features import load_reliability_cache


ROOT = Path(__file__).resolve().parents[1]


def new_output(phase):
    path = ROOT / 'outputs' / f'early-exit-round7-{phase}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    path.mkdir(exist_ok=False)
    return path, Trajectory(path)


def snapshot_sources(output, sources):
    for path in sources:
        path = Path(path).resolve()
        if path.suffix == '.py' and path.is_relative_to(ROOT):
            saved = output / 'source' / path.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, saved)


def setup():
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError('Approved timing protocol requires the existing CUDA device.')
    config = cost.read_json(cost.checked_member(cost.ROUND2, 'config.json'))
    checkpoint = Path(config['checkpoint'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state['epoch'] != 194:
        raise ValueError('Expected original epoch194 classifier.')
    teacher = build_classifier().to('cuda').eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'])
    bundle = joblib.load(cost.checked_member(cost.ROUND2, 'models.joblib'))
    with np.load(cost.checked_member(cost.ROUND1, 'prototypes.npz')) as saved:
        prototypes = saved['prototypes'].copy()
    source_cache = Path(config['query_caches']['reliability_train'])
    records, provenance = load_reliability_cache(source_cache)
    if file_sha256(checkpoint) != provenance['checkpoint_sha256']:
        raise ValueError('Classifier source hash mismatch.')
    dataset = CIFAR10(config['data_dir'], train=True, download=False)
    split_file = Path(config['data_dir']) / 'splits/cifar10-seed42.json'
    splits = cost.read_json(split_file)['indices']
    np.testing.assert_array_equal(np.asarray(dataset.targets)[records['original_image_id']], records['targets'])
    sources = [checkpoint, split_file, source_cache,
               cost.ROUND2 / 'models.joblib', cost.ROUND1 / 'prototypes.npz',
               ROOT / 'src/early_exit.py', ROOT / 'src/early_exit_reliability.py', Path(__file__)]
    return teacher, state, dataset, splits, records, bundle, prototypes, sources


def original_a_probability(bundle, x):
    columns = bundle['columns']['A']
    z = (x - bundle['scaler'].mean_[columns]) / bundle['scaler'].scale_[columns]
    return bundle['models']['A'].predict_proba(z)[:, 1]


class Runtime:
    """Same resident uint8 input/float32 backbone/float64 scores as earlier cost runs."""

    def __init__(self, teacher, prototypes, original_bundle, full_lr=None, confidnet=None):
        self.teacher, self.prototypes, self.original_bundle = teacher, prototypes, original_bundle
        self.full_lr, self.confidnet = full_lr, confidnet
        self.routes = {}
        self.cutoffs = {}

    def final_score(self, name, logits, pooled, early, lr=None):
        if name == 'Margin':
            return -output_features(logits)[:, 2]
        x = a_features(logits, pooled, self.prototypes)
        if name == 'A-LR-original':
            return 1 - original_a_probability(self.original_bundle, x)
        if name == 'A-LR+confusion':
            x = np.column_stack((x, confusion(early, logits)))
        return 1 - probability(lr or self.full_lr, x)

    @torch.inference_mode()
    def infer(self, name, images):
        pixels = images.float() / 255 if images.dtype == torch.uint8 else images
        inputs = (pixels * 2 - 1).to('cuda')
        if name in self.routes:
            route = self.routes[name]
            gate = (lambda z: output_features(z)[:, 0]) if route['family'] == 'MSP' else (
                lambda z: probability(route['gate'], output_features(z)))
            return route['model'].infer(inputs, gate, route['threshold'],
                lambda z, h, e: self.final_score(route['final'], z, h, e, route.get('lr')),
                self.cutoffs.get(name, np.inf))
        if name in ('MSP', 'Margin'):
            logits = self.teacher(inputs).cpu().numpy()
            z = logits.astype(np.float64)
            if name == 'MSP':
                shifted = z - z.max(axis=1, keepdims=True)
                log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
                score = 1 - np.exp(log_p).max(axis=1)
            else:
                top = np.sort(z, axis=1)[:, -2:]
                score = top[:, 0] - top[:, 1]
        else:
            z, h = frozen_teacher_forward(self.teacher, inputs)
            if name == 'ConfidNet-Head':
                score = -self.confidnet(h).sigmoid().flatten().cpu().numpy()
                logits = z.cpu().numpy()
            else:
                logits, pooled = z.cpu().numpy(), h.cpu().numpy()
                score = self.final_score(name, logits, pooled, None)
        return {'prediction': logits.argmax(1), 'logits': logits,
                'accepted': score <= self.cutoffs.get(name, np.inf),
                'early': np.zeros(len(images), dtype=bool), 'final_score': score,
                'gate_probability': np.full(len(images), np.nan),
                'exit': np.full(len(images), 'final')}


def benchmark(runtime, names, images_by_view, output, trajectory, quick=False):
    """Within-round interleaving, shared requests, synchronization outside and inside boundary."""
    rows = []
    rng = np.random.default_rng(20261128)
    for batch in (1, 128):
        iterations, warmup = ((4, 2) if quick else (200, 30)) if batch == 1 else (
            (2, 1) if quick else (20, 5))
        batches = [images[start:start+batch] for start in range(0, min(map(len, images_by_view))-batch+1, batch)
                   for images in images_by_view]
        rounds = 1 if quick else 3
        for round_id in range(rounds):
            for name in names:
                for i in range(warmup):
                    runtime.infer(name, batches[i % len(batches)])
            torch.cuda.synchronize()
            for i in range(iterations):
                sample = batches[i % len(batches)]
                for name in rng.permutation(names):
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    started = time.perf_counter_ns()
                    result = runtime.infer(name, sample)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    rows.append({'method': str(name), 'batch': batch, 'round': round_id + 1,
                                 'iteration': i, 'milliseconds': elapsed,
                                 'early_count': int(result['early'].sum()),
                                 'prediction_checksum': int(result['prediction'].sum()),
                                 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                                 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20})
            trajectory.add('timing_round', batch=batch, round=round_id+1, methods=list(names))
            print(json.dumps({'timing_batch': batch, 'round': round_id+1}), flush=True)
    write_csv(output / 'timing-raw.csv', rows)
    summary = {}
    for name in names:
        summary[name] = {}
        for batch in (1, 128):
            group = [r for r in rows if r['method'] == name and r['batch'] == batch]
            values = np.array([r['milliseconds'] for r in group])
            summary[name][str(batch)] = {'mean_ms': float(values.mean()),
                'p50_ms': float(np.median(values)), 'p95_ms': float(np.quantile(values, .95)),
                'images_per_second': float(batch * 1000 / values.mean()), 'samples': len(values),
                'peak_allocated_mib': max(r['peak_allocated_mib'] for r in group),
                'peak_reserved_mib': max(r['peak_reserved_mib'] for r in group)}
    write_json(output / 'timing-summary.json', summary)
    return summary


def smoke(quick=False):
    output, trajectory = new_output('smoke' if quick else 'feasibility')
    teacher, state, dataset, splits, records, bundle, prototypes, sources = setup()
    ids = records['original_image_id'][:1024]
    images = torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy())
    runtime = Runtime(teacher, prototypes, bundle)
    for position in ('layer2', 'layer3'):
        torch.manual_seed(42)
        model = FrozenEarlyExit(teacher, SDNInternalClassifier(position).to('cuda')).eval()
        for mode, threshold in [('all', 0.), ('none', None)]:
            runtime.routes[f'{position}-{mode}'] = {'model': model, 'family': 'MSP',
                                                     'threshold': threshold, 'final': 'Margin'}
    provenance = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output / 'config.json', {'phase': 'unlabelled_feasibility', 'quick': quick,
        'input_sha256': provenance, 'ids': ids.tolist(), 'quality_evaluated': False,
        'precision': 'float32 backbone, float64 CPU scoring, TF32 disabled',
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'boundary': 'resident CPU images -> preprocessing/transfer/conditional inference/scoring/CPU output'})
    # Disabled exiting must match the original classifier at both batch sizes.
    equivalence = {}
    for batch in (1, 128):
        reference = runtime.infer('MSP', images[:batch])
        for position in ('layer2', 'layer3'):
            result = runtime.infer(f'{position}-none', images[:batch])
            np.testing.assert_array_equal(result['prediction'], reference['prediction'])
            equivalence[f'{position}/batch{batch}'] = float(abs(result['logits'] - reference['logits']).max())
    timing = benchmark(runtime, ('MSP', 'Margin', 'A-LR-original', 'layer2-all', 'layer2-none',
                                  'layer3-all', 'layer3-none'), [images], output, trajectory, quick)
    eligible = [p for p in ('layer2', 'layer3') if timing[f'{p}-all']['1']['mean_ms'] <=
                .85 * timing['A-LR-original']['1']['mean_ms']]
    assert_classifier_unchanged(teacher, state)
    verify_hashes(provenance)
    summary = {'phase': 'feasibility', 'eligible_positions': eligible, 'quick': quick,
               'logits_max_differences': equivalence, 'classifier_unchanged': True,
               'quality_evaluated': False, 'timing': timing,
               'stop_acceleration': not eligible if not quick else None}
    finalize(output, summary, trajectory)
    print(json.dumps({'output': str(output), 'eligible_positions': eligible, 'timing': timing}), flush=True)
    return output


def training_augmentation(pixels):
    """RandomCrop(32,padding=4) with zero padding, then independent horizontal flips."""
    n = len(pixels)
    padded = F.pad(pixels.float() / 255, (4, 4, 4, 4))
    offsets = torch.randint(0, 9, (n, 2), device=pixels.device)
    rows = offsets[:, 0, None, None] + torch.arange(32, device=pixels.device)[None, :, None]
    cols = offsets[:, 1, None, None] + torch.arange(32, device=pixels.device)[None, None, :]
    cropped = padded[torch.arange(n, device=pixels.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
    flipped = torch.rand(n, device=pixels.device) < .5
    cropped[flipped] = cropped[flipped].flip(-1)
    return cropped * 2 - 1


def train(feasibility):
    prior = verify_run(feasibility)
    if prior.get('quick') or not prior['eligible_positions']:
        raise ValueError('Training requires a full, passing feasibility measurement.')
    positions = prior['eligible_positions']
    output, trajectory = new_output('training')
    teacher, state, dataset, splits, records, bundle, prototypes, sources = setup()
    sources += [feasibility / 'manifest.json', feasibility / 'summary.json']
    provenance = hashes(sources)
    snapshot_sources(output, sources)
    config = {'phase': 'training', 'positions': positions, 'seeds': SEEDS, 'epochs': 25,
        'batch': 128, 'optimizer': {'name': 'Adam', 'lr': .001, 'weight_decay': .0001},
        'decay_after_epoch': 15, 'selection': 'fixed epoch25', 'input_sha256': provenance,
        'train_ids': splits['classifier_train'], 'head_budget_maximum': 6,
        'feasibility': str(feasibility)}
    write_json(output / 'config.json', config)
    pixels = torch.from_numpy(dataset.data[splits['classifier_train']].transpose(0, 3, 1, 2).copy()).to('cuda')
    labels = torch.tensor(np.asarray(dataset.targets)[splits['classifier_train']], device='cuda')
    history = []
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        heads = {p: SDNInternalClassifier(p).to('cuda').train() for p in positions}
        optimizers = {p: torch.optim.Adam(h.parameters(), lr=.001, weight_decay=.0001) for p, h in heads.items()}
        for epoch in range(1, 26):
            started = time.perf_counter()
            order = torch.randperm(len(pixels), device='cuda')
            loss_sums = {p: 0. for p in positions}
            correct_sums = {p: 0 for p in positions}
            teacher.eval()
            for start in range(0, len(order), 128):
                idx = order[start:start+128]
                with torch.no_grad():
                    x = training_augmentation(pixels[idx])
                    x = teacher.maxpool(teacher.relu(teacher.bn1(teacher.conv1(x))))
                    layer2 = teacher.layer2(teacher.layer1(x))
                    features = {'layer2': layer2}
                    if 'layer3' in positions:
                        features['layer3'] = teacher.layer3(layer2)
                for p, head in heads.items():
                    optimizers[p].zero_grad(set_to_none=True)
                    logits = head(features[p])
                    loss = F.cross_entropy(logits, labels[idx])
                    loss.backward(); optimizers[p].step()
                    loss_sums[p] += float(loss.detach()) * len(idx)
                    correct_sums[p] += int((logits.argmax(1) == labels[idx]).sum())
            assert_classifier_unchanged(teacher, state)
            for p, head in heads.items():
                row = {'seed': seed, 'position': p, 'epoch': epoch, 'loss': loss_sums[p] / len(pixels),
                       'accuracy': correct_sums[p] / len(pixels), 'alpha': head.alpha.item(),
                       'lr': optimizers[p].param_groups[0]['lr'], 'seconds': time.perf_counter()-started}
                history.append(row)
                trajectory.add('epoch', **row)
            write_csv(output / 'history.csv', history)
            print(json.dumps({'seed': seed, 'epoch': epoch, 'seconds': time.perf_counter()-started,
                              'accuracy': {p: correct_sums[p]/len(pixels) for p in positions}}), flush=True)
            if epoch == 15:
                for optimizer in optimizers.values():
                    for group in optimizer.param_groups:
                        group['lr'] *= .1
        for p, head in heads.items():
            torch.save({'head': cpu_state(head), 'seed': seed, 'position': p, 'epoch': 25,
                        'classifier_sha256': provenance[str(sources[0].resolve())],
                        'config': config}, output / f'{p}-seed{seed}.pt')
        trajectory.add('seed_completed', seed=seed)
    verify_hashes(provenance)
    summary = {'phase': 'training', 'seeds': list(SEEDS), 'positions': positions,
               'heads': len(positions) * len(SEEDS), 'epochs': 25, 'classifier_unchanged': True}
    finalize(output, summary, trajectory)
    print(json.dumps({'training_output': str(output)}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('smoke', 'feasibility', 'train', 'develop', 'check', 'confirm', 'all'), default='all')
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.phase in ('smoke', 'feasibility', 'all'):
            source = smoke(args.phase == 'smoke')
            if args.phase == 'all' and verify_run(source)['eligible_positions']:
                source = train(source)
                from scripts.early_exit_round7_evaluation import develop, check, confirm
                source = develop(source)
                source = check(source)
                if verify_run(source).get('passed'):
                    confirm(source)
                from scripts.evaluate_early_exit_round7_history import run as history
                history(Path(verify_run(source)['development']))
        elif args.phase == 'train':
            if args.source is None:
                parser.error('--source feasibility directory is required')
            train(args.source)
        else:
            if args.source is None:
                parser.error('--source is required')
            from scripts.early_exit_round7_evaluation import develop, check, confirm
            {'develop': develop, 'check': check, 'confirm': confirm}[args.phase](args.source)


if __name__ == '__main__':
    main()
