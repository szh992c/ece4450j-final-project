"""Measure single-model CPU-to-CPU inference after round17 training is complete."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from src.evaluate_baselines import write_csv
from src.round14_execution import gpu_settings, inference_precision
from src.round15_timing import choose_pool, measure, POOL_SEED
from src.round17_evaluation import model_from_training, validation_images
from src.round17_execution import ROOT, DOCS, bindings, bounded, start, complete, completed, save_npz, WakeGuard
from src.round17_training import training_data
from src.sure_extensions import VARIANTS


def benchmark(training, seed, phase, output):
    training, output = Path(training), bounded(output)
    variants = tuple(VARIANTS) if phase == 'pilot' else ('ce', 'combined')
    directories = {variant: training / variant / f'seed-{seed}' for variant in variants}
    summaries = {variant: completed(directory) for variant, directory in directories.items()}
    samples = next(iter(summaries.values()))['train_samples']
    config = {'kind': 'round17-single-model-inference-cost-v1', 'phase': phase, 'seed': seed,
              'variants': list(variants), 'pool_seed': POOL_SEED, 'pool_originals': 256,
              'order_seed': 20261198 + seed, 'repetitions': 3,
              'measured_views': ['clean', 'paired-perturbation'], 'paired_view_seed': 20261196,
              'precision': inference_precision(), 'gpu': torch.cuda.get_device_name(),
              'checkpoints': {variant: summary['checkpoint_sha256'] for variant, summary in summaries.items()},
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_timing.py',
                                         ROOT / 'src/round17_evaluation.py', ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    gpu_settings()
    trajectory = start(output, config)
    data, labels, groups, _, ids = training_data(phase, samples)
    chosen = choose_pool(ids, labels[ids], groups[ids], size=256)
    selected_ids = ids[chosen]
    images = torch.from_numpy(validation_images(data.data[selected_ids], selected_ids))
    save_npz(output / 'pool.npz', {'ids': selected_ids, 'targets': labels[selected_ids], 'groups': groups[selected_ids]},
             {'pool_seed': POOL_SEED})
    models = {variant: model_from_training(directory, phase, variant, seed)[0] for variant, directory in directories.items()}
    states = {variant: {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
              for variant, model in models.items()}
    rng = np.random.default_rng(config['order_seed'])

    @torch.inference_mode()
    def infer(batch, variant):
        normalized = ((batch - .5) / .5).to('cuda', dtype=torch.float32)
        logits = models[variant](normalized).cpu().numpy()
        probability = softmax(logits.astype(np.float64), axis=1)
        return probability.argmax(1), 1. - probability.max(1)

    requests = []
    with WakeGuard():
        for variant in variants:
            for size in (1, 128):
                for _ in range(8):
                    infer(images[0, :size], variant)
        for repetition in range(config['repetitions']):
            for size in (1, 128):
                blocks = [(view, rows) for view in range(2) for rows in rng.permutation(len(chosen)).reshape(-1, size)]
                for request_index, index in enumerate(rng.permutation(len(blocks))):
                    view, rows = blocks[index]
                    batch = images[view, rows]
                    for order, variant in enumerate(rng.permutation(variants).tolist()):
                        answer, milliseconds, peak, begin, end = measure(lambda x: infer(x, variant), batch)
                        prediction, score = answer
                        requests.append({'seed': seed, 'variant': variant, 'phase': phase, 'repetition': repetition,
                                         'request': request_index, 'order': order, 'view': ('clean', 'augmented')[view],
                                         'batch_size': size, 'ids': selected_ids[rows].tolist(),
                                         'predictions': prediction.tolist(), 'risk_scores': score.tolist(),
                                         'milliseconds': milliseconds, 'peak_shared_allocated_mib': peak,
                                         'wall_start_ns': begin, 'wall_end_ns': end})
    write_csv(output / 'requests.csv', requests)
    for variant, model in models.items():
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor.cpu(), states[variant][name]):
                raise RuntimeError('Inference timing changed the selected weight or BatchNorm statistics.')
    costs = {}
    for variant in variants:
        costs[variant] = {}
        for size in (1, 128):
            times = np.array([row['milliseconds'] for row in requests if row['variant'] == variant and row['batch_size'] == size])
            costs[variant][str(size)] = {'requests': len(times), 'mean_ms': float(times.mean()),
                                        'p95_ms': float(np.quantile(times, .95)),
                                        'images_per_second': float(size * 1000. / times.mean())}
    return complete(output, {'kind': config['kind'], 'seed': seed, 'phase': phase, 'costs': costs,
                             'requests': len(requests), 'selected_weights_and_bn_unchanged': True,
                             'boundary': 'decoded CPU batch to CPU own class and MSP error score',
                             'latency_is_not_a_quality_gate': True}, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--phase', choices=('pilot', 'full'), required=True)
    parser.add_argument('--seed', type=int, choices=(142, 242), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.training, args.seed, args.phase, args.output)
