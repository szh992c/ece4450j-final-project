"""Measure CPU-to-CPU inference for one completed SURE seed and its comparators."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv
from src.round14_execution import gpu_settings, inference_precision
from src.round14_pipeline import frozen_runtime, paired_images
from src.round15_timing import POOL_SEED, choose_pool, measure
from src.round16_evaluation import METHODS, VIEWS, development_rows
from src.round16_execution import FITTING, ROOT, TRAINING, WakeGuard, bindings, complete, completed, start
from src.sure_training import build_sure


def benchmark(training, group, output):
    seed = 100 * group + 42
    directory = training / f'seed-{seed}'
    receipt = completed(directory)
    if receipt['seed'] != seed or receipt['kind'] != 'round16-sure-trained-v1':
        raise ValueError('Timing requires a completed matching SURE model.')
    config = {'kind': 'round16-inference-cost-v1', 'seed': seed, 'pool_seed': POOL_SEED,
              'pool_originals': 256, 'order_seed': 20261193 + group, 'repetitions': 3,
              'precision': inference_precision(), 'gpu': torch.cuda.get_device_name(),
              'sure_checkpoint_sha256': receipt['checkpoint_sha256'],
              'comparator_fitting_manifest_sha256': digest(FITTING / f'group-{group}/manifest.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_timing.py',
                                         ROOT / 'src/round14_reliability.py', ROOT / 'src/round16_evaluation.py',
                                         ROOT / 'src/sure_training.py'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    gpu_settings()
    runtime, _, states = frozen_runtime(TRAINING, FITTING, group)
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    sure = build_sure().to('cuda').eval().requires_grad_(False)
    sure.load_state_dict(checkpoint['model_state_dict'], strict=True)
    pixels, ids, targets, groups = development_rows()
    chosen = choose_pool(ids, targets, groups, size=config['pool_originals'])
    images = torch.from_numpy(paired_images(pixels[chosen], ids[chosen]))
    np.savez_compressed(output / 'pool.npz', ids=ids[chosen], targets=targets[chosen], groups=groups[chosen])
    rng = np.random.default_rng(config['order_seed'])

    @torch.inference_mode()
    def infer(batch, method):
        if method != 'SURE':
            result = runtime.infer(batch, method)
            return result['prediction'], result['final_score']
        logits = sure(runtime.preprocess(batch)).cpu().numpy()
        probability = softmax(logits.astype(np.float64), axis=1)
        return probability.argmax(1), 1 - probability.max(1)

    requests = []
    with WakeGuard():
        for method in METHODS:
            for batch_size in (1, 128):
                for _ in range(8):
                    infer(images[0, :batch_size], method)
        for repetition in range(config['repetitions']):
            for batch_size in (1, 128):
                block = [(v, batch) for v in range(2)
                         for batch in rng.permutation(len(chosen)).reshape(-1, batch_size)]
                for request_index, block_index in enumerate(rng.permutation(len(block))):
                    view, rows = block[block_index]
                    batch = images[view, rows]
                    for order, method in enumerate(rng.permutation(METHODS).tolist()):
                        answer, ms, peak, begin, end = measure(lambda x: infer(x, method), batch)
                        prediction, score = answer
                        requests.append({'seed': seed, 'repetition': repetition, 'request': request_index,
                                         'method': method, 'order': order, 'view': VIEWS[view], 'batch_size': batch_size,
                                         'ids': ids[chosen[rows]].tolist(), 'predictions': prediction.tolist(),
                                         'risk_scores': score.tolist(), 'milliseconds': ms, 'peak_allocated_mib': peak,
                                         'wall_start_ns': begin, 'wall_end_ns': end})
    write_csv(output / 'requests.csv', requests)
    for model, expected in [(sure, checkpoint['model_state_dict']),
                            *((runtime.members[role], state) for role, state in states.items())]:
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), expected[name], rtol=0, atol=0)
    costs = {}
    for method in METHODS:
        costs[method] = {}
        for batch_size in (1, 128):
            rows = [r for r in requests if r['method'] == method and r['batch_size'] == batch_size]
            times = np.array([r['milliseconds'] for r in rows])
            costs[method][str(batch_size)] = {'requests': len(times), 'mean_ms': float(times.mean()),
                                             'p95_ms': float(np.quantile(times, .95)),
                                             'images_per_second': float(batch_size * 1000 / times.mean()),
                                             'peak_shared_experiment_mib': max(r['peak_allocated_mib'] for r in rows)}
    return complete(output, {'kind': config['kind'], 'seed': seed, 'costs': costs,
                             'requests': len(requests), 'weights_and_bn_unchanged': True,
                             'boundary': 'decoded CPU batch to CPU final class and risk score'}, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--group', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.training, args.group, args.output)
