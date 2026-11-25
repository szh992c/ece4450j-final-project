"""Non-result GPU recovery and real Fit/development routing smoke."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from scripts.train_ensemble_member import run_batches, state_digest
from src.cinic_confirmation import digest
from src.round14_execution import gpu_settings
from src.round14_pipeline import load_members, paired_images, source_rows
from src.round15_execution import ROOT, BASE, SOURCES, TRAINING, bindings, start, complete, completed
from src.round15_reliability import fit_answer_models, matrices, score_lr, prototypes, calibrate_probe, score_answer
from src.round15_runtime import Runtime
from src.round15_training import predict, weighted_batches


def run(output, recovered=None, uninterrupted=None):
    config = {'kind': 'round15-minimal-real-input-smoke-v1', 'formal_result': False,
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_reliability.py', ROOT / 'src/round15_runtime.py',
                                        ROOT / 'src/round15_training.py', ROOT / 'src/round15_data.py']),
              'split_sha256': digest(SOURCES / 'split-manifest.json')}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    recovery = None
    if recovered is not None:
        a, b = completed(recovered), completed(uninterrupted)
        if a['kind'] != 'round15-training-smoke-v1' or b['kind'] != a['kind']:
            raise ValueError('Recovery smoke may not consume formal results.')
        first = torch.load(recovered / 'last.pt', map_location='cpu', weights_only=True)
        second = torch.load(uninterrupted / 'last.pt', map_location='cpu', weights_only=True)
        np.testing.assert_equal(state_digest(first['model_state_dict']), state_digest(second['model_state_dict']))
        recovery = {'recovered_state': state_digest(first['model_state_dict']), 'uninterrupted_state': state_digest(second['model_state_dict']),
                    'identical': True}
    gpu_settings()
    members, _, _ = load_members(TRAINING, 1)
    pixels, ids, targets, groups = source_rows(SOURCES, 'fit')
    chosen = np.concatenate([np.flatnonzero(targets == c)[:24] for c in range(10)])
    images = paired_images(pixels[chosen], ids[chosen])
    main, aux, pooled = [], [], []
    for view in range(2):
        z, h = predict(members['main'], images[view], pooled=True)
        a, _ = predict(members['aux-A'], images[view])
        main.append(z); aux.append(a); pooled.append(h)
    main, aux, pooled = map(np.stack, (main, aux, pooled))
    bundles = fit_answer_models(main, aux, pooled, targets[chosen], ids[chosen], 1, {'formal': False})
    train_pixels = np.load(SOURCES / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False)
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as saved:
        train_targets = saved['targets']
    from src.round14_data import read_json
    approved = np.asarray(read_json(SOURCES / 'split-manifest.json')['indices']['train'])
    train_choice = np.concatenate([approved[train_targets[approved] == c][:8] for c in range(10)])
    _, train_features = predict(members['main'], np.ascontiguousarray(train_pixels[train_choice].transpose(0, 3, 1, 2)), pooled=True)
    proto = prototypes(train_features, train_targets[train_choice], train_choice, train_choice)['prototypes']
    pixels, ids, targets, groups = source_rows(SOURCES, 'cinic-train')
    chosen = np.concatenate([np.flatnonzero(targets == c)[:16] for c in range(10)])
    images = paired_images(pixels[chosen], ids[chosen])
    main, aux, pooled = [], [], []
    for view in range(2):
        z, h = predict(members['main'], images[view], pooled=True)
        a, _ = predict(members['aux-A'], images[view])
        main.append(z); aux.append(a); pooled.append(h)
    main, aux, pooled = map(np.stack, (main, aux, pooled))
    from src.round15_reliability import anomaly
    base = matrices(main, aux, pooled)[0]
    risk = score_lr(bundles['R0'], base.reshape(-1, 4)).reshape(2, -1)
    signal = np.stack([anomaly(pooled[v], main[v].argmax(1), proto) for v in range(2)])
    gate = calibrate_probe(risk, softmax(main.astype(float), axis=-1).max(-1), signal)
    replays = []
    for output_rule in ('main', 'average'):
        expected = score_answer(main, aux, pooled, bundles, gate, output_rule, proto, ids[chosen])
        runtime = Runtime(members['main'], members['aux-A'], bundles, proto, gate, output_rule, 0.)
        for view in range(2):
            actual = runtime.infer(torch.from_numpy(images[view]))
            np.testing.assert_array_equal(actual['called'], expected['called'][view])
            np.testing.assert_array_equal(actual['predictions'], expected['predictions'][view])
            np.testing.assert_allclose(actual['scores'], expected['scores'][view], rtol=2e-5, atol=3e-4)
            for i in np.unique(np.r_[np.flatnonzero(actual['called'])[:2], np.flatnonzero(~actual['called'])[:2]]):
                single = runtime.infer(torch.from_numpy(images[view, i:i+1]))
                np.testing.assert_array_equal(single['called'], actual['called'][i:i+1])
                np.testing.assert_array_equal(single['predictions'], actual['predictions'][i:i+1])
                np.testing.assert_allclose(single['scores'], actual['scores'][i:i+1], rtol=2e-5, atol=3e-4)
            replays.append({'output': output_rule, 'view': view, 'calls': int(actual['called'].sum()),
                            'max_score_delta': float(np.abs(actual['scores'] - expected['scores'][view]).max())})
    # Identical initial models/RNG, unit sample weights: match an actual training batch.
    from src.round15_training import build
    torch.manual_seed(43)
    model_a = build('ResNet-18').to('cuda')
    model_b = build('ResNet-18').to('cuda')
    model_b.load_state_dict(model_a.state_dict())
    pixels = torch.tensor(train_pixels[train_choice[:32]].transpose(0, 3, 1, 2).copy(), dtype=torch.uint8, device='cuda')
    labels = torch.tensor(train_targets[train_choice[:32]], device='cuda')
    optimizers = [torch.optim.SGD(m.parameters(), lr=.1, momentum=.9, weight_decay=.0005) for m in (model_a, model_b)]
    generators = [torch.Generator(device='cuda').manual_seed(43) for _ in range(2)]
    ordinary = run_batches(model_a, pixels, labels, 128, generators[0], optimizers[0])
    weighted = weighted_batches(model_b, pixels, labels, torch.ones(32, device='cuda'), 128, generators[1], optimizers[1])
    residual = max(float((model_a.state_dict()[k] - model_b.state_dict()[k]).abs().max()) for k in model_a.state_dict())
    if residual > 1e-7:
        raise ValueError('Unit weighted GPU update differs from original training beyond roundoff.')
    summary = {'kind': config['kind'], 'pass': True, 'formal_result': False, 'fit_originals': 240,
               'development_originals': 160, 'final_evaluation_data_used': False,
               'recovery': recovery, 'replays': replays, 'unit_weight_update_max_delta': residual,
               'ordinary_batch': ordinary, 'weighted_batch': weighted}
    return complete(output, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--recovered', type=Path)
    parser.add_argument('--uninterrupted', type=Path)
    args = parser.parse_args()
    print(run(args.output.resolve(), args.recovered, args.uninterrupted), flush=True)
