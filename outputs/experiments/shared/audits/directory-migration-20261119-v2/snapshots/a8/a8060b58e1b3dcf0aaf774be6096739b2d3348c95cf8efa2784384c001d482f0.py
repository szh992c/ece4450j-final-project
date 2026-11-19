"""Frozen comparison on previously used validation, external and CIFAR-10-C data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10
from threadpoolctl import threadpool_limits

from scripts import benchmark_reliability_cost as cost
from scripts.early_exit_round7_evaluation import collect, restore_runtime
from scripts.run_early_exit_round7 import ROOT, new_output, snapshot_sources
from scripts.run_reliability_round3 import augmented_pixels, assert_classifier_unchanged, hashes, verify_hashes
from src.confidnet_baseline import ConfidNetHead
from src.early_exit_reliability import metrics
from src.evaluate_baselines import write_json
from src.experiment_utils import finalize, verify_run
from src.final_data import CORRUPTIONS, SEVERITIES, corruption_slice, validate_labels, verify_corruption_files


def run(development):
    verify_run(development)
    runtime, teacher, state, dataset, protocol, sources = restore_runtime(development)
    output, trajectory = new_output('history')
    saved = torch.load(cost.checked_member(cost.TRAINING, 'head-best.pt'), map_location='cpu', weights_only=True)
    runtime.confidnet = ConfidNetHead().to('cuda').eval().requires_grad_(False)
    runtime.confidnet.load_state_dict(saved['head'])
    runtime.cutoffs['ConfidNet-Head'] = cost.read_json(cost.checked_member(cost.EVALUATION,
        'frozen-protocol.json'))['thresholds']['ConfidNet-Head']
    sources += [cost.TRAINING / 'head-best.pt', cost.EVALUATION / 'frozen-protocol.json', Path(__file__)]
    split = cost.read_json(Path(dataset.root) / 'splits/cifar10-seed42.json')['indices']
    external1_file = ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy'
    external1_labels = ROOT / 'data/cifar10.1-v6/cifar10.1_v6_labels.npy'
    external2_file = ROOT / 'data/cifar10.2/cifar102_test.npz'
    sources += [external1_file, external1_labels, external2_file]
    test = CIFAR10(dataset.root, train=False, download=False)
    corruptions = ROOT / 'data/cifar10-c'
    pre_sliced, metadata, corruption_hashes = verify_corruption_files(corruptions)
    validate_labels(np.load(corruptions / 'labels.npy'), np.asarray(test.targets))
    sources += [Path(path) for path in corruption_hashes]
    provenance = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output / 'config.json', {'phase': 'history', 'development': str(development.resolve()),
        'input_sha256': provenance, 'all_data_previously_used': True,
        'no_training_calibration_or_selection': True, 'demo_changed': False})
    methods = ['MSP', 'Margin', 'A-LR-fit', 'A-LR-original', 'ConfidNet-Head', *runtime.routes]
    stats = {}

    def evaluate(name, images, ids, targets):
        folder = output / name
        folder.mkdir()
        for method in methods:
            result = collect(runtime, method, images)
            np.savez_compressed(folder / f'{method}.npz', original_image_id=ids, targets=targets, **result)
            stats.setdefault(name, {})[method] = metrics(result, targets)
        write_json(folder / 'metrics.json', stats[name])
        trajectory.add('historical_condition', condition=name, originals=len(ids))
        print(json.dumps({'historical_condition': name, 'originals': len(ids)}), flush=True)

    for name, images, labels, ids, seed in [
        ('validation', dataset.data[split['validation']], np.asarray(dataset.targets)[split['validation']],
         np.asarray(split['validation']), 20261115),
        ('cifar10_1', np.load(external1_file), np.load(external1_labels), np.arange(2000)+100000, 20261116)]:
        evaluate(name+'-clean', torch.from_numpy(images.transpose(0,3,1,2).copy()), ids, labels)
        evaluate(name+'-augmented', augmented_pixels(images, ids, seed), ids, labels)
    with np.load(external2_file) as saved:
        images, labels = saved['images'].copy(), saved['labels'].copy()
    ids = np.arange(len(labels)) + 200000
    evaluate('cifar10_2-clean', torch.from_numpy(images.transpose(0,3,1,2).copy()), ids, labels)
    evaluate('cifar10_2-augmented', augmented_pixels(images, ids, 20261117), ids, labels)
    labels, ids = np.asarray(test.targets), np.arange(10000)+50000
    evaluate('cifar10-test-clean', torch.from_numpy(test.data.transpose(0,3,1,2).copy()), ids, labels)
    for kind in CORRUPTIONS:
        for severity in SEVERITIES:
            filename = f'{kind}-{severity}.npy' if pre_sliced else f'{kind}.npy'
            images = corruption_slice(np.load(corruptions / filename, mmap_mode='r'), severity, pre_sliced)
            evaluate(f'cifar10-c-{kind}-{severity}', torch.from_numpy(images.transpose(0,3,1,2).copy()), ids, labels)
    assert_classifier_unchanged(teacher, state)
    verify_hashes(provenance)
    finalize(output, {'phase': 'history', 'development': str(development.resolve()), 'metrics': stats,
        'conditions': len(stats), 'predictions': sum(next(iter(c.values()))['samples'] * len(c) for c in stats.values()),
        'all_data_previously_used': True, 'used_to_select': False, 'classifier_unchanged': True,
        'C_LR_reference': str(cost.EVALUATION), 'C_LR_recomputed': False}, trajectory)
    print(json.dumps({'historical_output': str(output), 'conditions': len(stats)}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.source)


if __name__ == '__main__':
    main()
