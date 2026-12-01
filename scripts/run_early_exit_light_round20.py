"""Run the sealed lightweight layer3 early-exit pilot on two frozen SURE models."""

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from src.cinic_confirmation import digest
from src.deep_ensemble import normalize_cifar
from src.evaluate_baselines import write_json
from src.early_exit_light import (EXIT_EPOCHS, EXIT_LEARNING_RATE, EXIT_RATE, EXIT_WEIGHT_DECAY,
                                  DISTILL_TEMPERATURE, GATE_C, GATE_MAX_ITER, METHODS,
                                  TRAIN_SAMPLES_PER_CLASS, TRAIN_SEED, audit_predictions,
                                  evaluate_condition, extract_prefix_and_final, fit_exits, fit_gates,
                                  freeze_thresholds, load_exit, paired_intervals, timing_suite)
from src.early_exit_light_report import write_report
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset
from src.round14_data import array_digest, read_json
from src.round14_execution import gpu_settings, inference_precision
from src.round15_execution import bindings, verify_bindings
from src.round16_execution import ROOT
from scripts.run_sure_head_round18 import inputs, load_frozen


BASE = ROOT / 'outputs/experiments/round20/runs'
TRAINING = ROOT / 'outputs/experiments/round16/runs/training-20261125'
SEEDS = (142, 242)
EXECUTION_SOURCES = (
    'scripts/run_early_exit_light_round20.py', 'src/early_exit_light.py',
    'src/early_exit_light_report.py', 'scripts/run_sure_head_round18.py',
    'src/sure_head_metrics.py', 'src/sure_training.py', 'src/models.py',
    'src/deep_ensemble.py', 'src/round15_training.py', 'src/round14_data.py',
    'src/round14_execution.py', 'src/round14_pipeline.py', 'src/round15_execution.py',
    'src/round16_execution.py', 'src/cross_layer_reliability.py', 'src/final_data.py',
    'src/rm_evaluation.py', 'src/experiment_utils.py', 'src/cinic_confirmation.py',
    'src/evaluate_baselines.py', 'requirements.txt',
)


def load_shared_training():
    manifests = []
    for seed in SEEDS:
        with np.load(TRAINING / f'seed-{seed}/training-ids.npz', allow_pickle=False) as saved:
            manifests.append((saved['train'].copy(), saved['train_targets'].copy()))
    if any(not np.array_equal(manifests[0][0], values[0]) or not np.array_equal(manifests[0][1], values[1])
           for values in manifests[1:]):
        raise ValueError('The two SURE checkpoints do not share identical retained Train IDs.')
    train_ids, train_targets = manifests[0]
    if len(train_ids) != 38992 or len(np.unique(train_ids)) != len(train_ids):
        raise ValueError('Expected 38,992 unique retained Train originals.')
    exit_ids = np.sort(np.concatenate([np.random.default_rng(TRAIN_SEED).choice(
        train_ids[train_targets == label], TRAIN_SAMPLES_PER_CLASS, replace=False) for label in range(10)]))
    if len(exit_ids) != 6000 or len(np.unique(exit_ids)) != len(exit_ids):
        raise ValueError('Exit training sample selection is invalid.')
    return train_ids, train_targets, exit_ids


def verify_frozen_inputs(seed, folder, checkpoint_hash, expected_hash, exit_paths, gates, threshold_path):
    if (digest(folder / 'exit-B.pt') != exit_paths['B']['sha256']
            or digest(folder / 'exit-C.pt') != exit_paths['C']['sha256']
            or digest(folder / 'gates.npz') != gates['sha256']
            or checkpoint_hash != expected_hash):
        raise ValueError(f'Frozen early-exit inputs changed for seed {seed}.')
    thresholds = read_json(threshold_path)
    for method in ('B', 'C', 'D', 'E'):
        if not np.isfinite(thresholds['threshold_exit_score'][method]):
            raise ValueError(f'Threshold for {method} is nonfinite.')


def timing_rows(test_rows, labels):
    selected = np.concatenate([test_rows[labels[test_rows] == label][:20] for label in range(10)])
    if (len(selected) != 200 or len(np.unique(selected)) != len(selected)
            or not all((labels[selected][position * 20:(position + 1) * 20] == position).all()
                       for position in range(10))):
        raise ValueError('Timing sample must contain the first twenty IDs in each class block.')
    return np.asarray(selected, dtype=np.int64)


def smoke_runtime(model, exit_path, gates, pixels):
    head = load_exit(exit_path)
    direct = model(normalize_cifar(torch.from_numpy(
        np.ascontiguousarray(pixels[:16].transpose(0, 3, 1, 2))).to(next(model.parameters()).device))).cpu().numpy()
    from src.early_exit_light import route_forward
    predictions, confidence, early, suffix_rows = route_forward(
        model, head, pixels[:16], 0.0, gate={'method': 'D', 'parameters': gates}, batch_size=16)
    with torch.inference_mode():
        device = next(model.parameters()).device
        images = normalize_cifar(torch.from_numpy(
            np.ascontiguousarray(pixels[:16].transpose(0, 3, 1, 2)))).to(device)
        hidden = model.maxpool(model.relu(model.bn1(model.conv1(images))))
        hidden = model.layer3(model.layer2(model.layer1(hidden)))
        expected_exit = head(model.avgpool(hidden).flatten(1)).cpu().numpy().argmax(1)
    if (not early.all() or suffix_rows != 0
            or not np.array_equal(predictions, expected_exit)):
        raise ValueError('Threshold zero did not route all images through the exit.')
    predictions, confidence, early, suffix_rows = route_forward(
        model, head, pixels[:16], np.inf, batch_size=16)
    if not (~early).all() or suffix_rows != 16 or not np.allclose(predictions, direct.argmax(1)):
        raise ValueError('Infinite threshold did not route all images through the final layer.')
    return {'final_logit_shape': list(direct.shape), 'all_exit_verified': True,
            'all_final_verified': True, 'suffix_call_counting_verified': True}


def run_pilot(output, device, trajectory):
    gpu_settings()
    datasets, labels, rows, corrupt, pre_sliced, hashes, split_hash = inputs()
    train_ids, train_targets, exit_ids = load_shared_training()
    data = CIFAR10(ROOT / 'data', train=True, download=False)
    if not np.array_equal(np.asarray(data.targets, dtype=np.int64)[train_ids], train_targets):
        raise ValueError('Retained Train labels changed.')
    write_json(output / 'sample-ids.json', {
        **{name: {'ids': values[1].tolist(), 'targets': values[2].tolist(), 'groups': values[3].tolist()}
           for name, values in datasets.items()},
        'exit_train_ids': exit_ids.tolist(),
        'exit_train_targets': train_targets[np.isin(train_ids, exit_ids)].tolist(),
        'exit_train_seed': TRAIN_SEED})
    if not (output / 'sample-ids.json').is_file():
        raise FileNotFoundError('The sealed sample manifest was not written.')
    source_hashes = bindings(ROOT / path for path in EXECUTION_SOURCES)
    for name, expected in source_hashes.items():
        snapshot = output / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / name).read_bytes())
        if digest(snapshot) != expected:
            raise ValueError(f'Execution source snapshot changed: {name}')
    write_json(output / 'protocol.json', {
        'kind': 'round20-light-early-exit-protocol-v1', 'seeds': list(SEEDS), 'conditions': list(CONDITIONS),
        'device': str(device), 'split_sha256': split_hash, 'corruption_files': hashes,
        'exit_train_samples_per_class': TRAIN_SAMPLES_PER_CLASS, 'exit_train_seed': TRAIN_SEED,
        'exit_epochs': EXIT_EPOCHS, 'exit_batch_size': 128, 'exit_learning_rate': EXIT_LEARNING_RATE,
        'exit_weight_decay': EXIT_WEIGHT_DECAY, 'distill_temperature': DISTILL_TEMPERATURE,
        'gate_C': GATE_C, 'gate_solver': 'lbfgs', 'gate_max_iter': GATE_MAX_ITER,
        'holdout_exit_rate': EXIT_RATE, 'bootstrap_draws': 2000, 'bootstrap_seed': 20261202,
        'inference_precision': inference_precision(), 'source_sha256': source_hashes,
        'torch': torch.__version__, 'numpy': np.__version__})

    fitting = {}
    for seed in SEEDS:
        trajectory.add('fit_started', seed=seed)
        folder = output / f'seed-{seed}'
        folder.mkdir()
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        train_cache = folder / 'exit-train-cache.npz'
        extraction = {}
        extraction['exit_train'] = extract_prefix_and_final(
            model, data.data[exit_ids], exit_ids, train_targets[np.isin(train_ids, exit_ids)],
            np.full(len(exit_ids), -1), train_cache, device)
        extraction['fit'] = extract_prefix_and_final(model, *datasets['fit'], folder / 'fit-cache.npz', device)
        extraction['holdout'] = extract_prefix_and_final(model, *datasets['holdout'], folder / 'holdout-cache.npz', device)
        exit_details = fit_exits(train_cache, folder)
        gates, gate_details = fit_gates(folder / 'fit-cache.npz',
                                        (folder / 'exit-B.pt', folder / 'exit-C.pt'), folder / 'gates.npz')
        thresholds, holdout = freeze_thresholds(folder / 'holdout-cache.npz',
                                                (folder / 'exit-B.pt', folder / 'exit-C.pt'),
                                                gates, folder / 'thresholds.json')
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)
        smoke = smoke_runtime(model, folder / 'exit-B.pt', gates, datasets['clean'][0])
        fitting[seed] = {'checkpoint_sha256': checkpoint_hash, 'extraction': extraction,
                         'exits': exit_details, 'gates': gate_details, 'holdout': holdout,
                         'thresholds': thresholds, 'smoke': smoke}
        trajectory.add('frozen_started', seed=seed, checkpoint_sha256=checkpoint_hash)
        del model
        print(f'Seed {seed}: exits, gates and holdout thresholds frozen.', flush=True)
    write_json(output / 'frozen-heads.json', fitting)

    results = {}
    for seed in SEEDS:
        trajectory.add('evaluation_started', seed=seed)
        folder = output / f'seed-{seed}'
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        verify_frozen_inputs(seed, folder, checkpoint_hash, fitting[seed]['checkpoint_sha256'],
                             fitting[seed]['exits'],
                             {'sha256': digest(folder / 'gates.npz')}, folder / 'thresholds.json')
        gates = np.load(folder / 'gates.npz', allow_pickle=False)
        thresholds = fitting[seed]['thresholds']
        results[seed] = {}
        for condition in ('fit', 'holdout', *CONDITIONS):
            trajectory.add('condition_started', seed=seed, condition=condition)
            cache = folder / f'{condition}-cache.npz'
            if condition not in ('fit', 'holdout'):
                if condition == 'clean':
                    view = datasets['clean']
                else:
                    kind, severity = condition.rsplit('-', 1)
                    ds = condition_dataset(corrupt, kind, int(severity), labels, pre_sliced)
                    view = (ds.pixels[rows], *datasets['clean'][1:])
                extraction = extract_prefix_and_final(model, *view, cache, device)
                fitting[seed]['extraction'][condition] = extraction
            predictions = folder / f'{condition}-predictions.npz'
            result = evaluate_condition(cache, (folder / 'exit-B.pt', folder / 'exit-C.pt'),
                                        gates, thresholds, predictions)
            results[seed][condition] = result
            audit_predictions(predictions, result)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)
        gates.close()
        trajectory.add('evaluation_verified', seed=seed)
        print(f'Seed {seed}: all conditions evaluated and audited.', flush=True)

    print('Running paired bootstrap.', flush=True)
    trajectory.add('bootstrap_started')
    records = []
    for seed in SEEDS:
        for condition in CONDITIONS[1:]:
            records.append(audit_predictions(output / f'seed-{seed}/{condition}-predictions.npz',
                                             results[seed][condition]))
    intervals = paired_intervals(records)
    write_json(output / 'intervals.json', intervals)

    print('Running synchronized conditional timing.', flush=True)
    trajectory.add('timing_started')
    selected = timing_rows(rows, labels)
    timing = {}
    for seed in SEEDS:
        folder = output / f'seed-{seed}'
        model, _ = load_frozen(seed, split_hash, device)
        gates = dict(np.load(folder / 'gates.npz', allow_pickle=False))
        pixels = [datasets['clean'][0][selected]]
        for kind in CONDITIONS[1:]:
            corruption, severity = kind.rsplit('-', 1)
            ds = condition_dataset(corrupt, corruption, int(severity), labels, pre_sliced)
            pixels.append(ds.pixels[selected])
        combined = np.concatenate(pixels)
        timing[seed] = timing_suite(model, (folder / 'exit-B.pt', folder / 'exit-C.pt'),
                                    gates, fitting[seed]['thresholds'], combined)
        write_json(folder / 'timing.json', timing[seed])
        del model
    write_json(output / 'timing-summary.json', timing)
    summary = write_report(output, results, timing, fitting, fitting[SEEDS[0]]['thresholds'], intervals)
    verify_bindings(source_hashes)
    finalize(output, summary, trajectory)
    verify_run(output)
    print(output, flush=True)


def run(output, device):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', device=str(device))
    try:
        run_pilot(output, device, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default=datetime.now().strftime('pilot-%Y%m%d-%H%M%S'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or not args.run_name.startswith('pilot-'):
        parser.error('--run-name must be a single directory name starting with pilot-')
    with threadpool_limits(limits=4):
        run(BASE / args.run_name, torch.device(args.device))


if __name__ == '__main__':
    main()
