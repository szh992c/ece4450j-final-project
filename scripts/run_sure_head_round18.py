"""Fit and evaluate CPU error heads on two sealed SURE classifiers."""

import argparse
import math
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from src.cinic_confirmation import digest
from src.cross_layer_reliability import tie_keys
from src.deep_ensemble import normalize_cifar
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset, validate_labels, verify_corruption_files
from src.rm_evaluation import calibration_ece
from src.round14_data import array_digest, read_json
from src.round14_execution import gpu_settings, inference_precision
from src.round14_pipeline import source_rows
from src.round15_training import predict
from src.round15_execution import bindings, verify_bindings
from src.round16_execution import ROOT, SOURCES
from src.sure_head_metrics import METHODS, condition_metrics, paired_intervals
from src.sure_head_report import write_report
from src.sure_training import RECIPE, build_sure


BASE = ROOT / 'outputs/experiments/round18/runs'
TRAINING = ROOT / 'outputs/experiments/round16/runs/training-20261125'
SEEDS = (142, 242)
SAMPLE_SEED = 20261129
EXECUTION_SOURCES = (
    'scripts/run_sure_head_round18.py', 'src/sure_head_metrics.py', 'src/sure_head_report.py',
    'src/sure_training.py', 'src/models.py', 'src/deep_ensemble.py', 'src/round15_training.py',
    'src/round14_data.py', 'src/round14_execution.py', 'src/round14_pipeline.py',
    'src/round15_execution.py', 'src/round16_execution.py', 'src/cross_layer_reliability.py',
    'src/final_data.py', 'src/rm_evaluation.py', 'src/experiment_utils.py',
    'src/cinic_confirmation.py', 'src/evaluate_baselines.py', 'requirements.txt',
)


def load_frozen(seed, split_hash, device):
    directory = TRAINING / f'seed-{seed}'
    summary = verify_run(directory)
    weight = directory / 'best.pt'
    if (summary['kind'] != 'round16-sure-trained-v1' or summary['seed'] != seed
            or summary['recipe'] != RECIPE or summary['split_sha256'] != split_hash
            or summary['train_samples'] != 38992 or summary['validation_samples'] != 3901
            or summary['fit_data_used'] or summary['test_data_used']
            or digest(weight) != summary['checkpoint_sha256']):
        raise ValueError(f'Invalid sealed SURE checkpoint for seed {seed}.')
    checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
    model = build_sure()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False).to(device), summary['checkpoint_sha256']


def inputs():
    train = CIFAR10(ROOT / 'data', train=True, download=False)
    test = CIFAR10(ROOT / 'data', train=False, download=False)
    split_path = SOURCES / 'split-manifest.json'
    split = read_json(split_path)
    if (array_digest(train.data) != split['all_training_pixels_sha256']
            or array_digest(np.asarray(train.targets, dtype=np.int64)) != split['all_training_targets_sha256']):
        raise ValueError('Original CIFAR-10 train pixels or labels do not match the sealed split.')
    datasets = {}
    for name, count in (('fit', 2926), ('holdout', 2921)):
        pixels, ids, targets, groups = source_rows(SOURCES, name)
        np.testing.assert_array_equal(pixels, train.data[ids])
        np.testing.assert_array_equal(targets, np.asarray(train.targets)[ids])
        if len(ids) != count:
            raise ValueError(f'Unexpected sample count in {name}.')
        datasets[name] = pixels, ids, targets, groups
    pixels, ids, labels, groups = source_rows(SOURCES, 'cifar-clean')
    np.testing.assert_array_equal(pixels, test.data)
    np.testing.assert_array_equal(labels, test.targets)
    np.testing.assert_array_equal(ids, np.arange(50000, 60000))
    corrupt = ROOT / 'data/cifar10-c'
    pre_sliced, _, hashes = verify_corruption_files(corrupt)
    validate_labels(np.load(corrupt / 'labels.npy', allow_pickle=False), labels)
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == i), 200, replace=False)
                                   for i in range(10)]))
    datasets['clean'] = pixels[rows], ids[rows], labels[rows], groups[rows]
    return datasets, labels, rows, corrupt, pre_sliced, hashes, digest(split_path)


def extract(model, pixels, ids, targets, groups, output, device, batch_size, smoke=False):
    start = perf_counter()
    chw = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))
    smoke_deltas = None
    if smoke:
        sample = normalize_cifar(torch.from_numpy(chw[:8]))
        np.testing.assert_allclose(sample.numpy(), chw[:8].astype(np.float64) / 127.5 - 1, atol=1e-7, rtol=0)
        with torch.inference_mode():
            direct = model(sample.to(device)).cpu().numpy()
        logits, features = predict(model, chw[:8], batch_size=8, pooled=True)
        with torch.inference_mode():
            restored = model.fc(torch.from_numpy(features).to(device)).cpu().numpy()
        np.testing.assert_allclose(logits, direct, atol=1e-6, rtol=0)
        np.testing.assert_allclose(logits, restored, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(logits.argmax(1), direct.argmax(1))
        smoke_deltas = {'direct': float(np.max(np.abs(logits - direct))),
                        'restored_head': float(np.max(np.abs(logits - restored)))}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    while True:
        try:
            logits, features = predict(model, chw, batch_size=batch_size, pooled=True)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size != 64:
                raise
            batch_size = 32
        torch.cuda.empty_cache()
    if (features.shape != (len(ids), 512) or logits.shape != (len(ids), 10)
            or not np.isfinite(features).all() or not np.isfinite(logits).all()):
        raise ValueError('Invalid SURE features or logits.')
    np.savez(output, ids=ids, targets=targets, groups=groups, logits=logits, features=features)
    return {'seconds': perf_counter() - start, 'batch_size': batch_size, 'views': len(ids),
            'smoke_max_abs_logit_delta': smoke_deltas,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None}


def confidence_inputs(logits):
    msp = softmax(logits.astype(np.float64), axis=1).max(axis=1)
    clipped = np.clip(msp, 1e-7, 1 - 1e-7)
    return msp, (np.log1p(-clipped) - np.log(clipped))[:, None]


def fit_heads(cache, output):
    with np.load(cache, allow_pickle=False) as saved:
        features = saved['features'].astype(np.float64)
        errors = saved['logits'].argmax(axis=1) != saved['targets']
        _, confidence = confidence_inputs(saved['logits'])
    if np.unique(errors).size != 2:
        raise ValueError('Head fitting requires both correct predictions and errors.')
    pca = PCA(n_components=8, svd_solver='full')
    components = pca.fit_transform(features)
    parameters = {'pca_mean': pca.mean_, 'pca_components': pca.components_}
    details = {'samples': len(errors), 'errors': int(errors.sum()), 'correct': int((~errors).sum())}
    for name, x in (('B', confidence), ('C', np.column_stack((confidence, components)))):
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=1, solver='lbfgs', max_iter=1000).fit(scaler.transform(x), errors)
        if model.n_iter_[0] >= 1000:
            raise RuntimeError(f'Head {name} reached the iteration limit.')
        for key, value in (('mean', scaler.mean_), ('scale', scaler.scale_),
                           ('coef', model.coef_[0]), ('intercept', model.intercept_[0])):
            parameters[f'{name}_{key}'] = value
        details[name] = {'iterations': int(model.n_iter_[0]), 'confidence_coefficient': float(model.coef_[0, 0])}
    np.savez(output, **parameters)
    details['sha256'] = digest(output)
    return details


def evaluate(cache, heads, output):
    with np.load(cache, allow_pickle=False) as saved:
        ids, targets, logits = [saved[k] for k in ('ids', 'targets', 'logits')]
        msp, confidence = confidence_inputs(logits)
        components = (saved['features'] - heads['pca_mean']) @ heads['pca_components'].T
    predicted = logits.argmax(axis=1)
    errors = predicted != targets
    scores = [1 - msp]
    for name, x in (('B', confidence), ('C', np.column_stack((confidence, components)))):
        standardized = (x - heads[f'{name}_mean']) / heads[f'{name}_scale']
        scores.append(standardized @ heads[f'{name}_coef'] + heads[f'{name}_intercept'])
    scores = np.stack(scores)
    probabilities = np.stack((scores[0], expit(scores[1]), expit(scores[2])))
    keys = tie_keys(ids)
    metrics, masks, curves = {}, [], []
    for i, method in enumerate(METHODS):
        metrics[method], mask, curve = condition_metrics(errors, scores[i], probabilities[i], keys)
        masks.append(mask)
        curves.append(curve)
    masks = np.stack(masks)
    np.savez(output, ids=ids, targets=targets, prediction=predicted, errors=errors, msp=msp,
             scores=scores, probabilities=probabilities, accepted=masks, curves=np.stack(curves))
    return {'samples': len(ids), 'errors': int(errors.sum()), 'correct': int((~errors).sum()),
            'accuracy': float((~errors).mean()), 'class_ece15': calibration_ece(~errors, msp),
            'methods': metrics, 'C_vs_A': {
                'caught': ids[errors & masks[0] & ~masks[2]].tolist(),
                'admitted': ids[errors & ~masks[0] & masks[2]].tolist()}}


def audit_predictions(path, result):
    with np.load(path, allow_pickle=False) as saved:
        ids, targets, errors, scores = [saved[k] for k in ('ids', 'targets', 'errors', 'scores')]
        np.testing.assert_array_equal(errors, saved['prediction'] != targets)
        keys = tie_keys(ids)
        keep = math.ceil(.9 * len(errors))
        for i, method in enumerate(METHODS):
            score = scores[i]
            order = sorted(range(len(ids)), key=lambda j: (score[j], keys[j]))
            accepted = np.zeros(len(ids), bool)
            accepted[order[:keep]] = True
            row = result['methods'][method]
            np.testing.assert_array_equal(accepted, saved['accepted'][i])
            np.testing.assert_equal(row['accepted_errors'], int(np.count_nonzero(errors[accepted])))
            np.testing.assert_equal(row['risk90'], int(np.count_nonzero(errors[accepted])) / keep)
            np.testing.assert_allclose(saved['curves'][i], errors[order].cumsum() / np.arange(1, len(ids) + 1))
            if np.unique(errors).size == 2:
                sorted_negatives = np.sort(score[~errors])
                lower = np.searchsorted(sorted_negatives, score[errors], side='left')
                upper = np.searchsorted(sorted_negatives, score[errors], side='right')
                auc = (lower + upper).mean() / (2 * len(sorted_negatives))
                np.testing.assert_allclose(row['auroc'], auc, rtol=0, atol=1e-15)
            else:
                assert row['auroc'] is None
    return targets, keys, (errors, scores, result['methods'])


def run(output, device):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', device=str(device))
    try:
        run_pilot(output, device, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def run_pilot(output, device, trajectory):
    gpu_settings()
    datasets, labels, rows, corrupt, pre_sliced, hashes, split_hash = inputs()
    write_json(output / 'sample-ids.json', {
        **{name: {'ids': ids.tolist(), 'targets': targets.tolist(), 'groups': groups.tolist()}
           for name, (_, ids, targets, groups) in datasets.items()},
        'test_cifar_rows': rows.tolist(), 'test_sampling_seed': SAMPLE_SEED})
    source_hashes = bindings(ROOT / path for path in EXECUTION_SOURCES)
    for name, expected in source_hashes.items():
        snapshot = output / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / name).read_bytes())
        if digest(snapshot) != expected:
            raise ValueError(f'Execution source snapshot changed: {name}')
    write_json(output / 'protocol.json', {
        'seeds': list(SEEDS), 'conditions': list(CONDITIONS), 'device': str(device),
        'bootstrap_draws': 2000, 'bootstrap_seed': 20261130, 'split_sha256': split_hash,
        'corruption_files': hashes, 'initial_batch_size': 64, 'oom_batch_size': 32,
        'pca_components': 8, 'msp_clip': 1e-7, 'C': 1, 'solver': 'lbfgs', 'max_iter': 1000,
        'torch': torch.__version__, 'precision': inference_precision(),
        'source_sha256': source_hashes,
    })
    results, fitting, costs, audits = {}, {}, {}, []
    for seed in SEEDS:
        trajectory.add('fit_started', seed=seed)
        folder = output / f'seed-{seed}'
        folder.mkdir()
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        costs[seed] = {'fit': extract(model, *datasets['fit'], folder / 'fit-features.npz', device, 64, smoke=True)}
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)
        del value, model
        head_start = perf_counter()
        fitting[seed] = fit_heads(folder / 'fit-features.npz', folder / 'heads.npz')
        fitting[seed].update(checkpoint_sha256=checkpoint_hash, cpu_fit_seconds=perf_counter() - head_start)
        trajectory.add('head_fitted', seed=seed, head_sha256=fitting[seed]['sha256'])
    write_json(output / 'frozen-heads.json', fitting)
    print('Both heads frozen. Starting holdout and historical paired evaluation.', flush=True)
    test_labels, test_keys = datasets['clean'][2], tie_keys(datasets['clean'][1])
    for seed in SEEDS:
        trajectory.add('evaluation_started', seed=seed)
        folder = output / f'seed-{seed}'
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if checkpoint_hash != fitting[seed]['checkpoint_sha256'] or digest(folder / 'heads.npz') != fitting[seed]['sha256']:
            raise ValueError('The frozen classifier or head changed before evaluation.')
        results[seed] = {}
        batch_size = costs[seed]['fit']['batch_size']
        with np.load(folder / 'heads.npz', allow_pickle=False) as heads:
            for condition in ('fit', 'holdout', *CONDITIONS):
                trajectory.add('condition_started', seed=seed, condition=condition)
                cache = folder / f'{condition}-features.npz'
                if condition != 'fit':
                    if condition in datasets:
                        view = datasets[condition]
                    else:
                        kind, severity = condition.rsplit('-', 1)
                        ds = condition_dataset(corrupt, kind, int(severity), labels, pre_sliced)
                        view = (ds.pixels[rows], *datasets['clean'][1:])
                    costs[seed][condition] = extract(model, *view, cache, device, batch_size)
                    batch_size = costs[seed][condition]['batch_size']
                predictions = folder / f'{condition}-predictions.npz'
                row = evaluate(cache, heads, predictions)
                targets, keys, audit = audit_predictions(predictions, row)
                results[seed][condition] = row
                if condition in CONDITIONS[1:]:
                    np.testing.assert_array_equal(keys, test_keys)
                    np.testing.assert_array_equal(targets, test_labels)
                    audits.append(audit)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value.cpu(), state[name], rtol=0, atol=0)
        del value, model
        trajectory.add('evaluation_verified', seed=seed)
        print(f'Seed {seed}: evaluated and independently checked all conditions.', flush=True)
    print('Calculating paired bootstrap intervals.', flush=True)
    trajectory.add('bootstrap_started')
    intervals = paired_intervals(test_labels, test_keys, audits)
    summary = write_report(output, results, costs, fitting, intervals)
    verify_bindings(source_hashes)
    finalize(output, summary, trajectory)
    verify_run(output)
    print(output, flush=True)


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
