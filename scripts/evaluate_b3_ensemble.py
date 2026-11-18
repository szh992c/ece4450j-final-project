"""Evaluate the fixed three-member ensemble on Validation and the historical B3 tests."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from src.baselines import risk_coverage_curve, score_metrics
from src.deep_ensemble import mean_member_probabilities, normalize_cifar
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset, validate_labels, verify_corruption_files
from src.final_protocol import load_protocol, verify_assets
from src.models import build_classifier
from src.reliability_features import make_reliability_features
from src.rm_evaluation import calibration_ece, weighted_metrics


METHODS = ('MSP', 'Margin', 'RM-Clean', 'RM-Augmented', 'Ensemble-MSP')
FIELDS = ('error_auroc', 'aurc', 'risk_at_90pct_coverage')


def inference_cpu_inputs(pixels):
    """Canonical CPU float32 NCHW layout used by the original DataLoader."""
    values = np.asarray(pixels)
    if values.ndim != 4 or values.shape[1:] != (32, 32, 3) or values.dtype != np.uint8:
        raise ValueError('Expected uint8 NHWC CIFAR pixels.')
    return normalize_cifar(torch.from_numpy(values.transpose(0, 3, 1, 2).copy()))


def evaluate_probabilities(probabilities, targets, error_scores, cutoff, confidence=None):
    predicted = probabilities.argmax(1)
    correct = (predicted == targets).astype(np.uint8)
    values = score_metrics(correct, error_scores)
    accepted = error_scores <= cutoff
    values.update(accuracy=float(correct.mean()), classification_nll=float(-np.log(
        np.clip(probabilities[np.arange(len(targets)), targets], 1e-15, 1)).mean()),
        ece_15_bins=calibration_ece(correct, confidence) if confidence is not None else None,
        frozen_coverage=float(accepted.mean()), frozen_accepted=int(accepted.sum()),
        frozen_accepted_errors=int((1 - correct[accepted]).sum()),
        frozen_risk=float((1 - correct[accepted]).mean()) if accepted.any() else None)
    return values, predicted, correct


def independent_label_bootstrap(records, repeats=2000, seed=20261117, progress=None):
    """Use paired original draws, with each method's own correctness labels."""
    first = next(iter(records.values()))
    ids, labels = first['original_image_id'], first['targets']
    n = len(ids)
    if n == 0 or len(np.unique(ids)) != n or repeats < 1:
        raise ValueError('Expected unique nonempty originals and positive repeats.')
    for item in records.values():
        if (not np.array_equal(item['original_image_id'], ids) or not np.array_equal(item['targets'], labels)
                or item['correct_by_method'].shape != (n, len(METHODS))
                or item['error_scores'].shape != (n, len(METHODS))):
            raise ValueError('Methods and conditions are not paired by original ID.')
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    draws = np.empty((repeats, len(records), len(METHODS), len(FIELDS)))
    accuracy = np.empty((repeats, len(records), len(METHODS)))
    for start in range(0, repeats, 50):
        batch = min(50, repeats - start)
        sampled = np.concatenate([group[rng.integers(len(group), size=(batch, len(group)))] for group in groups], axis=1)
        counts = np.bincount((sampled + np.arange(batch)[:, None] * n).ravel(), minlength=batch*n).reshape(batch, n)
        for c, item in enumerate(records.values()):
            for m in range(len(METHODS)):
                y = item['correct_by_method'][:, m]
                draws[start:start+batch, c, m] = weighted_metrics(y, item['error_scores'][:, m], counts)
                accuracy[start:start+batch, c, m] = counts @ y.astype(np.float64) / n
        if progress:
            progress(start + batch)
    if not np.isfinite(draws).all():
        raise ValueError('At least one fixed comparison bootstrap metric is undefined.')
    return draws, accuracy


def infer_logits(model, pixels, device, trajectory, tag):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(pixels), 128):
            # Match historical ArrayImages: normalize float32 on CPU before transfer.
            logits = model(inference_cpu_inputs(pixels[start:start+128]).to(device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite logits.')
            outputs.append(logits.cpu().numpy())
    result = np.concatenate(outputs)
    trajectory.add('inferred', tag=tag, samples=len(result))
    return result


def softmax(values):
    values = np.asarray(values, dtype=np.float64)
    p = np.exp(values - values.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def assemble(old, new_logits, thresholds):
    member_logits = np.stack([old['logits'], *new_logits])
    average = mean_member_probabilities(member_logits)
    base = softmax(old['logits'])
    names = list(old['score_names'])
    scores = np.column_stack([old['error_scores'][:, names.index(name)] for name in METHODS[:-1]] + [1-average.max(1)])
    metrics, predictions, correctness = {}, [], []
    for m, name in enumerate(METHODS):
        probability = average if name == 'Ensemble-MSP' else base
        confidence = None if name == 'Margin' else 1-scores[:, m]
        result, prediction, correct = evaluate_probabilities(probability, old['targets'], scores[:, m], thresholds[name], confidence)
        metrics[name] = result
        predictions.append(prediction)
        correctness.append(correct)
    records = {'original_image_id': old['original_image_id'], 'targets': old['targets'],
               'member_logits': member_logits, 'mean_probabilities': average,
               'error_scores': scores, 'correct_by_method': np.column_stack(correctness),
               'predicted_by_method': np.column_stack(predictions), 'method_names': np.array(METHODS)}
    return records, metrics


def benchmark(models, bundle, pixels, device):
    """Resident normalized CPU tensors to CPU scores, including aggregation/transfer."""
    names = ('MSP', 'RM-Clean', 'Ensemble-MSP')
    rows = []
    pooled = []
    hook = models[0].avgpool.register_forward_hook(lambda module, inputs, value: pooled.append(value.flatten(1)))
    cpu = normalize_cifar(torch.from_numpy(pixels[:128].transpose(0, 3, 1, 2).copy()))

    def invoke(name, count):
        pooled.clear()
        batch = cpu[:count].to(device)
        logits = models[0](batch)
        if name == 'Ensemble-MSP':
            values = [logits.cpu().numpy(), *[model(batch).cpu().numpy() for model in models[1:]]]
            return 1 - mean_member_probabilities(np.stack(values)).max(1)
        logits_cpu = logits.cpu().numpy()
        if name == 'RM-Clean':
            features = make_reliability_features(logits_cpu, pooled[0].cpu().numpy())
            standardized = bundle['scaler'].transform(features)
            columns = bundle['feature_indices']['RM-Clean']
            return 1 - bundle['models']['RM-Clean'].predict_proba(standardized[:, columns])[:, 1]
        return 1 - softmax(logits_cpu).max(1)

    try:
        with torch.inference_mode(), threadpool_limits(limits=1):
            for count in (1, 128):
                for name in names:
                    for _ in range(10):
                        invoke(name, count)
                for block in range(3):
                    # Rotate method order to avoid always measuring the ensemble last.
                    for name in names[block:] + names[:block]:
                        for repetition in range(40 if count == 1 else 20):
                            torch.cuda.synchronize()
                            started = time.perf_counter()
                            invoke(name, count)
                            torch.cuda.synchronize()
                            rows.append({'batch_size': count, 'block': block, 'method': name,
                                         'repetition': repetition, 'seconds': time.perf_counter()-started})
    finally:
        hook.remove()
    summary = {}
    for count in (1, 128):
        summary[str(count)] = {}
        for name in names:
            values = np.array([r['seconds'] for r in rows if r['batch_size'] == count and r['method'] == name])
            summary[str(count)][name] = {'calls': len(values), 'mean_ms': float(values.mean()*1000),
                                         'p95_ms': float(np.quantile(values, .95)*1000),
                                         'images_per_second': float(count/values.mean())}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member-43', type=Path, required=True)
    parser.add_argument('--member-44', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--original', type=Path, default=Path('outputs/final-experiments-20261114-235920-226123'))
    parser.add_argument('--plan', type=Path, default=Path('docs/experiments/b3-ensemble-plan.md'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = load_protocol(args.original / 'protocol.json')
    verify_assets(protocol)
    verify_run(args.original)
    member_paths = (args.member_43, args.member_44)
    summaries = [verify_run(p) for p in member_paths]
    if [s['seed'] for s in summaries] != [43, 44] or any(s['epochs'] != 200 or not s['checkpoint_reload_verified'] for s in summaries):
        raise ValueError('Expected both complete independently trained members.')
    device = torch.device('cuda')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoints = [Path(protocol['checkpoint']), *[p / 'best.pt' for p in member_paths]]
    models, checkpoint_objects = [], []
    for p in checkpoints:
        saved = torch.load(p, map_location='cpu', weights_only=True)
        model = build_classifier()
        model.load_state_dict(saved['model_state_dict'], strict=True)
        models.append(model.to(device).eval().requires_grad_(False))
        checkpoint_objects.append(saved)
    split_path = Path(protocol['split_manifest'])
    for member, saved in zip(member_paths, checkpoint_objects[1:]):
        if saved['config']['split_sha256'] != file_sha256(split_path):
            raise ValueError('Ensemble member changed the fixed split.')
    sources = [Path(__file__), args.plan, Path('src/deep_ensemble.py'), Path('src/rm_evaluation.py'), Path('src/baselines.py')]
    source_hashes = {str(p.resolve()): file_sha256(p) for p in sources}
    args.output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(args.output)
    trajectory.add('started', historical_test_extension=True)
    try:
        with np.load(Path(protocol['model_run']) / 'validation_clean/records.npz', allow_pickle=False) as data:
            old_validation = {name: data[name].copy() for name in data.files}
        train_data = CIFAR10(args.data_dir, train=True, download=False)
        validation_pixels = train_data.data[old_validation['original_image_id']]
        if not np.array_equal(np.asarray(train_data.targets)[old_validation['original_image_id']], old_validation['targets']):
            raise ValueError('Validation labels changed.')
        val_logits = [infer_logits(model, validation_pixels, device, trajectory, f'validation-member-{seed}') for model, seed in zip(models[1:], (43, 44))]
        for values, checkpoint in zip(val_logits, checkpoint_objects[1:]):
            if float((values.argmax(1) == old_validation['targets']).mean()) != checkpoint['validation']['accuracy']:
                raise ValueError('Validation predictions do not reproduce checkpoint accuracy.')
        val_average = mean_member_probabilities(np.stack([old_validation['logits'], *val_logits]))
        val_score = 1-val_average.max(1)
        thresholds = {name: protocol['thresholds'][name]['error_score_max'] for name in METHODS[:-1]}
        thresholds['Ensemble-MSP'] = float(np.sort(val_score)[int(np.ceil(.9*len(val_score)))-1])
        validation_records, validation_metrics = assemble(old_validation, val_logits, thresholds)
        np.savez_compressed(args.output / 'validation.npz', **validation_records)
        write_json(args.output / 'validation-metrics.json', validation_metrics)
        write_json(args.output / 'thresholds.json', thresholds)
        # Freeze inputs and the Validation-selected ensemble threshold before loading test images.
        evaluation_protocol = {'created_at': datetime.now().astimezone().isoformat(), 'historical_test_extension': True,
            'test_data_previously_used': True, 'test_used_for_this_selection': False, 'members': [42, 43, 44],
            'checkpoints': [str(p.resolve()) for p in checkpoints], 'checkpoint_sha256': [file_sha256(p) for p in checkpoints],
            'plan_sha256': file_sha256(args.plan), 'source_sha256': source_hashes, 'thresholds': thresholds,
            'evaluation_preprocessing': 'contiguous NCHW float32 on CPU; (x/255-.5)/.5 before transfer, matching original ArrayImages and DataLoader layout',
            'conditions': list(CONDITIONS), 'methods': list(METHODS), 'bootstrap_repeats': 2000, 'bootstrap_seed': 20261117,
            'aggregation': 'mean of per-member softmax probabilities', 'correctness': 'each method uses its own predicted class versus the shared true target'}
        write_json(args.output / 'protocol.json', evaluation_protocol)
        trajectory.add('validation_frozen', thresholds=thresholds)
        clean = CIFAR10(args.data_dir, train=False, download=False)
        targets = np.asarray(clean.targets)
        corruption_dir = args.data_dir / 'cifar10-c'
        pre_sliced, source, data_hashes = verify_corruption_files(corruption_dir)
        validate_labels(np.load(corruption_dir / 'labels.npy', allow_pickle=False), targets)
        write_json(args.output / 'data-source.json', {'hashes': data_hashes, 'metadata': source})
        records, metrics, member_accuracy = {}, {}, {}
        for name in CONDITIONS:
            with np.load(args.original / name / 'records.npz', allow_pickle=False) as old_saved:
                old = {key: old_saved[key].copy() for key in ('original_image_id', 'targets', 'logits', 'score_names', 'error_scores')}
            if not np.array_equal(old['original_image_id'], np.arange(10000)) or not np.array_equal(old['targets'], targets):
                raise ValueError('Original historical records are not paired.')
            if name == 'clean':
                pixels = clean.data
            else:
                kind, level = name.rsplit('-', 1)
                pixels = condition_dataset(corruption_dir, kind, int(level), targets, pre_sliced).pixels
            logits = [infer_logits(model, pixels, device, trajectory, f'{name}-member-{seed}') for model, seed in zip(models[1:], (43, 44))]
            item, values = assemble(old, logits, thresholds)
            member_accuracy[name] = {str(seed): float((item['member_logits'][i].argmax(1) == targets).mean())
                                     for i, seed in enumerate((42, 43, 44))}
            directory = args.output / name
            directory.mkdir()
            np.savez_compressed(directory / 'records.npz', **item)
            write_json(directory / 'metrics.json', values)
            write_json(directory / 'member-accuracy.json', member_accuracy[name])
            write_csv(directory / 'risk-coverage.csv', [{'method': m, 'coverage': float(c), 'risk': float(r)}
                for j, m in enumerate(METHODS) for c, r in zip(*risk_coverage_curve(item['correct_by_method'][:, j], item['error_scores'][:, j]))])
            records[name], metrics[name] = item, values
            trajectory.add('condition_completed', condition=name, ensemble_accuracy=values['Ensemble-MSP']['accuracy'])
            print(json.dumps({'condition': name, 'ensemble': values['Ensemble-MSP']}), flush=True)
        with threadpool_limits(limits=1):
            draws, accuracy_draws = independent_label_bootstrap(records, progress=lambda done: trajectory.add('bootstrap_progress', completed=done))
        np.savez_compressed(args.output / 'bootstrap.npz', draws=draws, accuracy_draws=accuracy_draws,
                            condition_names=np.array(CONDITIONS), method_names=np.array(METHODS), metric_names=np.array(FIELDS))
        comparisons = {}
        for reference in ('MSP', 'RM-Clean'):
            comparison = {}
            for field_index, field in enumerate((*FIELDS, 'accuracy')):
                values = accuracy_draws if field == 'accuracy' else draws[:, :, :, field_index]
                delta = values[:, :, -1] - values[:, :, METHODS.index(reference)]
                comparison[field] = {'clean': {'delta': metrics['clean']['Ensemble-MSP'][field] - metrics['clean'][reference][field],
                    'ci95': np.quantile(delta[:, 0], [.025, .975]).tolist()},
                    'corruption_macro': {'delta': float(np.mean([metrics[n]['Ensemble-MSP'][field]-metrics[n][reference][field] for n in CONDITIONS[1:]])),
                        'ci95': np.quantile(delta[:, 1:].mean(1), [.025, .975]).tolist()}}
            comparisons[f'Ensemble-MSP minus {reference}'] = comparison
        write_json(args.output / 'comparisons.json', comparisons)
        macro_fields = ('accuracy', *FIELDS, 'ece_15_bins', 'classification_nll', 'frozen_coverage', 'frozen_risk')
        macro = {m: {f: float(np.mean([metrics[n][m][f] for n in CONDITIONS[1:]])) if all(metrics[n][m][f] is not None for n in CONDITIONS[1:]) else None
                     for f in macro_fields} for m in METHODS}
        write_csv(args.output / 'metrics.csv', [{'condition': n, 'method': m, **metrics[n][m]} for n in CONDITIONS for m in METHODS])
        bundle = joblib.load(Path(protocol['model_run']) / 'models.joblib')
        timings, cost = benchmark(models, bundle, clean.data, device)
        write_csv(args.output / 'timings.csv', timings)
        parameters_per_member = [sum(parameter.numel() for parameter in model.parameters()) for model in models]
        write_json(args.output / 'cost.json', {'scope': 'resident normalized CPU inputs to CPU scores; no decoding, queue or human intervention',
                   'device': torch.cuda.get_device_name(0), 'batch': cost, 'synchronized_calls': len(timings),
                   'classifier_parameters_per_member': parameters_per_member,
                   'ensemble_classifier_parameters': sum(parameters_per_member),
                   'forward_calls_per_input': {'MSP': 1, 'RM-Clean': 1, 'Ensemble-MSP': 3},
                   'additional_training_seconds': sum(s['training_seconds'] for s in summaries)})
        for model, checkpoint in zip(models, checkpoint_objects):
            for key, tensor in model.state_dict().items():
                if not torch.equal(tensor.cpu(), checkpoint['model_state_dict'][key]):
                    raise RuntimeError(f'Classifier state changed: {key}')
        for group in (source_hashes, data_hashes):
            for path, expected in group.items():
                if file_sha256(Path(path)) != expected:
                    raise RuntimeError(f'Frozen source/input changed: {path}')
        verify_assets(protocol)
        summary = {'kind': 'b3-historical-ensemble-v1', 'members': [42, 43, 44], 'conditions': list(CONDITIONS),
                   'distinct_originals': 10000, 'condition_records': 130000, 'validation': validation_metrics,
                   'clean': metrics['clean'], 'corruption_macro': macro, 'comparisons': comparisons,
                   'bootstrap': {'repeats': 2000, 'seed': 20261117, 'method_specific_correctness': True,
                                 'scope': 'paired fixed-model historical extension, not new independent confirmation'},
                   'training': summaries, 'historical_test_extension': True, 'trained_or_tuned_on_test': False,
                   'member_accuracy': member_accuracy,
                   'member_accuracy_corruption_macro': {str(seed): float(np.mean([member_accuracy[n][str(seed)] for n in CONDITIONS[1:]]))
                                                         for seed in (42, 43, 44)},
                   'classifier_states_unchanged': True, 'cost': cost}
        finalize(args.output, summary, trajectory)
        print(json.dumps({'output': str(args.output), 'corruption_macro': macro}), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
