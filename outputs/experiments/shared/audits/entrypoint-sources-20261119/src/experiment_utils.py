"""Artifact and scoring helpers shared by augmented development and final experiments."""

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from .baselines import baseline_error_scores, risk_coverage_curve
from .evaluate_baselines import file_sha256, write_csv, write_json
from .prepare_reliability_data import collect_reliability_records
from .reliability_features import FEATURE_NAMES, make_reliability_features
from .reliability_model import predict_reliability
from .train_reliability import metrics_table


class Trajectory:
    def __init__(self, output):
        self.path = output / 'trajectory.jsonl'
        self.start = time.perf_counter()
        self.sequence = 0

    def add(self, event, **details):
        self.sequence += 1
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'sequence': self.sequence,
                                     'timestamp': datetime.now().astimezone().isoformat(),
                                     'elapsed_seconds': time.perf_counter() - self.start,
                                     'event': event, **details}, allow_nan=False) + '\n')


def verify_run(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    if file_sha256(directory / 'manifest.json') != summary['manifest_sha256']:
        raise ValueError('Run manifest checksum mismatch.')
    for name, expected in json.loads((directory / 'manifest.json').read_text()).items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha256(path) != expected:
            raise ValueError(f'Run artifact checksum mismatch: {name}')
    return summary


def finalize(output, summary, trajectory):
    trajectory.add('completed')
    manifest = {str(path.relative_to(output)): file_sha256(path)
                for path in output.rglob('*') if path.is_file() and path.name not in ['manifest.json', 'summary.json']}
    write_json(output / 'manifest.json', manifest)
    summary.update(trajectory_events=trajectory.sequence, seconds=time.perf_counter() - trajectory.start,
                   manifest_sha256=file_sha256(output / 'manifest.json'))
    write_json(output / 'summary.json', summary)


def infer_records(model, state, dataset, ids, expected_targets, device, trajectory, condition):
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
    logits, pooled, targets = collect_reliability_records(
        model, loader, device, lambda batch: trajectory.add('batch', condition=condition, **batch))
    if logits.shape != (len(ids), 10) or pooled.shape != (len(ids), 512) or not np.array_equal(targets, expected_targets):
        raise ValueError('Inference records do not match expected IDs/classes/shapes.')
    for name, value in model.state_dict().items():
        if not torch.equal(value.cpu(), state[name]):
            raise RuntimeError(f'Classifier state changed: {name}')
    with torch.inference_mode():
        projected = torch.nn.functional.linear(torch.from_numpy(pooled), state['fc.weight'], state['fc.bias'])
    torch.testing.assert_close(projected, torch.from_numpy(logits), rtol=1e-5, atol=1e-5)
    predicted = logits.argmax(axis=1)
    return {'original_image_id': np.asarray(ids), 'targets': targets, 'logits': logits,
            'pooled_features': pooled, 'features': make_reliability_features(logits, pooled),
            'predicted_labels': predicted, 'correct': (predicted == targets).astype(np.uint8)}


def score_records(bundle, records):
    scores = baseline_error_scores(records['logits'])
    probabilities = {'MSP': 1 - scores['MSP'], **predict_reliability(bundle, records['features'])}
    scores.update({name: 1 - p for name, p in probabilities.items() if name != 'MSP'})
    return scores, probabilities, metrics_table(records['correct'], scores, probabilities)


def freeze_thresholds(scores, correct):
    thresholds = {}
    keep = int(np.ceil(.9 * len(correct)))
    for name, values in scores.items():
        cutoff = float(np.sort(values)[keep - 1])
        accepted = values <= cutoff
        thresholds[name] = {'error_score_max': cutoff, 'validation_coverage': float(accepted.mean()),
                            'validation_risk': float((1 - correct[accepted]).mean())}
    return thresholds


def export_condition(output, condition, bundle, records, thresholds=None, metadata=None):
    directory = output / condition
    directory.mkdir(exist_ok=False)
    scores, probabilities, methods = score_records(bundle, records)
    if thresholds is not None:
        for name, values in scores.items():
            accepted = values <= thresholds[name]['error_score_max']
            methods[name].update(frozen_coverage=float(accepted.mean()), frozen_accepted=int(accepted.sum()),
                                 frozen_rejected=int((~accepted).sum()),
                                 frozen_accepted_errors=int((1 - records['correct'][accepted]).sum()),
                                 frozen_risk=float((1 - records['correct'][accepted]).mean()) if accepted.any() else None,
                                 frozen_risk_undefined_reason=None if accepted.any() else 'All samples rejected.')
    np.savez_compressed(directory / 'records.npz', **records,
                        error_scores=np.column_stack(list(scores.values())), score_names=np.array(list(scores)),
                        feature_names=np.array(FEATURE_NAMES), metadata_json=np.array(json.dumps(metadata or {}, allow_nan=False)))
    write_csv(directory / 'predictions.csv', [
        {**(metadata or {}), 'original_image_id': int(records['original_image_id'][i]), 'true_label': int(records['targets'][i]),
         'predicted_label': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
         **{name: float(records['features'][i, j]) for j, name in enumerate(FEATURE_NAMES)},
         **{name: float(values[i]) for name, values in scores.items()},
         **{f'{name}_prob_correct': float(values[i]) for name, values in probabilities.items()},
         **({f'{name}_accepted': bool(values[i] <= thresholds[name]['error_score_max'])
             for name, values in scores.items()} if thresholds is not None else {})}
        for i in range(len(records['correct']))])
    curves = {name: risk_coverage_curve(records['correct'], values) for name, values in scores.items()}
    write_csv(directory / 'risk-coverage.csv', [
        {'method': name, 'coverage': float(c[i]), 'risk': float(r[i])}
        for name, (c, r) in curves.items() for i in range(len(records['correct']))])
    result = {'condition': condition, 'samples': len(records['correct']),
              'correct': int(records['correct'].sum()), 'accuracy': float(records['correct'].mean()),
              'methods': methods, 'metadata': metadata or {}}
    write_json(directory / 'metrics.json', result)
    return scores, result


def export_models(bundle, output, features):
    joblib.dump(bundle, output / 'models.joblib')
    parameters = {'feature_names': bundle['feature_names'], 'settings': bundle['settings'],
                  'scaler_mean': bundle['scaler'].mean_.tolist(), 'scaler_scale': bundle['scaler'].scale_.tolist(),
                  'scaler_samples': int(bundle['scaler'].n_samples_seen_),
                  'models': {name: {'columns': bundle['feature_indices'][name], 'coef': model.coef_[0].tolist(),
                                    'intercept': float(model.intercept_[0]), 'iterations': model.n_iter_.tolist()}
                             for name, model in bundle['models'].items()}}
    write_json(output / 'models.json', parameters)
    before, after = predict_reliability(bundle, features), predict_reliability(joblib.load(output / 'models.joblib'), features)
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
