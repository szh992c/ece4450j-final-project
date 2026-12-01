"""Frozen distilled-exit quality and end-to-end latency pilot for round21."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from .cross_layer_reliability import tie_keys
from .deep_ensemble import normalize_cifar
from .rm_evaluation import calibration_ece
from .sure_head_metrics import weighted_metrics


ROUND20 = Path('outputs/experiments/round20/runs/pilot-20261201-light-exit-v16')
METHODS = ('A', 'C30', 'C40')
DRAWS = 2000
BOOTSTRAP_SEED = 20261203
C40_RATE = .40


def load_exit(path):
    from .early_exit_light import load_exit as load_round20_exit
    return load_round20_exit(path)


def exit_answers(logits):
    probabilities = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    return probabilities.max(axis=1).astype(np.float64)


def select_threshold(scores, ids, rate):
    keys = tie_keys(ids)
    count = int(np.ceil(rate * len(ids)))
    order = np.lexsort((keys, -np.asarray(scores)))
    early = np.zeros(len(ids), dtype=bool)
    early[order[:count]] = True
    boundary_rows = order[:count][scores[order[:count]] == scores[order[count - 1]]]
    boundary_key = str(min(keys[boundary_rows])) if len(boundary_rows) else None
    return {'threshold': float(scores[order[count - 1]]), 'boundary_key': boundary_key,
            'target_count': count, 'fit_early': int(early.sum())}


def route_mask(exit_msp, ids, method, thresholds):
    if method == 'A':
        return np.zeros(len(exit_msp), dtype=bool)
    if method == 'C30':
        return exit_msp >= thresholds['C30']['threshold']
    values = thresholds['C40']
    above = exit_msp > values['threshold']
    if values['boundary_key'] is None:
        return above
    return above | ((exit_msp == values['threshold'])
                    & (np.asarray(tie_keys(ids)) <= values['boundary_key']))


def condition_metrics(errors, scores, probabilities, ids):
    keys = tie_keys(ids)
    order = np.lexsort((keys, scores))
    keep = (9 * len(errors) + 9) // 10
    curve = errors[order].cumsum() / np.arange(1, len(errors) + 1)
    accepted = np.zeros(len(errors), dtype=bool)
    accepted[order[:keep]] = True
    row = {
        'auroc': float(roc_auc_score(errors, scores)) if errors.any() and not errors.all() else None,
        'risk90': float(curve[keep - 1]), 'accepted': int(keep),
        'accepted_errors': int(errors[accepted].sum()),
        'brier': float(np.mean((probabilities - errors) ** 2)),
        'ece15': calibration_ece(errors, probabilities),
    }
    return row, accepted, curve


def evaluate_cache(cache, exit_path, thresholds, output):
    """Evaluate A/C30/C40 from a sealed prefix cache and audit returned answers."""
    with np.load(cache, allow_pickle=False) as saved:
        ids = saved['ids'].copy()
        targets = saved['targets'].copy()
        features = saved['exit_features'].copy()
        final_logits = saved['final_logits'].copy()
    exit_msp = exit_answers(load_exit(exit_path)(torch.from_numpy(features)).numpy())
    final_probabilities = softmax(final_logits.astype(np.float64), axis=1)
    final_predictions = final_logits.argmax(1)
    routes, predictions, probabilities = [], [], []
    for method in METHODS:
        early = route_mask(exit_msp, ids, method, thresholds)
        routes.append(early)
        predictions.append(np.where(early, exit_msp_to_prediction(exit_path, features), final_predictions))
        probabilities.append(np.where(early, exit_msp, final_probabilities.max(1)))
    routes, predictions, probabilities = map(np.stack, (routes, predictions, probabilities))
    errors = predictions != targets[None, :]
    scores = 1 - probabilities
    metrics, accepted, curves = {}, [], []
    for index, method in enumerate(METHODS):
        row, mask, curve = condition_metrics(errors[index], scores[index], probabilities[index], ids)
        metrics[method] = row
        accepted.append(mask)
        curves.append(curve)
    accepted, curves = np.stack(accepted), np.stack(curves)
    routes_detail = {}
    for method in METHODS:
        early = routes[METHODS.index(method)]
        routes_detail[method] = {
            'early': int(early.sum()), 'coverage': float(1 - early.mean()),
            'early_wrong_final_correct': int((early & (predictions[METHODS.index(method)] != targets)
                                              & (final_predictions == targets)).sum()),
            'early_correct_final_wrong': int((early & (predictions[METHODS.index(method)] == targets)
                                              & (final_predictions != targets)).sum())}
    high_confidence = {}
    for index, method in enumerate(METHODS):
        high_confidence[method] = {}
        for cutoff in (.95, .99):
            returned = probabilities[index] >= cutoff
            high_confidence[method][str(cutoff)] = {
                'predictions': int(returned.sum()),
                'errors': int((returned & errors[index]).sum()),
                'error_rate': float((returned & errors[index]).sum() / returned.sum())
                if returned.any() else None}
    np.savez(output, ids=ids, targets=targets, exit_features=features, final_logits=final_logits,
             exit_msp=exit_msp, routes=routes, predictions=predictions, probabilities=probabilities,
             errors=errors, scores=scores, accepted=accepted, curves=curves)
    return {'samples': len(ids), 'accuracy': {method: float((~errors[index]).mean())
                                              for index, method in enumerate(METHODS)},
            'class_ece15': {method: metrics[method]['ece15'] for method in METHODS},
            'methods': metrics, 'routes': routes_detail, 'high_confidence': high_confidence}


def exit_msp_to_prediction(exit_path, features):
    logits = load_exit(exit_path)(torch.from_numpy(features)).numpy()
    return logits.argmax(1)


def audit_quality(path, result):
    with np.load(path, allow_pickle=False) as saved:
        ids, targets = saved['ids'].copy(), saved['targets'].copy()
        routes, predictions = saved['routes'].copy(), saved['predictions'].copy()
        probabilities, errors = saved['probabilities'].copy(), saved['errors'].copy()
        saved_scores = saved['scores'].copy()
        accepted, curves = saved['accepted'].copy(), saved['curves'].copy()
        exit_msp = saved['exit_msp'].copy()
    np.testing.assert_array_equal(errors, predictions != targets[None, :])
    np.testing.assert_array_equal(scores_from_probabilities(probabilities), saved_scores)
    keys = tie_keys(ids)
    keep = (9 * len(ids) + 9) // 10
    for index, method in enumerate(METHODS):
        order = np.lexsort((keys, saved_scores[index]))
        expected = np.zeros(len(ids), dtype=bool)
        expected[order[:keep]] = True
        np.testing.assert_array_equal(expected, accepted[index])
        np.testing.assert_array_equal(curves[index], errors[index][order].cumsum()
                                      / np.arange(1, len(ids) + 1))
        row = result['methods'][method]
        assert row['accepted_errors'] == int(errors[index][accepted[index]].sum())
        assert row['risk90'] == int(errors[index][accepted[index]].sum()) / keep
        assert row['accepted'] == keep
        if errors[index].any() and not errors[index].all():
            np.testing.assert_allclose(row['auroc'], roc_auc_score(errors[index], saved_scores[index]),
                                       rtol=0, atol=1e-15)
        np.testing.assert_array_equal(routes[index], route_mask(exit_msp, ids, method,
                                                                result['thresholds']))
    return {'ids': ids, 'targets': targets, 'errors': errors, 'scores': saved_scores}


def scores_from_probabilities(probabilities):
    return 1 - probabilities


def paired_intervals(records):
    """Class-stratified paired bootstrap over A/C30/C40 corrupted predictions."""
    targets = records[0]['targets']
    ids = records[0]['ids']
    if any(not np.array_equal(targets, record['targets']) or not np.array_equal(ids, record['ids'])
           for record in records):
        raise ValueError('Bootstrap requires aligned historical originals.')
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = np.ones((DRAWS + 1, len(ids)), dtype=np.int64)
    for label in np.unique(targets):
        rows = np.flatnonzero(targets == label)
        counts[1:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), DRAWS)
    keys = tie_keys(ids)
    macro = np.zeros((len(METHODS), DRAWS + 1, 2))
    for record in records:
        for index, method in enumerate(METHODS):
            values = weighted_metrics(record['errors'][index], record['scores'][index], keys, counts)
            macro[index] += values[:, [0, 1]] / len(records)
    result = {}
    for pair in ('C40-A', 'C40-C30'):
        left, right = (METHODS.index(name) for name in pair.split('-'))
        delta = macro[left] - macro[right]
        result[pair] = {metric: {'difference': float(delta[0, column]),
                                 'percentile95': np.quantile(delta[1:, column], [.025, .975]).tolist()}
                        for column, metric in enumerate(('auroc', 'risk90'))}
    return result


def to_images(pixels):
    """Convert CPU HWC uint8 or CPU CHW float[0,1] input to a normalized GPU batch."""
    values = np.asarray(pixels)
    if values.ndim != 4 or values.shape[1:] not in ((32, 32, 3), (3, 32, 32)):
        raise ValueError('Timing input must be HWC uint8 or CHW float32.')
    if values.dtype == np.uint8:
        tensor = torch.from_numpy(np.ascontiguousarray(values.transpose(0, 3, 1, 2)))
        return normalize_cifar(tensor)
    if values.dtype != np.float32 or values.min() < 0 or values.max() > 1:
        raise ValueError('Float timing input must be float32 in [0,1].')
    return ((torch.from_numpy(np.ascontiguousarray(values)) - .5) / .5)


def model_prefix(model, images):
    hidden = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    hidden = model.layer3(model.layer2(model.layer1(hidden)))
    return hidden, model.avgpool(hidden).flatten(1)


def answers_from_logits(logits):
    probabilities = softmax(logits.cpu().numpy().astype(np.float64), axis=1)
    return probabilities.argmax(1), probabilities.max(1)


def full_contract(model, pixels, batch_size=128):
    """Baseline contract: one full forward, returning CPU class and returned MSP."""
    device = next(model.parameters()).device
    prediction, confidence = [], []
    with torch.inference_mode():
        for begin in range(0, len(pixels), batch_size):
            images = to_images(pixels[begin:begin + batch_size]).to(device)
            answers = answers_from_logits(model(images))
            prediction.append(answers[0])
            confidence.append(answers[1])
    return np.concatenate(prediction), np.concatenate(confidence)


def route_contract(model, head, pixels, threshold, route='natural'):
    """Unified conditional contract; route is natural, force_continue or force_exit."""
    if route not in ('natural', 'force_continue', 'force_exit'):
        raise ValueError('Unknown timing route.')
    device = next(model.parameters()).device
    head = head.to(device)
    prediction, confidence, early_all = [], [], []
    suffix_rows = 0
    with torch.inference_mode():
        for begin in range(0, len(pixels), 128):
            images = to_images(pixels[begin:begin + 128]).to(device)
            hidden, features = model_prefix(model, images)
            exit_logits = head(features)
            exit_answers_result = answers_from_logits(exit_logits)
            if route == 'force_continue':
                early = torch.zeros(len(images), dtype=torch.bool, device=device)
            elif route == 'force_exit':
                early = torch.ones(len(images), dtype=torch.bool, device=device)
            else:
                early = torch.from_numpy(exit_answers_result[1] >= threshold).to(device)
            survivors = torch.nonzero(~early, as_tuple=False).flatten()
            suffix_rows += int(survivors.numel())
            if route == 'force_exit' or survivors.numel() == 0:
                prediction.append(exit_answers_result[0])
                confidence.append(exit_answers_result[1])
            else:
                logits = exit_logits.clone()
                logits[survivors] = model.fc(model.avgpool(
                    model.layer4(hidden[survivors])).flatten(1))
                answers = answers_from_logits(logits)
                prediction.append(answers[0])
                confidence.append(answers[1])
            early_all.append(early.cpu().numpy())
    return (np.concatenate(prediction), np.concatenate(confidence),
            np.concatenate(early_all), suffix_rows)


def timing_suite(model, exit_path, thresholds, views, warmup_batches=50, repeats=5):
    """Interleave A, natural C30/C40 and forced C40 paths with identical contracts."""
    head = load_exit(exit_path)
    functions = {
        'A': lambda pixels: full_contract(model, pixels),
        'C30': lambda pixels: route_contract(model, head, pixels, thresholds['C30']['threshold']),
        'C40': lambda pixels: route_contract(model, head, pixels, thresholds['C40']['threshold']),
        'C40_continue': lambda pixels: route_contract(model, head, pixels, 0., 'force_continue'),
        'C40_exit': lambda pixels: route_contract(model, head, pixels, 2., 'force_exit'),
    }
    batches = {
        'batch1': [(index, index + 1) for index in range(len(views))],
        'batch128': [(begin, min(len(views), begin + 128)) for begin in range(0, len(views), 128)],
    }
    for name, function in functions.items():
        for size_name, size_batches in batches.items():
            warmup = [size_batches[index % len(size_batches)] for index in range(warmup_batches)]
            for begin, end in warmup:
                function(views[begin:end])
    records = []
    for repeat in range(repeats):
        for name, function in functions.items():
            for size_name, size_batches in batches.items():
                for begin, end in size_batches:
                    device = next(model.parameters()).device
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    import time
                    started = time.perf_counter()
                    result = function(views[begin:end])
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - started
                    records.append({'path': name, 'batch_size': int(end - begin), 'repeat': repeat,
                                    'begin': begin, 'seconds': elapsed,
                                    'early_rows': int(result[2].sum()) if len(result) == 4 else 0})
    summary = {}
    for name, function in functions.items():
        rows = [row for row in records if row['path'] == name and row['batch_size'] == 1]
        all_rows = [row for row in records if row['path'] == name]
        exit_rows = sum(row['early_rows'] for row in all_rows)
        throughput_rows = [row for row in all_rows if row['batch_size'] == 128]
        total_rows = sum(row['batch_size'] for row in throughput_rows)
        summary[name] = {
            'batch1_mean_ms': float(np.mean([row['seconds'] for row in rows]) * 1000),
            'batch1_p95_ms': float(np.percentile([row['seconds'] for row in rows], 95) * 1000),
            'batch128_throughput_images_per_second': float(total_rows / sum(row['seconds'] for row in throughput_rows)),
            'early_rows': exit_rows, 'early_rate': float(exit_rows / total_rows),
            'requests': len(all_rows)}
    continue_latency = summary['C40_continue']['batch1_mean_ms']
    exit_latency = summary['C40_exit']['batch1_mean_ms']
    baseline = summary['A']['batch1_mean_ms']
    denominator = continue_latency - exit_latency
    summary['C40_required_exit_rate_for_10pct'] = (
        (continue_latency - .9 * baseline) / denominator if denominator > 0 else None)
    summary['all_exit_beats_90pct_baseline'] = bool(exit_latency < .9 * baseline)
    return {'summary': summary, 'requests': records,
            'timing_input_views': len(views), 'warmup_batches': warmup_batches, 'repeats': repeats}
