"""Lightweight layer3 early exits, learned gates and conditional timing."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .cross_layer_reliability import tie_keys
from .deep_ensemble import normalize_cifar
from .evaluate_baselines import write_json
from .rm_evaluation import calibration_ece, weighted_metrics
from .sure_head_metrics import condition_metrics


METHODS = ('A', 'B', 'C', 'D', 'E')
TRAIN_SEED = 20261201
TRAIN_SAMPLES_PER_CLASS = 600
EXIT_EPOCHS = 30
EXIT_BATCH_SIZE = 128
EXIT_LEARNING_RATE = .001
EXIT_WEIGHT_DECAY = .0001
DISTILL_TEMPERATURE = 2.
GATE_C = 1
GATE_MAX_ITER = 1000
EXIT_RATE = .30
HIGH_CONFIDENCE = (.95, .99)


class ExitHead(nn.Module):
    """The only newly trainable module: pooled layer3 features to ten logits."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256, 10)

    def forward(self, pooled):
        return self.linear(pooled)


def fit_exits(cache, output):
    """Fit CE and distillation exits on cached prefixes with identical batches."""
    with np.load(cache, allow_pickle=False) as saved:
        features = torch.from_numpy(saved['exit_features'].copy())
        teacher_logits = torch.from_numpy(saved['final_logits'].copy())
        targets = torch.from_numpy(saved['targets'].copy())
    if features.shape[1:] != (256,) or teacher_logits.shape[1:] != (10,):
        raise ValueError('Exit training cache has incompatible shapes.')
    details, initial = {}, ExitHead().state_dict()
    paths = {'B': output / 'exit-B.pt', 'C': output / 'exit-C.pt'}
    teacher_probabilities = F.softmax(teacher_logits / DISTILL_TEMPERATURE, dim=1)
    for method in ('B', 'C'):
        head = ExitHead()
        head.load_state_dict(initial, strict=True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=EXIT_LEARNING_RATE,
                                      weight_decay=EXIT_WEIGHT_DECAY)
        generator = torch.Generator().manual_seed(TRAIN_SEED)
        losses = []
        for _ in range(EXIT_EPOCHS):
            epoch_loss, seen = 0., 0
            order = torch.randperm(len(features), generator=generator)
            head.train()
            for begin in range(0, len(order), EXIT_BATCH_SIZE):
                rows = order[begin:begin + EXIT_BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                logits = head(features[rows])
                ce = F.cross_entropy(logits, targets[rows])
                if method == 'B':
                    loss = ce
                else:
                    student = F.log_softmax(logits / DISTILL_TEMPERATURE, dim=1)
                    distill = F.kl_div(student, teacher_probabilities[rows],
                                       reduction='batchmean') * DISTILL_TEMPERATURE ** 2
                    loss = .5 * ce + .5 * distill
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(rows)
                seen += len(rows)
            losses.append(epoch_loss / seen)
        if not np.isfinite(losses).all():
            raise FloatingPointError(f'Exit {method} produced a nonfinite loss.')
        torch.save({'kind': f'round20-exit-{method}-v1', 'state_dict': head.state_dict(),
                    'parameter_count': sum(value.numel() for value in head.parameters())},
                   paths[method])
        head.eval()
        with torch.inference_mode():
            logits = head(features).numpy()
        details[method] = {
            'path': paths[method].name, 'sha256': hashlib.sha256(paths[method].read_bytes()).hexdigest(),
            'parameter_count': sum(value.numel() for value in head.parameters()),
            'epochs': EXIT_EPOCHS, 'final_loss': losses[-1], 'train_accuracy': float((logits.argmax(1) == targets.numpy()).mean())}
    return details


def load_exit(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['kind'] not in {'round20-exit-B-v1', 'round20-exit-C-v1'}:
        raise ValueError(f'Unexpected early-exit head: {saved.get("kind")}')
    head = ExitHead()
    head.load_state_dict(saved['state_dict'], strict=True)
    return head.eval().requires_grad_(False)


def gate_inputs(logits):
    """Thirteen exit-only features: confidence, separation, entropy and answer."""
    probabilities = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    ordered = np.sort(probabilities, axis=1)
    features = np.column_stack((
        ordered[:, -1], ordered[:, -1] - ordered[:, -2],
        -np.sum(probabilities * np.log(probabilities + 1e-15), axis=1),
        np.eye(10)[probabilities.argmax(1)],
    ))
    if not np.isfinite(features).all():
        raise FloatingPointError('Gate inputs are nonfinite.')
    return features


def fit_gates(cache, exit_paths, output):
    """Fit correction-opportunity gates on clean Fit using final answers only for labels."""
    with np.load(cache, allow_pickle=False) as saved:
        features = saved['exit_features']
        targets = saved['targets']
        final = saved['final_logits'].argmax(1)
    parameters, details = {}, {}
    for method, path in zip(('D', 'E'), exit_paths):
        logits = load_exit(path)(torch.from_numpy(features)).numpy()
        labels = (logits.argmax(1) != final) & (final == targets)
        positive = int(labels.sum())
        details[method] = {'samples': len(labels), 'exit_wrong_final_correct': positive,
                           'fitted': positive > 0 and positive < len(labels)}
        if not details[method]['fitted']:
            details[method]['reason'] = 'Fit contains only one correction-opportunity label.'
            continue
        x = gate_inputs(logits)
        scaler = StandardScaler().fit(x)
        model = LogisticRegression(C=GATE_C, solver='lbfgs', max_iter=GATE_MAX_ITER).fit(
            scaler.transform(x), labels)
        if model.n_iter_[0] >= GATE_MAX_ITER:
            raise RuntimeError(f'Gate {method} reached the iteration limit.')
        for key, value in (('mean', scaler.mean_), ('scale', scaler.scale_),
                           ('coef', model.coef_[0]), ('intercept', model.intercept_[0])):
            parameters[f'{method}_{key}'] = value
        details[method].update(iterations=int(model.n_iter_[0]))
    np.savez(output, **parameters)
    details['sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    return parameters, details


def gate_probabilities(parameters, logits, method):
    if not parameters:
        raise ValueError(f'Gate {method} was not fitted.')
    x = gate_inputs(logits)
    z = ((x - parameters[f'{method}_mean']) / parameters[f'{method}_scale']
         @ parameters[f'{method}_coef'] + parameters[f'{method}_intercept'])
    return expit(z)


def select_early(scores, ids, count):
    """Choose the largest scores, using the project hash order only on exact ties."""
    scores, ids, keys = map(np.asarray, (scores, ids, tie_keys(ids)))
    if (scores.shape != ids.shape or count < 0 or count > len(scores)
            or not np.isfinite(scores).all()):
        raise ValueError('Early selection requires aligned finite scores and a valid count.')
    order = np.lexsort((keys, -scores))
    early = scores > scores[order[count - 1]] if count else np.zeros(len(scores), bool)
    early[order[:count]] = True
    return early, float(scores[order[count - 1]]) if count else -np.inf


def freeze_thresholds(cache, exit_paths, gates, output):
    with np.load(cache, allow_pickle=False) as saved:
        ids, features = saved['ids'], saved['exit_features']
    count = int(np.ceil(EXIT_RATE * len(ids)))
    values, details = {}, {}
    exits = {method: load_exit(path)(torch.from_numpy(features)).numpy()
             for method, path in zip(('B', 'C'), exit_paths)}
    for method in ('B', 'C'):
        early, threshold = select_early(softmax(exits[method], axis=1).max(1), ids, count)
        values[method], details[method] = threshold, {'holdout_early': int(early.sum())}
    for method, source in zip(('D', 'E'), ('B', 'C')):
        probability = gate_probabilities(gates, exits[source], method)
        early, threshold = select_early(1 - probability, ids, count)
        values[method], details[method] = threshold, {'holdout_early': int(early.sum())}
    write_json(output, {'target_early_count': count, 'threshold_exit_score': values, 'holdout': details})
    return values, details


def evaluate_condition(cache, exit_paths, gates, thresholds, output):
    """Route cached prefixes once per method and score returned answers."""
    with np.load(cache, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in ('ids', 'targets', 'exit_features', 'final_logits')}
    ids, targets, features, final = (arrays[name] for name in
                                     ('ids', 'targets', 'exit_features', 'final_logits'))
    exits = {method: load_exit(path)(torch.from_numpy(features)).numpy()
             for method, path in zip(('B', 'C'), exit_paths)}
    exit_probabilities = {method: softmax(logits, axis=1) for method, logits in exits.items()}
    final_probabilities = softmax(final.astype(np.float64), axis=1)
    final_predictions = final.argmax(1)
    route_rows, prediction_rows, probability_rows = [], [], []
    for method in METHODS:
        if method == 'A':
            early = np.zeros(len(ids), dtype=bool)
        elif method in ('B', 'C'):
            early, _ = select_early(exit_probabilities[method].max(1), ids,
                                    int(np.ceil(EXIT_RATE * len(ids))))
            if thresholds:
                early = exit_probabilities[method].max(1) >= thresholds[method]
        else:
            source = 'B' if method == 'D' else 'C'
            score = 1 - gate_probabilities(gates, exits[source], method)
            early, _ = select_early(score, ids, int(np.ceil(EXIT_RATE * len(ids))))
            if thresholds:
                early = score >= thresholds[method]
        predictions = np.where(early, exits['B' if method in ('B', 'D') else 'C'].argmax(1),
                               final_predictions)
        probabilities = np.where(early, exit_probabilities['B' if method in ('B', 'D') else 'C'].max(1),
                                 final_probabilities.max(1))
        route_rows.append(early)
        prediction_rows.append(predictions)
        probability_rows.append(probabilities)
    routes, predictions, probabilities = map(np.stack, (route_rows, prediction_rows, probability_rows))
    errors = predictions != targets[None, :]
    scores = 1 - probabilities
    keys = tie_keys(ids)
    metrics, accepted, curves = {}, [], []
    for index, method in enumerate(METHODS):
        row, mask, curve = condition_metrics(errors[index], scores[index], 1 - probabilities[index], keys)
        row['accuracy'] = float((~errors[index]).mean())
        metrics[method] = row
        accepted.append(mask)
        curves.append(curve)
    accepted, curves = np.stack(accepted), np.stack(curves)
    route_stats, high_confidence, gate_stats = {}, {}, {}
    route_stats['A'] = {'early': 0, 'coverage': 1., 'early_wrong_final_correct': 0,
                        'early_correct_final_wrong': 0}
    high_confidence['A'] = {}
    for cutoff in HIGH_CONFIDENCE:
        returned = final_probabilities.max(1) >= cutoff
        high_confidence['A'][str(cutoff)] = {
            'predictions': int(returned.sum()),
            'errors': int((returned & (final_predictions != targets)).sum()),
            'error_rate': float((returned & (final_predictions != targets)).sum() / returned.sum())
            if returned.any() else None}
    for method in ('B', 'C', 'D', 'E'):
        early = routes[METHODS.index(method)]
        source = 'B' if method in ('B', 'D') else 'C'
        exit_predictions = exits[source].argmax(1)
        route_stats[method] = {
            'early': int(early.sum()), 'coverage': float(1 - early.mean()),
            'early_wrong_final_correct': int((early & (exit_predictions != targets)
                                              & (final_predictions == targets)).sum()),
            'early_correct_final_wrong': int((early & (exit_predictions == targets)
                                              & (final_predictions != targets)).sum())}
        high_confidence[method] = {}
        for cutoff in HIGH_CONFIDENCE:
            returned = probabilities[METHODS.index(method)] >= cutoff
            high_confidence[method][str(cutoff)] = {
                'predictions': int(returned.sum()), 'errors': int((returned & errors[METHODS.index(method)]).sum()),
                'error_rate': float((returned & errors[METHODS.index(method)]).sum() / returned.sum())
                if returned.any() else None}
    for gated, source in zip(('D', 'E'), ('B', 'C')):
        fixed = (exit_probabilities[source].max(1) >= .95) & (exits[source].argmax(1) != targets)
        early = routes[METHODS.index(gated)]
        gate_stats[gated] = {'fixed_exit_confident_errors': int(fixed.sum()),
                             'sent_to_final': int((fixed & ~early).sum()),
                             'final_corrected': int((fixed & ~early & (final_predictions == targets)).sum()),
                             'admitted_confident_errors': int((fixed & early).sum())}
    np.savez(output, ids=ids, targets=targets, exit_features=features, final_logits=final,
             exit_logits_B=exits['B'], exit_logits_C=exits['C'],
             gate_probability_D=gate_probabilities(gates, exits['B'], 'D'),
             gate_probability_E=gate_probabilities(gates, exits['C'], 'E'),
             routes=routes, predictions=predictions, probabilities=probabilities,
             errors=errors, accepted=accepted, curves=curves)
    return {'samples': len(ids), 'accuracy': {method: metrics[method]['accuracy'] for method in METHODS},
            'class_ece15': {method: calibration_ece(~errors[index], probabilities[index])
                            for index, method in enumerate(METHODS)},
            'methods': metrics, 'routes': route_stats, 'high_confidence': high_confidence,
            'gates': gate_stats, 'A_vs_final': {
                'final_errors': int((final_predictions != targets).sum()),
                'same_predictions': int(np.all(predictions == final_predictions[None, :], axis=0).sum())}}


def audit_predictions(path, result):
    """Recompute acceptance, risk, AUROC and route alignment from saved rows."""
    from sklearn.metrics import roc_auc_score
    with np.load(path, allow_pickle=False) as saved:
        ids, targets, routes = saved['ids'], saved['targets'], saved['routes']
        predictions, probabilities, errors = saved['predictions'], saved['probabilities'], saved['errors']
        curves, accepted = saved['curves'], saved['accepted']
    np.testing.assert_array_equal(errors, predictions != targets[None, :])
    keys = tie_keys(ids)
    keep = (9 * len(ids) + 9) // 10
    for index, method in enumerate(METHODS):
        order = np.lexsort((keys, 1 - probabilities[index]))
        expected = np.zeros(len(ids), bool)
        expected[order[:keep]] = True
        np.testing.assert_array_equal(expected, accepted[index])
        row = result['methods'][method]
        np.testing.assert_equal(row['accepted_errors'], int(errors[index][expected].sum()))
        np.testing.assert_allclose(row['risk90'], errors[index][expected].mean(), rtol=0, atol=0)
        np.testing.assert_allclose(curves[index], errors[index][order].cumsum() / np.arange(1, len(ids) + 1))
        if np.unique(errors[index]).size == 2:
            np.testing.assert_allclose(row['auroc'], roc_auc_score(errors[index], 1 - probabilities[index]),
                                       rtol=0, atol=1e-15)
    return {'ids': ids, 'targets': targets, 'errors': errors, 'scores': 1 - probabilities}


def paired_intervals(records, pairs=('E-B', 'E-A'), draws=2000, seed=20261202):
    """Class-stratified paired intervals shared by all methods and corrupted conditions."""
    if not records:
        raise ValueError('Bootstrap needs paired corrupted predictions.')
    targets = records[0]['targets']
    rows = np.flatnonzero(np.isin(targets, np.unique(targets)))
    rng = np.random.default_rng(seed)
    counts = np.tile(np.ones(len(targets), dtype=np.int32), (draws + 1, 1))
    for target in np.unique(targets):
        group = np.flatnonzero(targets == target)
        probabilities = np.full(len(group), 1 / len(group))
        counts[1:, group] = rng.multinomial(len(group), probabilities, draws)
    macro = np.zeros((len(METHODS), draws + 1, 2))
    for record in records:
        for index in range(len(METHODS)):
            values = weighted_metrics(~record['errors'][index], record['scores'][index], counts)
            macro[index] += values[:, [0, 2]] / len(records)
    result = {}
    for pair in pairs:
        left, right = (METHODS.index(name) for name in pair.split('-'))
        delta = macro[left] - macro[right]
        result[pair] = {metric: {'difference': float(delta[0, column]),
                                 'percentile95': np.quantile(delta[1:, column], [.025, .975]).tolist()}
                        for column, metric in enumerate(('auroc', 'risk90'))}
    return result


def extract_prefix_and_final(model, pixels, ids, targets, groups, output, device, batch_size=64):
    """Cache pooled layer3 and the unchanged SURE final logits in one pass."""
    from .round15_training import predict
    pooled, final = [], []
    with torch.inference_mode():
        for begin in range(0, len(pixels), batch_size):
            images = normalize_cifar(torch.from_numpy(
                np.ascontiguousarray(pixels[begin:begin + batch_size].transpose(0, 3, 1, 2))
            )).to(device)
            hidden = model.maxpool(model.relu(model.bn1(model.conv1(images))))
            hidden = model.layer3(model.layer2(model.layer1(hidden)))
            features = model.avgpool(hidden).flatten(1)
            logits = model.fc(model.avgpool(model.layer4(hidden)).flatten(1))
            pooled.append(features.cpu().numpy())
            final.append(logits.cpu().numpy())
    pooled, final = np.concatenate(pooled), np.concatenate(final)
    if (pooled.shape != (len(ids), 256) or final.shape != (len(ids), 10)
            or not np.isfinite(pooled).all() or not np.isfinite(final).all()):
        raise ValueError('Prefix cache has invalid shapes or values.')
    smoke = {}
    if len(pixels) >= 8:
        rows = min(64, len(pixels))
        direct = predict(model, np.ascontiguousarray(pixels[:rows].transpose(0, 3, 1, 2)),
                         batch_size=rows, pooled=True)[0]
        np.testing.assert_allclose(final[:rows], direct, atol=1e-6, rtol=0)
        smoke['replay_rows'] = rows
        smoke['max_abs_final_logit_delta'] = float(np.max(np.abs(final[:rows] - direct)))
    np.savez(output, ids=ids, targets=targets, groups=groups, exit_features=pooled, final_logits=final)
    return {'views': len(ids), 'smoke_max_abs_final_logit_delta': smoke,
            'output': output.name}


def full_forward(model, pixels, batch_size):
    outputs = []
    with torch.inference_mode():
        for begin in range(0, len(pixels), batch_size):
            images = normalize_cifar(torch.from_numpy(
                np.ascontiguousarray(pixels[begin:begin + batch_size].transpose(0, 3, 1, 2)))).to(next(model.parameters()).device)
            outputs.append(model(images).cpu().numpy())
    return np.concatenate(outputs)


def route_forward(model, head, pixels, threshold, gate=None, batch_size=64):
    """Conditionally run only survivors through layer4 and return CPU arrays in order."""
    device = next(model.parameters()).device
    head = head.to(device)
    prediction, confidence, early_all = [], [], []
    suffix_rows = 0
    with torch.inference_mode():
        for begin in range(0, len(pixels), batch_size):
            images = normalize_cifar(torch.from_numpy(
                np.ascontiguousarray(pixels[begin:begin + batch_size].transpose(0, 3, 1, 2)))).to(device)
            hidden = model.maxpool(model.relu(model.bn1(model.conv1(images))))
            hidden = model.layer3(model.layer2(model.layer1(hidden)))
            features = model.avgpool(hidden).flatten(1)
            exit_logits = head(features)
            exit_probabilities = softmax(exit_logits.cpu().numpy().astype(np.float64), axis=1)
            score = exit_probabilities.max(1) if gate is None else 1 - gate_probabilities(
                gate['parameters'], exit_logits.cpu().numpy(), gate['method'])
            early = torch.from_numpy(score >= threshold).to(device)
            survivors = torch.nonzero(~early, as_tuple=False).flatten()
            suffix_rows += int(survivors.numel())
            final_logits = torch.empty_like(exit_logits)
            final_logits[early] = exit_logits[early]
            if survivors.numel():
                final_logits[survivors] = model.fc(model.avgpool(model.layer4(hidden[survivors])).flatten(1))
            probabilities = softmax(final_logits.cpu().numpy().astype(np.float64), axis=1)
            prediction.append(probabilities.argmax(1))
            confidence.append(probabilities.max(1))
            early_all.append(early.cpu().numpy())
    return (np.concatenate(prediction), np.concatenate(confidence),
            np.concatenate(early_all), suffix_rows)


def warm_and_time(function, pixels, batch_size, device=None, warmup_batches=50, repeats=5):
    """Time complete CPU-input-to-CPU-output passes after synchronized warmup."""
    import time
    batches = (len(pixels) + batch_size - 1) // batch_size
    for index in range(warmup_batches):
        begin = (index % batches) * batch_size
        function(pixels[begin:min(len(pixels), begin + batch_size)])
        if device is not None and device.type == 'cuda':
            torch.cuda.synchronize(device)
    latencies, exit_rows = [], 0
    for _ in range(repeats):
        for begin in range(0, len(pixels), batch_size):
            chunk = pixels[begin:min(len(pixels), begin + batch_size)]
            if device is not None and device.type == 'cuda':
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            result = function(chunk)
            if device is not None and device.type == 'cuda':
                torch.cuda.synchronize(device)
            latencies.append(time.perf_counter() - started)
            if len(result) == 4:
                exit_rows += int(result[2].sum())
    return {'batch_size': batch_size, 'batches_per_repeat': batches, 'repeats': repeats,
            'mean_ms': float(np.mean(latencies) * 1000), 'p95_ms': float(np.percentile(latencies, 95) * 1000),
            'throughput_images_per_second': float(len(pixels) * repeats / np.sum(latencies)),
            'early_rows': int(exit_rows), 'early_rate': float(exit_rows / (len(pixels) * repeats))}


def timing_suite(model, exit_paths, gates, thresholds, views):
    """Time full SURE and four early policies over the same concatenated views."""
    heads = {method: load_exit(path) for method, path in zip(('B', 'C'), exit_paths)}
    policies = {
        'A': lambda pixels: full_forward(model, pixels, len(pixels)),
        'B': lambda pixels: route_forward(model, heads['B'], pixels, thresholds['B']),
        'C': lambda pixels: route_forward(model, heads['C'], pixels, thresholds['C']),
        'D': lambda pixels: route_forward(model, heads['B'], pixels, thresholds['D'],
                                          {'method': 'D', 'parameters': gates}),
        'E': lambda pixels: route_forward(model, heads['C'], pixels, thresholds['E'],
                                          {'method': 'E', 'parameters': gates}),
    }
    result = {}
    device = next(model.parameters()).device
    for method, function in policies.items():
        result[method] = {name: warm_and_time(function, views, batch_size, device)
                          for name, batch_size in (('batch1', 1), ('batch128', 128))}
    return result
