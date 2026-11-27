"""Answer-specific SURE/ordinary/ensemble historical risk comparison."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
import torch

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_json
from .final_data import CORRUPTIONS, SEVERITIES, corruption_slice, validate_labels, verify_corruption_files
from .round14_data import array_digest, read_json
from .round14_pipeline import load_records, paired_images, source_rows
from .round14_reliability import score_records, METHODS as OLD_METHODS
from .round14_execution import gpu_settings, inference_precision
from .round15_data import verify_partition
from .round15_training import predict
from .round16_execution import (ROOT, DOCS, SOURCES, TRAINING, FITTING, EVALUATION,
                                PREPARATION, OLD_SELECTION, bindings, start, complete, completed,
                                save_npz, load_npz, WakeGuard)
from .sure_training import build_sure, RECIPE


METHODS = ('MSP', 'C25-A', 'Deep Ensemble', 'SURE')
VIEWS = ('clean', 'augmented')
HISTORICAL = ('cifar-clean', 'cinic-valid', 'stl')
CORRUPTION_DOMAINS = tuple(f'{c}-{s}' for c in CORRUPTIONS for s in SEVERITIES)


def image_batches(pixels, ids, view, single_view):
    for begin in range(0, len(ids), 1024):
        rows = slice(begin, begin + 1024)
        if view == 'clean' or single_view:
            yield np.ascontiguousarray(pixels[rows].transpose(0, 3, 1, 2), dtype=np.float32) / 255
        else:
            yield paired_images(pixels[rows], ids[rows])[1]


def score_images(model, pixels, ids, single_view):
    """Stream predictions and hash the same C-order array as the original cache."""
    digest = hashlib.sha256()
    digest.update(b'float32')
    digest.update(json.dumps((2, len(ids), 3, 32, 32)).encode())
    logits = []
    for view in VIEWS:
        batches = []
        for images in image_batches(pixels, ids, view, single_view):
            digest.update(memoryview(images).cast('B'))
            if not single_view or view == 'clean':
                batches.append(predict(model, torch.from_numpy(images))[0])
        logits.append(np.concatenate(batches) if batches else logits[0])
    return np.stack(logits), digest.hexdigest()


def answer_metrics(ids, targets, probability, scores):
    probability, scores = np.asarray(probability, np.float64), np.asarray(scores, np.float64)
    targets, ids = np.asarray(targets), np.asarray(ids)
    n = len(ids)
    if (probability.shape != (2, n, 10) or scores.shape != (2, n) or targets.shape != (n,)
            or not np.isfinite(probability).all() or not np.isfinite(scores).all()
            or len(np.unique(ids)) != n or not np.allclose(probability.sum(-1), 1, rtol=0, atol=1e-12)):
        raise ValueError('Require unique aligned originals, two finite ten-class predictions and error scores.')
    predictions = probability.argmax(-1)
    errors = predictions != targets[None, :]
    masks, curves, result = np.zeros((2, 3, n), bool), np.empty((2, n)), {}
    keys = tie_keys(ids)
    for v, view in enumerate(VIEWS):
        order = np.lexsort((keys, scores[v]))
        risk = errors[v, order].cumsum(dtype=np.int64) / np.arange(1, n + 1)
        curves[v] = risk
        row = {'samples': n, 'accuracy': float((~errors[v]).mean()), 'total_errors': int(errors[v].sum()),
               'aurc': float(risk.mean()), 'error_auroc': float(roc_auc_score(errors[v], scores[v])) if len(np.unique(errors[v])) == 2 else None,
               'nll': float(-np.log(np.clip(probability[v, np.arange(n), targets], 1e-15, 1)).mean()),
               'class_brier': float(np.square(probability[v] - np.eye(10)[targets]).sum(1).mean()),
               'tie_policy': 'round10-v1 ID SHA256; labels never break ties'}
        for j, coverage in enumerate((.8, .9, .95)):
            keep = int(np.ceil(coverage * n))
            mask = masks[v, j]
            mask[order[:keep]] = True
            suffix = int(round(100 * coverage))
            row[f'risk_at_{suffix}'] = int(errors[v, mask].sum()) / keep
            row[f'accepted_at_{suffix}'] = keep
            row[f'accepted_errors_at_{suffix}'] = int(errors[v, mask].sum())
            row[f'coverage_at_{suffix}'] = keep / n
        confidence = probability[v].max(1)
        high = confidence >= .99
        high_errors = high & errors[v]
        row['high_confidence'] = {'definition': 'own classification MSP >= 0.99',
            'predictions': int(high.sum()), 'errors': int(high_errors.sum()),
            'error_rate_all_samples': int(high_errors.sum()) / n,
            'risk_among_high_confidence': int(high_errors.sum()) / int(high.sum()) if high.any() else None,
            'accepted_errors_at_90': int((high_errors & masks[v, 1]).sum()),
            'rejected_errors_at_90': int((high_errors & ~masks[v, 1]).sum())}
        result[view] = row
    result['M'] = .5 * (result['clean']['risk_at_90'] + result['augmented']['risk_at_90'])
    return result, {'predictions': predictions, 'errors': errors, 'ranked_accepted': masks,
                    'risk_curves': curves, 'class_probabilities': probability, 'scores': scores}


def development_gate(points):
    if len(points) != 2:
        raise ValueError('Expansion uses exactly the two seed-matched development repetitions.')
    difference = [p['SURE']['M'] - p['MSP']['M'] for p in points]
    accuracy = [p['SURE']['clean']['accuracy'] - p['MSP']['clean']['accuracy'] for p in points]
    if not np.isfinite(difference + accuracy).all():
        raise ValueError('Gate requires measured finite answer-specific metrics.')
    delta_m, delta_accuracy = float(np.mean(difference)), float(np.mean(accuracy))
    return {'seeds': [142, 242], 'M_delta_per_seed': difference, 'clean_accuracy_delta_per_seed': accuracy,
            'mean_M_delta': delta_m, 'mean_clean_accuracy_delta': delta_accuracy,
            'M_threshold': -.002, 'clean_accuracy_threshold': -.001,
            'risk_pass': delta_m <= -.002, 'accuracy_pass': delta_accuracy >= -.001,
            'expand': bool(delta_m <= -.002 and delta_accuracy >= -.001),
            'engineering_gate_only': True, 'statistical_significance_claimed': False,
            'next_if_failed': 'FMFP; no further SURE parameter search in this round'}


def development_rows():
    completed(PREPARATION)
    pixels, ids, targets, groups = source_rows(SOURCES, 'cinic-train')
    partition = read_json(PREPARATION / 'partition-manifest.json')
    verify_partition(ids, groups, partition['development'])
    with np.load(PREPARATION / 'development-indices.npz', allow_pickle=False) as z:
        indices = z['selection']
    if len(indices) != 33710 or not np.array_equal(ids[indices], partition['development']['selection']):
        raise ValueError('Historical CINIC selection IDs differ from the fixed whole-group partition.')
    return pixels[indices], ids[indices], targets[indices], groups[indices]


def old_records(domain, group):
    if domain == 'selection':
        return load_records(OLD_SELECTION / f'group-{group}/original-records.npz')
    return load_records(EVALUATION / domain / f'group-{group}/records.npz')


def old_answers(domain, group):
    records = old_records(domain, group)
    directory = FITTING / f'group-{group}'
    # Read frozen LR parameters and actual selected-auxiliary forward records.
    summary = read_json(directory / 'summary.json')
    for name, expected in summary['checkpoints_sha256'].items():
        seed = 100 * group + 42 + ('main', 'aux-A', 'aux-B').index(name)
        if digest(TRAINING / f'group-{group}/{name}-{seed}/best.pt') != expected:
            raise ValueError('Historical comparator checkpoint binding changed.')
    manifest = read_json(directory / 'manifest.json')
    bundles = {}
    for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B'):
        path = directory / f'{name}.joblib'
        if digest(path) != manifest[path.name]:
            raise ValueError('Historical frozen LR file changed.')
        bundles[name] = joblib.load(path)
    calibration = read_json(directory / 'calibration.json')
    scored = score_records(records, bundles, calibration['call_threshold'])
    answers = {}
    for name in METHODS[:3]:
        m = OLD_METHODS.index(name)
        probability = scored['class_probabilities'][1 if name == 'Deep Ensemble' else 0]
        answers[name] = {'class_probabilities': probability, 'scores': scored['scores'][m]}
        np.testing.assert_array_equal(scored['errors'][m], probability.argmax(-1) != records['targets'][None])
        if domain == 'selection':
            label = 'Current' if name == 'C25-A' else name
            cached, _ = load_npz(OLD_SELECTION / f'group-{group}/{label}-decisions.npz')
            np.testing.assert_array_equal(cached['predictions'], probability.argmax(-1))
            np.testing.assert_allclose(cached['scores'], scored['scores'][m], rtol=0, atol=1e-12)
        else:
            with np.load(EVALUATION / domain / f'group-{group}/scores.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['predictions'][m], probability.argmax(-1))
                np.testing.assert_array_equal(z['scores'][m], scored['scores'][m])
    return records, answers


def evaluation_sources():
    return [ROOT / 'src/round16_evaluation.py', ROOT / 'src/round16_execution.py',
            ROOT / 'src/sure_training.py', ROOT / 'src/round14_pipeline.py', ROOT / 'src/round14_reliability.py',
            ROOT / 'src/round15_training.py', ROOT / 'src/round15_execution.py',
            ROOT / 'src/augmentation.py', ROOT / 'src/cross_layer_reliability.py', DOCS / 'plan.md']


def evaluate(domain, group, training, output, baseline_only=False):
    records, answers = old_answers(domain, group)
    ids, targets, groups = [records[k] for k in ('ids', 'targets', 'groups')]
    metadata = records['metadata']
    del records
    single_view = domain in CORRUPTION_DOMAINS
    config = {'kind': 'round16-historical-baseline-audit-v1' if baseline_only else 'round16-answer-evaluation-v1',
              'domain': domain, 'group': group, 'seed': 100 * group + 42,
              'ids_sha256': array_digest(ids), 'targets_sha256': array_digest(targets),
              'groups_sha256': array_digest(groups), 'samples': len(ids),
              'old_records_sha256': digest(OLD_SELECTION / f'group-{group}/original-records.npz' if domain == 'selection'
                                           else EVALUATION / domain / f'group-{group}/records.npz'),
              'source_sha256': bindings(evaluation_sources()), 'historical_data_only': True,
              'inference_precision': inference_precision(),
              'methods': list(METHODS[:3] if baseline_only else METHODS), 'rank_coverages': [.8, .9, .95]}
    model_summary = None
    if not baseline_only:
        gpu_settings()
        train_dir = Path(training) / f'seed-{100 * group + 42}'
        model_summary = completed(train_dir)
        if (model_summary['kind'] != 'round16-sure-trained-v1' or model_summary['epochs'] != 200
                or model_summary['recipe'] != RECIPE or model_summary['seed'] != 100 * group + 42):
            raise ValueError('Evaluation requires the completed fixed-recipe SURE model for this seed.')
        config['sure_checkpoint_sha256'] = digest(train_dir / 'best.pt')
        if model_summary['checkpoint_sha256'] != config['sure_checkpoint_sha256']:
            raise ValueError('SURE selected checkpoint changed after training.')
    if (Path(output) / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    if not baseline_only:
        pixels, actual_ids, actual_targets, actual_groups = development_rows() if domain == 'selection' else domain_rows(domain)
        for a, b in zip((ids, targets, groups), (actual_ids, actual_targets, actual_groups)):
            np.testing.assert_array_equal(a, b)
        checkpoint = torch.load(train_dir / 'best.pt', map_location='cpu', weights_only=True)
        model = build_sure().to('cuda')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.eval().requires_grad_(False)
        before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        with WakeGuard():
            logits, images_sha256 = score_images(model, pixels, ids, single_view)
        if images_sha256 != metadata['images_sha256']:
            raise ValueError('Actual clean/paired inputs differ from the historical comparator cache.')
        for name, value in model.state_dict().items():
            if not torch.equal(before[name], value.cpu()):
                raise RuntimeError('SURE prediction modified frozen weights or BN statistics.')
        probability = softmax(logits.astype(np.float64), axis=-1)
        answers['SURE'] = {'class_probabilities': probability, 'scores': 1 - probability.max(-1)}
        save_npz(Path(output) / 'sure-logits.npz', {'ids': ids, 'targets': targets, 'groups': groups, 'logits': logits},
                 {'seed': config['seed'], 'checkpoint_sha256': config['sure_checkpoint_sha256'],
                  'images_sha256': images_sha256, 'final_answer': 'SURE own argmax'})
        trajectory.add('sure_predicted', samples=len(ids), model_state_unchanged=True)
    metrics = {}
    for method, answer in answers.items():
        result, arrays = answer_metrics(ids, targets, answer['class_probabilities'], answer['scores'])
        metrics[method] = result
        save_npz(Path(output) / f'{method}-decisions.npz', {'ids': ids, 'targets': targets, 'groups': groups, **arrays},
                 {'method': method, 'domain': domain, 'seed': config['seed'], 'actual_output_labels': True})
    write_json(Path(output) / 'metrics.json', metrics)
    summary = {'kind': config['kind'], 'domain': domain, 'group': group, 'seed': config['seed'],
               'samples': len(ids), 'methods': list(answers), 'metrics': metrics,
               'historical_data_only': True, 'final_answer_errors_recomputed': True,
               'official_corruption_single_view': single_view,
               'sure_training': model_summary}
    return complete(Path(output), summary, trajectory)


def domain_rows(domain):
    if domain in HISTORICAL:
        return source_rows(SOURCES, domain)
    corruption, severity = domain.rsplit('-', 1)
    if corruption not in CORRUPTIONS or int(severity) not in SEVERITIES:
        raise ValueError('Unknown predeclared historical corruption condition.')
    corruption_dir = ROOT / 'data/cifar10-c'
    # Historical source bindings provide the original label array and file digest.
    _, ids, targets, groups = source_rows(SOURCES, 'cifar-clean')
    pre_sliced, _, _ = verify_corruption_files(corruption_dir)
    validate_labels(np.load(corruption_dir / 'labels.npy', allow_pickle=False), targets)
    filename = f'{domain}.npy' if pre_sliced else f'{corruption}.npy'
    pixels = corruption_slice(np.load(corruption_dir / filename, mmap_mode='r', allow_pickle=False), int(severity), pre_sliced)
    return pixels, ids, targets, groups


def baseline_comparison(output):
    config = {'kind': 'round16-existing-baseline-reference-v1', 'source_sha256': bindings(evaluation_sources()),
              'domains': ['selection', *HISTORICAL], 'groups': [1, 2, 3, 4, 5],
              'historical_data_only': True, 'new_training': False}
    if (Path(output) / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    results = {}
    for domain in config['domains']:
        groups = [1, 2] if domain == 'selection' else list(range(1, 6))
        results[domain] = []
        for group in groups:
            result = evaluate(domain, group, None, Path(output) / domain / f'group-{group}', baseline_only=True)
            results[domain].append(result['metrics'])
            print(json.dumps({'baseline_domain': domain, 'group': group, 'M': {m: p['M'] for m, p in result['metrics'].items()}}), flush=True)
    write_json(Path(output) / 'reference.json', results)
    return complete(Path(output), {'kind': config['kind'], 'results': results,
                    'old_logits_answers_recomputed': True, 'historical_data_only': True}, trajectory)
