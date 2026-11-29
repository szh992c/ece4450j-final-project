"""Answer-specific two-view evaluation and fixed gates for the round17 matrix."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from .augmentation import apply_augmentation, make_augmentation_plan
from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round14_data import array_digest, read_json
from .round14_execution import gpu_settings, inference_precision
from .round15_training import predict
from .round16_evaluation import (VIEWS, CORRUPTION_DOMAINS, answer_metrics, development_rows,
                                 domain_rows, old_answers, score_images)
from .round17_execution import (ROOT, DOCS, SOURCES, OLD_SURE_TRAINING, OLD_SURE_EVALUATION,
                                bindings, bounded, start, complete, completed, save_npz, load_npz, WakeGuard)
from .round17_training import VALIDATION_VIEW_SEED, training_data
from .sure_training import build_sure, RECIPE
from .sure_extensions import VARIANTS, phase_recipe


def enriched_metrics(ids, targets, probability, scores):
    metrics, arrays = answer_metrics(ids, targets, probability, scores)
    n = len(ids)
    for view in VIEWS:
        errors = metrics[view]['total_errors']
        correct = n - errors
        oracle = np.arange(1, errors + 1, dtype=np.float64) / np.arange(correct + 1, n + 1)
        oracle_aurc = float(oracle.sum() / n)
        metrics[view]['oracle_aurc'] = oracle_aurc
        metrics[view]['excess_aurc'] = metrics[view]['aurc'] - oracle_aurc
    return metrics, arrays


def evaluation_sources():
    return [ROOT / name for name in ('src/round17_evaluation.py', 'src/round17_execution.py',
                                     'src/round17_training.py', 'src/sure_extensions.py',
                                     'src/round16_evaluation.py', 'src/round14_execution.py',
                                     'src/round14_pipeline.py', 'src/round15_training.py',
                                     'src/sure_training.py', 'src/augmentation.py',
                                     'src/cross_layer_reliability.py', 'scripts/evaluate_sure_round17.py',
                                     'docs/experiments/round17/plan.md')]


def validation_images(pixels, ids):
    clean = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32) / 255.
    augmented = np.stack([apply_augmentation(image, make_augmentation_plan(int(original_id), VALIDATION_VIEW_SEED)).numpy()
                          for image, original_id in zip(pixels, ids)])
    return np.stack((clean, augmented))


def model_from_training(directory, phase, variant, seed):
    summary = completed(directory)
    config = read_json(Path(directory) / 'config.json')
    if (summary['phase'] != phase or summary['variant'] != variant or summary['seed'] != seed
            or summary['recipe'] != phase_recipe(phase) or config['extension'] != VARIANTS[variant]
            or digest(Path(directory) / 'best.pt') != summary['checkpoint_sha256']):
        raise ValueError('Evaluation requires the completed, declared round17 training and selected checkpoint.')
    checkpoint = torch.load(Path(directory) / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['config'] != config or checkpoint['epoch'] != summary['selected_epoch']:
        raise ValueError('Checkpoint and completed training metadata disagree.')
    model = build_sure().to('cuda')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval().requires_grad_(False), summary


def predict_frozen(model, images):
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    logits = np.stack([predict(model, view)[0] for view in images])
    for name, value in model.state_dict().items():
        if not torch.equal(before[name], value.cpu()):
            raise RuntimeError('Prediction modified frozen model weights or BatchNorm statistics.')
    return logits


def evaluate_pilot(training, output):
    training, output = Path(training), bounded(output)
    train_config = read_json(training / 'config.json')
    if train_config['phase'] != 'pilot':
        raise ValueError('Pilot evaluation requires a completed pilot checkpoint.')
    gpu_settings()
    model, model_summary = model_from_training(training, 'pilot', train_config['variant'], train_config['seed'])
    data, targets, groups, _, ids = training_data('pilot', train_config['train_samples'])
    config = {'kind': 'round17-pilot-evaluation-v1', 'domain': 'validation',
              'seed': train_config['seed'], 'variant': train_config['variant'],
              'training_summary_sha256': digest(training / 'summary.json'),
              'checkpoint_sha256': model_summary['checkpoint_sha256'],
              'samples': len(ids), 'ids_sha256': array_digest(ids), 'targets_sha256': array_digest(targets[ids]),
              'groups_sha256': array_digest(groups[ids]), 'view_seed': VALIDATION_VIEW_SEED,
              'inference_precision': inference_precision(), 'source_sha256': bindings(evaluation_sources()),
              'training_directory': training.relative_to(ROOT).as_posix()}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    with WakeGuard():
        images = validation_images(data.data[ids], ids)
        logits = predict_frozen(model, images)
    probability = softmax(logits.astype(np.float64), axis=-1)
    metrics, decisions = enriched_metrics(ids, targets[ids], probability, 1 - probability.max(-1))
    save_npz(output / 'logits.npz', {'ids': ids, 'targets': targets[ids], 'groups': groups[ids], 'logits': logits},
             {'images_sha256': array_digest(images), 'checkpoint_sha256': model_summary['checkpoint_sha256'],
              'view_seed': VALIDATION_VIEW_SEED, 'final_answer': 'own argmax'})
    save_npz(output / 'decisions.npz', {'ids': ids, 'targets': targets[ids], 'groups': groups[ids], **decisions},
             {'variant': train_config['variant'], 'own_answer_errors': True})
    write_json(output / 'metrics.json', metrics)
    trajectory.add('predicted', prediction_events=2 * len(ids), frozen_bn_verified=True)
    return complete(output, {'kind': config['kind'], 'domain': 'validation', 'seed': train_config['seed'],
                             'variant': train_config['variant'], 'samples': len(ids), 'metrics': metrics,
                             'training': model_summary, 'paired_view_seed': VALIDATION_VIEW_SEED,
                             'own_answer_errors_recomputed': True}, trajectory)


def gate(points, phase):
    if len(points) != 2 or phase not in ('pilot', 'full'):
        raise ValueError('A round17 gate requires exactly two seed-matched repetitions.')
    reference = 'sure' if phase == 'pilot' else 'SURE'
    delta = [point['combined']['M'] - point[reference]['M'] for point in points]
    accuracy = [point['combined']['clean']['accuracy'] - point[reference]['clean']['accuracy'] for point in points]
    incremental = [point['combined']['M'] - point['ce']['M'] for point in points]
    if not np.isfinite(delta + accuracy + incremental).all():
        raise ValueError('Gate inputs must be measured, finite, answer-specific metrics.')
    m, a, increment = map(float, (np.mean(delta), np.mean(accuracy), np.mean(incremental)))
    accuracy_threshold = -.003 if phase == 'pilot' else -.001
    risk_pass, accuracy_pass, increment_pass = m <= -.002, a >= accuracy_threshold, increment <= -.001
    return {'phase': phase, 'seeds': [142, 242], 'reference': reference,
            'M_delta_per_seed': delta, 'clean_accuracy_delta_per_seed': accuracy,
            'ranking_increment_M_delta_per_seed': incremental,
            'mean_M_delta': m, 'mean_clean_accuracy_delta': a, 'mean_ranking_increment_M_delta': increment,
            'M_threshold': -.002, 'clean_accuracy_threshold': accuracy_threshold,
            'ranking_increment_threshold': -.001, 'risk_pass': bool(risk_pass),
            'accuracy_pass': bool(accuracy_pass), 'ranking_increment_pass': bool(increment_pass),
            'overall_pass': bool(risk_pass and accuracy_pass),
            'proceed': bool(risk_pass and accuracy_pass and increment_pass),
            'engineering_gate_only': True, 'statistical_significance_claimed': False}


def historical_answers(domain, seed):
    group = (seed - 42) // 100
    records, answers = old_answers(domain, group)
    old = OLD_SURE_EVALUATION / domain / f'group-{group}'
    old_summary = completed(old)
    model_summary = completed(OLD_SURE_TRAINING / f'seed-{seed}')
    if (model_summary['seed'] != seed or model_summary['recipe'] != RECIPE or model_summary['epochs'] != 200
            or old_summary['sure_training']['checkpoint_sha256'] != model_summary['checkpoint_sha256']
            or model_summary['checkpoint_sha256'] != digest(OLD_SURE_TRAINING / f'seed-{seed}/best.pt')):
        raise ValueError('Historical SURE recipe, seed or checkpoint provenance changed.')
    saved, metadata = load_npz(old / 'sure-logits.npz')
    for name in ('ids', 'targets', 'groups'):
        np.testing.assert_array_equal(saved[name], records[name])
    if metadata['checkpoint_sha256'] != model_summary['checkpoint_sha256']:
        raise ValueError('Original SURE logits no longer bind the seed-matched selected weight.')
    probability = softmax(saved['logits'].astype(np.float64), axis=-1)
    answers['SURE'] = {'class_probabilities': probability, 'scores': 1 - probability.max(-1)}
    return records, answers


def evaluate_history(domain, seed, training, output):
    output, training = bounded(output), Path(training)
    if domain not in ('selection', 'cifar-clean', 'cinic-valid', 'stl', *CORRUPTION_DOMAINS):
        raise ValueError('Historical domain is outside the fixed round17 evaluation list.')
    records, answers = historical_answers(domain, seed)
    ids, targets, groups = [records[name] for name in ('ids', 'targets', 'groups')]
    images_sha256 = records['metadata']['images_sha256']
    del records
    train_dirs = {variant: training / variant / f'seed-{seed}' for variant in ('ce', 'combined')}
    config = {'kind': 'round17-historical-evaluation-v1', 'domain': domain, 'seed': seed,
              'samples': len(ids), 'ids_sha256': array_digest(ids), 'targets_sha256': array_digest(targets),
              'groups_sha256': array_digest(groups), 'images_sha256': images_sha256,
              'new_training_summaries': {variant: digest(directory / 'summary.json') for variant, directory in train_dirs.items()},
              'source_sha256': bindings(evaluation_sources()), 'inference_precision': inference_precision(),
              'historical_data_only': True, 'official_corruption_single_view': domain in CORRUPTION_DOMAINS}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    pixels, actual_ids, actual_targets, actual_groups = development_rows() if domain == 'selection' else domain_rows(domain)
    for expected, actual in zip((ids, targets, groups), (actual_ids, actual_targets, actual_groups)):
        np.testing.assert_array_equal(expected, actual)
    gpu_settings()
    for variant, directory in train_dirs.items():
        model, summary = model_from_training(directory, 'full', variant, seed)
        before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        with WakeGuard():
            logits, actual_hash = score_images(model, pixels, ids, domain in CORRUPTION_DOMAINS)
        if actual_hash != images_sha256:
            raise ValueError('Candidate inputs differ from the historical clean/paired comparator pixels.')
        if any(not torch.equal(value.cpu(), before[name]) for name, value in model.state_dict().items()):
            raise RuntimeError('Historical candidate inference changed model or BN state.')
        probability = softmax(logits.astype(np.float64), axis=-1)
        answers[variant] = {'class_probabilities': probability, 'scores': 1 - probability.max(-1)}
        save_npz(output / f'{variant}-logits.npz', {'ids': ids, 'targets': targets, 'groups': groups, 'logits': logits},
                 {'checkpoint_sha256': summary['checkpoint_sha256'], 'images_sha256': actual_hash, 'own_final_answers': True})
        trajectory.add('candidate_predicted', variant=variant, samples=len(ids), model_state_unchanged=True)
        del model
    metrics = {}
    for name, answer in answers.items():
        metrics[name], arrays = enriched_metrics(ids, targets, answer['class_probabilities'], answer['scores'])
        save_npz(output / f'{name}-decisions.npz', {'ids': ids, 'targets': targets, 'groups': groups, **arrays},
                 {'method': name, 'domain': domain, 'seed': seed, 'own_final_answers': True})
    write_json(output / 'metrics.json', metrics)
    return complete(output, {'kind': config['kind'], 'domain': domain, 'seed': seed, 'samples': len(ids),
                             'metrics': metrics, 'methods': list(answers), 'historical_data_only': True,
                             'official_corruption_single_view': domain in CORRUPTION_DOMAINS,
                             'own_answer_errors_recomputed': True}, trajectory)
