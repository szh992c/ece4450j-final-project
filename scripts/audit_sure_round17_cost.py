"""Replay every timed request at its actual batch shape and audit pool decisions."""

import argparse
import ast
import csv
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from scripts.audit_sure_round17 import independent_metrics
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import gpu_settings, inference_precision
from src.round15_timing import choose_pool
from src.round15_training import predict
from src.round17_evaluation import model_from_training, validation_images
from src.round17_execution import ROOT, DOCS, bindings, bounded, start, complete, completed, load_npz, save_npz, WakeGuard
from src.round17_training import training_data


def audit(run_root, phase, seed, output):
    run_root, output = bounded(run_root), bounded(output)
    cost_directory = run_root / phase / 'cost' / f'seed-{seed}'
    cost = completed(cost_directory)
    cost_config = read_json(cost_directory / 'config.json')
    variants = tuple(cost['costs'])
    training = run_root / phase / 'training'
    summaries = {variant: completed(training / variant / f'seed-{seed}') for variant in variants}
    evaluation_summaries = {variant: digest(run_root / 'pilot/evaluation' / variant / f'seed-{seed}/summary.json')
                            for variant in variants} if phase == 'pilot' else {}
    config = {'kind': 'round17-timed-request-replay-audit-v1', 'phase': phase, 'seed': seed,
              'cost_summary_sha256': digest(cost_directory / 'summary.json'),
              'evaluation_summaries': evaluation_summaries, 'precision': inference_precision(),
              'source_sha256': bindings([Path(__file__), ROOT / 'scripts/benchmark_sure_round17.py',
                                         ROOT / 'scripts/audit_sure_round17.py', ROOT / 'src/round17_evaluation.py',
                                         ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    if cost['seed'] != seed or cost['phase'] != phase or cost_config['precision'] != config['precision']:
        raise ValueError('Timing replay requires the declared seed, phase and float32 inference settings.')
    if cost_config['checkpoints'] != {variant: summary['checkpoint_sha256'] for variant, summary in summaries.items()}:
        raise ValueError('Timed checkpoint bindings differ from completed training.')
    with (cost_directory / 'requests.csv').open(encoding='utf-8', newline='') as handle:
        requests = list(csv.DictReader(handle))
    if len(requests) != cost['requests']:
        raise ValueError('Timed requests differ from the sealed request count.')
    pool, _ = load_npz(cost_directory / 'pool.npz')
    data, targets, groups, _, validation_ids = training_data(phase, next(iter(summaries.values()))['train_samples'])
    chosen = choose_pool(validation_ids, targets[validation_ids], groups[validation_ids], size=256)
    np.testing.assert_array_equal(pool['ids'], validation_ids[chosen])
    np.testing.assert_array_equal(pool['targets'], targets[pool['ids']])
    np.testing.assert_array_equal(pool['groups'], groups[pool['ids']])
    images = torch.from_numpy(validation_images(data.data[pool['ids']], pool['ids']))
    index_by_id = {int(original_id): index for index, original_id in enumerate(pool['ids'])}
    gpu_settings()
    models = {variant: model_from_training(training / variant / f'seed-{seed}', phase, variant, seed)[0]
              for variant in variants}
    states = {variant: {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
              for variant, model in models.items()}
    logits_by_request = []
    offsets = [0]
    actual = np.full((len(variants), cost_config['repetitions'], 2, 2, len(pool['ids']), 10), np.nan, np.float32)
    visits = np.zeros(actual.shape[:-1], np.uint8)
    reference = {}
    with WakeGuard(), torch.inference_mode():
        for variant in variants:
            for size in (1, 128):
                for _ in range(8):
                    batch = ((images[0, :size] - .5) / .5).to('cuda', dtype=torch.float32)
                    models[variant](batch)
            if phase == 'pilot':
                saved, _ = load_npz(run_root / 'pilot/evaluation' / variant / f'seed-{seed}/logits.npz')
                lookup = {int(original_id): index for index, original_id in enumerate(saved['ids'])}
                rows = np.array([lookup[int(original_id)] for original_id in pool['ids']])
                reference[variant] = saved['logits'][:, rows]
            else:
                reference[variant] = np.stack([predict(models[variant], view)[0] for view in images])
        for request in requests:
            variant = request['variant']
            rows = np.array([index_by_id[int(original_id)] for original_id in ast.literal_eval(request['ids'])])
            view = ('clean', 'augmented').index(request['view'])
            size_index = (1, 128).index(int(request['batch_size']))
            repetition = int(request['repetition'])
            if len(rows) != int(request['batch_size']) or len(np.unique(rows)) != len(rows):
                raise ValueError('Timed batch has a different size or repeats an original within one request.')
            batch = ((images[view, rows] - .5) / .5).to('cuda', dtype=torch.float32)
            logits = models[variant](batch).cpu().numpy()
            probability = softmax(logits.astype(np.float64), axis=1)
            np.testing.assert_array_equal(probability.argmax(1), np.asarray(ast.literal_eval(request['predictions'])))
            np.testing.assert_array_equal(1. - probability.max(1), np.asarray(ast.literal_eval(request['risk_scores'])))
            variant_index = variants.index(variant)
            actual[variant_index, repetition, size_index, view, rows] = logits
            visits[variant_index, repetition, size_index, view, rows] += 1
            logits_by_request.append(logits)
            offsets.append(offsets[-1] + len(rows))
    np.testing.assert_array_equal(visits, np.ones_like(visits))
    details, mask_checks, curve_checks = [], 0, 0
    maximum = 0.
    for variant_index, variant in enumerate(variants):
        expected, expected_arrays = independent_metrics(pool['ids'], pool['targets'], logits=reference[variant])
        for repetition in range(cost_config['repetitions']):
            for size_index, size in enumerate((1, 128)):
                point, arrays = independent_metrics(pool['ids'], pool['targets'],
                                                   logits=actual[variant_index, repetition, size_index])
                for name in ('predictions', 'errors', 'ranked_accepted', 'risk_curves'):
                    np.testing.assert_array_equal(arrays[name], expected_arrays[name])
                difference = float(np.abs(arrays['scores'] - expected_arrays['scores']).max())
                maximum = max(maximum, difference)
                mask_checks += 6
                curve_checks += 2
                details.append({'variant': variant, 'repetition': repetition, 'batch_size': size,
                                'maximum_reference_score_difference': difference,
                                'maximum_reference_logit_difference': float(np.abs(actual[variant_index, repetition, size_index]
                                                                                    - reference[variant]).max()),
                                'pool_M': point['M'], 'reference_pool_M': expected['M'],
                                'pool_answers_acceptance_and_error_curve_equal': True})
        for name, value in models[variant].state_dict().items():
            if not torch.equal(value.cpu(), states[variant][name]):
                raise ValueError('Timing replay modified selected model weights or BatchNorm statistics.')
    save_npz(output / 'request-logits.npz', {'logits': np.concatenate(logits_by_request),
                                          'request_offsets': np.asarray(offsets, np.int64)},
             {'request_csv_sha256': digest(cost_directory / 'requests.csv'),
              'request_order_matches_csv': True, 'scores_replayed_bitwise_equal': True})
    save_npz(output / 'pool-replays.npz', {'ids': pool['ids'], 'targets': pool['targets'],
                                        'logits': actual, 'reference_logits': np.stack([reference[name] for name in variants])},
             {'variants': list(variants), 'reference': 'official pilot batch 128 logits' if phase == 'pilot'
              else 'independently regenerated Validation pool batch 128 logits'})
    write_json(output / 'batch-comparisons.json', details)
    return complete(output, {'kind': config['kind'], 'pass': True, 'phase': phase, 'seed': seed,
                             'requests_replayed': len(requests), 'prediction_events_replayed': offsets[-1],
                             'timed_predictions_and_scores_bitwise_equal': True,
                             'maximum_reference_score_difference': maximum,
                             'pool_acceptance_masks_checked': mask_checks, 'pool_error_curves_checked': curve_checks,
                             'pool_answers_errors_acceptance_and_error_curves_equal': True,
                             'weights_and_bn_unchanged': True,
                             'reference_scope': '256 original Validation images and their paired views',
                             'cross_batch_score_difference_retained': True}, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=('pilot', 'full'), required=True)
    parser.add_argument('--seed', type=int, choices=(142, 242), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.phase, args.seed, args.output)
