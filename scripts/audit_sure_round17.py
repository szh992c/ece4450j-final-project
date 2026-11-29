"""Independent NumPy audit of round17 labels, logits, acceptance and recovery."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from scripts.audit_sure_round16 import raw_old
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json, verify_split
from src.round17_execution import ROOT, DOCS, SOURCES, OLD_SURE_EVALUATION, bindings, bounded, start, complete, completed, load_npz
from src.sure_extensions import VARIANTS, phase_recipe


def softmax_numpy(logits):
    shifted = np.asarray(logits, np.float64) - np.asarray(logits, np.float64).max(-1, keepdims=True)
    probability = np.exp(shifted)
    return probability / probability.sum(-1, keepdims=True)


def independent_metrics(ids, targets, logits=None, probability=None, scores=None):
    p = softmax_numpy(logits) if logits is not None else np.asarray(probability, np.float64)
    score = 1. - p.max(-1) if scores is None else np.asarray(scores, np.float64)
    predictions = p.argmax(-1)
    errors = predictions != np.asarray(targets)[None]
    keys = np.array([hashlib.sha256(f'round10-v1:{int(original_id)}'.encode()).hexdigest() for original_id in ids])
    n = len(ids)
    masks = np.zeros((2, 3, n), bool)
    curves = np.zeros((2, n), np.float64)
    metrics = {}
    for view_index, view in enumerate(('clean', 'augmented')):
        order = np.lexsort((keys, score[view_index]))
        curves[view_index] = np.cumsum(errors[view_index, order], dtype=np.int64) / np.arange(1, n + 1)
        error_count = int(errors[view_index].sum())
        correct_count = n - error_count
        oracle = sum(error_number / (correct_count + error_number) for error_number in range(1, error_count + 1)) / n
        row = {'samples': n, 'accuracy': (n - error_count) / n, 'total_errors': error_count,
               'aurc': float(curves[view_index].mean()), 'oracle_aurc': oracle,
               'excess_aurc': float(curves[view_index].mean()) - oracle}
        for coverage_index, coverage in enumerate((.8, .9, .95)):
            keep = math.ceil(coverage * n)
            masks[view_index, coverage_index, order[:keep]] = True
            count = int(errors[view_index, masks[view_index, coverage_index]].sum())
            suffix = round(coverage * 100)
            row.update({f'risk_at_{suffix}': count / keep, f'accepted_at_{suffix}': keep,
                        f'accepted_errors_at_{suffix}': count, f'coverage_at_{suffix}': keep / n})
        high = p[view_index].max(1) >= .99
        high_errors = high & errors[view_index]
        row['high_confidence'] = {'predictions': int(high.sum()), 'errors': int(high_errors.sum()),
                                 'error_rate_all_samples': int(high_errors.sum()) / n,
                                 'risk_among_high_confidence': int(high_errors.sum()) / int(high.sum()) if high.any() else None,
                                 'accepted_errors_at_90': int((high_errors & masks[view_index, 1]).sum()),
                                 'rejected_errors_at_90': int((high_errors & ~masks[view_index, 1]).sum())}
        metrics[view] = row
    metrics['M'] = (metrics['clean']['risk_at_90'] + metrics['augmented']['risk_at_90']) / 2.
    return metrics, {'predictions': predictions, 'errors': errors, 'ranked_accepted': masks,
                     'risk_curves': curves, 'class_probabilities': p, 'scores': score}


def assert_metrics(actual, expected):
    for view in ('clean', 'augmented'):
        for key, value in expected[view].items():
            if key == 'high_confidence':
                for field, number in value.items():
                    if number is None:
                        assert actual[view][key][field] is None
                    else:
                        np.testing.assert_allclose(actual[view][key][field], number, rtol=0., atol=2e-15)
            else:
                np.testing.assert_allclose(actual[view][key], value, rtol=0., atol=2e-15)
    assert actual['M'] == expected['M']


def audit_evaluation(directory, output):
    directory, output = Path(directory), bounded(output)
    summary = completed(directory)
    config = {'kind': 'round17-independent-evaluation-audit-v1',
              'evaluation_summary_sha256': digest(directory / 'summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'scripts/audit_sure_round16.py',
                                         ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    sources = {}
    if summary['domain'] == 'validation':
        arrays, _ = load_npz(directory / 'logits.npz')
        sources[summary['variant']] = (arrays, {'logits': arrays['logits']}, directory / 'decisions.npz', summary['metrics'])
    else:
        original, old_answers = raw_old(summary['domain'], (summary['seed'] - 42) // 100)
        for name, (probability, scores) in old_answers.items():
            sources[name] = (original, {'probability': probability, 'scores': scores},
                             directory / f'{name}-decisions.npz', summary['metrics'][name])
        old_directory = OLD_SURE_EVALUATION / summary['domain'] / f"group-{(summary['seed'] - 42) // 100}"
        completed(old_directory)
        old_arrays, _ = load_npz(old_directory / 'sure-logits.npz')
        sources['SURE'] = (old_arrays, {'logits': old_arrays['logits']}, directory / 'SURE-decisions.npz', summary['metrics']['SURE'])
        for name in ('ce', 'combined'):
            arrays, _ = load_npz(directory / f'{name}-logits.npz')
            sources[name] = (arrays, {'logits': arrays['logits']}, directory / f'{name}-decisions.npz', summary['metrics'][name])
    points, events = {}, 0
    source_targets = None
    if summary['domain'] == 'validation':
        with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as origin:
            source_targets = origin['targets']
    for name, (raw, arguments, decisions_path, expected) in sources.items():
        if source_targets is not None:
            np.testing.assert_array_equal(source_targets[raw['ids']], raw['targets'])
        point, recalculated = independent_metrics(raw['ids'], raw['targets'], **arguments)
        saved, _ = load_npz(decisions_path)
        for key in ('ids', 'targets', 'groups'):
            np.testing.assert_array_equal(saved[key], raw[key])
        for key, values in recalculated.items():
            if key in ('class_probabilities', 'scores'):
                np.testing.assert_allclose(saved[key], values, rtol=0., atol=2e-12)
            else:
                np.testing.assert_array_equal(saved[key], values)
        assert_metrics(expected, point)
        points[name] = point
        events += sum(point[view][f'accepted_at_{coverage}'] for view in ('clean', 'augmented') for coverage in (80, 90, 95))
    write_json(output / 'recomputed-metrics.json', points)
    return complete(output, {'kind': config['kind'], 'pass': True, 'domain': summary['domain'], 'seed': summary['seed'],
                             'points': points, 'accepted_events_recomputed': events,
                             'own_answers_errors_and_acceptance_verified': True}, trajectory)


def audit_training(directory, output):
    directory, output = Path(directory), bounded(output)
    summary = completed(directory)
    config = read_json(directory / 'config.json')
    audit_config = {'kind': 'round17-independent-training-audit-v1',
                    'training_summary_sha256': digest(directory / 'summary.json'),
                    'source_sha256': bindings([Path(__file__), ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, audit_config)
    trajectory = start(output, audit_config)
    ids, _ = load_npz(directory / 'training-ids.npz')
    split = read_json(SOURCES / 'split-manifest.json')
    partitions = verify_split(split)
    if not set(ids['train'].tolist()) <= set(partitions['train']) or not set(ids['validation'].tolist()) <= set(partitions['validation']):
        raise ValueError('Saved training IDs left the original retained group partitions.')
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as original:
        for prefix in ('train', 'validation'):
            np.testing.assert_array_equal(ids[f'{prefix}_targets'], original['targets'][ids[prefix]])
            np.testing.assert_array_equal(ids[f'{prefix}_groups'], original['groups'][ids[prefix]])
    if set(ids['train_groups'].tolist()) & set(ids['validation_groups'].tolist()):
        raise ValueError('Saved training and Validation near-duplicate groups overlap.')
    if config['recipe'] != phase_recipe(config['phase']) or config['extension'] != VARIANTS[config['variant']]:
        raise ValueError('Actual saved training recipe or extension differs from the fixed plan.')
    history = read_json(directory / 'history.json')
    recipe = config['recipe']
    batches = math.ceil(len(ids['train']) / recipe['batch_size'])
    if len(history) != recipe['epochs'] or [row['epoch'] for row in history] != list(range(1, recipe['epochs'] + 1)):
        raise ValueError('Training curve does not contain the complete declared epoch sequence.')
    selected = max(range(len(history)), key=lambda index: history[index]['validation']['accuracy']) + 1
    assert selected == summary['selected_epoch']
    assert summary['final_swa_n_averaged'] == recipe['epochs'] - recipe['swa_start']
    for row in history:
        training = row['train']
        assert training['samples'] == len(ids['train'])
        assert training['sam_steps'] == batches
        assert training['bn_forward_updates'] == batches * config['sam_bn_forwards_per_batch']
        assert training['max_correctness'] == row['epoch']
        assert training['auxiliary_active'] == (row['epoch'] > recipe['auxiliary_warmup_epochs'])
        assert sum(training['perturbation_counts'].values()) == len(ids['train'])
        expected_loss = (training['ce'] + recipe['mixup_weight'] * training['mixup'] + recipe['crl_weight'] * training['crl']
                         + config['extension']['augmented_ce'] * training['augmented_ce']
                         + recipe['pair_weight'] * training['pair'] + config['extension']['jsd'] * training['jsd'])
        np.testing.assert_allclose(training['loss'], expected_loss, rtol=2e-7, atol=2e-7)
        if row['epoch'] > recipe['swa_start']:
            assert row['swa_bn']['samples'] == len(ids['train'])
            assert row['swa_bn']['batches'] == batches
            assert row['swa_n_averaged'] == row['epoch'] - recipe['swa_start']
            assert row['validation_model'] == 'SWA'
        else:
            assert row['swa_bn'] is None and row['swa_n_averaged'] == 0
            assert row['validation_model'] == 'online'
    correctness, metadata = load_npz(directory / 'correctness-history.npz')
    np.testing.assert_array_equal(correctness['train_ids'], ids['train'])
    assert metadata['max_correctness'] == recipe['epochs']
    assert float(correctness['counts'].sum()) == sum(row['train']['correct_predictions'] for row in history)
    logits, _ = load_npz(directory / 'validation-logits.npz')
    np.testing.assert_array_equal(logits['ids'], ids['validation'])
    np.testing.assert_array_equal(logits['targets'], ids['validation_targets'])
    assert int((logits['logits'].argmax(1) == logits['targets']).sum()) == round(summary['validation']['accuracy'] * len(ids['validation']))
    np.testing.assert_allclose(summary['training_seconds'], sum(row['seconds'] for row in history), rtol=0., atol=1e-9)
    return complete(output, {'kind': audit_config['kind'], 'pass': True, 'seed': summary['seed'],
                             'variant': summary['variant'], 'phase': summary['phase'], 'epochs': recipe['epochs'],
                             'actual_labels_groups_loss_bn_swa_and_selection_verified': True}, trajectory)


def compare_saved(left, right, path='state'):
    if isinstance(left, torch.Tensor):
        if not torch.equal(left.cpu(), right.cpu()):
            raise ValueError(f'Continuous/resumed tensor differs at {path}.')
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f'Continuous/resumed keys differ at {path}.')
        for key in left:
            compare_saved(left[key], right[key], f'{path}.{key}')
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for index, (a, b) in enumerate(zip(left, right)):
            compare_saved(a, b, f'{path}[{index}]')
    elif left != right:
        raise ValueError(f'Continuous/resumed value differs at {path}.')


def audit_recovery(continuous, resumed, output):
    continuous, resumed, output = Path(continuous), Path(resumed), bounded(output)
    completed(continuous)
    completed(resumed)
    config = {'kind': 'round17-real-input-recovery-audit-v1',
              'continuous_summary_sha256': digest(continuous / 'summary.json'),
              'resumed_summary_sha256': digest(resumed / 'summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    a = torch.load(continuous / 'resume.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed / 'resume.pt', map_location='cpu', weights_only=False)
    for saved in (a, b):
        for row in saved['history']:
            for field in ('seconds', 'training_seconds', 'swa_bn_seconds', 'validation_seconds'):
                row.pop(field)
    compare_saved(a, b)
    for name in ('best.pt', 'last-online.pt', 'last-swa.pt'):
        compare_saved(torch.load(continuous / name, map_location='cpu', weights_only=False),
                      torch.load(resumed / name, map_location='cpu', weights_only=False), name)
    return complete(output, {'kind': config['kind'], 'pass': True,
                             'bitwise_model_sgd_swa_schedulers_history_and_all_rng_equal': True,
                             'timing_fields_excluded': True, 'epochs': a['epoch']}, trajectory)


def audit_statistics(directory, output):
    directory, output = Path(directory), bounded(output)
    summary = completed(directory)
    statistics_config = read_json(directory / 'config.json')
    config = {'kind': 'round17-independent-group-bootstrap-audit-v1',
              'statistics_summary_sha256': digest(directory / 'summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round17_execution.py', DOCS / 'plan.md'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    with np.load(directory / 'bootstrap/draws.npz', allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    counts = np.load(directory / 'bootstrap/group-counts.npy', mmap_mode='r', allow_pickle=False)
    group_sizes = np.bincount(arrays['group_inverse'], minlength=len(arrays['group_ids']))
    totals = counts @ group_sizes.astype(np.int64)
    np.testing.assert_array_equal(totals, arrays['sample_totals'])
    np.testing.assert_array_equal(np.ceil(.9 * totals).astype(np.int64), arrays['accepted_budgets'])
    for label in np.unique(arrays['group_labels']):
        group_rows = arrays['group_labels'] == label
        np.testing.assert_array_equal(counts[:, group_rows].sum(1), np.full(len(counts), int(group_rows.sum())))
    decisions = {}
    for name in statistics_config['evaluation_summaries']:
        evaluation = ROOT / name
        point = completed(evaluation)
        if summary['phase'] == 'pilot':
            decisions[point['seed'], point['variant']] = load_npz(evaluation / 'decisions.npz')[0]
        else:
            for method in summary['methods']:
                decisions[point['seed'], method] = load_npz(evaluation / f'{method}-decisions.npz')[0]
    views = 1 if summary['official_corruption_single_view'] else 2
    check_draws = np.unique(np.concatenate(([0, len(counts) - 1], np.random.default_rng(20261199).choice(len(counts), 16, replace=False))))
    keys = np.array([hashlib.sha256(f'round10-v1:{int(original_id)}'.encode()).hexdigest() for original_id in arrays['ids']])
    checked = 0
    for draw in check_draws:
        sample_counts = counts[draw, arrays['group_inverse']]
        keep = int(arrays['accepted_budgets'][draw])
        for method_index, method in enumerate(summary['methods']):
            for view in range(views):
                literal_risk, literal_accuracy = [], []
                for seed in (142, 242):
                    saved = decisions[seed, method]
                    for name in ('ids', 'targets', 'groups'):
                        np.testing.assert_array_equal(saved[name], arrays[name])
                    order = np.lexsort((keys, saved['scores'][view]))
                    copies = np.repeat(order, sample_counts[order])
                    literal_errors = saved['errors'][view, copies]
                    literal_risk.append(float(literal_errors[:keep].mean()))
                    literal_accuracy.append(float(1. - literal_errors.mean()))
                np.testing.assert_allclose(arrays['risk'][draw, method_index, view], np.mean(literal_risk), rtol=0., atol=2e-15)
                np.testing.assert_allclose(arrays['accuracy'][draw, method_index, view], np.mean(literal_accuracy), rtol=0., atol=2e-15)
                checked += 1
    if views == 2:
        np.testing.assert_array_equal(arrays['risk'][:, :, 2], arrays['risk'][:, :, :2].mean(2))
    return complete(output, {'kind': config['kind'], 'pass': True, 'draws': len(counts),
                             'all_class_group_counts_totals_and_integer_budgets_verified': True,
                             'literal_copy_draws_checked': len(check_draws), 'method_view_checks': checked,
                             'two_model_seeds_fixed': True}, trajectory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--training', type=Path)
    modes.add_argument('--evaluation', type=Path)
    modes.add_argument('--continuous', type=Path)
    modes.add_argument('--statistics', type=Path)
    parser.add_argument('--resumed', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.training:
        audit_training(args.training, args.output)
    elif args.evaluation:
        audit_evaluation(args.evaluation, args.output)
    elif args.statistics:
        audit_statistics(args.statistics, args.output)
    else:
        if args.resumed is None:
            parser.error('Recovery audit requires --resumed.')
        audit_recovery(args.continuous, args.resumed, args.output)


if __name__ == '__main__':
    main()
