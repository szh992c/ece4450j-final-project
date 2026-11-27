"""Independent NumPy audit from raw logits, labels, LR parameters and saved masks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round16_execution import ROOT, BASE, FITTING, PREPARATION, OLD_SELECTION, EVALUATION, start, complete, completed, bindings


def probabilities(logits):
    z = np.asarray(logits, np.float64)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def keys(ids):
    return np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])


def base_features(logits, pooled):
    z = np.asarray(logits, np.float64)
    shift = z - z.max(1, keepdims=True)
    log_p = shift - logsumexp(shift, axis=1, keepdims=True)
    p = np.exp(log_p)
    top = np.sort(z, axis=1)[:, -2:]
    return np.column_stack((p.max(1), -(p * log_p).sum(1), top[:, 1] - top[:, 0], np.linalg.norm(pooled.astype(np.float64), axis=1)))


def auxiliary_features(main, auxiliary):
    main, auxiliary = np.asarray(main, np.float64), np.asarray(auxiliary, np.float64)
    prediction = main.argmax(1)
    rows = np.arange(len(main))
    log_main = main - logsumexp(main, axis=1, keepdims=True)
    log_aux = auxiliary - logsumexp(auxiliary, axis=1, keepdims=True)
    p, q = np.exp(log_main), np.exp(log_aux)
    competitor = auxiliary.copy()
    competitor[rows, prediction] = -np.inf
    mid = np.logaddexp(log_main, log_aux) - np.log(2)
    js = .5 * ((p * (log_main - mid)).sum(1) + (q * (log_aux - mid)).sum(1))
    return np.column_stack((q[rows, prediction], auxiliary[rows, prediction] - competitor.max(1),
                             np.maximum(js, 0), auxiliary.argmax(1) == prediction))


def lr(parameters, features):
    x = (features - np.array(parameters['scaler_mean'])) / np.array(parameters['scaler_scale'])
    return np.sum(x * np.array(parameters['coef'])[0], axis=1, dtype=np.float64) + parameters['intercept'][0]


def raw_old(domain, group):
    path = OLD_SELECTION / f'group-{group}/original-records.npz' if domain == 'selection' else EVALUATION / domain / f'group-{group}/records.npz'
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in ('ids', 'targets', 'groups', 'logits', 'pooled', 'conditional_logits', 'conditional_called')}
    main, auxiliary = arrays['logits'][0], arrays['conditional_logits'][0]
    directory = FITTING / f'group-{group}'
    r0 = read_json(directory / 'R0-parameters.json')
    r1 = read_json(directory / 'R1-A-parameters.json')
    threshold = read_json(directory / 'calibration.json')['call_threshold']
    scored = []
    for v in range(2):
        base = base_features(main[v], arrays['pooled'][v])
        score = lr(r0, base)
        called = score > threshold
        np.testing.assert_array_equal(called, arrays['conditional_called'][v])
        if called.any():
            features = np.column_stack((base[called], auxiliary_features(main[v, called], auxiliary[v, called])))
            score[called] = lr(r1, features)
        scored.append(score)
    p_main = probabilities(main)
    p_ensemble = probabilities(arrays['logits']).mean(0)
    return arrays, {'MSP': (p_main, 1 - p_main.max(-1)), 'C25-A': (p_main, np.stack(scored)),
                    'Deep Ensemble': (p_ensemble, 1 - p_ensemble.max(-1))}


def audit_evaluation(directory, output):
    directory, output = Path(directory), Path(output)
    summary = completed(directory)
    config = {'kind': 'round16-independent-answer-audit-v1',
              'evaluation_summary_sha256': digest(directory / 'summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round16_execution.py']),
              'domain': summary['domain'], 'seed': summary['seed']}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    original, answers = raw_old(summary['domain'], summary['group'])
    ids, targets = original['ids'], original['targets']
    if 'SURE' in summary['methods']:
        with np.load(directory / 'sure-logits.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['targets'], targets)
            np.testing.assert_array_equal(z['groups'], original['groups'])
            p = probabilities(z['logits'])
        answers['SURE'] = (p, 1 - p.max(-1))
    points, checked = {}, 0
    hashed_ids = keys(ids)
    prediction_changes = {}
    main_pred = answers['MSP'][0].argmax(-1)
    for name, (p, scores) in answers.items():
        with np.load(directory / f'{name}-decisions.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['ids'], ids)
            np.testing.assert_array_equal(z['targets'], targets)
            np.testing.assert_array_equal(z['groups'], original['groups'])
            np.testing.assert_allclose(z['class_probabilities'], p, rtol=0, atol=2e-15)
            np.testing.assert_allclose(z['scores'], scores, rtol=0, atol=2e-12)
            predictions = p.argmax(-1)
            errors = predictions != targets[None]
            main_errors = main_pred != targets[None]
            prediction_changes[name] = {view: {
                'changed_answers': int((predictions[v] != main_pred[v]).sum()),
                'corrected_errors': int((main_errors[v] & ~errors[v]).sum()),
                'introduced_errors': int((~main_errors[v] & errors[v]).sum()),
            } for v, view in enumerate(('clean', 'augmented'))}
            np.testing.assert_array_equal(z['predictions'], predictions)
            np.testing.assert_array_equal(z['errors'], errors)
            point = {}
            for v, view in enumerate(('clean', 'augmented')):
                # Independently rebuild the order; LR implementations can differ in
                # their last bits, so demand the same masks and complete risk curve.
                order = np.lexsort((hashed_ids, scores[v]))
                risks = errors[v, order].cumsum(dtype=np.int64) / np.arange(1, len(ids) + 1)
                np.testing.assert_array_equal(z['risk_curves'][v], risks)
                expected = summary['metrics'][name][view]
                assert expected['accuracy'] == float((~errors[v]).mean())
                assert expected['aurc'] == float(risks.mean())
                row = {'accuracy': expected['accuracy'], 'aurc': float(risks.mean())}
                for j, coverage in enumerate((.8, .9, .95)):
                    keep = int(np.ceil(coverage * len(ids)))
                    mask = np.zeros(len(ids), bool)
                    mask[order[:keep]] = True
                    np.testing.assert_array_equal(z['ranked_accepted'][v, j], mask)
                    risk = int(errors[v, mask].sum()) / keep
                    suffix = int(round(100 * coverage))
                    assert expected[f'risk_at_{suffix}'] == risk
                    assert expected[f'accepted_errors_at_{suffix}'] == int(errors[v, mask].sum())
                    row[f'risk_at_{suffix}'] = risk
                    checked += keep
                high_errors = (p[v].max(1) >= .99) & errors[v]
                assert expected['high_confidence']['predictions'] == int((p[v].max(1) >= .99).sum())
                assert expected['high_confidence']['errors'] == int(high_errors.sum())
                assert expected['high_confidence']['accepted_errors_at_90'] == int((high_errors & z['ranked_accepted'][v, 1]).sum())
                row['high_confidence_errors'] = int(high_errors.sum())
                point[view] = row
            point['M'] = .5 * (point['clean']['risk_at_90'] + point['augmented']['risk_at_90'])
            assert point['M'] == summary['metrics'][name]['M']
            points[name] = point
    write_json(output / 'recomputed-metrics.json', points)
    result = {'kind': config['kind'], 'pass': True, 'domain': summary['domain'], 'seed': summary['seed'],
              'samples': len(ids), 'methods': list(answers), 'accepted_events_recomputed': checked,
              'original_logits_lr_parameters_used': True, 'actual_answers_errors_and_masks_verified': True,
              'points': points, 'prediction_changes_vs_msp': prediction_changes, 'historical_data_only': True}
    return complete(output, result, trajectory)


def audit_training(directory, output):
    import torch
    from src.round14_data import array_digest, verify_split
    from src.round16_execution import SOURCES
    from src.sure_training import RECIPE
    directory, output = Path(directory), Path(output)
    summary = completed(directory)
    cfg = read_json(directory / 'config.json')
    config = {'kind': 'round16-independent-training-audit-v1', 'seed': summary['seed'],
              'training_summary_sha256': digest(directory / 'summary.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round16_execution.py'])}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    assert summary['epochs'] == 200 and summary['recipe'] == RECIPE
    split = verify_split(read_json(SOURCES / 'split-manifest.json'))
    with np.load(directory / 'training-ids.npz', allow_pickle=False) as z:
        for name in ('train', 'validation'):
            np.testing.assert_array_equal(z[name], split[name])
            assert array_digest(z[name]) == cfg[f'{name}_ids_sha256']
        train_targets, val_targets = z['train_targets'], z['validation_targets']
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(train_targets, z['targets'][split['train']])
        np.testing.assert_array_equal(val_targets, z['targets'][split['validation']])
    history = read_json(directory / 'history.json')
    assert len(history) == 200 and [r['epoch'] for r in history] == list(range(1, 201))
    for r in history:
        assert r['train']['sam_steps'] == 305 and r['train']['bn_forward_updates'] == 1220
        assert abs(r['train']['loss'] - r['train']['ce'] - .5 * r['train']['mixup'] - .5 * r['train']['crl']) < 2e-7
        assert r['train']['max_correctness'] == r['epoch']
        if r['epoch'] > 120:
            assert r['swa_bn']['samples'] == 38992 and r['swa_bn']['batches'] == 305
            assert r['validation_model'] == 'SWA' and r['swa_n_averaged'] == r['epoch'] - 120
        else:
            assert r['validation_model'] == 'online' and r['swa_bn'] is None
    best = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    expected = max(range(200), key=lambda i: history[i]['validation']['accuracy'])
    assert best['epoch'] == expected + 1 and best['validation'] == history[expected]['validation']
    assert best['model_type'] == history[expected]['validation_model']
    last = torch.load(directory / 'last-swa.pt', map_location='cpu', weights_only=True)
    assert int(last['model_state_dict']['n_averaged']) == 80
    bn = [int(t) for k, t in last['model_state_dict'].items() if k.endswith('num_batches_tracked')]
    assert bn and set(bn) == {305}
    with np.load(directory / 'validation-logits.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], split['validation'])
        np.testing.assert_array_equal(z['targets'], val_targets)
        accuracy = float((z['logits'].argmax(1) == val_targets).mean())
        assert accuracy == summary['validation']['accuracy']
    result = {'kind': config['kind'], 'pass': True, 'seed': summary['seed'], 'epochs': 200,
              'selected_epoch': best['epoch'], 'selected_model': best['model_type'], 'final_swa_n_averaged': 80,
              'train_validation_ids_labels_verified': True, 'loss_recipe_sam_bn_curve_verified': True,
              'earliest_validation_checkpoint_verified': True, 'swa_bn_train_only_verified': True,
              'validation_accuracy_recomputed': accuracy}
    return complete(output, result, trajectory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', type=Path)
    p.add_argument('--training', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if bool(args.evaluation) == bool(args.training):
        p.error('Specify exactly one of --evaluation or --training')
    print(audit_evaluation(args.evaluation, args.output) if args.evaluation else audit_training(args.training, args.output), flush=True)


if __name__ == '__main__':
    main()
