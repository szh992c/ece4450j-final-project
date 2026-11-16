"""Compare frozen ConfidNet-R18 models with prior baselines on six used conditions."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.run_confidence_heads import RUNS, all_scores, cache_paths, load_records, verify_dependencies
from scripts.run_reliability_round3 import augmented_pixels, assert_classifier_unchanged, hashes, read_arrays, verify_hashes
from scripts.train_confidnet import configure_torch, predict, restore_checkpoint
from src.baselines import risk_coverage_curve
from src.confidnet_baseline import frozen_teacher_forward, normalize_pixels
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.models import build_classifier
from src.round3_reliability import freeze_cutoffs, stratified_counts
from src.round4_reliability import evaluate_scores
from src.validation_cache import array_sha256


ROOT = Path(__file__).resolve().parent.parent
METHODS = ('ConfidNet-Head', 'ConfidNet-FT20')
SEED = 20261119
PAIRS = [(a, b) for a in METHODS for b in ('C-LR', 'MSP', 'Margin')]+[(METHODS[1], METHODS[0])]


def condition_pixels(name, records, data_dir):
    ids = records['original_image_id']
    if name.startswith('validation'):
        dataset = CIFAR10(data_dir, train=True, download=False)
        images, labels, seed = dataset.data[ids], np.asarray(dataset.targets)[ids], 20261115
    elif name.startswith('cifar10_1'):
        rows = ids-100000
        images = np.load(data_dir/'cifar10.1-v6/cifar10.1_v6_data.npy', allow_pickle=False)[rows]
        labels = np.load(data_dir/'cifar10.1-v6/cifar10.1_v6_labels.npy', allow_pickle=False)[rows]
        seed = 20261116
    elif name.startswith('cifar10_2'):
        rows = ids-200000
        with np.load(data_dir/'cifar10.2/cifar102_test.npz', allow_pickle=False) as saved:
            images, labels = saved['images'][rows], saved['labels'][rows]
        seed = 20261117
    else:
        raise ValueError('Unknown evaluation condition.')
    np.testing.assert_array_equal(labels, records['targets'])
    return (torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean')
            else augmented_pixels(images, ids, seed))


def condition_scores(name, paths, teacher, models, prior, tree, constant, config, trajectory):
    records = load_records(name, paths)
    pixels = condition_pixels(name, records, Path(config['data_dir']))
    saved = read_arrays(paths[name])
    pixel_hashes = np.array([array_sha256(x) for x in pixels.numpy()])
    if 'base_pixel_sha256' in saved:
        np.testing.assert_array_equal(pixel_hashes, saved['base_pixel_sha256'])
    logits, pooled = [], []
    for start in range(0, len(pixels), 128):
        a, b = frozen_teacher_forward(teacher, normalize_pixels(pixels[start:start+128].to(config['device'])))
        logits.append(a.cpu()); pooled.append(b.cpu())
    logits, pooled = torch.cat(logits), torch.cat(pooled)
    np.testing.assert_array_equal(logits.argmax(1).numpy(), records['predicted_labels'])
    max_delta = float(np.abs(logits.numpy()-records['logits']).max())
    scores, probabilities = all_scores(records, {}, prior, tree, constant, config['device'])
    for method, (head, encoder, _) in models.items():
        scores[method] = -predict(head, pooled, config['device'], encoder, pixels)
    trajectory.add('condition_scored', condition=name, originals=len(pixels), predictions_identical=True,
                   teacher_logits_max_delta_vs_cache=max_delta)
    # Existing baseline scores remain byte-for-byte comparable to prior rounds.
    records['fresh_teacher_logits'] = logits.numpy()
    records['fresh_teacher_features'] = pooled.numpy()
    records['pixel_sha256'] = pixel_hashes
    return records, scores, probabilities


def export_condition(output, name, records, scores, probabilities, thresholds, counts):
    metrics, comparisons, draws = evaluate_scores(records, scores, probabilities, thresholds, counts, PAIRS)
    p = softmax(records['fresh_teacher_logits'].astype(float), axis=1)
    tcp = p[np.arange(len(p)), records['targets']]
    for method in METHODS:
        metrics[method]['tcp_mse'] = float(np.mean((-scores[method]-tcp)**2))
    folder = output/name
    folder.mkdir()
    np.savez_compressed(folder/'records.npz', **records)
    np.savez_compressed(folder/'scores.npz', error_scores=np.column_stack(list(scores.values())),
                        methods=np.array(list(scores)), original_image_id=records['original_image_id'])
    np.savez_compressed(folder/'bootstrap.npz', draws=draws, methods=np.array(list(scores)),
                        metrics=np.array(['error_auroc', 'aurc', 'risk_at_90pct_coverage', 'frozen_coverage', 'frozen_risk']))
    write_json(folder/'metrics.json', metrics)
    write_json(folder/'comparisons.json', comparisons)
    write_csv(folder/'predictions.csv', [{'original_image_id': int(idx), 'target': int(records['targets'][i]),
        'prediction': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
        **{method: float(s[i]) for method, s in scores.items()},
        **{method+'_accepted': bool(s[i] <= thresholds[method]) for method, s in scores.items()}}
        for i, idx in enumerate(records['original_image_id'])])
    curves = []
    for method, score in scores.items():
        coverage, risk = risk_coverage_curve(records['correct'], score)
        curves.extend({'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk))
    write_csv(folder/'risk-coverage.csv', curves)
    print(json.dumps({'condition': name, 'metrics': {m: {k: metrics[m][k] for k in (
        'error_auroc', 'accepted_errors_at_90pct', 'frozen_coverage', 'frozen_risk')} for m in ('MSP', 'Margin', 'C-LR', *METHODS)}}), flush=True)
    return {'metrics': metrics, 'comparisons': comparisons, 'originals': len(records['correct'])}


def evaluate(args, output, trajectory):
    run = args.training_run.resolve()
    summary = verify_run(run)
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    if summary['smoke'] or config['head_epochs'] != 500 or config['finetune_epochs'] != 20:
        raise ValueError('Comparison requires completed preregistered training, not a smoke run.')
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(config[group])
    verify_dependencies(include_posthoc=True)
    state = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    teacher = build_classifier().to(config['device']).eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    models = {name: restore_checkpoint(run/(stage+'-best.pt'), teacher, config['device'])
              for name, stage in zip(METHODS, ('head', 'finetune'))}
    paths = cache_paths()
    prior, tree = joblib.load(RUNS['round2']/'models.joblib'), joblib.load(RUNS['nonlinear']/'tree.joblib')
    constant = float(load_records('reliability_train', paths)['correct'].mean())
    names = [dataset+'_'+view for dataset in ('validation', 'cifar10_1', 'cifar10_2') for view in ('clean', 'augmented')]
    data_dir = Path(config['data_dir'])
    inputs = [run/f for f in ('summary.json', 'manifest.json', 'head-best.pt', 'finetune-best.pt')]
    inputs += [paths[name] for name in names]+[RUNS['round2']/'models.joblib', RUNS['nonlinear']/'tree.joblib']
    inputs += [data_dir/'cifar10.1-v6'/f'cifar10.1_v6_{kind}.npy' for kind in ('data', 'labels')]
    inputs += [data_dir/'cifar10.2/cifar102_test.npz']
    eval_config = {'training_run': str(run), 'device': config['device'], 'bootstrap_repeats': args.bootstrap,
        'bootstrap_seed': SEED, 'pairs': PAIRS, 'data_status': 'All evaluation data previously used; exploratory comparison.',
        'source_sha256': hashes([Path(__file__), ROOT/'scripts/train_confidnet.py', ROOT/'scripts/run_confidence_heads.py',
            ROOT/'scripts/run_reliability_round3.py', *sorted((ROOT/'src').glob('*.py'))]), 'input_sha256': hashes(inputs)}
    write_json(output/'config.json', eval_config)
    first = condition_scores('validation_clean', paths, teacher, models, prior, tree, constant, config, trajectory)
    thresholds = freeze_cutoffs(first[1])
    for method, stage in zip(METHODS, ('head', 'finetune')):
        np.testing.assert_array_equal(-first[1][method], np.load(run/(stage+'-validation-confidence.npy'), allow_pickle=False))
    protocol = {'thresholds': thresholds, 'constant_probability': constant, 'training_run': str(run),
                'models': hashes([run/'head-best.pt', run/'finetune-best.pt']), 'selected': summary['selected'],
                'created_at': datetime.now().astimezone().isoformat(), 'selection_finished': True,
                'followup_domains_used_for_selection': False, 'error_score': 'negative float32 sigmoid confidence'}
    write_json(output/'frozen-protocol.json', protocol)
    trajectory.add('protocol_frozen_before_followup', protocol_sha256=file_sha256(output/'frozen-protocol.json'))
    results = {}
    for dataset in ('validation', 'cifar10_1', 'cifar10_2'):
        clean = first if dataset == 'validation' else condition_scores(dataset+'_clean', paths, teacher, models, prior, tree, constant, config, trajectory)
        counts = stratified_counts(clean[0]['targets'], args.bootstrap, SEED)
        np.savez_compressed(output/(dataset+'-bootstrap-counts.npz'), counts=counts, original_image_id=clean[0]['original_image_id'])
        for view in ('clean', 'augmented'):
            name = dataset+'_'+view
            records, scores, probabilities = clean if view == 'clean' else condition_scores(name, paths, teacher, models, prior, tree, constant, config, trajectory)
            np.testing.assert_array_equal(records['original_image_id'], clean[0]['original_image_id'])
            np.testing.assert_array_equal(records['targets'], clean[0]['targets'])
            results[name] = export_condition(output, name, records, scores, probabilities, thresholds, counts)
    assert_classifier_unchanged(teacher, state)
    rows = []
    keys = ('error_auroc', 'aurc', 'error_average_precision', 'risk_at_90pct_coverage', 'accepted_errors_at_90pct',
            'high_msp_errors_rejected_at_90pct', 'frozen_coverage', 'frozen_risk', 'frozen_accepted_errors', 'unique_scores', 'tied_samples', 'tcp_mse')
    for condition, result in results.items():
        for method, metrics in result['metrics'].items():
            rows.append({'condition': condition, 'method': method, **{k: metrics.get(k) for k in keys}})
    write_csv(output/'comparison.csv', rows)
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(eval_config[group])
    verify_run(run)
    finalize(output, {'results': results, 'protocol_sha256': file_sha256(output/'frozen-protocol.json'),
        'teacher_unchanged': True, 'new_independent_test_claimed': False, 'fitting_performed': False}, trajectory)
    print(json.dumps({'evaluation_completed': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('bootstrap must be positive')
    configure_torch()
    output = ROOT/'outputs'/f'confidnet-r18-evaluation-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    try:
        with threadpool_limits(limits=4):
            evaluate(args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
