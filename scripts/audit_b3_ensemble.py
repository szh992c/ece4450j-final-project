"""Independently check saved ensemble outputs, metrics and inference examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torchvision.datasets import CIFAR10

from scripts.evaluate_b3_ensemble import FIELDS, METHODS
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset, verify_corruption_files
from src.models import build_classifier


def independent_rank_metrics(correct, scores):
    order = np.argsort(scores, kind='stable')
    values, errors = scores[order], 1-correct[order]
    cumulative = np.empty(len(order), dtype=np.float64)
    total = 0
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[stop] == values[start]:
            stop += 1
        fraction = float(errors[start:stop].mean())
        cumulative[start:stop] = total + fraction*np.arange(1, stop-start+1)
        total += int(errors[start:stop].sum())
        start = stop
    risk = cumulative/np.arange(1, len(order)+1)
    # Independent rank-sum AUROC with average ranks for ties.
    errors = 1-correct
    n_error = int(errors.sum())
    n_correct = len(errors)-n_error
    ranks = rankdata(scores)
    auc = float((ranks[errors == 1].sum()-n_error*(n_error+1)/2)/(n_error*n_correct))
    return {'error_auroc': auc, 'aurc': float(risk.mean()),
            'risk_at_90pct_coverage': float(risk[int(np.ceil(.9*len(risk)))-1])}


def independent_ece(correct, confidence):
    output = 0.
    for bin_index in range(15):
        low, high = bin_index/15, (bin_index+1)/15
        selected = (confidence >= low) & (confidence < high if bin_index < 14 else confidence <= high)
        if selected.any():
            output += float(selected.mean()) * abs(float(correct[selected].mean()-confidence[selected].mean()))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = verify_run(args.run)
    protocol = json.loads((args.run/'protocol.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(args.output)
    trajectory.add('started')
    assertions, conditions, maximum_metric_error = 0, {}, 0.
    try:
        for name in ('validation', *CONDITIONS):
            npz = args.run/'validation.npz' if name == 'validation' else args.run/name/'records.npz'
            metrics_path = args.run/'validation-metrics.json' if name == 'validation' else args.run/name/'metrics.json'
            with np.load(npz, allow_pickle=False) as saved:
                record = {key: saved[key].copy() for key in saved.files}
            metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
            probabilities = softmax(record['member_logits'].astype(np.float64), axis=2).mean(axis=0)
            np.testing.assert_allclose(probabilities, record['mean_probabilities'], rtol=0, atol=5e-16)
            for m, method in enumerate(METHODS):
                member_probability = probabilities if method == 'Ensemble-MSP' else softmax(record['member_logits'][0].astype(np.float64), axis=1)
                predicted = member_probability.argmax(1)
                correct = (predicted == record['targets']).astype(np.uint8)
                np.testing.assert_array_equal(correct, record['correct_by_method'][:, m])
                np.testing.assert_array_equal(predicted, record['predicted_by_method'][:, m])
                score = record['error_scores'][:, m]
                if method == 'Ensemble-MSP':
                    np.testing.assert_allclose(score, 1-probabilities.max(1), rtol=0, atol=5e-16)
                recomputed = independent_rank_metrics(correct, score)
                sklearn_auc = roc_auc_score(1-correct, score)
                if abs(recomputed['error_auroc']-sklearn_auc) > 1e-12:
                    raise ValueError('Rank sum and sklearn AUROC disagree.')
                recomputed['accuracy'] = float(correct.mean())
                recomputed['classification_nll'] = float(-np.log(np.clip(member_probability[np.arange(len(predicted)), record['targets']], 1e-15, 1)).mean())
                if method != 'Margin':
                    recomputed['ece_15_bins'] = independent_ece(correct, 1-score)
                accepted = score <= protocol['thresholds'][method]
                recomputed.update(frozen_coverage=float(accepted.mean()), frozen_accepted=int(accepted.sum()),
                    frozen_accepted_errors=int((1-correct[accepted]).sum()), frozen_risk=float((1-correct[accepted]).mean()) if accepted.any() else None)
                for field, value in recomputed.items():
                    actual = metrics[method][field]
                    if value is None:
                        assert actual is None
                    else:
                        error = abs(value-actual)
                        maximum_metric_error = max(maximum_metric_error, error)
                        if error > 2e-12:
                            raise ValueError(f'Metric mismatch: {name}/{method}/{field}')
                    assertions += 1
            if name == 'validation':
                score = record['error_scores'][:, -1]
                assert protocol['thresholds']['Ensemble-MSP'] == float(np.sort(score)[int(np.ceil(.9*len(score)))-1])
            else:
                np.testing.assert_array_equal(record['original_image_id'], np.arange(10000))
                conditions[name] = record
                member = json.loads((args.run/name/'member-accuracy.json').read_text())
                for i, seed in enumerate((42, 43, 44)):
                    assert member[str(seed)] == float((record['member_logits'][i].argmax(1) == record['targets']).mean())
            trajectory.add('condition_verified', condition=name)
        comparisons = json.loads((args.run/'comparisons.json').read_text())
        with np.load(args.run/'bootstrap.npz', allow_pickle=False) as saved:
            draws, accuracy = saved['draws'], saved['accuracy_draws']
            assert draws.shape == (2000, 13, 5, 3) and accuracy.shape == (2000, 13, 5)
            for reference in ('MSP', 'RM-Clean'):
                for j, field in enumerate((*FIELDS, 'accuracy')):
                    values = accuracy if field == 'accuracy' else draws[:, :, :, j]
                    delta = values[:, :, -1]-values[:, :, METHODS.index(reference)]
                    expected = comparisons[f'Ensemble-MSP minus {reference}'][field]
                    np.testing.assert_allclose(np.quantile(delta[:, 0], [.025, .975]), expected['clean']['ci95'], rtol=0, atol=1e-15)
                    np.testing.assert_allclose(np.quantile(delta[:, 1:].mean(1), [.025, .975]), expected['corruption_macro']['ci95'], rtol=0, atol=1e-15)
            # Recompute selected bootstrap replicates with explicit materialized draws.
            labels = conditions['clean']['targets']
            groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
            rng = np.random.default_rng(20261117)
            sampled = np.concatenate([group[rng.integers(len(group), size=(50, len(group)))] for group in groups], axis=1)
            for replicate in (0, 1, 49):
                indices = sampled[replicate]
                for c in (0, 2, 12):
                    item = conditions[CONDITIONS[c]]
                    for m in range(len(METHODS)):
                        y = item['correct_by_method'][indices, m]
                        s = item['error_scores'][indices, m]
                        values = independent_rank_metrics(y, s)
                        np.testing.assert_allclose([values[f] for f in FIELDS], draws[replicate, c, m], rtol=0, atol=2e-12)
                        assert float(y.mean()) == accuracy[replicate, c, m]
        timings = np.genfromtxt(args.run/'timings.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
        cost = json.loads((args.run/'cost.json').read_text())
        for count in (1, 128):
            for method in ('MSP', 'RM-Clean', 'Ensemble-MSP'):
                values = timings['seconds'][(timings['batch_size'] == count) & (timings['method'] == method)]
                metrics = cost['batch'][str(count)][method]
                assert abs(metrics['mean_ms']-values.mean()*1000) < 1e-12
                assert abs(metrics['p95_ms']-np.quantile(values, .95)*1000) < 1e-12
                assert abs(metrics['images_per_second']-count/values.mean()) < 1e-9
        checkpoints = list(map(Path, protocol['checkpoints']))
        for p, digest in zip(checkpoints, protocol['checkpoint_sha256']):
            assert file_sha256(p) == digest
        initial_states = []
        for seed, p in zip((43, 44), checkpoints[1:]):
            trained = verify_run(p.parent)
            config = json.loads((p.parent/'config.json').read_text())
            history = json.loads((p.parent/'history.json').read_text())
            assert len(history) == 200 and [r['epoch'] for r in history] == list(range(1, 201))
            chosen = max(range(len(history)), key=lambda i: history[i]['validation']['accuracy'])
            assert trained['best_epoch'] == chosen+1
            assert config['split_seed'] == 42 and config['seed'] == seed and config['test_data_used'] is False
            initial_states.append(config['initial_state_sha256'])
        assert len(set(initial_states)) == 2
        # Re-infer only the first ordinary batch on three representative conditions.
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = torch.device('cuda')
        clean = CIFAR10(args.data_dir, train=False, download=False)
        pre_sliced, _, _ = verify_corruption_files(args.data_dir/'cifar10-c')
        max_logit_error = 0.
        for i, p in enumerate(checkpoints):
            saved = torch.load(p, map_location='cpu', weights_only=True)
            model = build_classifier().to(device)
            model.load_state_dict(saved['model_state_dict'])
            model.eval().requires_grad_(False)
            for name in ('clean', 'gaussian_noise-3', 'jpeg_compression-5'):
                if name == 'clean':
                    pixels = clean.data[:128]
                else:
                    kind, level = name.rsplit('-', 1)
                    pixels = condition_dataset(args.data_dir/'cifar10-c', kind, int(level), np.asarray(clean.targets), pre_sliced).pixels[:128]
                inputs = torch.from_numpy(pixels.transpose(0, 3, 1, 2).copy()).float()
                # Preserve the saved float32 operation order; /127.5-1 rounds differently.
                inputs = ((inputs/255-.5)/.5).to(device)
                with torch.inference_mode():
                    actual = model(inputs).cpu().numpy()
                expected = conditions[name]['member_logits'][i, :128]
                max_logit_error = max(max_logit_error, float(np.max(abs(actual-expected))))
                np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)
                np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
            del model
        report = {'run_manifest_verified': True,
            'audited_run': {'path': str(args.run.resolve()),
                'manifest_sha256': file_sha256(args.run/'manifest.json'),
                'summary_sha256': file_sha256(args.run/'summary.json')},
            'audit_source_sha256': {str(Path(__file__).resolve()): file_sha256(Path(__file__))},
            'metrics_independently_checked': assertions,
            'maximum_metric_error': maximum_metric_error, 'member_probability_and_label_checks': True,
            'validation_quantile_threshold_checked': True, 'bootstrap_materialized_samples_checked': 45,
            'all_saved_comparison_intervals_recomputed': True, 'all_timing_rows_recomputed': len(timings),
            'two_complete_training_histories_and_selection_checked': True, 'reinferred_predictions': 3*3*128,
            'maximum_reinference_logit_error': max_logit_error, 'not_new_test_confirmation': True}
        write_json(args.output/'audit.json', report)
        finalize(args.output, report, trajectory)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
