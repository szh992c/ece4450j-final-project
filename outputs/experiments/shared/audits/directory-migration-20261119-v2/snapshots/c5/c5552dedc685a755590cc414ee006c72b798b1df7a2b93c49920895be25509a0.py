"""Independently check selection, model boundaries, scores and paired statistics."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.special import expit, softmax
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torchvision.transforms.functional import hflip, rotate, to_tensor

from scripts.audit_geometry_round1 import independent_metrics, replay_counts
from scripts.evaluate_confidnet import METHODS, PAIRS, SEED, condition_pixels
from scripts.run_confidence_heads import RUNS, all_scores, cache_paths, load_records
from scripts.run_reliability_round3 import read_arrays, verify_hashes
from scripts.train_confidnet import configure_torch, predict, restore_checkpoint
from src.confidnet_baseline import confidence_train_mode, geometric_augmentation
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.models import build_classifier
from src.round4_reliability import evaluate_scores
from src.validation_cache import array_sha256


ROOT = Path(__file__).resolve().parent.parent
METRICS = ('error_auroc', 'aurc', 'risk_at_90pct_coverage', 'frozen_coverage', 'frozen_risk')


def manual_head(state, features):
    x = features.astype(np.float64)
    for i in range(1, 6):
        x = x@state[f'uncertainty{i}.weight'].numpy().astype(float).T+state[f'uncertainty{i}.bias'].numpy()
        if i < 5:
            x = np.maximum(x, 0)
    return expit(x[:, 0])


def check_selection(run):
    history = json.loads((run/'history.json').read_text(encoding='utf-8'))
    chosen = {}
    for stage, epochs in [('head', list(range(1, 501))), ('finetune', list(range(21)))]:
        rows = [row for row in history if row['stage'] == stage]
        assert [row['epoch'] for row in rows] == epochs
        best = max(rows, key=lambda row: row['validation_ap_error'])
        checkpoint = torch.load(run/(stage+'-best.pt'), map_location='cpu', weights_only=True)
        assert checkpoint['epoch'] == best['epoch']
        assert checkpoint['validation_ap_error'] == best['validation_ap_error']
        last = torch.load(run/(stage+'-last.pt'), map_location='cpu', weights_only=True)
        assert last['epoch'] == epochs[-1]
        previous = -1.
        for row in rows:
            assert row['selected'] == (row['validation_ap_error'] > previous)
            previous = max(previous, row['validation_ap_error'])
        chosen[stage] = {'epoch': best['epoch'], 'ap_error': best['validation_ap_error']}
    ids = read_arrays(run/'split-ids.npz')
    assert len(np.unique(ids['train_ids'])) == 6000
    assert len(np.unique(ids['validation_ids'])) == 4000
    assert not np.intersect1d(ids['train_ids'], ids['validation_ids']).size
    return chosen


def check_geometry(device):
    rng = np.random.default_rng(918)
    images = rng.integers(0, 256, (128, 32, 32, 3), dtype=np.uint8)
    angles = rng.uniform(-15, 15, 128).astype(np.float32)
    flips = rng.random(128) < .5
    result = geometric_augmentation(torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).to(device), angles, flips).cpu()
    max_delta, pil_different_pixels, pil_different_images = 0., 0, 0
    for i in range(128):
        source = Image.fromarray(images[i])
        if flips[i]: source = hflip(source)
        reference = rotate(to_tensor(source), float(angles[i]), fill=0)
        pil_reference = to_tensor(rotate(source, float(angles[i]), fill=0))
        # CUDA division by 255 can differ from the CPU by one float32 ULP.
        # Require identical selected uint8 pixels, separately bound float rounding.
        torch.testing.assert_close((result[i]*255).round().byte(), (reference*255).round().byte(), rtol=0, atol=0)
        torch.testing.assert_close(result[i], reference, rtol=0, atol=1e-7)
        max_delta = max(max_delta, float((result[i]-reference).abs().max()))
        different = ((result[i]*255).round().byte() != (pil_reference*255).round().byte()).any(0)
        pil_different_pixels += int(different.sum())
        pil_different_images += int(different.any())
    # PIL and Tensor nearest-neighbor backends are not bitwise equivalent.
    # Record this deviation explicitly; do not claim the PIL equality check passed.
    return {'images': 128, 'torchvision_tensor_uint8_pixels_identical': True,
        'tensor_float32_max_abs_delta': max_delta, 'pil_uint8_pixels_identical': pil_different_pixels == 0,
        'pil_differing_spatial_pixels': pil_different_pixels, 'spatial_pixels': 128*32*32,
        'pil_differing_images': pil_different_images,
        'adaptation': 'Tensor nearest-neighbor backend; PIL backend pixel differences explicitly retained.'}


def audit(args, output, trajectory):
    run = args.evaluation_run.resolve()
    summary = verify_run(run)
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    training = Path(config['training_run'])
    verify_run(training)
    train_config = json.loads((training/'config.json').read_text(encoding='utf-8'))
    for cfg in (config, train_config):
        for key in ('source_sha256', 'input_sha256'): verify_hashes(cfg[key])
    chosen = check_selection(training)
    state = torch.load(train_config['checkpoint'], map_location='cpu', weights_only=True)
    device = config['device']
    teacher = build_classifier().to(device).eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    models = {name: restore_checkpoint(training/(stage+'-best.pt'), teacher, device)
              for name, stage in zip(METHODS, ('head', 'finetune'))}
    encoder = models[METHODS[1]][1]
    assert encoder is not None
    assert not ({p.data_ptr() for p in teacher.parameters()}&{p.data_ptr() for p in encoder.parameters()})
    confidence_train_mode(teacher, models[METHODS[1]][0], encoder)
    bn_count = 0
    for module in encoder.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            assert not module.training and module.weight.requires_grad
            bn_count += 1
    for k, v in encoder.state_dict().items():
        if 'running_' in k or 'num_batches_tracked' in k:
            assert torch.equal(v.cpu(), state['model_state_dict'][k]), k
    last_encoder = torch.load(training/'finetune-last.pt', map_location='cpu', weights_only=True)['encoder']
    assert any(not torch.equal(v, state['model_state_dict'][k]) for k, v in last_encoder.items())
    for k, v in last_encoder.items():
        if 'running_' in k or 'num_batches_tracked' in k:
            assert torch.equal(v, state['model_state_dict'][k]), k
    geometry_n = check_geometry(device)
    prior, tree = joblib.load(RUNS['round2']/'models.joblib'), joblib.load(RUNS['nonlinear']/'tree.joblib')
    protocol = json.loads((run/'frozen-protocol.json').read_text(encoding='utf-8'))
    thresholds = protocol['thresholds']
    checks = {}
    for dataset in ('validation', 'cifar10_1', 'cifar10_2'):
        clean = read_arrays(run/(dataset+'_clean')/'records.npz')
        count_cache = read_arrays(run/(dataset+'-bootstrap-counts.npz'))
        counts = replay_counts(clean['targets'], config['bootstrap_repeats'], SEED)
        np.testing.assert_array_equal(counts, count_cache['counts'])
        np.testing.assert_array_equal(clean['original_image_id'], count_cache['original_image_id'])
        for view in ('clean', 'augmented'):
            name = dataset+'_'+view
            folder = run/name
            records, cached = read_arrays(folder/'records.npz'), read_arrays(folder/'scores.npz')
            np.testing.assert_array_equal(records['original_image_id'], clean['original_image_id'])
            np.testing.assert_array_equal(records['targets'], clean['targets'])
            np.testing.assert_array_equal(cached['original_image_id'], records['original_image_id'])
            scores = dict(zip(cached['methods'].tolist(), cached['error_scores'].T))
            old = load_records(name, cache_paths())
            for key in ('correct', 'predicted_labels', 'logits', 'features'):
                np.testing.assert_array_equal(records[key], old[key])
            baseline, probabilities = all_scores(old, {}, prior, tree, protocol['constant_probability'], device)
            for method in baseline: np.testing.assert_array_equal(baseline[method], scores[method])
            pixels = condition_pixels(name, records, Path(train_config['data_dir']))
            np.testing.assert_array_equal([array_sha256(x) for x in pixels.numpy()], records['pixel_sha256'])
            features = torch.from_numpy(records['fresh_teacher_features'])
            manual = manual_head(models[METHODS[0]][2]['head'], features.numpy())
            np.testing.assert_allclose(manual, -scores[METHODS[0]], rtol=0, atol=3e-6)
            for method, (head, enc, _) in models.items():
                actual = predict(head, features, device, enc, pixels)
                np.testing.assert_array_equal(actual, -scores[method])
            metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
            _, comparisons, draws = evaluate_scores(records, scores, probabilities, thresholds, counts, PAIRS)
            np.testing.assert_array_equal(draws, read_arrays(folder/'bootstrap.npz')['draws'])
            assert comparisons == json.loads((folder/'comparisons.json').read_text(encoding='utf-8'))
            y = records['correct']
            for j, (method, score) in enumerate(scores.items()):
                values, risks = independent_metrics(y, score)
                np.testing.assert_allclose(values, [metrics[method][k] for k in METRICS[:3]], rtol=0, atol=1e-14)
                assert float(average_precision_score(1-y, score)) == metrics[method]['error_average_precision']
                keep = int(np.ceil(.9*len(y)))
                np.testing.assert_allclose(risks[keep-1]*keep, metrics[method]['accepted_errors_at_90pct'], rtol=0, atol=1e-12)
                accepted = score <= thresholds[method]
                assert float(accepted.mean()) == metrics[method]['frozen_coverage']
                assert int((1-y[accepted]).sum()) == metrics[method]['frozen_accepted_errors']
                if name == 'validation_clean':
                    assert float(np.sort(score)[keep-1]) == thresholds[method]
                for repeat in (0, 77, config['bootstrap_repeats']-1):
                    idx = np.repeat(np.arange(len(y)), counts[repeat])
                    independent, _ = independent_metrics(y[idx], score[idx])
                    accepted_draw = score[idx] <= thresholds[method]
                    expected = [*independent, accepted_draw.mean(), (1-y[idx][accepted_draw]).mean()]
                    np.testing.assert_allclose(draws[repeat, j], expected, rtol=0, atol=1e-13)
            checks[name] = {'originals': len(y), 'all_model_scores_identical_on_reload': True,
                'prior_baseline_scores_identical': True, 'independent_point_metrics': True,
                'all_bootstrap_replicates_replayed': len(counts), 'explicit_resamples_per_method': 3,
                'numpy_head_max_abs_delta': float(np.abs(manual+scores[METHODS[0]]).max())}
            trajectory.add('condition_verified', condition=name)
    # Published checkpoint metrics are rechecked separately from the R18 comparison.
    original = verify_run(args.original_run)
    raw = read_arrays(args.original_run/'predictions.npz')
    for method, key in [('MSP', 'msp'), ('ConfidNet', 'confidence')]:
        values, _ = independent_metrics(raw['correct'], -raw[key])
        np.testing.assert_allclose(values, [original['results'][method][k] for k in METRICS[:3]], rtol=0, atol=1e-14)
    write_json(output/'config.json', {'evaluation_run': str(run), 'training_run': str(training), 'original_run': str(args.original_run)})
    finalize(output, {'selection_verified': chosen, 'batchnorm_layers_frozen': bn_count,
        'encoder_teacher_storage_disjoint': True, 'last_encoder_trained_with_fixed_bn_statistics': True,
        'gpu_augmentations_vs_pil': geometry_n,
        'conditions': checks, 'original_release_metrics_independently_checked': True,
        'evaluation_manifest_sha256': summary['manifest_sha256']}, trajectory)
    print(json.dumps({'audit_completed': str(output), 'checks': checks}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-run', type=Path, required=True)
    parser.add_argument('--original-run', type=Path, required=True)
    args = parser.parse_args()
    configure_torch()
    output = ROOT/'outputs'/f'confidnet-r18-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir()
    trajectory = Trajectory(output)
    with threadpool_limits(limits=4):
        audit(args, output, trajectory)


if __name__ == '__main__':
    main()
