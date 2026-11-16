"""Compare earlier single-pass RMs to current C-LR; preserve the earlier cost run."""

import argparse
from datetime import datetime
from pathlib import Path
import json

import joblib
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts import benchmark_reliability_cost as base
from scripts.train_confidnet import configure_torch
from src.confidnet_baseline import ConfidNetHead, frozen_teacher_forward
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import normalized_vectors
from src.models import build_classifier
from src.reliability_features import load_reliability_cache, make_reliability_features


ROOT = base.ROOT
AUGMENTED = ROOT / 'outputs/rm-augmented-20261114-230651-475966'
METHODS = ('MSP', 'RM-Clean', 'RM-NoNorm', 'RM-Augmented', 'Prototype-only',
           'A-LR', 'C-LR', 'ConfidNet-Head')
OLD_MODELS = ('RM-Clean', 'RM-NoNorm', 'RM-Augmented')


class VariantPipeline(base.Pipeline):
    def __init__(self, *args, old_bundle):
        super().__init__(*args)
        self.old = old_bundle

    def variant_score(self, method, logits, pooled):
        raw = make_reliability_features(logits, pooled)
        if method in OLD_MODELS:
            z = self.old['scaler'].transform(raw)
            return 1 - self.old['models'][method].predict_proba(z[:, self.old['feature_indices'][method]])[:, 1]
        predicted = logits.argmax(1)
        sim = normalized_vectors(pooled) @ self.prototypes.T
        own = sim[np.arange(len(sim)), predicted].copy()
        sim[np.arange(len(sim)), predicted] = -np.inf
        margin = own - sim.max(1)
        if method == 'Prototype-only':
            return -margin
        if method != 'A-LR':
            raise ValueError(method)
        columns = self.bundle['columns']['A']
        x = np.column_stack((raw[:, :3], margin))
        z = (x - self.bundle['scaler'].mean_[columns]) / self.bundle['scaler'].scale_[columns]
        return 1 - self.bundle['models']['A'].predict_proba(z)[:, 1]

    @torch.inference_mode()
    def infer(self, method, images, details=False):
        if method in base.METHODS:
            return super().infer(method, images, details=details)
        pixels = images.float() / 255
        logits, pooled = frozen_teacher_forward(self.teacher, (pixels * 2 - 1).to(self.device))
        logits, pooled = logits.cpu().numpy(), pooled.cpu().numpy()
        score = self.variant_score(method, logits, pooled)
        result = (logits.argmax(1), score, score <= self.thresholds[method])
        return (result, (logits, pooled, None)) if details else result


def validate_variants(pipeline, pixels, records, historical):
    maximum = {}
    for batch in (1, 128):
        base_result = pipeline.infer('MSP', pixels[:batch])
        for method in (*OLD_MODELS, 'Prototype-only', 'A-LR'):
            result, (logits, pooled, _) = pipeline.infer(method, pixels[:batch], details=True)
            raw = make_reliability_features(logits, pooled)
            if method in OLD_MODELS:
                bundle, name = pipeline.old, method
                cols = bundle['feature_indices'][name]
                features = raw[:, cols]
            else:
                h = pooled.astype(float)
                h /= np.linalg.norm(h, axis=1, keepdims=True)
                sim = h @ pipeline.prototypes.T
                pred = logits.argmax(1)
                margin = np.array([sim[i, c] - max(np.delete(sim[i], c)) for i, c in enumerate(pred)])
                if method == 'Prototype-only':
                    reference = -margin
                else:
                    bundle, name = pipeline.bundle, 'A'
                    cols = bundle['columns'][name]
                    features = np.column_stack((raw[:, :3], margin))
            if method != 'Prototype-only':
                z = (features - bundle['scaler'].mean_[cols]) / bundle['scaler'].scale_[cols]
                lr = bundle['models'][name]
                reference = 1 - expit(z @ lr.coef_[0] + lr.intercept_[0])
            np.testing.assert_array_equal(result[0], base_result[0])
            np.testing.assert_allclose(result[1], reference, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(result[2], reference <= pipeline.thresholds[method])
            maximum[f'{method}/batch{batch}'] = float(np.max(np.abs(result[1] - reference)))
    expected = 1 - pipeline.bundle['models']['A'].predict_proba(
        pipeline.bundle['scaler'].transform(historical[:128])[:, pipeline.bundle['columns']['A']])[:, 1]
    actual = pipeline.variant_score('A-LR', records['logits'][:128], records['pooled_features'][:128])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    return {'live_variant_score_max_errors': maximum, 'cached_A_score_max_error': float(np.max(abs(actual-expected)))}


def run(args, output, trajectory):
    configure_torch()
    assert torch.cuda.is_available()
    prior_path = base.checked_member(base.ROUND2, 'config.json')
    prior = base.read_json(prior_path)
    sources = [prior_path, base.checked_member(base.ROUND2, 'models.joblib'),
        base.checked_member(base.ROUND1, 'prototypes.npz'), base.checked_member(AUGMENTED, 'models.joblib'),
        base.checked_member(base.TRAINING, 'head-best.pt'), base.checked_member(base.EVALUATION, 'frozen-protocol.json'),
        base.checked_member(base.ROUND2, 'reliability_train/features.npz'),
        base.checked_member(base.ROUND2, 'reliability_train/stability.npz'),
        Path(prior['checkpoint']), Path(prior['query_caches']['reliability_train']),
        Path(prior['data_dir'])/'splits/cifar10-seed42.json', ROOT/'outputs/final-protocol-v1.json']
    records, provenance = load_reliability_cache(Path(prior['query_caches']['reliability_train']))
    assert file_sha256(Path(prior['checkpoint'])) == provenance['checkpoint_sha256']
    assert file_sha256(sources[-2]) == provenance['split_manifest_sha256']
    state = torch.load(prior['checkpoint'], map_location='cpu', weights_only=True)
    assert state['epoch'] == 194
    teacher = build_classifier().to('cuda').eval().requires_grad_(False)
    teacher.load_state_dict(state['model_state_dict'], strict=True)
    hs = torch.load(base.TRAINING/'head-best.pt', map_location='cpu', weights_only=True)
    head = ConfidNetHead().eval().requires_grad_(False)
    head.load_state_dict(hs['head'], strict=True)
    bundle = joblib.load(base.ROUND2/'models.joblib')
    old = joblib.load(AUGMENTED/'models.joblib')
    with np.load(base.ROUND1/'prototypes.npz', allow_pickle=False) as saved:
        prototypes = saved['prototypes'].copy()
    thresholds = base.read_json(base.EVALUATION/'frozen-protocol.json')['thresholds']
    formal = base.read_json(ROOT/'outputs/final-protocol-v1.json')
    thresholds.update({m: formal['thresholds'][m]['error_score_max'] for m in OLD_MODELS})
    thresholds['A-LR'] = .5  # Timing-only comparison; A has no frozen deployment cutoff.
    pipeline = VariantPipeline(teacher, head, bundle, prototypes, thresholds, old_bundle=old)
    data = CIFAR10(prior['data_dir'], train=True, download=False)
    ids = records['original_image_id'][:1024]
    splits = base.read_json(Path(prior['data_dir'])/'splits/cifar10-seed42.json')['indices']
    np.testing.assert_array_equal(ids, splits['reliability_train'][:1024])
    assert not set(ids).intersection(splits['validation'])
    pixels = torch.from_numpy(data.data[ids].transpose(0, 3, 1, 2).copy())
    with np.load(base.ROUND2/'reliability_train/features.npz', allow_pickle=False) as saved:
        historical = saved['features'].copy()
    with np.load(base.ROUND2/'reliability_train/stability.npz', allow_pickle=False) as saved:
        stability = saved['transformed_logits'].copy()
    sources += [Path(__file__).resolve(), Path(base.__file__).resolve(), ROOT/'scripts/train_confidnet.py']
    sources += [ROOT/'src'/n for n in ('models.py','confidnet_baseline.py','reliability_features.py',
                                      'round2_reliability.py','geometry_reliability.py','baselines.py',
                                      'experiment_utils.py','evaluate_baselines.py')]
    hashes = {str(p): file_sha256(p) for p in sources}
    config = {'kind': 'rm-variant-inference-cost-v1', 'created_at': datetime.now().astimezone().isoformat(),
        'mode': 'smoke' if args.smoke else 'full', 'methods': METHODS, 'rounds': 1 if args.smoke else 3,
        'iterations': {'1': 5 if args.smoke else 200, '128': 2 if args.smoke else 20},
        'warmup': {'1': 2 if args.smoke else 30, '128': 1 if args.smoke else 5}, 'order_seed': 20261201,
        'source_sha256': hashes, 'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'torch_threads': 4, 'blas_threads': 1, 'tf32': False,
        'precision': 'float32 backbone and head; float64 feature and LR computation',
        'boundary': 'resident CPU uint8 to CPU predictions/scores/decision; includes preprocessing and transfers',
        'A-LR_threshold': '0.5 used only to include a comparison operation in timing, not a deployment policy',
        'no_training': True, 'no_quality_evaluation': True,
        'timing_originals': 'first 1024 Reliability Train IDs; no label-driven choice'}
    write_json(output/'config.json', config)
    np.save(output/'timing-original-ids.npy', ids, allow_pickle=False)
    checks = base.validate_pipeline(pipeline, pixels, records, historical, stability)
    checks.update(validate_variants(pipeline, pixels, records, historical))
    write_json(output/'validation.json', checks)
    trajectory.add('validation_passed')
    measurements = []
    rng = np.random.default_rng(config['order_seed'])
    for repeat in range(config['rounds']):
        for batch in (1, 128):
            batches = list(pixels.split(batch))
            for method in rng.permutation(METHODS).tolist():
                result = base.measure(pipeline, method, batches, config['iterations'][str(batch)], config['warmup'][str(batch)])
                measurements.append({'method': method, 'repeat': repeat, 'batch_size': batch, **result})
                trajectory.add('measured', method=method, repeat=repeat, batch_size=batch)
                print(method, repeat, batch, round(float(np.mean(result['milliseconds'])), 4), flush=True)
    write_json(output/'timing-samples.json', measurements)
    summaries = {}
    for method in METHODS:
        summaries[method] = {}
        for batch in (1, 128):
            selected = [r for r in measurements if r['method'] == method and r['batch_size'] == batch]
            values = np.concatenate([r['milliseconds'] for r in selected])
            summaries[method][str(batch)] = {'calls': len(values), 'p50_ms': float(np.quantile(values, .5)),
                'p95_ms': float(np.quantile(values, .95)), 'mean_ms': float(values.mean()),
                'images_per_second': float(batch*1000/values.mean()),
                'round_p95_ms': [float(np.quantile(r['milliseconds'], .95)) for r in selected],
                'peak_allocated_mib': max(r['peak_allocated_mib'] for r in selected)}
    for name, value in teacher.state_dict().items():
        assert torch.equal(value.cpu(), state['model_state_dict'][name])
    for name, value in head.state_dict().items():
        assert torch.equal(value.cpu(), hs['head'][name])
    assert all(file_sha256(Path(p)) == expected for p, expected in hashes.items())
    checks.update(states_unchanged=True, sources_unchanged=True)
    write_json(output/'validation.json', checks)
    finalize(output, {'status': 'completed', 'mode': config['mode'], 'device': config['device'],
        'methods': summaries, 'checks': checks, 'training_executed': False, 'new_quality_evaluation': False}, trajectory)
    print(output, flush=True)


def audit(run_path, output, trajectory):
    summary = verify_run(run_path)
    config = base.read_json(run_path/'config.json')
    raw = base.read_json(run_path/'timing-samples.json')
    assert config['mode'] == 'full' and config['rounds'] == 3
    assert config['iterations'] == {'1': 200, '128': 20} and config['warmup'] == {'1': 30, '128': 5}
    assert set(config['methods']) == set(METHODS)
    expected = {(r,b,m) for r in range(3) for b in (1,128) for m in METHODS}
    observed = [(v['repeat'],v['batch_size'],v['method']) for v in raw]
    assert len(observed) == len(set(observed)) == len(expected) and set(observed) == expected
    total_calls = 0
    for method in METHODS:
        for batch in (1,128):
            rows = [v for v in raw if v['method'] == method and v['batch_size'] == batch]
            values = np.array([t for v in rows for t in v['milliseconds']])
            assert len(values) == 3*config['iterations'][str(batch)] and np.isfinite(values).all() and (values > 0).all()
            total_calls += len(values)
            reference = {'calls': len(values), 'mean_ms': sum(values)/len(values),
                'p50_ms': np.percentile(values,50), 'p95_ms': np.percentile(values,95),
                'images_per_second': len(values)*batch*1000/sum(values),
                'peak_allocated_mib': max(v['peak_allocated_mib'] for v in rows)}
            for key,value in reference.items():
                np.testing.assert_allclose(summary['methods'][method][str(batch)][key],value,rtol=1e-12,atol=1e-12)
    for path, value in config['source_sha256'].items():
        assert file_sha256(Path(path)) == value
    checks = summary['checks']
    assert checks['states_unchanged'] and checks['sources_unchanged']
    assert max(checks['live_variant_score_max_errors'].values()) <= 1e-12 and checks['cached_A_score_max_error'] <= 1e-12
    assert checks['cached_C_score_max_abs_difference'] <= 1e-12
    assert max(checks['live_reference_score_max_abs_differences'].values()) <= 1e-10
    assert checks['live_predictions_agree_between_methods'] and checks['threshold_decisions_match_reference']
    split_path = next(Path(p) for p in config['source_sha256'] if p.endswith('cifar10-seed42.json'))
    ids = np.load(run_path/'timing-original-ids.npy',allow_pickle=False)
    np.testing.assert_array_equal(ids,base.read_json(split_path)['indices']['reliability_train'][:1024])
    result = {'status': 'passed', 'run': str(run_path), 'groups': len(raw), 'timed_calls': total_calls,
        'source_files': len(config['source_sha256']), 'recomputed_all_summaries': True,
        'audit_source_sha256': file_sha256(Path(__file__).resolve())}
    write_json(output/'audit.json',result)
    finalize(output,result.copy(),trajectory)
    print(json.dumps(result,indent=2)); print(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--audit-run',type=Path)
    args=parser.parse_args()
    kind='audit' if args.audit_run else ('smoke' if args.smoke else 'benchmark')
    output=ROOT/'outputs'/f'rm-variants-cost-{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True,exist_ok=False)
    trajectory=Trajectory(output)
    try:
        with threadpool_limits(limits=1,user_api='blas'):
            if args.audit_run:
                audit(args.audit_run.resolve(),output,trajectory)
            else:
                run(args,output,trajectory)
    except Exception as exc:
        trajectory.add('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
