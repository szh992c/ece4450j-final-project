"""Round14 dynamic-size provenance, paired views and declared checkpoint loading."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .augmentation import apply_augmentation, make_augmentation_plan
from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .experiment_utils import verify_run
from .models import build_classifier
from .round14_data import array_digest, read_json, verify_split
from .round14_execution import inference_precision, verify_completed, verify_sources
from .round14_reliability import AUGMENTATION_SEED, MEMBER_ROLES, PipelineRuntime, lr_score
from .independent_model_reliability import auxiliary_signals
from .reliability_features import make_reliability_features


ROOT = Path(__file__).resolve().parents[1]
RECORD_SCHEMA = 'round14-three-member-paired-records-v1'


def source_manifest(sources, full=False):
    if full:
        verify_run(sources)
    summary = read_json(sources / 'summary.json')
    manifest = read_json(sources / 'manifest.json')
    if digest(sources / 'manifest.json') != summary['manifest_sha256']:
        raise ValueError('Sealed data source manifest changed.')
    return manifest


def check_source_files(sources, names):
    manifest = source_manifest(sources)
    for name in names:
        if digest(sources / name) != manifest[name]:
            raise ValueError(f'Sealed source data changed: {name}')


def paired_images(pixels, ids):
    """CPU decoded float32 [0,1], exactly the historical paired perturbation."""
    if pixels.shape != (len(ids), 32, 32, 3) or pixels.dtype != np.uint8:
        raise ValueError('Require aligned RGB32 originals for paired views.')
    clean = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32) / 255
    augmented = np.stack([apply_augmentation(image, make_augmentation_plan(int(i), AUGMENTATION_SEED)).numpy()
                          for image, i in zip(pixels, ids)])
    return np.stack((clean, augmented))


def source_rows(sources, domain):
    if domain in ('fit', 'holdout'):
        check_source_files(sources, ['split-manifest.json', 'cifar-pixels.npy', 'cifar-origins.npz'])
        split = read_json(sources / 'split-manifest.json')
        ids = np.array(verify_split(split)[domain], np.int64)
        pixels = np.load(sources / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False)[ids]
        with np.load(sources / 'cifar-origins.npz', allow_pickle=False) as saved:
            targets, groups = saved['targets'][ids], saved['groups'][ids]
        return pixels, ids, targets, groups
    if domain.startswith('cinic-') or domain == 'stl':
        part = domain.split('-')[-1]
        name = f'cinic-{part}-included.json' if domain.startswith('cinic-') else 'stl-included.json'
        filename = 'cinic-pixels.npy' if domain.startswith('cinic-') else 'stl-pixels.npy'
        check_source_files(sources, [name, filename])
        if domain == 'stl' and not read_json(sources / 'summary.json')['stl_scoring_allowed']:
            raise ValueError('STL source minimum independent-group gate failed before scoring.')
        rows = read_json(sources / name)
        ids = np.array([r['original_id'] for r in rows], np.int64)
        targets = np.array([r['label'] for r in rows], np.int64)
        groups = np.array([r['group_id'] for r in rows], np.int64)
        pixels = np.load(sources / filename, mmap_mode='r', allow_pickle=False)[[r['pixel_row'] for r in rows]]
        return pixels, ids, targets, groups
    if domain == 'cifar-clean':
        check_source_files(sources, ['cifar-pixels.npy', 'cifar-origins.npz'])
        ids = np.arange(50000, 60000, dtype=np.int64)
        pixels = np.load(sources / 'cifar-pixels.npy', mmap_mode='r', allow_pickle=False)[ids]
        with np.load(sources / 'cifar-origins.npz', allow_pickle=False) as saved:
            targets, groups = saved['targets'][ids], saved['groups'][ids]
        return pixels, ids, targets, groups
    raise ValueError('Unknown round14 source domain.')


def load_members(training, group):
    members, summaries, states = {}, {}, {}
    for index, role in enumerate(MEMBER_ROLES):
        seed = 100 * group + 42 + index
        directory = training / f'group-{group}' / f'{role}-{seed}'
        summary = verify_run(directory)
        if (summary['seed'] != seed or summary['role'] != role or summary['group'] != group
                or summary['epochs'] != 200 or summary['kind'] != 'round14-trained-member-v1'):
            raise ValueError('Checkpoint does not match an approved complete round14 member.')
        checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
        config = read_json(directory / 'config.json')
        if (checkpoint['epoch'] != summary['best_epoch'] or checkpoint['validation'] != summary['validation']
                or digest(directory / 'best.pt') != summary['checkpoint_sha256']
                or checkpoint['config'] != config or config['split_sha256'] != summary['split_sha256']
                or config['seed'] != seed or config['group'] != group or config['role'] != role
                or config['train_samples'] != summary['train_samples']
                or config['validation_samples'] != summary['validation_samples']):
            raise ValueError('Model best checkpoint does not match its sealed training summary.')
        model = build_classifier().to('cuda')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        members[role] = model.eval().requires_grad_(False)
        summaries[role], states[role] = summary, checkpoint['model_state_dict']
    return members, summaries, states


def frozen_runtime(training, fitting, group):
    seal = verify_completed(fitting)
    if seal['kind'] != 'round14-all-five-pre-scoring-seal-v1' or seal['members'] != 15:
        raise ValueError('Inference requires the complete pre-scoring seal.')
    verify_sources(seal['source_sha256'])
    if read_json(fitting / 'config.json')['inference_precision'] != inference_precision():
        raise ValueError('Frozen fitting inference precision differs from the deployed/timing recipe.')
    if digest(training / 'manifest.json') != seal['training_manifest_sha256']:
        raise ValueError('Training members changed after all-five sealing.')
    if digest(training / 'summary.json') != seal['training_summary_sha256']:
        raise ValueError('Training summary changed after all-five sealing.')
    for name, expected in seal['training_member_summaries'].items():
        if digest(training / name) != expected:
            raise ValueError('Training member summary changed after all-five sealing.')
    models_dir = fitting / f'group-{group}'
    summary = verify_completed(models_dir)
    if (summary['group'] != group or summary['split_sha256'] != seal['split_sha256']
            or digest(models_dir / 'manifest.json') != seal['group_manifests'][f'group-{group}']):
        raise ValueError('Fitted group differs from the pre-scoring seal.')
    calibration = read_json(models_dir / 'calibration.json')
    expected = summary['checkpoints_sha256']
    if calibration['checkpoint_sha256'] != expected:
        raise ValueError('Calibration checkpoint binding changed.')
    bundles = {name: joblib.load(models_dir / f'{name}.joblib') for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B')}
    for bundle in bundles.values():
        if bundle['split_sha256'] != seal['split_sha256'] or bundle['primary_seed'] != 100 * group + 42:
            raise ValueError('Reliability bundle split/member differs from the pre-scoring seal.')
    members, summaries, states = load_members(training, group)
    if ({role: row['checkpoint_sha256'] for role, row in summaries.items()} != expected
            or any(row['split_sha256'] != seal['split_sha256'] for row in summaries.values())):
        raise ValueError('Loaded weights differ from the fitted/calibrated member bindings.')
    runtime = PipelineRuntime(members, bundles, calibration['call_threshold'], calibration['cutoffs'])
    return runtime, summaries, states


def collect_records(runtime, images, ids, targets, groups, provenance, progress=None):
    if images.shape != (2, len(ids), 3, 32, 32) or targets.shape != ids.shape or groups.shape != ids.shape:
        raise ValueError('Paired extraction views, IDs, labels and groups must align.')
    n = len(ids)
    logits, pooled = np.empty((3, 2, n, 10), np.float32), np.empty((2, n, 512), np.float32)
    deployed = hasattr(runtime, 'threshold')
    if deployed:
        conditional_scores = np.empty((2, 2, n), np.float64)
        conditional_logits = np.zeros((2, 2, n, 10), np.float32)
        conditional_called = np.zeros((2, n), bool)
    for view in range(2):
        for start in range(0, n, 128):
            stop = min(n, start + 128)
            z, h = runtime.collect(torch.from_numpy(images[view, start:stop]))
            logits[:, view, start:stop], pooled[view, start:stop] = z, h
            if deployed:
                base = make_reliability_features(z[0], h)
                r0, _ = lr_score(runtime.bundles['R0'], base)
                called = r0 > runtime.threshold
                conditional_called[view, start:stop] = called
                x = runtime.preprocess(torch.from_numpy(images[view, start:stop]))
                for member, suffix in enumerate(('A', 'B')):
                    score = r0.copy()
                    if called.any():
                        rows = torch.as_tensor(np.flatnonzero(called), device=runtime.device)
                        with torch.inference_mode():
                            actual = runtime.members['aux-' + suffix](x.index_select(0, rows)).cpu().numpy()
                        conditional_logits[member, view, start:stop][called] = actual
                        values = np.column_stack((base[called], auxiliary_signals(z[0, called], actual)))
                        score[called], _ = lr_score(runtime.bundles['R1-' + suffix], values)
                    conditional_scores[member, view, start:stop] = score
            if progress is not None and (stop % 4096 == 0 or stop == n):
                progress(view, stop)
    if not np.isfinite(logits).all() or not np.isfinite(pooled).all():
        raise FloatingPointError('Nonfinite paired logits/pooled features.')
    main = runtime.members['main']
    projected = pooled.astype(np.float64) @ main.fc.weight.detach().cpu().numpy().astype(np.float64).T
    projected += main.fc.bias.detach().cpu().numpy()
    np.testing.assert_allclose(logits[0], projected, rtol=2e-5, atol=2e-5)
    return {'ids': ids, 'targets': targets, 'groups': groups, 'logits': logits, 'pooled': pooled,
            **({'conditional_scores': conditional_scores, 'conditional_logits': conditional_logits,
                'conditional_called': conditional_called} if deployed else {}),
            'metadata': {**provenance, 'schema': RECORD_SCHEMA, 'samples': n,
                         'member_roles': list(MEMBER_ROLES), 'augmentation_seed': AUGMENTATION_SEED,
                         'ids_sha256': array_digest(ids), 'targets_sha256': array_digest(targets),
                         'images_sha256': array_digest(images), 'fc_projection_verified': True,
                         'actual_selected_auxiliary_forward': deployed}}


def collect_conditional(runtime, images, records):
    """Replay only the selected auxiliary rows against already frozen main records."""
    n = len(records['ids'])
    scores = np.empty((2, 2, n), np.float64)
    logits = np.zeros((2, 2, n, 10), np.float32)
    calls = np.zeros((2, n), bool)
    for view in range(2):
        for start in range(0, n, 128):
            stop = min(start + 128, n)
            main = records['logits'][0, view, start:stop]
            base = make_reliability_features(main, records['pooled'][view, start:stop])
            r0, _ = lr_score(runtime.bundles['R0'], base)
            called = r0 > runtime.threshold
            calls[view, start:stop] = called
            x = runtime.preprocess(torch.from_numpy(images[view, start:stop]))
            for member, suffix in enumerate(('A', 'B')):
                score = r0.copy()
                if called.any():
                    rows = torch.as_tensor(np.flatnonzero(called), device=runtime.device)
                    with torch.inference_mode():
                        actual = runtime.members['aux-' + suffix](x.index_select(0, rows)).cpu().numpy()
                    logits[member, view, start:stop][called] = actual
                    values = np.column_stack((base[called], auxiliary_signals(main[called], actual)))
                    score[called], _ = lr_score(runtime.bundles['R1-' + suffix], values)
                scores[member, view, start:stop] = score
    records.update(conditional_scores=scores, conditional_logits=logits, conditional_called=calls)
    records['metadata']['actual_selected_auxiliary_forward'] = True
    return records


def save_records(path, records):
    arrays = {name: records[name] for name in ('ids', 'targets', 'groups', 'logits', 'pooled')}
    if 'conditional_scores' in records:
        arrays.update({name: records[name] for name in ('conditional_scores', 'conditional_logits', 'conditional_called')})
    metadata = {**records['metadata'], 'arrays_sha256': {name: array_digest(value) for name, value in arrays.items()}}
    np.savez_compressed(path, **arrays, metadata_json=np.array(json.dumps(metadata, allow_nan=False)))


def load_records(path):
    with np.load(path, allow_pickle=False) as saved:
        records = {name: saved[name].copy() for name in ('ids', 'targets', 'groups', 'logits', 'pooled')}
        metadata = json.loads(saved['metadata_json'].item())
        if metadata.get('actual_selected_auxiliary_forward'):
            records.update({name: saved[name].copy() for name in ('conditional_scores', 'conditional_logits', 'conditional_called')})
    n = metadata['samples']
    if (metadata['schema'] != RECORD_SCHEMA or records['ids'].shape != (n,)
            or records['logits'].shape != (3, 2, n, 10) or records['pooled'].shape != (2, n, 512)
            or len(np.unique(records['ids'])) != n
            or metadata['arrays_sha256'] != {name: array_digest(value) for name, value in records.items()}):
        raise ValueError('Dynamic paired cache shape/IDs/source-array digest mismatch.')
    records['metadata'] = metadata
    return records


def verify_member_states(runtime, states):
    for role, model in runtime.members.items():
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor.cpu(), states[role][name]):
                raise RuntimeError('Inference modified a frozen classifier or BatchNorm state.')
