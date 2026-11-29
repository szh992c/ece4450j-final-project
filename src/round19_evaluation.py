"""Frozen evaluation, high-confidence counts and paired decision audits."""

from datetime import datetime

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from torchvision.datasets import CIFAR10

from scripts.train_ensemble_member import state_digest
from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .deep_ensemble import normalize_cifar
from .experiment_utils import verify_run
from .final_data import CONDITIONS, condition_dataset, validate_labels, verify_corruption_files
from .rm_evaluation import calibration_ece
from .round14_data import array_digest, read_json
from .round14_execution import gpu_settings, inference_precision
from .round14_pipeline import source_rows
from .round15_execution import ROOT, SOURCES, bindings, load_npz, save_npz
from .round17_evaluation import validation_images
from .round17_training import training_data
from .round19_training import ROUND17, finish, stage, training_bindings
from .sure_round19 import HIGH_THRESHOLDS, SEEDS, VARIANTS, build_variant, selective_forward


METHODS = (*VARIANTS, 'selective_msp')
DEV = ('validation-clean', 'validation-augmented')
HISTORY = ('test-clean', *CONDITIONS[1:])
ROUND18 = ROOT / 'outputs/experiments/round18/runs/pilot-20261129-delivery'


def checkpoint_bindings(root):
    reference = read_json(root / 'baseline.json')
    models = {}
    for seed in SEEDS:
        histories = {}
        for variant in VARIANTS:
            folder = (ROOT / reference[str(seed)]['directory'] if variant == 'sure'
                      else root / f'training/{variant}/seed-{seed}')
            summary = verify_run(folder)
            if (summary['variant'] != variant or summary['seed'] != seed or summary['epochs'] != 60
                    or digest(folder / 'best.pt') != summary['checkpoint_sha256']):
                raise ValueError('Evaluation requires the selected checkpoint for the complete declared matrix.')
            if variant == 'sure' and digest(folder / 'summary.json') != reference[str(seed)]['summary_sha256']:
                raise ValueError('Reused baseline provenance changed before evaluation.')
            if variant != 'sure' and read_json(folder / 'config.json')['source_sha256'] != training_bindings():
                raise ValueError('A round19 training source changed before evaluation.')
            models[f'{variant}/{seed}'] = {
                'directory': folder.relative_to(ROOT).as_posix(), 'sha256': summary['checkpoint_sha256'],
                'training_seconds': summary['training_seconds'], 'reused': variant == 'sure',
                'selected_epoch': summary['selected_epoch'] if variant == 'sure' else summary['epoch'],
            }
            histories[variant] = read_json(folder / 'history.json')
        for variant in VARIANTS[1:]:
            for a, b in zip(histories['sure'], histories[variant], strict=True):
                for stream in ('order', 'weak', 'swa_order', 'swa_weak', 'mixup_beta', 'mixup_permutation'):
                    if a['rng_after_epoch'][stream] != b['rng_after_epoch'][stream]:
                        raise ValueError(f'Diverged sampling stream {variant}/{seed}/{b["epoch"]}/{stream}')
                for field in ('indices', 'weak'):
                    if a['train']['first_batch_sha256'][field] != b['train']['first_batch_sha256'][field]:
                        raise ValueError(f'Diverged first training batch {variant}/{seed}/{b["epoch"]}/{field}')
    return models


def evaluation_inputs():
    data, labels, groups, _, ids = training_data('pilot', 12000)
    dev_views = validation_images(data.data[ids], ids)
    dev = {key: (view, ids, labels[ids], groups[ids]) for key, view in zip(DEV, dev_views)}
    verify_run(ROUND18)
    sample = read_json(ROUND18 / 'sample-ids.json')
    pixels, test_ids, targets, test_groups = source_rows(SOURCES, 'cifar-clean')
    original = CIFAR10(ROOT / 'data', train=False, download=False)
    np.testing.assert_array_equal(pixels, original.data)
    np.testing.assert_array_equal(targets, original.targets)
    rows = np.asarray(sample['test_cifar_rows'], np.int64)
    for name, values in [('ids', test_ids), ('targets', targets), ('groups', test_groups)]:
        np.testing.assert_array_equal(sample['clean'][name], values[rows])
    np.testing.assert_array_equal(np.bincount(targets[rows], minlength=10), np.full(10, 200))
    if len(np.unique(rows)) != 2000:
        raise ValueError('Expected 2,000 distinct historical test originals.')
    directory = ROOT / 'data/cifar10-c'
    pre_sliced, _, hashes = verify_corruption_files(directory)
    validate_labels(np.load(directory / 'labels.npy', allow_pickle=False), targets)
    common = test_ids[rows], targets[rows], test_groups[rows]
    history = {'test-clean': (np.ascontiguousarray(pixels[rows].transpose(0, 3, 1, 2)), *common)}
    for name in HISTORY[1:]:
        kind, severity = name.rsplit('-', 1)
        dataset = condition_dataset(directory, kind, int(severity), targets, pre_sliced)
        x = np.ascontiguousarray(dataset.pixels[rows].transpose(0, 3, 1, 2))
        history[name] = x, *common
    return {**dev, **history}, hashes


@torch.inference_mode()
def predict(model, pixels, selective):
    outputs, choices = [], []
    for begin in range(0, len(pixels), 128):
        x = torch.as_tensor(pixels[begin:begin + 128])
        x = normalize_cifar(x) if x.dtype == torch.uint8 else (x - .5) / .5
        x = x.to('cuda', dtype=torch.float32)
        if selective:
            z, gate = selective_forward(model, x)
            choices.append(gate.sigmoid().cpu().numpy())
        else:
            z = model(x)
        outputs.append(z.cpu().numpy())
    return np.concatenate(outputs), np.concatenate(choices) if choices else None


def classify(ids, labels, logits, gate=None):
    probability = softmax(logits.astype(np.float64), axis=1)
    prediction = probability.argmax(1)
    errors = prediction != labels
    confidence = probability.max(1)
    scores = 1. - (confidence if gate is None else gate.astype(np.float64))
    if not np.isfinite(scores).all() or not np.isfinite(probability).all():
        raise FloatingPointError('Nonfinite prediction at evaluation.')
    order = np.lexsort((tie_keys(ids), scores))
    keep = (9 * len(ids) + 9) // 10
    accepted = np.zeros(len(ids), bool)
    accepted[order[:keep]] = True
    curve = errors[order].cumsum() / np.arange(1, len(ids) + 1)
    stats = {'N': len(ids), 'accuracy': float((~errors).mean()),
             'ece15': calibration_ece(~errors, confidence),
             'auroc': float(roc_auc_score(errors, scores)) if len(np.unique(errors)) == 2 else None,
             'risk90': float(curve[keep - 1]), 'aurc': float(curve.mean()),
             'accepted': keep, 'accepted_errors': int((errors & accepted).sum())}
    for threshold in HIGH_THRESHOLDS:
        high = confidence >= threshold
        h, e = int(high.sum()), int((high & errors).sum())
        stats[f'high_{threshold}'] = {'H': h, 'E': e, 'E/N': e / len(ids), 'H/N': h / len(ids),
                                     'E/H': e / h if h else None,
                                     'accepted_high_errors': int((high & errors & accepted).sum())}
    return stats, {'prediction': prediction, 'msp': confidence, 'errors': errors,
                   'scores': scores, 'accepted': accepted, 'curve': curve}


def audit_saved(path, rows):
    """Independent point check using saved logits, Python ordering and NumPy counts."""
    arrays, _ = load_npz(path)
    ids, labels = arrays['ids'], arrays['targets']
    z = arrays['logits'].astype(np.float64)
    pred = z.argmax(1)
    error = pred != labels
    msp = 1. / np.exp(z - z.max(1, keepdims=True)).sum(1)
    keys = tie_keys(ids)
    n = len(ids)
    keep = (9 * n + 9) // 10
    for method, stats in rows.items():
        score = 1. - (arrays['selection'].astype(np.float64) if method == 'selective' else arrays['msp'])
        order = sorted(range(n), key=lambda i: (score[i], keys[i]))
        accepted = np.isin(np.arange(n), order[:keep])
        np.testing.assert_array_equal(pred, arrays['prediction'])
        np.testing.assert_array_equal(error, arrays['errors'])
        np.testing.assert_allclose(msp, arrays['msp'], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(score, arrays[f'{method}_scores'])
        np.testing.assert_array_equal(accepted, arrays[f'{method}_accepted'])
        np.testing.assert_array_equal(error[order].cumsum() / np.arange(1, n + 1), arrays[f'{method}_curve'])
        assert stats['risk90'] == np.count_nonzero(accepted & error) / keep
        assert stats['accepted_errors'] == np.count_nonzero(accepted & error)
        assert stats['accuracy'] == np.count_nonzero(~error) / n
        for threshold in HIGH_THRESHOLDS:
            row = stats[f'high_{threshold}']
            high = msp >= threshold
            h, e = int(np.count_nonzero(high)), int(np.count_nonzero(high & error))
            assert (h, e, e / n, h / n, e / h if h else None, int(np.count_nonzero(high & error & accepted))) == (
                row['H'], row['E'], row['E/N'], row['H/N'], row['E/H'], row['accepted_high_errors'])
        if error.any() and not error.all():
            negatives = np.sort(score[~error])
            lower = np.searchsorted(negatives, score[error], side='left')
            upper = np.searchsorted(negatives, score[error], side='right')
            np.testing.assert_allclose(stats['auroc'], (lower + upper).mean() / (2 * len(negatives)), atol=1e-15)
    return arrays


def evaluate(root):
    from .round19_report import finish_analysis

    output = root / 'evaluation'
    if output.exists() and not (output / 'summary.json').is_file():
        # A failed attempt stays intact, including any useful audited predictions.
        completed = sorted(p for p in root.glob('evaluation-retry-*') if (p / 'summary.json').is_file())
        output = (completed[-1] if completed else
                  root / datetime.now().strftime('evaluation-retry-%Y%m%d-%H%M%S-%f'))
    gpu_settings()
    bound = checkpoint_bindings(root)
    inputs, hashes = evaluation_inputs()
    config = {'kind': 'round19-evaluation-v1', 'precision': inference_precision(), 'checkpoints': bound,
              'corruption_sha256': hashes, 'sample_manifest_sha256': digest(ROUND18 / 'sample-ids.json'),
              'input_sha256': {k: array_digest(v[0]) for k, v in inputs.items()},
              'source_sha256': {**training_bindings(), **bindings(ROOT / p for p in (
                  'src/round19_evaluation.py', 'src/round19_report.py', 'src/round19_statistics.py',
                  'src/final_data.py', 'src/rm_evaluation.py', 'src/cross_layer_reliability.py',
                  'src/augmentation.py', 'src/round14_execution.py', 'src/round16_evaluation.py'))}}
    if (output / 'summary.json').exists():
        if config != read_json(output / 'config.json'):
            raise ValueError('Completed evaluation is bound to a different configuration.')
        return verify_run(output)
    trajectory = stage(output, config)
    records = {}
    try:
        for seed in SEEDS:
            for variant in VARIANTS:
                info = bound[f'{variant}/{seed}']
                checkpoint = ROOT / info['directory'] / 'best.pt'
                if digest(checkpoint) != info['sha256']:
                    raise ValueError('Checkpoint changed during evaluation.')
                saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
                model = build_variant(variant, seed).eval().requires_grad_(False).to('cuda')
                model.load_state_dict(saved['model_state_dict'], strict=True)
                before = state_digest(model.state_dict())
                folder = output / f'seed-{seed}' / variant
                folder.mkdir(parents=True)
                if variant == 'sure':
                    prior = ROUND17 / f'evaluation/sure/seed-{seed}'
                    verify_run(prior)
                    prior_logits, metadata = load_npz(prior / 'logits.npz')
                    if metadata['checkpoint_sha256'] != info['sha256']:
                        raise ValueError('Historical baseline evaluation bound to a different checkpoint.')
                for condition, (pixels, ids, labels, groups) in inputs.items():
                    logits, gate = predict(model, pixels, variant == 'selective')
                    if variant == 'sure' and condition in DEV:
                        np.testing.assert_array_equal(ids, prior_logits['ids'])
                        np.testing.assert_array_equal(labels, prior_logits['targets'])
                        np.testing.assert_array_equal(logits, prior_logits['logits'][DEV.index(condition)])
                    stats, decisions = classify(ids, labels, logits, gate)
                    arrays = {'ids': ids, 'targets': labels, 'groups': groups, 'logits': logits,
                              **{k: decisions[k] for k in ('prediction', 'errors', 'msp')}}
                    rows = {variant: stats}
                    for k in ('scores', 'accepted', 'curve'):
                        arrays[f'{variant}_{k}'] = decisions[k]
                    if gate is not None:
                        arrays['selection'] = gate
                        extra, extra_decisions = classify(ids, labels, logits)
                        rows['selective_msp'] = extra
                        for k in ('scores', 'accepted', 'curve'):
                            arrays[f'selective_msp_{k}'] = extra_decisions[k]
                    path = folder / f'{condition}.npz'
                    save_npz(path, arrays, {'checkpoint_sha256': info['sha256'], 'condition': condition})
                    checked = audit_saved(path, rows)
                    for method, row in rows.items():
                        records[seed, condition, method] = row, checked
                if state_digest(model.state_dict()) != before:
                    raise ValueError('Evaluation modified the checkpoint.')
                del model
                trajectory.add('model_evaluated', variant=variant, seed=seed)
                print(f'Evaluated and audited {variant}/{seed}.', flush=True)
        result = finish_analysis(output, records, bound)
        return finish(output, config, result, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise
