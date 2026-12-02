"""Fixed Round25 looped-CNN training, frozen-head fitting, evaluation and reporting."""

import ctypes
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from torchvision.datasets import CIFAR10

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .deep_ensemble import gpu_cifar_augmentation, normalize_cifar
from .evaluate_baselines import file_sha256, write_csv, write_json
from .experiment_utils import Trajectory, finalize, verify_run
from .final_data import CONDITIONS
from .loop_cnn_round25 import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, CHANNELS, HEADS, RESOLUTIONS,
                              SEEDS, VARIANTS, accuracy_intervals, architecture_audit,
                              build_model, forward_macs, group_resample_weights, parameter_count)
from .rm_evaluation import calibration_ece
from .round15_execution import ROOT, SOURCES, WakeGuard, bindings, load_npz, save_npz
from .round17_training import configure_gpu, training_data
from .round19_evaluation import ROUND18, classify, evaluation_inputs
from .round14_data import array_digest, read_json
from .round14_execution import gpu_settings


BASE = ROOT / 'outputs/experiments/round25'
DOCS = ROOT / 'docs/experiments/round25'
PLAN = DOCS / 'plan.md'
SHIFTED = CONDITIONS[1:]
METHODS = tuple(f'{variant}-{head}' for variant in VARIANTS for head in HEADS)
RECIPE = {'epochs': 60, 'batch_size': 128, 'lr': .1, 'momentum': .9, 'weight_decay': .0005,
          'cosine_T_max': 60, 'smoke_epochs': 2}


def source_paths():
    return [PLAN, ROOT / 'src/loop_cnn_round25.py', ROOT / 'src/round25_pipeline.py',
            ROOT / 'scripts/run_loop_cnn_round25.py', ROOT / 'tests/test_loop_cnn_round25.py',
            ROOT / 'src/round15_execution.py', ROOT / 'src/round17_training.py',
            ROOT / 'src/round19_evaluation.py', ROOT / 'src/deep_ensemble.py',
            ROOT / 'src/final_data.py', ROOT / 'src/rm_evaluation.py',
            ROOT / 'src/round14_data.py', ROOT / 'src/round14_execution.py',
            ROOT / 'src/experiment_utils.py', ROOT / 'requirements.txt']


def bounded(path):
    path = Path(path).absolute()
    if path == BASE or not path.is_relative_to(BASE) or not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Round25 outputs must stay inside outputs/experiments/round25.')
    return path.resolve()


def start_stage(output, config, resume=False):
    output = bounded(output)
    if output.exists():
        if not resume or (output / 'summary.json').is_file():
            raise FileExistsError(f'Completed or undeclared Round25 evidence exists: {output}')
        if read_json(output / 'config.json') != config:
            raise ValueError(f'Round25 recovery configuration changed: {output}')
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', config)
        source_dir = output / 'source'
        source_dir.mkdir()
        for name, expected in config['source_sha256'].items():
            target = source_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
            if digest(target) != expected:
                raise ValueError(f'Round25 source snapshot changed: {name}')
    trajectory = Trajectory(output)
    if trajectory.path.exists():
        rows = [json.loads(row) for row in trajectory.path.read_text(encoding='utf-8').splitlines()]
        trajectory.sequence = max((row['sequence'] for row in rows), default=0)
    return trajectory


def finish_stage(output, config, summary, trajectory):
    finalize(output, summary, trajectory)
    return verify_run(output)


def training_config(variant, seed, smoke):
    audit = architecture_audit(seed)
    data, targets, groups, train_ids, validation_ids = training_data('smoke' if smoke else 'pilot', 12000)
    arrays = {'train_ids': train_ids, 'validation_ids': validation_ids,
              'train_targets': targets[train_ids], 'validation_targets': targets[validation_ids],
              'train_groups': groups[train_ids], 'validation_groups': groups[validation_ids]}
    recipe = {**RECIPE, 'epochs': RECIPE['smoke_epochs'] if smoke else RECIPE['epochs'],
              'cosine_T_max': RECIPE['smoke_epochs'] if smoke else RECIPE['cosine_T_max']}
    return data, targets, groups, train_ids, validation_ids, {
        'kind': 'round25-smoke-training-v1' if smoke else 'round25-pilot-training-v1',
        'variant': variant, 'seed': seed, 'architecture': 'Round25 small residual CNN',
        'recipe': recipe, 'audit': audit,
        'data': {name: array_digest(value) for name, value in arrays.items()},
        'split_sha256': digest(SOURCES / 'split-manifest.json'),
        'train_samples': len(train_ids), 'validation_samples': len(validation_ids),
        'source_sha256': bindings(source_paths()),
        'precision': 'float32', 'normalization': {'mean': [.5] * 3, 'std': [.5] * 3, 'range': [-1, 1]},
        'augmentation': {'padding': 4, 'crop': 32, 'horizontal_flip': .5},
        'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
    }, arrays


def device_arrays(data, targets, train_ids, validation_ids):
    train_pixels = np.ascontiguousarray(data.data[train_ids].transpose(0, 3, 1, 2))
    validation_pixels = np.ascontiguousarray(data.data[validation_ids].transpose(0, 3, 1, 2))
    return (torch.as_tensor(train_pixels, device='cuda'), torch.as_tensor(targets[train_ids], device='cuda'),
            torch.as_tensor(validation_pixels, device='cuda'), torch.as_tensor(targets[validation_ids], device='cuda'))


def first_batch_record(pixels, generator):
    state = generator.get_state()
    values = gpu_cifar_augmentation(pixels[:128], generator)
    generator.set_state(state)
    return array_digest(values.cpu().numpy())


@torch.inference_mode()
def validation_metrics(model, pixels, labels, batch_size=128):
    model.eval()
    total = 0.
    correct = 0
    logits = []
    for begin in range(0, len(pixels), batch_size):
        z = model(normalize_cifar(pixels[begin:begin + batch_size]))
        total += float(torch.nn.functional.cross_entropy(z, labels[begin:begin + batch_size])) * len(z)
        correct += int((z.argmax(1) == labels[begin:begin + batch_size]).sum())
        logits.append(z.cpu().numpy())
    return {'loss': total / len(pixels), 'accuracy': correct / len(pixels),
            'samples': len(pixels)}, np.concatenate(logits)


def train(output, variant, seed, smoke=False, stop_after=None, data_info=None):
    if not torch.cuda.is_available():
        raise RuntimeError('Round25 training requires CUDA.')
    if data_info is None:
        data_info = training_config(variant, seed, smoke)
    else:
        data_info = training_config(variant, seed, smoke)
    data, targets, groups, train_ids, validation_ids, config, arrays = data_info
    if (output / 'summary.json').is_file():
        if read_json(output / 'config.json') != config:
            raise ValueError(f'Completed Round25 training config changed: {output}')
        return verify_run(output)
    resume = (output / 'resume.pt').is_file()
    trajectory = start_stage(output, config, resume=resume)
    configure_gpu(seed)
    model = build_model(variant, seed).to('cuda')
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe_lr(config), momentum=config['recipe']['momentum'],
                                weight_decay=config['recipe']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['recipe']['cosine_T_max'])
    generator = torch.Generator(device='cuda').manual_seed(seed + 20261205)
    train_pixels, train_labels, valid_pixels, valid_labels = device_arrays(data, targets, train_ids, validation_ids)
    epoch, history = 0, []
    if resume:
        saved = torch.load(output / 'resume.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(saved['model_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        generator.set_state(saved['generator'].cpu())
        epoch, history = saved['epoch'], saved['history']
        if history != read_json(output / 'history.json'):
            raise ValueError('Recovered Round25 history changed.')
    else:
        save_npz(output / 'training-ids.npz', arrays, {'split_sha256': config['split_sha256']})
        write_json(output / 'history.json', history)
        write_json(output / 'verification.json', {'first_batch_sha256': first_batch_record(train_pixels, generator),
                                                   'variant_state_digest': array_digest(
                                                       np.concatenate([value.detach().cpu().numpy().ravel()
                                                                       for value in model.state_dict().values()]))})
    trajectory.add('started' if not resume else 'resumed', variant=variant, seed=seed, epoch=epoch)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        for epoch in range(epoch + 1, config['recipe']['epochs'] + 1):
            begin_time = time.perf_counter()
            model.train()
            order = torch.randperm(len(train_pixels), generator=generator, device='cuda')
            loss_sum, correct, seen = 0., 0, 0
            for begin in range(0, len(order), config['recipe']['batch_size']):
                rows = order[begin:begin + config['recipe']['batch_size']]
                images = gpu_cifar_augmentation(train_pixels[rows], generator)
                labels = train_labels[rows]
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(rows)
                correct += int((logits.argmax(1) == labels).sum())
                seen += len(rows)
            scheduler.step()
            validation, _ = validation_metrics(model, valid_pixels, valid_labels, config['recipe']['batch_size'])
            record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
                      'train': {'loss': loss_sum / seen, 'accuracy': correct / seen, 'samples': seen},
                      'validation': validation, 'seconds': time.perf_counter() - begin_time}
            history.append(record)
            write_json(output / 'history.json', history)
            trajectory.add('epoch', **record)
            if epoch % 5 == 0 or epoch == config['recipe']['epochs'] or epoch == stop_after:
                torch.save({'model_state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(), 'generator': generator.get_state().cpu(),
                            'epoch': epoch, 'history': history, 'config': config}, output / 'resume.pt')
            print(f'Round25 {variant}/{seed} epoch {epoch}/{config["recipe"]["epochs"]} '
                  f'train={record["train"]["accuracy"]:.4f} valid={validation["accuracy"]:.4f}', flush=True)
            if epoch == stop_after and epoch < config['recipe']['epochs']:
                trajectory.add('intentional_stop', epoch=epoch)
                return None
        torch.save({'model_state_dict': model.state_dict(), 'epoch': config['recipe']['epochs'],
                    'config': config, 'validation': validation}, output / 'best.pt')
        loaded = torch.load(output / 'best.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(loaded['model_state_dict'], strict=True)
        replay, _ = validation_metrics(model, valid_pixels, valid_labels, config['recipe']['batch_size'])
        if replay != loaded['validation']:
            raise ValueError(f'Round25 final checkpoint replay changed: {variant}/{seed}')
        return finish_stage(output, config, {
            'kind': config['kind'], 'variant': variant, 'seed': seed, 'epochs': len(history),
            'selected_epoch': config['recipe']['epochs'], 'validation': replay,
            'checkpoint_sha256': file_sha256(output / 'best.pt'),
            'training_seconds': sum(row['seconds'] for row in history),
            'peak_cuda_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'parameter_count': parameter_count(model), 'macs': forward_macs(variant),
        }, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc), epoch=epoch)
        raise


def recipe_lr(config):
    return config['recipe']['lr']


def preflight(root):
    root = bounded(root)
    output = root / 'smoke'
    if (output / 'verification.json').is_file() and not (output / 'summary.json').is_file():
        write_json(output / 'verification.json', read_json(output / 'verification.json'))
    if not (output / 'summary.json').is_file():
        output.mkdir(parents=True, exist_ok=True)
        smoke_data = training_config('A', 142, True)
        results = {}
        for variant in VARIANTS:
            results[variant] = train(output / variant, variant, 142, smoke=True, data_info=smoke_data)
        write_json(output / 'summary.json', {'kind': 'round25-smoke-matrix-v1', 'results': results,
                                             'source_sha256': bindings(source_paths())})
    recover = root / 'smoke-recovery'
    data_info = training_config('A', 142, True)
    stopped = recover / 'A'
    if not (stopped / 'summary.json').is_file() and not (stopped / 'resume.pt').is_file():
        train(stopped, 'A', 142, smoke=True, stop_after=1, data_info=data_info)
    if not (stopped / 'summary.json').is_file():
        train(stopped, 'A', 142, smoke=True, data_info=data_info)
    else:
        verify_run(stopped)
    continued = torch.load(output / 'A' / 'resume.pt', map_location='cpu', weights_only=False)
    recovered = torch.load(stopped / 'resume.pt', map_location='cpu', weights_only=False)
    strip_seconds = lambda rows: [{key: value for key, value in row.items() if key != 'seconds'}
                                  for row in rows]
    same_state(continued['model_state_dict'], recovered['model_state_dict'], 'model_state_dict')
    same_state(continued['optimizer'], recovered['optimizer'], 'optimizer')
    same_state(continued['scheduler'], recovered['scheduler'], 'scheduler')
    same_state(strip_seconds(continued['history']), strip_seconds(recovered['history']), 'history')
    if continued['epoch'] != recovered['epoch']:
        raise ValueError('Round25 recovery epoch differs.')
    torch.testing.assert_close(continued['generator'].cpu(), recovered['generator'].cpu(), rtol=0, atol=0)
    write_json(root / 'preflight.json', {'real_cifar': True, 'architecture': architecture_audit(142),
                                         'recovery_exact': True, 'seeds': list(SEEDS)})
    return verify_run(recover / 'A')


def same_state(left, right, name):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left.cpu(), right.cpu(), rtol=0, atol=0, msg=lambda _: name)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), name
        for key in left:
            same_state(left[key], right[key], f'{name}.{key}')
    elif isinstance(left, list):
        assert len(left) == len(right), name
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            same_state(a, b, f'{name}.{index}')
    elif left != right:
        raise ValueError(f'Round25 recovery state differs: {name}')


def train_matrix(root):
    for seed in SEEDS:
        for variant in VARIANTS:
            train(bounded(root) / 'training' / variant / f'seed-{seed}', variant, seed)


def load_model(path, seed, variant):
    summary = verify_run(path)
    if (summary['variant'] != variant or summary['seed'] != seed or summary['epochs'] != 60
            or file_sha256(path / 'best.pt') != summary['checkpoint_sha256']):
        raise ValueError(f'Round25 checkpoint mismatch: {path}')
    checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=False)
    model = build_model(variant, seed).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model, summary, checkpoint


@torch.inference_mode()
def backbone_features(model, pixels, device='cuda'):
    values = []
    for begin in range(0, len(pixels), 128):
        x = torch.as_tensor(pixels[begin:begin + 128])
        x = normalize_cifar(x) if x.dtype == torch.uint8 else (x - .5) / .5
        values.append(model.backbone(x.to(device, dtype=torch.float32)).cpu().numpy())
    result = np.concatenate(values).astype(np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite Round25 features.')
    return result


def merged_head(coef, intercept, mean, scale):
    coef, intercept, mean, scale = map(np.asarray, (coef, intercept, mean, scale))
    weight = coef / scale[None, :]
    bias = intercept - np.sum(coef * mean / scale, axis=1)
    return weight.astype(np.float64), bias.astype(np.float64)


def fit_heads(root):
    data, targets, groups, train_ids, _ = training_data('pilot', 12000)
    pixels = np.ascontiguousarray(data.data[train_ids].transpose(0, 3, 1, 2))
    gpu_settings()
    summaries = {}
    for seed in SEEDS:
        for variant in VARIANTS:
            source = bounded(root) / 'training' / variant / f'seed-{seed}'
            model, training_summary, _ = load_model(source, seed, variant)
            model = model.to('cuda')
            before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            output = bounded(root) / 'heads' / variant / f'seed-{seed}'
            features_path = output / 'train-features.npz'
            if features_path.is_file():
                features, _ = load_npz(features_path)
                if not np.array_equal(features['ids'], train_ids):
                    raise ValueError('Cached Round25 training features changed IDs.')
                values = features['features']
            else:
                output.mkdir(parents=True, exist_ok=False)
                values = backbone_features(model, pixels)
                save_npz(features_path, {'ids': train_ids, 'targets': targets[train_ids],
                                         'groups': groups[train_ids], 'features': values},
                         {'checkpoint_sha256': training_summary['checkpoint_sha256']})
            scaler = StandardScaler().fit(values)
            classifier = LogisticRegression(C=1., solver='lbfgs', max_iter=1000).fit(
                scaler.transform(values), targets[train_ids])
            if int(classifier.n_iter_[0]) >= 1000:
                raise RuntimeError(f'Round25 independent head did not converge: {variant}/{seed}')
            weight, bias = merged_head(classifier.coef_, classifier.intercept_, scaler.mean_, scaler.scale_)
            separate = classifier.decision_function(scaler.transform(values[:32]))
            merged = values[:32] @ weight.T + bias
            np.testing.assert_allclose(separate, merged, rtol=1e-4, atol=1e-5)
            save_npz(output / 'head.npz',
                     {'mean': scaler.mean_, 'scale': scaler.scale_, 'coef': classifier.coef_,
                      'intercept': classifier.intercept_, 'merged_weight': weight, 'merged_bias': bias,
                      'train_ids': train_ids, 'train_targets': targets[train_ids]},
                     {'checkpoint_sha256': training_summary['checkpoint_sha256'],
                      'iterations': int(classifier.n_iter_[0]), 'classes': classifier.classes_.tolist()})
            after = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            for name in before:
                torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
            summaries[f'{variant}/{seed}'] = {
                'checkpoint_sha256': training_summary['checkpoint_sha256'],
                'head_sha256': file_sha256(output / 'head.npz'), 'iterations': int(classifier.n_iter_[0]),
                'train_accuracy': float(classifier.score(scaler.transform(values), targets[train_ids])),
                'backbone_frozen': True, 'merged_head_verified': True}
            del model
            print(f'Fit Round25 head {variant}/{seed}', flush=True)
    output = bounded(root) / 'head-summary'
    if output.exists():
        shutil.rmtree(output)
    output.mkdir()
    return finish_stage(output, {'kind': 'round25-head-fitting-v1', 'source_sha256': bindings(source_paths()),
                                 'settings': {'C': 1., 'solver': 'lbfgs', 'max_iter': 1000}},
                        {'kind': 'round25-head-fitting-v1', 'models': summaries,
                         'train_features': len(train_ids)}, Trajectory(output))


def evaluation_records(root):
    output = bounded(root) / 'evaluation'
    inputs, hashes = evaluation_inputs()
    gpu_settings()
    config = {'kind': 'round25-evaluation-v1', 'conditions': CONDITIONS,
              'corruption_sha256': hashes, 'sample_manifest_sha256': digest(ROUND18 / 'sample-ids.json'),
              'input_sha256': {name: array_digest(value[0]) for name, value in inputs.items()},
              'source_sha256': bindings(source_paths()), 'precision': 'cuda float32'}
    if (output / 'summary.json').is_file():
        if read_json(output / 'config.json') != config:
            raise ValueError('Round25 completed evaluation configuration changed.')
        return read_saved_records(output), verify_run(output)
    if output.exists():
        raise FileExistsError(f'Incomplete evaluation must be preserved: {output}')
    trajectory = start_stage(output, config)
    records = {}
    try:
        for seed in SEEDS:
            for variant in VARIANTS:
                model, summary, _ = load_model(bounded(root) / 'training' / variant / f'seed-{seed}', seed, variant)
                model = model.to('cuda')
                head_arrays, _ = load_npz(bounded(root) / 'heads' / variant / f'seed-{seed}' / 'head.npz')
                joint_weight = model.head.weight.detach().cpu().numpy().astype(np.float64)
                joint_bias = model.head.bias.detach().cpu().numpy().astype(np.float64)
                folder = output / f'{variant}' / f'seed-{seed}'
                folder.mkdir(parents=True)
                for condition, (pixels, ids, labels, groups) in inputs.items():
                    features = backbone_features(model, pixels)
                    logits = {
                        'joint': features.astype(np.float64) @ joint_weight.T + joint_bias,
                        'independent': features.astype(np.float64) @ head_arrays['merged_weight'].T
                                       + head_arrays['merged_bias'],
                    }
                    arrays = {'ids': ids, 'targets': labels, 'groups': groups, 'features': features}
                    rows = {}
                    for head, values in logits.items():
                        stats, decisions = classify(ids, labels, values)
                        records[seed, condition, variant, head] = stats, arrays
                        rows[head] = stats
                        for name in ('prediction', 'msp', 'errors', 'scores', 'accepted', 'curve'):
                            arrays[f'{variant}_{head}_{name}'] = decisions[name]
                    save_npz(folder / f'{condition}.npz', arrays,
                             {'checkpoint_sha256': summary['checkpoint_sha256'],
                              'head_sha256': file_sha256(bounded(root) / 'heads' / variant / f'seed-{seed}' / 'head.npz'),
                              'condition': condition})
                    audit_condition(folder / f'{condition}.npz', rows, variant)
                del model
                print(f'Evaluated Round25 {variant}/{seed}', flush=True)
        write_json(output / 'records.json', {'conditions': CONDITIONS, 'methods': METHODS, 'seeds': SEEDS})
        result = finish_stage(output, config, {'kind': 'round25-evaluation-v1', 'records': len(records),
                                               'conditions': len(CONDITIONS)}, trajectory)
        return records, result
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def read_saved_records(output):
    records = {}
    for seed in SEEDS:
        for variant in VARIANTS:
            for condition in CONDITIONS:
                stored = 'test-clean' if condition == 'clean' else condition
                path = output / variant / f'seed-{seed}' / f'{stored}.npz'
                arrays, _ = load_npz(path)
                rows = {}
                for head in HEADS:
                    stats = saved_prediction_stats(
                        arrays['ids'], arrays['targets'], arrays[f'{variant}_{head}_prediction'],
                        arrays[f'{variant}_{head}_msp'])
                    records[seed, condition, variant, head] = stats, arrays
                    rows[head] = stats
                audit_condition(path, rows, variant)
    return records


def saved_prediction_stats(ids, labels, prediction, confidence):
    """Rebuild identical Round25 statistics from sealed predictions, without saved logits."""
    errors = np.asarray(prediction) != np.asarray(labels)
    confidence = np.asarray(confidence, dtype=np.float64)
    scores = 1. - confidence
    keys = tie_keys(ids)
    keep = int(np.ceil(.9 * len(ids)))
    order = np.lexsort((keys, scores))
    accepted = np.zeros(len(ids), dtype=bool)
    accepted[order[:keep]] = True
    curve = errors[order].cumsum() / np.arange(1, len(ids) + 1)
    stats = {'N': len(ids), 'accuracy': float((~errors).mean()),
             'ece15': calibration_ece(~errors, confidence),
             'auroc': float(roc_auc_score(errors, scores)) if len(np.unique(errors)) == 2 else None,
             'risk90': float(curve[keep - 1]), 'aurc': float(curve.mean()), 'accepted': keep,
             'accepted_errors': int((errors & accepted).sum())}
    for threshold in (.95, .99):
        high = confidence >= threshold
        h, e = int(high.sum()), int((high & errors).sum())
        stats[f'high_{threshold}'] = {'H': h, 'E': e, 'E/N': e / len(ids), 'H/N': h / len(ids),
                                      'E/H': e / h if h else None,
                                      'accepted_high_errors': int((high & errors & accepted).sum())}
    return stats


def audit_condition(path, rows, variant):
    arrays, _ = load_npz(path)
    ids, labels = arrays['ids'], arrays['targets']
    keys = tie_keys(ids)
    keep = int(np.ceil(.9 * len(ids)))
    for head, saved in rows.items():
        probability = arrays[f'{variant}_{head}_msp']
        prediction = arrays[f'{variant}_{head}_prediction']
        errors = arrays[f'{variant}_{head}_errors']
        scores = arrays[f'{variant}_{head}_scores']
        accepted = arrays[f'{variant}_{head}_accepted']
        curve = arrays[f'{variant}_{head}_curve']
        np.testing.assert_array_equal(errors, prediction != labels)
        np.testing.assert_allclose(scores, 1. - probability, rtol=0, atol=1e-15)
        order = np.lexsort((keys, scores))
        expected = np.zeros(len(ids), bool)
        expected[order[:keep]] = True
        np.testing.assert_array_equal(expected, accepted)
        np.testing.assert_array_equal(errors[order].cumsum() / np.arange(1, len(ids) + 1), curve)
        assert saved['accuracy'] == (~errors).mean()
        assert saved['risk90'] == errors[accepted].sum() / keep
        assert saved['accepted_errors'] == int(errors[accepted].sum())
        for threshold in (.95, .99):
            high = probability >= threshold
            row = saved[f'high_{threshold}']
            assert row['H'] == int(high.sum()) and row['E'] == int((high & errors).sum())


def paired_statistics(records, output):
    first = records[SEEDS[0], CONDITIONS[0], 'A', 'independent'][1]
    weights, unique, inverse = group_resample_weights(first['groups'], first['targets'])
    estimates = np.empty((len(CONDITIONS), len(METHODS), len(weights)), dtype=np.float64)
    for condition_index, condition in enumerate(CONDITIONS):
        for method_index, method in enumerate(METHODS):
            variant, head = method.split('-')
            rows = [records[seed, condition, variant, head][1] for seed in SEEDS]
            errors = [row[f'{variant}_{head}_errors'] for row in rows]
            estimates[condition_index, method_index] = np.mean(
                [accuracy_draws(errors_row, weights, inverse) for errors_row in errors], axis=0)
    clean = estimates[0]
    corrupted = estimates[1:].mean(0)
    comparisons = {}
    for left, right in (('B-independent', 'A-independent'), ('B-independent', 'C-independent'),
                        ('C-independent', 'A-independent')):
        delta = corrupted[METHODS.index(left)] - corrupted[METHODS.index(right)]
        comparisons[f'{left} minus {right}'] = {
            'delta': float(delta[0]), 'interval95': np.quantile(delta[1:], [.025, .975]).tolist()}
        clean_delta = clean[METHODS.index(left)] - clean[METHODS.index(right)]
        comparisons[f'{left} minus {right} clean'] = {
            'delta': float(clean_delta[0]), 'interval95': np.quantile(clean_delta[1:], [.025, .975]).tolist()}
    np.savez_compressed(output / 'paired-accuracy-draws.npz', estimates=estimates,
                        multiplicity=weights, group_ids=unique, inverse=inverse,
                        methods=np.asarray(METHODS), conditions=np.asarray(CONDITIONS),
                        seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS)
    return comparisons


def accuracy_draws(errors, weights, inverse):
    from .loop_cnn_round25 import accuracy_draws as draw_accuracy
    return draw_accuracy(errors, weights, inverse)


def summarize_metrics(records):
    result = {}
    for method in METHODS:
        variant, head = method.split('-')
        shifted = [records[seed, condition, variant, head][0] for seed in SEEDS for condition in SHIFTED]
        clean = [records[seed, 'clean', variant, head][0] for seed in SEEDS]
        high = [row['high_0.95'] for row in shifted]
        h, e = sum(row['H'] for row in high), sum(row['E'] for row in high)
        result[method] = {
            'clean_accuracy': float(np.mean([row['accuracy'] for row in clean])),
            'accuracy': float(np.mean([row['accuracy'] for row in shifted])),
            'risk90': float(np.mean([row['risk90'] for row in shifted])),
            'auroc': float(np.mean([row['auroc'] for row in shifted if row['auroc'] is not None])),
            'ece15': float(np.mean([row['ece15'] for row in shifted])),
            'high_H': h, 'high_E': e, 'high_E/H': e / h if h else None,
        }
    return result


def expansion_gate(records, intervals):
    all_metrics = summarize_metrics(records)
    methods = all_metrics['B-independent']
    seed_deltas = []
    for seed in SEEDS:
        seed_deltas.append(float(np.mean([records[seed, condition, 'B', 'independent'][0]['accuracy']
                                          - records[seed, condition, 'A', 'independent'][0]['accuracy']
                                          for condition in SHIFTED])))
    interval = intervals['B-independent minus A-independent']
    clean_delta = methods['clean_accuracy'] - all_metrics['A-independent']['clean_accuracy']
    risk_delta = methods['risk90'] - all_metrics['A-independent']['risk90']
    base = all_metrics['A-independent']
    high_ok = (methods['high_E'] <= base['high_E'] and methods['high_H'] > 0
               and methods['high_E/H'] <= base['high_E/H'])
    conditions = {
        'accuracy_both_seeds': all(value > 0 for value in seed_deltas),
        'accuracy_mean_0_50pp': float(np.mean(seed_deltas)) >= .005 - 1e-15,
        'interval_lower_above_zero': interval['interval95'][0] > 0,
        'clean_accuracy_drop_0_30pp': clean_delta >= -.003 - 1e-15,
        'risk90_not_worse': risk_delta <= 1e-15,
        'high_confidence_not_worse': bool(high_ok),
    }
    return {'B minus A': {'delta_by_seed': seed_deltas, 'mean_delta': float(np.mean(seed_deltas)),
                          'clean_delta': clean_delta, 'risk90_delta': risk_delta,
                          'interval': interval, 'conditions': conditions, 'pass': all(conditions.values())}}


def transition_counts(records):
    counts = {'corrected': 0, 'new_error': 0, 'unchanged_error': 0, 'unchanged_correct': 0,
              'A_high_error_corrected': 0, 'A_high_error_new_error': 0, 'A_high_error_still_error': 0}
    examples = []
    for seed in SEEDS:
        for condition in SHIFTED:
            _, base = records[seed, condition, 'A', 'independent']
            _, cand = records[seed, condition, 'B', 'independent']
            base_error = base['A_independent_errors']
            cand_error = cand['B_independent_errors']
            masks = {
                'corrected': base_error & ~cand_error,
                'new_error': ~base_error & cand_error,
                'unchanged_error': base_error & cand_error,
                'unchanged_correct': ~base_error & ~cand_error,
            }
            if sum(int(mask.sum()) for mask in masks.values()) != len(base_error):
                raise ValueError('Round25 answer transitions do not reconcile.')
            high = base_error & (base['A_independent_msp'] >= .95)
            masks['A_high_error_corrected'] = high & ~cand_error
            masks['A_high_error_new_error'] = high & cand_error & (cand['B_independent_msp'] >= .95)
            masks['A_high_error_still_error'] = high & cand_error
            for name, mask in masks.items():
                counts[name] += int(mask.sum())
                if name in ('corrected', 'new_error') and mask.any() and not any(
                        row['outcome'] == name and row['condition'] == condition for row in examples):
                    index = int(np.flatnonzero(mask)[0])
                    examples.append({'seed': seed, 'condition': condition, 'outcome': name,
                                     'id': int(base['ids'][index]), 'target': int(base['targets'][index]),
                                     'A_prediction': int(base['A_independent_prediction'][index]),
                                     'B_prediction': int(cand['B_independent_prediction'][index]),
                                     'A_msp': float(base['A_independent_msp'][index]),
                                     'B_msp': float(cand['B_independent_msp'][index])})
    return counts, examples


def timing_contract(model, pixels, head='joint', head_arrays=None):
    values = np.asarray(pixels)
    if values.dtype != np.uint8 or values.shape[1:] != (3, 32, 32):
        raise ValueError('Round25 timing requires decoded CPU uint8 CHW pixels.')
    x = normalize_cifar(torch.from_numpy(np.ascontiguousarray(values)))
    features = model.backbone(x)
    if head == 'joint':
        logits = torch.nn.functional.linear(features, model.head.weight, model.head.bias)
    else:
        logits = torch.nn.functional.linear(features,
            torch.as_tensor(head_arrays['merged_weight'], dtype=features.dtype),
            torch.as_tensor(head_arrays['merged_bias'], dtype=features.dtype))
    probability = torch.softmax(logits.double(), 1)
    confidence, prediction = probability.max(1)
    return prediction.numpy(), confidence.numpy()


def process_peak_memory_mib():
    class Memory(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t)]
    memory = Memory(); memory.cb = ctypes.sizeof(Memory)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb):
        return None
    return memory.PeakWorkingSetSize / 2**20


def benchmark(root):
    output = bounded(root) / 'benchmark-timing-v2'
    inputs, _ = evaluation_inputs()
    clean_inputs = {'clean': inputs['test-clean'], **{name: inputs[name] for name in SHIFTED}}
    ids, targets, _ = clean_inputs['clean'][1:]
    keys = tie_keys(ids)
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        candidates = sorted(candidates, key=lambda index: keys[index])
        selected.extend(candidates[:20])
    selected = np.asarray(selected, np.int64)
    if len(selected) != 200 or np.bincount(targets[selected], minlength=10).tolist() != [20] * 10:
        raise ValueError('Round25 timing sample must have 200 class-balanced originals.')
    views = np.concatenate([np.ascontiguousarray(clean_inputs[name][0][selected]) for name in CONDITIONS])
    if views.shape != (2600, 3, 32, 32):
        raise ValueError('Unexpected Round25 timing workload shape.')
    config = {'kind': 'round25-benchmark-v1', 'device': 'cpu', 'views': len(views),
              'originals': len(selected), 'warmup_batches': 50, 'repeats': 5,
              'source_sha256': bindings(source_paths())}
    if (output / 'summary.json').is_file():
        if read_json(output / 'config.json') != config:
            raise ValueError('Completed Round25 benchmark config changed.')
        return verify_run(output)
    if output.exists():
        raise FileExistsError(f'Incomplete benchmark must be preserved: {output}')
    trajectory = start_stage(output, config)
    torch.set_num_threads(4)
    batches = {1: [(index, index + 1) for index in range(len(views))],
               128: [(begin, min(begin + 128, len(views))) for begin in range(0, len(views), 128)]}
    raw, summaries = [], {}
    try:
        for variant in VARIANTS:
            model, summary, _ = load_model(bounded(root) / 'training' / variant / 'seed-142', 142, variant)
            head_arrays, _ = load_npz(bounded(root) / 'heads' / variant / 'seed-142' / 'head.npz')
            model = model.to('cpu')
            for head in HEADS:
                key = f'{variant}-{head}'
                probe = timing_contract(model, views[:8], head, head_arrays)
                if probe[0].shape != (8,) or not np.isfinite(probe[1]).all():
                    raise ValueError(f'Round25 timing smoke failed: {key}')
                peak_before = process_peak_memory_mib()
                trajectory.add('timing_started', method=key)
                for size in (1, 128):
                    for index in range(50):
                        begin, end = batches[size][index % len(batches[size])]
                        timing_contract(model, views[begin:end], head, head_arrays)
                for repeat in range(5):
                    for size in (1, 128):
                        for begin, end in batches[size]:
                            started = time.perf_counter()
                            timing_contract(model, views[begin:end], head, head_arrays)
                            raw.append({'method': key, 'batch_size': size, 'repeat': repeat,
                                        'begin': begin, 'end': end, 'rows': end - begin,
                                        'seconds': time.perf_counter() - started})
                requests = [row for row in raw if row['method'] == key]
                first = np.asarray([row['seconds'] for row in requests if row['batch_size'] == 1])
                full = np.asarray([row for row in requests if row['batch_size'] == 128], dtype=object)
                throughput = sum(row['rows'] for row in full) / sum(row['seconds'] for row in full)
                peak_after = process_peak_memory_mib()
                summaries[key] = {'batch1_mean_ms': float(first.mean() * 1000),
                                  'batch1_p95_ms': float(np.percentile(first, 95) * 1000),
                                  'batch1_requests': int(len(first)),
                                  'batch128_throughput_images_per_second': float(throughput),
                                  'batch128_requests': len(full), 'macs': forward_macs(variant),
                                  'peak_process_working_set_mib': None if peak_after is None else float(max(peak_after, peak_before or 0)),
                                  'checkpoint_sha256': summary['checkpoint_sha256']}
                print(f'Timed Round25 {key}', flush=True)
        write_json(output / 'timing-summary.json', summaries)
        write_csv(output / 'timing-requests.csv', raw)
        return finish_stage(output, config, {'kind': 'round25-benchmark-v1', 'methods': len(summaries),
                                             'requests': len(raw)}, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def save_figures(output, records, metrics):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    labels = {'A-joint': 'A joint', 'A-independent': 'A independent', 'B-joint': 'B loop joint',
              'B-independent': 'B loop independent', 'C-joint': 'C deep joint',
              'C-independent': 'C deep independent'}
    figure = Figure(figsize=(7, 4.2), layout='constrained'); FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method in METHODS:
        values = []
        for severity in (1, 3, 5):
            conditions = [name for name in SHIFTED if name.endswith(f'-{severity}')]
            variant, head = method.split('-')
            values.append(100 * np.mean([records[seed, condition, variant, head][0]['accuracy']
                                         for seed in SEEDS for condition in conditions]))
        axis.plot((1, 3, 5), values, marker='o', label=labels[method])
    axis.set(title='CIFAR-10-C historical accuracy by severity', xlabel='Severity', ylabel='Accuracy (%)')
    axis.grid(alpha=.18); axis.legend(fontsize=8)
    figure.savefig(output / 'severity-accuracy.png', dpi=160)

    figure = Figure(figsize=(7, 4.2), layout='constrained'); FigureCanvasAgg(figure)
    axis = figure.subplots()
    for method in METHODS:
        variant, head = method.split('-')
        curves = [records[seed, condition, variant, head][1][f'{variant}_{head}_curve']
                  for seed in SEEDS for condition in SHIFTED]
        curve = np.mean(curves, axis=0)
        axis.plot(np.arange(1, len(curve) + 1) / len(curve), curve, label=labels[method])
    axis.axvline(.9, color='grey', linewidth=1)
    axis.set(title='Historical CIFAR-10-C risk coverage', xlabel='Coverage', ylabel='Accepted error risk')
    axis.grid(alpha=.18); axis.legend(fontsize=8)
    figure.savefig(output / 'risk-coverage.png', dpi=160)

    figure = Figure(figsize=(7, 4.2), layout='constrained'); FigureCanvasAgg(figure)
    axis = figure.subplots()
    benchmark = read_json(output.parent / 'benchmark-timing-v2' / 'timing-summary.json')
    for method in METHODS:
        axis.scatter(benchmark[method]['batch1_mean_ms'], metrics[method]['accuracy'] * 100, label=labels[method])
        axis.annotate(labels[method], (benchmark[method]['batch1_mean_ms'], metrics[method]['accuracy'] * 100),
                      xytext=(3, 3), textcoords='offset points', fontsize=8)
    axis.set(title='Quality and CPU latency', xlabel='Batch 1 mean latency (ms)', ylabel='Corrupted accuracy (%)')
    axis.grid(alpha=.18)
    figure.savefig(output / 'quality-latency.png', dpi=160)


def format_ratio(value):
    return '—' if value is None else f'{value:.3%}'


def make_report(root, records, intervals, benchmark_summary):
    output = bounded(root) / 'analysis'
    if output.exists():
        raise FileExistsError(f'Round25 analysis output already exists: {output}')
    output.mkdir(parents=True)
    metrics = summarize_metrics(records)
    gate = expansion_gate(records, intervals)
    counts, examples = transition_counts(records)
    write_csv(output / 'transitions.csv', [counts])
    write_json(output / 'cases.json', examples)
    save_figures(output, records, metrics)
    lines = ['# Round 25：循环复用 CNN 参数预实验', '',
             '比较普通小 CNN（A）、同一阶段模块循环两次（B）、以及近似同计算深度的两个独立模块（C）。'
             '主指标为 12 个历史 CIFAR-10-C 条件的等权宏平均 accuracy，主比较是独立输出头下的 B−A。', '',
             '| 结构 / 输出头 | 干净 accuracy | 受扰 accuracy | risk@90 | AUROC | ECE15 | HC.95 E/H | batch1 ms | 吞吐 img/s |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        row, cost = metrics[method], benchmark_summary[method]
        lines.append(f"| {method} | {row['clean_accuracy']:.3%} | {row['accuracy']:.3%} | {row['risk90']:.3%} | "
                     f"{row['auroc']:.5f} | {row['ece15']:.3%} | {format_ratio(row['high_E/H'])} | "
                     f"{cost['batch1_mean_ms']:.3f} | {cost['batch128_throughput_images_per_second']:.1f} |")
    lines += ['', '## B−A 保留门槛', '',
              '| 条件 | 实测 | 通过 |', '| --- | ---: | --- |']
    result = gate['B minus A']
    interval = result['interval']
    condition_rows = [
        ('两 seed 受扰 accuracy 均提高', f"{result['delta_by_seed'][0]:+.3%} / {result['delta_by_seed'][1]:+.3%}",
         result['conditions']['accuracy_both_seeds']),
        ('平均提高 ≥0.50 pp', f"{result['mean_delta']:+.3%}", result['conditions']['accuracy_mean_0_50pp']),
        ('95% 区间下界 >0', f"[{interval['interval95'][0]:+.3%}, {interval['interval95'][1]:+.3%}]",
         result['conditions']['interval_lower_above_zero']),
        ('干净 accuracy 平均下降 ≤0.30 pp', f"{result['clean_delta']:+.3%}", result['conditions']['clean_accuracy_drop_0_30pp']),
        ('受扰 risk@90 不升', f"{result['risk90_delta']:+.3%}", result['conditions']['risk90_not_worse']),
        ('HC.95 合计 E 与 E/H 不升', f"{metrics['B-independent']['high_E']} vs {metrics['A-independent']['high_E']}；"
         f"{metrics['B-independent']['high_E/H']:.3%} vs {metrics['A-independent']['high_E/H']:.3%}",
         result['conditions']['high_confidence_not_worse'])]
    for name, value, passed in condition_rows:
        lines.append(f'| {name} | {value} | {"是" if passed else "否"} |')
    lines.append(f"\n总门槛：**{'通过' if result['pass'] else '未通过'}**。")
    lines += ['', '| 相对 A 独立头 | 数量 |', '| --- | ---: |']
    for name, count in counts.items():
        lines.append(f'| {name} | {count} |')
    for example in examples:
        lines.append(f"- {example['outcome']}：seed {example['seed']}，{example['condition']}，原图 {example['id']}；"
                     f"预测 {example['A_prediction']} → {example['B_prediction']}，"
                     f"MSP {example['A_msp']:.4f} → {example['B_msp']:.4f}。")
    lines += ['', 'CIFAR-10-C 为第十八轮固定原图上的历史配对诊断，不用于选择超参数或拟合输出头。'
              '区间是 2,000 次类别内近重复组配对 bootstrap，两个模型 seed 的同次抽样复用于全部方法与条件。', '',
              '![强度准确率](severity-accuracy.png)', '', '![风险覆盖率](risk-coverage.png)', '',
              '![质量与时延](quality-latency.png)', '']
    (output / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
    metric_rows = []
    for (seed, condition, variant, head), (stats, _) in records.items():
        metric_rows.append({'seed': seed, 'condition': condition, 'variant': variant, 'head': head,
                            **{key: value for key, value in stats.items() if not key.startswith('high_')}})
    write_csv(output / 'metrics.csv', metric_rows)
    return finish_stage(output, {'kind': 'round25-analysis-v1', 'source_sha256': bindings(source_paths())},
                        {'kind': 'round25-analysis-v1', 'gate': gate, 'intervals': intervals,
                         'metrics': metrics, 'cases': examples}, Trajectory(output))


def run(root, mode):
    with WakeGuard():
        root = bounded(root)
        root.mkdir(parents=True, exist_ok=True)
        if mode in ('all', 'preflight'):
            preflight(root)
            if mode == 'preflight':
                return
        if mode in ('all', 'train'):
            train_matrix(root)
            if mode == 'train':
                return
        if mode in ('all', 'fit-head'):
            fit_heads(root)
            if mode == 'fit-head':
                return
        records = None
        if mode in ('all', 'evaluate'):
            records, _ = evaluation_records(root)
            if mode == 'evaluate':
                return
        else:
            records, _ = read_saved_records(bounded(root) / 'evaluation'), None
        if mode in ('all', 'benchmark'):
            benchmark(root)
            if mode == 'benchmark':
                return
        benchmark_summary = read_json(bounded(root) / 'benchmark-timing-v2' / 'timing-summary.json')
        first = records[SEEDS[0], CONDITIONS[0], 'A', 'independent'][1]
        weights, _, inverse = group_resample_weights(first['groups'], first['targets'])
        analysis_root = bounded(root) / 'bootstrap'
        if analysis_root.exists():
            intervals = read_json(analysis_root / 'intervals.json')
        else:
            analysis_root.mkdir()
            intervals = paired_statistics(records, analysis_root)
            write_json(analysis_root / 'intervals.json', intervals)
        make_report(root, records, intervals, benchmark_summary)
        write_json(root / 'run-summary.json', {'kind': 'round25-complete-v1', 'mode': mode,
                                               'source_sha256': bindings(source_paths())})
        print(root, flush=True)
