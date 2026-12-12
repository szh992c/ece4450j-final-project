"""Freeze the two-seed matrix before official test; independently recalculate predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round14_data import read_json
from .round29_data import BASE, DATASETS, NoisyDataset, verify_prepared
from .round29_training import (METHODS, SEEDS, build_model, predict, select_checkpoint,
                               source_hashes)


def expected_runs():
    return [(dataset, method, seed) for dataset in DATASETS for method in METHODS for seed in SEEDS]


def freeze(output=BASE):
    output = Path(output)
    frozen = []
    for dataset in DATASETS:
        verify_prepared(output / 'prepared' / dataset)
    for dataset, method, seed in expected_runs():
        run = output / 'training' / dataset / f'{method}-{seed}'
        summary = read_json(run / 'summary.json')
        config = read_json(run / 'config.json')
        curves = read_json(run / 'curves.json')
        if (summary['status'] != 'training_completed' or summary['epochs'] != 200
                or summary['config'] != config or config['schema'] != 'round29-training-v1'
                or config['source_sha256'] != source_hashes() or config['device'] != 'cuda'
                or (config['dataset'], config['method'], config['seed']) != (dataset, method, seed)
                or config['manifest_sha256'] != digest(output / 'prepared' / dataset / 'manifest.json')
                or config['batch_freeze_sha256'] != digest(output / 'smoke' / dataset / 'batch-freeze.json')):
            raise ValueError(f'Formal 200-epoch complete run required: {run}')
        if [row['epoch'] for row in curves] != list(range(1, 201)):
            raise ValueError('Missing/duplicate training epochs.')
        best = None
        for row in curves:
            if select_checkpoint(row['validation']['accuracy'], row['epoch'], best):
                best = {'epoch': row['epoch'], 'accuracy': row['validation']['accuracy'], 'candidate': row['candidate']}
        if best != summary['best']:
            raise ValueError('Checkpoint selection differs from earliest highest noisy Validation accuracy.')
        for filename, field in [('best.pt', 'checkpoint_sha256'), ('curves.json', 'curves_sha256'),
                                ('resume.pt', 'resume_sha256')]:
            if digest(run / filename) != summary[field]:
                raise ValueError(f'Completed run artifact changed: {run / filename}')
        frozen.append({'dataset': dataset, 'method': method, 'seed': seed, 'best': best,
                       'checkpoint_sha256': digest(run / 'best.pt'), 'config_sha256': digest(run / 'config.json'),
                       'summary_sha256': digest(run / 'summary.json')})
    for dataset in DATASETS:
        for seed in SEEDS:
            configs = [read_json(output / 'training' / dataset / f'{method}-{seed}' / 'config.json') for method in METHODS]
            for key in ('initial_backbone_sha256', 'train_ids_sha256', 'validation_ids_sha256', 'batch_size'):
                if len({config[key] for config in configs}) != 1:
                    raise ValueError(f'Paired control differs: {dataset}/{seed}/{key}')
            orders = [[row['train']['order_sha256'] for row in read_json(
                output / 'training' / dataset / f'{method}-{seed}' / 'curves.json')] for method in METHODS]
            if orders[0] != orders[1] or orders[1] != orders[2]:
                raise ValueError('Paired sample order differs.')
    receipt = {'schema': 'round29-all-12-frozen-v2', 'seeds': list(SEEDS), 'runs': frozen, 'test_before_freeze': False}
    path = output / 'evaluation' / 'freeze.json'
    if path.exists() and read_json(path) != receipt:
        raise ValueError('Previously frozen selections changed.')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    return receipt


def recalculate_predictions(path, expected_ids=None, expected_labels=None):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = [row['id'] for row in rows]
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    predicted = np.asarray([int(row['prediction']) for row in rows], dtype=np.int64)
    if not rows or len(set(ids)) != len(ids) or np.any((labels < 0) | (labels >= 10)) or np.any((predicted < 0) | (predicted >= 10)):
        raise ValueError('Invalid or duplicated per-image official predictions.')
    if expected_ids is not None and ids != list(expected_ids):
        raise ValueError('Prediction IDs differ from official test order/scope.')
    if expected_labels is not None and not np.array_equal(labels, expected_labels):
        raise ValueError('Prediction labels differ from official test labels.')
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    counts = confusion.sum(axis=1)
    per_class = [None if count == 0 else float(confusion[c, c] / count) for c, count in enumerate(counts)]
    correct = int(np.trace(confusion))
    return {'samples': len(rows), 'correct': correct, 'accuracy': correct / len(rows),
            'per_class_accuracy': per_class, 'per_class_samples': counts.tolist(),
            'confusion_matrix': confusion.tolist(), 'definition': 'Top-1 correct / all official test images',
            'predictions_sha256': digest(path)}


def evaluate(output=BASE, dataset=None, method=None, seed=None, device='cuda'):
    output = Path(output)
    receipt = freeze(output)  # All 12 runs are required even for filtered evaluation.
    results = []
    torch.set_num_threads(4)
    for binding in receipt['runs']:
        d, m, s = binding['dataset'], binding['method'], binding['seed']
        if (dataset and dataset != d) or (method and method != m) or (seed and seed != s):
            continue
        run = output / 'training' / d / f'{m}-{s}'
        destination = output / 'evaluation' / d / f'{m}-{s}'
        config = read_json(run / 'config.json')
        data = NoisyDataset(output / 'prepared' / d, 'test')
        if len(data) != (10000 if d == 'cifar10n' else 5000):
            raise ValueError('Official test scope differs from the fixed protocol.')
        destination.mkdir(parents=True, exist_ok=True)
        if not (destination / 'predictions.csv').exists():
            checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
            if checkpoint['config'] != config or checkpoint['selection'] != binding['best']:
                raise ValueError('Selected checkpoint metadata differs from freeze.')
            model = build_model(d, m, config['recipe']['cosine_scale'])
            model.load_state_dict(checkpoint['model'], strict=True)
            model.to(device)
            measured, predictions, labels = predict(model, data, config['normalization'], config['batch_size'], device)
            pending = destination / 'predictions.csv.pending'
            with pending.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('id', 'label', 'prediction'))
                writer.writerows(zip(data.ids[data.indices].tolist(), labels.tolist(), predictions.tolist()))
            pending.replace(destination / 'predictions.csv')
            del model, checkpoint
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            measured = None
        recalculated = recalculate_predictions(destination / 'predictions.csv', data.ids[data.indices], data.labels[data.indices])
        if measured is not None and recalculated['accuracy'] != measured['accuracy']:
            raise ValueError('Independent CSV Top-1 recalculation disagrees with runtime.')
        result = {**binding, **recalculated, 'freeze_sha256': digest(output / 'evaluation/freeze.json'),
                  'official_test_recalculated': True}
        if (destination / 'metrics.json').exists() and read_json(destination / 'metrics.json') != result:
            raise ValueError('Previously evaluated prediction artifacts changed.')
        write_json(destination / 'metrics.json', result)
        results.append(result)
    return results


def paired_summary(sure, apr):
    sure, apr = np.asarray(sure, np.float64), np.asarray(apr, np.float64)
    size = len(SEEDS)
    if sure.shape != (size,) or apr.shape != (size,) or not np.isfinite(sure).all() or not np.isfinite(apr).all():
        raise ValueError('Exactly two finite paired seeds 142/242 are required.')
    differences = (apr - sure) * 100  # Percentage points, with seed as the statistical unit.
    mean, std = float(differences.mean()), float(differences.std(ddof=1))
    half = float(t.ppf(.975, df=size - 1) * std / np.sqrt(size))
    lower, upper = mean - half, mean + half
    return {'seeds': list(SEEDS), 'differences_pp': differences.tolist(), 'mean_difference_pp': mean,
            'sample_std_pp': std, 'paired_t_95_ci_pp': [lower, upper], 'df': size - 1, 'n': size,
            'evidence': '区间跨零，证据不足；仅两个种子，结论为探索性' if lower <= 0 <= upper
                        else '区间未跨零；仅两个种子，结论为探索性，推断能力有限'}


def report(output=BASE):
    output = Path(output)
    freeze(output)
    tables, seed_rows, paired = {}, [], {}
    for dataset in DATASETS:
        values = {}
        for method in METHODS:
            values[method] = []
            for seed in SEEDS:
                run = output / 'training' / dataset / f'{method}-{seed}'
                destination = output / 'evaluation' / dataset / f'{method}-{seed}'
                metric = read_json(destination / 'metrics.json')
                data = NoisyDataset(output / 'prepared' / dataset, 'test')
                check = recalculate_predictions(destination / 'predictions.csv', data.ids[data.indices], data.labels[data.indices])
                if any(metric[key] != value for key, value in check.items()) or metric['freeze_sha256'] != digest(output / 'evaluation/freeze.json'):
                    raise ValueError('Report metrics no longer match original predictions or freeze.')
                summary = read_json(run / 'summary.json')
                values[method].append(check['accuracy'])
                seed_rows.append({'dataset': dataset, 'method': method, 'seed': seed,
                    'accuracy_pct': check['accuracy'] * 100, 'best_epoch': summary['best']['epoch'],
                    'train_hours': summary['training_seconds'] / 3600,
                    'swa_bn_hours': summary['swa_bn_seconds'] / 3600,
                    'total_epoch_hours': summary['total_epoch_seconds'] / 3600,
                    'peak_allocated_gib': summary['peak_memory_allocated_bytes'] / 1024**3,
                    'peak_reserved_gib': summary['peak_memory_reserved_bytes'] / 1024**3,
                    'config_sha256': digest(run / 'config.json'), 'checkpoint_sha256': digest(run / 'best.pt'),
                    'predictions_sha256': check['predictions_sha256']})
        tables[dataset] = [{'method': method, 'mean_accuracy_pct': float(np.mean(values[method]) * 100),
                            'sample_std_accuracy_pct': float(np.std(values[method], ddof=1) * 100)} for method in METHODS]
        paired[dataset] = paired_summary(values['sure'], values['sure_apr'])
    destination = output / 'report'
    destination.mkdir(parents=True, exist_ok=True)
    result = {'schema': 'round29-report-v1', 'main_tables': tables, 'per_seed': seed_rows, 'paired': paired,
              'scope': '统一协议下的复现与扩展；带噪标签方法比较，不量化噪声损失，不跨数据集合并胜负',
              'freeze_sha256': digest(output / 'evaluation/freeze.json')}
    write_json(destination / 'results.json', result)
    with (destination / 'per-seed.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lines = ['# Round 29 标签噪声结果', '', result['scope'], '',
             '所有模型先冻结，再统一测试；准确率与混淆矩阵从逐图 CSV 独立复算。标准差使用 ddof=1。']
    for dataset in DATASETS:
        lines += ['', f'## {dataset}', '', '| 方法 | Top-1 均值 (%) | 样本标准差 (pp) |', '|---|---:|---:|']
        for row in tables[dataset]:
            lines.append(f'| {row["method"]} | {row["mean_accuracy_pct"]:.3f} | {row["sample_std_accuracy_pct"]:.3f} |')
        contrast = paired[dataset]
        lines += ['', f'SURE-APR − SURE 逐种子差（pp）：{contrast["differences_pp"]}；均值 '
                  f'{contrast["mean_difference_pp"]:.3f} pp，配对 t 95% 区间 '
                  f'[{contrast["paired_t_95_ci_pp"][0]:.3f}, {contrast["paired_t_95_ci_pp"][1]:.3f}] pp。'
                  f'{contrast["evidence"]}。', '', f'![训练曲线]({dataset}-curves.png)']
        figure, axes = plt.subplots(2, 3, figsize=(15, 7))
        for column, method in enumerate(METHODS):
            for seed in SEEDS:
                curves = read_json(output / 'training' / dataset / f'{method}-{seed}' / 'curves.json')
                axes[0, column].plot([row['epoch'] for row in curves], [row['train']['loss'] for row in curves], label=str(seed))
                axes[1, column].plot([row['epoch'] for row in curves], [row['validation']['accuracy'] * 100 for row in curves], label=str(seed))
            axes[0, column].set_title(method)
            axes[0, column].set_ylabel('Train loss (noisy labels)')
            axes[1, column].set_ylabel('Validation Top-1 (%) (noisy labels)')
            axes[1, column].set_xlabel('Epoch')
            axes[0, column].legend()
        figure.tight_layout()
        figure.savefig(destination / f'{dataset}-curves.png', dpi=160)
        plt.close(figure)
    (destination / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(destination / 'artifact-hashes.json', {path.name: digest(path) for path in destination.iterdir()
                                                    if path.is_file() and path.name != 'artifact-hashes.json'})
    return result
