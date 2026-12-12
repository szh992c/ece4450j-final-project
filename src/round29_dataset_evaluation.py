"""Official evaluation of one complete six-model dataset batch, preserving training bindings."""

import csv
from pathlib import Path
import time

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .cinic_confirmation import digest
from .evaluate_baselines import write_json
from .round14_data import array_digest, read_json
from .round29_data import BASE, DATASETS, NoisyDataset, ROOT, verify_prepared
from .round29_evaluation import paired_summary, recalculate_predictions
from .round29_training import METHODS, SEEDS, build_model, predict, select_checkpoint, source_hashes


def batch_path(output, dataset):
    if dataset not in DATASETS:
        raise ValueError('Choose one official Round 29 dataset.')
    return Path(output) / 'evaluation' / f'{dataset}-six-models'


def freeze_dataset(output=BASE, dataset='cifar10n'):
    """Check all three methods and two seeds before any official test forward."""
    output = Path(output)
    prepared = output / 'prepared' / dataset
    manifest = verify_prepared(prepared)
    frozen, configs, orders = [], {}, {}
    sources = source_hashes()
    for method in METHODS:
        for seed in SEEDS:
            run = output / 'training' / dataset / f'{method}-{seed}'
            config, summary, curves = [read_json(run / name) for name in (
                'config.json', 'summary.json', 'curves.json')]
            if (summary['status'] != 'training_completed' or summary['epochs'] != 200
                    or summary['config'] != config or config['schema'] != 'round29-training-v1'
                    or config['source_sha256'] != sources or config['device'] != 'cuda'
                    or (config['dataset'], config['method'], config['seed']) != (dataset, method, seed)
                    or config['normalization'] != manifest['normalization']
                    or config['manifest_sha256'] != digest(prepared / 'manifest.json')
                    or config['batch_freeze_sha256'] != digest(output / 'smoke' / dataset / 'batch-freeze.json')):
                raise ValueError(f'Unchanged complete formal training is required: {run}')
            if [row['epoch'] for row in curves] != list(range(1, 201)):
                raise ValueError(f'Missing/duplicate training epochs: {run}')
            best = None
            for row in curves:
                if select_checkpoint(row['validation']['accuracy'], row['epoch'], best):
                    best = {'epoch': row['epoch'], 'accuracy': row['validation']['accuracy'],
                            'candidate': row['candidate']}
            if best != summary['best']:
                raise ValueError(f'Earliest best noisy Validation selection differs: {run}')
            for filename, field in [('best.pt', 'checkpoint_sha256'), ('resume.pt', 'resume_sha256'),
                                    ('curves.json', 'curves_sha256')]:
                if digest(run / filename) != summary[field]:
                    raise ValueError(f'Completed run artifact changed: {run / filename}')
            configs[method, seed] = config
            orders[method, seed] = [row['train']['order_sha256'] for row in curves]
            frozen.append({'dataset': dataset, 'method': method, 'seed': seed, 'best': best,
                           'checkpoint_sha256': summary['checkpoint_sha256'],
                           'config_sha256': digest(run / 'config.json'),
                           'summary_sha256': digest(run / 'summary.json')})
    for seed in SEEDS:
        for key in ('initial_backbone_sha256', 'train_ids_sha256', 'validation_ids_sha256', 'batch_size'):
            if len({configs[method, seed][key] for method in METHODS}) != 1:
                raise ValueError(f'Paired control differs: {dataset}/{seed}/{key}')
        if orders['ce', seed] != orders['sure', seed] or orders['sure', seed] != orders['sure_apr', seed]:
            raise ValueError(f'Paired sample order differs: {dataset}/{seed}')
    receipt = {'schema': 'round29-dataset-six-frozen-v1', 'dataset': dataset, 'seeds': list(SEEDS),
               'runs': frozen, 'training_sources_sha256': sources,
               'evaluation_sources_sha256': {name: digest(ROOT / name) for name in (
                   'src/round29_dataset_evaluation.py', 'scripts/rounds/round29/evaluate_dataset.py',
                   'docs/experiments/round29/dataset-evaluation-amendment.md')},
               'scope': 'Single complete dataset batch; Animal remains pending',
               'authorization': 'User requested evaluating completed CIFAR models first',
               'test_before_batch_freeze': False}
    path = batch_path(output, dataset) / 'freeze.json'
    if path.exists() and read_json(path) != receipt:
        raise ValueError('Previously frozen dataset batch changed.')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    return receipt


def official_test_data(output, dataset):
    data = NoisyDataset(Path(output) / 'prepared' / dataset, 'test')
    if len(data) != (10000 if dataset == 'cifar10n' else 5000):
        raise ValueError('Official test cardinality differs.')
    if dataset == 'cifar10n':
        official = CIFAR10(ROOT / 'data', train=False, download=False)
        if (not np.array_equal(data.pixels[data.indices], official.data)
                or not np.array_equal(data.labels[data.indices], np.asarray(official.targets, np.int64))):
            raise ValueError('Prepared test images/labels differ from original official CIFAR-10.')
    return data


def load_selected(output, binding, device):
    run = Path(output) / 'training' / binding['dataset'] / f'{binding["method"]}-{binding["seed"]}'
    config = read_json(run / 'config.json')
    if (digest(run / 'best.pt') != binding['checkpoint_sha256']
            or digest(run / 'config.json') != binding['config_sha256']):
        raise ValueError('Selected model changed after freezing.')
    saved = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    if saved['config'] != config or saved['selection'] != binding['best']:
        raise ValueError('Selected checkpoint metadata differs from frozen selection.')
    model = build_model(binding['dataset'], binding['method'], config['recipe']['cosine_scale'])
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device), config


def evaluate_dataset(output=BASE, dataset='cifar10n', device='cuda'):
    output = Path(output)
    receipt = freeze_dataset(output, dataset)
    destination = batch_path(output, dataset)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    # Verify every selected model on Validation before testing any model.
    val = NoisyDataset(output / 'prepared' / dataset, 'validation')
    checks = []
    for binding in receipt['runs']:
        model, config = load_selected(output, binding, device)
        measured, _, _ = predict(model, val, config['normalization'], config['batch_size'], device)
        run = output / 'training' / dataset / f'{binding["method"]}-{binding["seed"]}'
        expected = read_json(run / 'curves.json')[binding['best']['epoch'] - 1]['validation']
        if measured['accuracy'] != expected['accuracy'] or abs(measured['loss'] - expected['loss']) > 1e-6:
            raise ValueError(f'Selected checkpoint Validation replay differs: {run}')
        checks.append({'method': binding['method'], 'seed': binding['seed'],
                       'expected': expected, 'replayed': measured})
        del model
    write_json(destination / 'validation-replay.json', {'all_six_passed_before_test': True, 'checks': checks})
    data = official_test_data(output, dataset)
    write_json(destination / 'official-test-audit.json', {
        'dataset': dataset, 'samples': len(data), 'ids_sha256': array_digest(data.ids[data.indices]),
        'labels_sha256': array_digest(data.labels[data.indices]),
        'pixels_sha256': array_digest(data.pixels[data.indices]),
        'original_official_cifar_elementwise_alignment': dataset == 'cifar10n',
        'test_time_augmentation': False, 'apr_at_test': False})
    results = []
    for binding in receipt['runs']:
        folder = destination / f'{binding["method"]}-{binding["seed"]}'
        folder.mkdir(exist_ok=True)
        path = folder / 'predictions.csv'
        runtime = None
        if not path.exists():
            model, config = load_selected(output, binding, device)
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            started = time.perf_counter()
            runtime, predictions, labels = predict(model, data, config['normalization'], config['batch_size'], device)
            if device == 'cuda':
                torch.cuda.synchronize()
            timing = {'test_seconds': time.perf_counter() - started,
                      'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None}
            pending = path.with_suffix('.csv.pending')
            with pending.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('id', 'label', 'prediction'))
                writer.writerows(zip(data.ids[data.indices].tolist(), labels.tolist(), predictions.tolist()))
            pending.replace(path)
            write_json(folder / 'runtime.json', {**runtime, **timing})
            del model
        check = recalculate_predictions(path, data.ids[data.indices], data.labels[data.indices])
        if runtime is not None and check['accuracy'] != runtime['accuracy']:
            raise ValueError('Runtime and independent CSV accuracy differ.')
        result = {**binding, **check, 'freeze_sha256': digest(destination / 'freeze.json'),
                  'official_test_recalculated': True}
        if (folder / 'metrics.json').exists() and read_json(folder / 'metrics.json') != result:
            raise ValueError('Previously evaluated dataset predictions changed.')
        write_json(folder / 'metrics.json', result)
        results.append(result)
        print(f'{dataset} {binding["method"]} {binding["seed"]}: {check["correct"]}/{check["samples"]}', flush=True)
    return results


def report_dataset(output=BASE, dataset='cifar10n'):
    output = Path(output)
    receipt = freeze_dataset(output, dataset)
    batch = batch_path(output, dataset)
    data = official_test_data(output, dataset)
    classes = read_json(output / 'prepared' / dataset / 'manifest.json')['classes']
    seed_rows, class_rows, matrices, values = [], [], {}, {method: [] for method in METHODS}
    for binding in receipt['runs']:
        method, seed = binding['method'], binding['seed']
        folder = batch / f'{method}-{seed}'
        check = recalculate_predictions(folder / 'predictions.csv', data.ids[data.indices], data.labels[data.indices])
        metric = read_json(folder / 'metrics.json')
        if (any(metric[key] != value for key, value in check.items())
                or metric['freeze_sha256'] != digest(batch / 'freeze.json')
                or any(metric[key] != value for key, value in binding.items())):
            raise ValueError('Report differs from original predictions or frozen models.')
        summary = read_json(output / 'training' / dataset / f'{method}-{seed}' / 'summary.json')
        values[method].append(check['accuracy'])
        matrices[f'{method}-{seed}'] = check['confusion_matrix']
        seed_rows.append({'method': method, 'seed': seed, 'correct': check['correct'], 'samples': check['samples'],
            'accuracy_pct': check['accuracy'] * 100, 'best_epoch': binding['best']['epoch'],
            'train_hours': summary['training_seconds'] / 3600, 'swa_bn_hours': summary['swa_bn_seconds'] / 3600,
            'total_epoch_hours': summary['total_epoch_seconds'] / 3600,
            'peak_allocated_gib': summary['peak_memory_allocated_bytes'] / 1024**3,
            'peak_reserved_gib': summary['peak_memory_reserved_bytes'] / 1024**3,
            'config_sha256': binding['config_sha256'], 'checkpoint_sha256': binding['checkpoint_sha256'],
            'predictions_sha256': check['predictions_sha256']})
        for c, name in enumerate(classes):
            class_rows.append({'method': method, 'seed': seed, 'class': name,
                               'samples': check['per_class_samples'][c],
                               'accuracy_pct': None if check['per_class_accuracy'][c] is None
                                               else check['per_class_accuracy'][c] * 100})
    table = [{'method': method, 'mean_accuracy_pct': float(np.mean(values[method]) * 100),
              'sample_std_accuracy_pp': float(np.std(values[method], ddof=1) * 100)} for method in METHODS]
    paired = paired_summary(values['sure'], values['sure_apr'])
    destination = output / 'report' / f'{dataset}-six-models'
    destination.mkdir(parents=True, exist_ok=True)
    result = {'schema': 'round29-dataset-report-v1', 'dataset': dataset, 'main_table': table,
              'per_seed': seed_rows, 'paired': paired, 'freeze_sha256': digest(batch / 'freeze.json'),
              'scope': '单数据集六模型冻结后测试；统一协议下的带噪标签方法比较；Animal 尚未完成',
              'other_dataset_pending': True, 'statistics': 'two seeds; sample std ddof=1; paired t df=1; pp units'}
    write_json(destination / 'results.json', result)
    write_json(destination / 'confusion-matrices.json', {'classes': classes, 'rows': 'true', 'columns': 'predicted', 'matrices': matrices})
    for filename, rows in [('per-seed.csv', seed_rows), ('per-class.csv', class_rows)]:
        with (destination / filename).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(15, 7))
    for column, method in enumerate(METHODS):
        for seed in SEEDS:
            curves = read_json(output / 'training' / dataset / f'{method}-{seed}' / 'curves.json')
            axes[0, column].plot([r['epoch'] for r in curves], [r['train']['loss'] for r in curves], label=str(seed))
            axes[1, column].plot([r['epoch'] for r in curves], [r['validation']['accuracy'] * 100 for r in curves], label=str(seed))
        axes[0, column].set_title(method)
        axes[0, column].set_ylabel('Train loss (noisy labels)')
        axes[1, column].set_ylabel('Validation Top-1 (%) (noisy labels)')
        axes[1, column].set_xlabel('Epoch')
        axes[0, column].legend()
    figure.tight_layout()
    figure.savefig(destination / 'training-curves.png', dpi=160)
    plt.close(figure)
    lines = ['# Round 29 CIFAR-10N 单数据集测试结果', '', result['scope'], '',
             '准确率来自官方全量测试逐图 CSV 复算；标准差为两种子的样本标准差。', '',
             '| 方法 | Top-1 均值 (%) | 样本标准差 (pp) |', '|---|---:|---:|']
    lines += [f'| {r["method"]} | {r["mean_accuracy_pct"]:.3f} | {r["sample_std_accuracy_pp"]:.3f} |' for r in table]
    lines += ['', '| 方法 | 种子 | 正确数 / 总数 | Top-1 (%) | 选中轮数 |', '|---|---:|---:|---:|---:|']
    lines += [f'| {r["method"]} | {r["seed"]} | {r["correct"]} / {r["samples"]} | {r["accuracy_pct"]:.2f} | {r["best_epoch"]} |' for r in seed_rows]
    lower, upper = paired['paired_t_95_ci_pp']
    lines += ['', f'SURE-APR − SURE：逐种子 {paired["differences_pp"]} pp；均值 '
              f'{paired["mean_difference_pp"]:.3f} pp；配对 t 95% 区间 [{lower:.3f}, {upper:.3f}] pp。'
              f'{paired["evidence"]}。', '', '![训练曲线](training-curves.png)', '',
              '逐图预测见 evaluation 的对应六模型批次；每类准确率和混淆矩阵见本目录 CSV／JSON。',
              '训练时间包含旧执行与续训阶段，不能用于单独衡量速度优化收益。',
              '测试结果不用于重选 checkpoint、修改本批次配方或追加／剔除种子；不外推到 Animal 或图像受扰。']
    (destination / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    paths = [path for path in batch.rglob('*') if path.is_file()]
    paths += [path for path in destination.iterdir() if path.is_file() and path.name != 'artifact-hashes.json']
    write_json(destination / 'artifact-hashes.json', {path.relative_to(output).as_posix(): digest(path) for path in sorted(paths)})
    return result
