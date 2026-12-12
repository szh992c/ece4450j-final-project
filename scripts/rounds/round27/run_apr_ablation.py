"""Prepare, verify, run and report the approved six-cell Round 27 experiment."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import array_digest, read_json
from src.round27_ablation import (MATRIX, Streams, load_training_data, metrics, now, prepare,
    source_hashes, state_hash, train_cell, train_epoch, verify_prepared)
from src.sure_training import build_sure, CorrectnessHistory


def check_gpu_available():
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
        '--format=csv,noheader'], text=True).strip()
    # WDDM lists desktop graphics applications here as well as compute jobs.
    compute_jobs = [line for line in processes.splitlines()
                    if int(line.split(',')[0].strip()) != os.getpid()
                    and any(name in line.lower() for name in ('python', 'train', 'jupyter'))]
    if compute_jobs:
        raise RuntimeError(f'GPU has another training process; waiting is required: {compute_jobs}')
    # Windows WDDM may omit compute apps; also check the prior bound queue PID.
    record = Path('outputs/experiments/round29/run-v5-speed/process.json')
    if sys.platform == 'win32' and record.exists():
        pid = read_json(record)['pid']
        active = subprocess.check_output(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], text=True)
        if str(pid) in active:
            raise RuntimeError('Round 29 queue process still exists; do not start competing work.')


def equal_states(a, b, path='root'):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a.cpu(), b.cpu()):
            raise AssertionError(f'Resume tensor mismatch: {path}')
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f'Resume keys mismatch: {path}')
        for key in a:
            equal_states(a[key], b[key], f'{path}.{key}')
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise AssertionError(f'Resume length mismatch: {path}')
        for index, value in enumerate(a):
            equal_states(value, b[index], f'{path}[{index}]')
    elif a != b:
        raise AssertionError(f'Resume value mismatch: {path}')


def smoke(root):
    verify_prepared(root)
    check_gpu_available()
    data, labels, train, _ = load_training_data()
    real_batches = {}
    for cell in ('A', 'C'):
        torch.manual_seed(142)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        model = build_sure().cuda()
        ids = train[:128]
        pixels = torch.as_tensor(np.ascontiguousarray(data[ids].transpose(0, 3, 1, 2)), device='cuda')
        targets = torch.as_tensor(labels[ids], device='cuda')
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=.0005)
        stats = train_epoch(model, pixels, targets, ids, optimizer, CorrectnessHistory(128, 'cuda'),
                            Streams('cuda'), cell, 1)
        if stats['steps'] != 1 or stats['training_forwards'] != 4:
            raise AssertionError('A/C real-batch forward check failed.')
        real_batches[cell] = stats
        del model, optimizer, pixels, targets
        torch.cuda.empty_cache()
    train_cell(root, 'B', stage='smoke')
    train_cell(root, 'B', stage='smoke', stop_after_epoch=2, smoke_replay=True)
    # Restore in a fresh Python process, ensuring this tests a real restart.
    subprocess.run([sys.executable, '-u', '-m', 'scripts.rounds.round27.run_apr_ablation',
        '--output', str(root), '--stage', 'smoke-resume-internal'], check=True)
    paths = [Path(root) / name / 'B/seed-142' for name in ('smoke', 'smoke-replay')]
    saved = [torch.load(p / 'resume.pt', map_location='cpu', weights_only=False) for p in paths]
    for record in saved:
        for epoch in record['history']:
            epoch.pop('seconds')
    equal_states(saved[0], saved[1])
    scores = [np.load(p / 'validation-logits.npz') for p in paths]
    for key in scores[0].files:
        np.testing.assert_array_equal(scores[0][key], scores[1][key])
    # Independently draw the next order and augmentation stream after recovery.
    streams = [Streams('cuda') for _ in saved]
    for stream, record in zip(streams, saved):
        stream.load_state_dict(record['streams'])
    equal_states(torch.randperm(1024, generator=streams[0]['order']),
                 torch.randperm(1024, generator=streams[1]['order']))
    result = {'pass': True, 'time': now(), 'source_sha256': source_hashes(), 'real_batches': real_batches,
        'continuous_vs_restarted': 'all resume state including model/BN/SGD/SWA/CRL/RNG/history/best exact; seconds excluded',
        'next_order_equal': True, 'logits_equal': True, 'swa_epochs': [2, 3],
        'train_samples': 1024, 'validation_samples': 256, 'official_test_accessed': False}
    write_json(Path(root) / 'smoke/verification.json', result)
    print(json.dumps({'event': 'smoke_passed', 'time': now()}), flush=True)
    return result


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    protocol = verify_prepared(root)
    runs = {cell: Path(root) / 'pilot' / cell / 'seed-142' for cell in MATRIX}
    summaries, histories = {}, {}
    for cell, path in runs.items():
        summary = read_json(path / 'summary.json')
        history = read_json(path / 'history.json')
        if (not summary['complete'] or summary['epochs'] != 40 or summary['total_sgd_steps'] != 12200
            or summary['total_training_forwards'] != 48800 or summary['swa_n_averaged'] != 0
            or len(history) != 40 or summary['selected_model'] != 'online'
            or summary['checkpoint_sha256'] != digest(path / 'best.pt')):
            raise AssertionError(f'Incomplete or invalid 40-epoch cell: {cell}')
        best = max(history, key=lambda r: r['validation']['correct'])
        if summary['selected_epoch'] != best['epoch']:
            raise AssertionError('Earliest best mismatch.')
        with np.load(path / 'training-ids.npz') as ids:
            for name, value in [('train', protocol['train_ids_sha256']), ('validation', protocol['validation_ids_sha256']),
                                ('train_targets', protocol['train_targets_sha256']), ('validation_targets', protocol['validation_targets_sha256'])]:
                if array_digest(ids[name]) != value:
                    raise AssertionError('IDs or labels drifted from frozen protocol.')
        for view, filename in [('clean', 'validation-logits.npz'), ('gaussian', 'gaussian-logits.npz')]:
            with np.load(path / filename) as z:
                actual = metrics(z['ids'], z['targets'], z['logits'])
                # Independently recalculate risk@90 and ECE using original scores.
                from scipy.special import softmax
                probability = softmax(z['logits'].astype(np.float64), axis=1)
                errors = probability.argmax(1) != z['targets']
                import hashlib
                keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in z['ids']])
                order = np.lexsort((keys, 1. - probability.max(1)))
                accepted = int(np.ceil(.9 * len(errors)))
                expected_risk = int(errors[order[:accepted]].sum()) / accepted
                confidence = probability.max(1)
                bins = np.minimum((confidence * 15).astype(int), 14)
                independent_ece = sum(abs(float((~errors[bins == b]).sum()) - float(confidence[bins == b].sum()))
                                      for b in range(15)) / len(errors)
                if (accepted != 3511 or actual['risk_at_90'] != expected_risk or actual != summary[view]
                    or abs(actual['ece_15_bins'] - independent_ece) > 1e-12):
                    raise AssertionError('Saved logits independent metric audit failed.')
        summaries[cell], histories[cell] = summary, history
    reference = histories['A']
    for cell in MATRIX:
        if summaries[cell]['initial_state_sha256'] != summaries['A']['initial_state_sha256']:
            raise AssertionError('Initial states are not paired.')
        for row, original in zip(histories[cell], reference):
            if row['epoch'] != original['epoch'] or row['lr'] != original['lr'] or row['validation_model'] != 'online' or row['swa_bn'] is not None:
                raise AssertionError('Scheduling/SWA isolation mismatch.')
            for key in ('train_order_sha256', 'augmentation_sha256'):
                if row['train'][key] != original['train'][key]:
                    raise AssertionError(f'Paired training stream mismatch: {cell}, {row["epoch"]}, {key}')
            expected_a = int(38992 * MATRIX[cell][0])
            for sam_pass in row['train']['sam_passes']:
                if (sam_pass['branches']['apr']['samples'] != expected_a or
                    sam_pass['branches']['regmixup']['samples'] != 38992 - expected_a):
                    raise AssertionError('Auxiliary branch denominator mismatch.')
    analysis = Path(root) / 'analysis'
    analysis.mkdir(exist_ok=False)
    rows = []
    for cell, s in summaries.items():
        row = {key: s[key] for key in ('cell', 'apr_fraction', 'aux_weight', 'selected_epoch',
            'epoch40_accuracy', 'last10_mean_accuracy', 'training_validation_seconds', 'peak_cuda_allocated_bytes')}
        for view in ('clean', 'gaussian'):
            row.update({f'{view}_{key}': s[view][key] for key in ('samples', 'accuracy', 'risk_at_90',
                'accepted_at_90', 'accepted_errors_at_90', 'total_errors', 'error_auroc', 'ece_15_bins', 'aurc')})
        rows.append(row)
    write_csv(analysis / 'metrics.csv', rows)
    pairs = [('B', 'A'), ('C', 'A'), ('E', 'D'), ('F', 'D'), ('C', 'B'), ('F', 'E'), ('D', 'A'), ('E', 'B'), ('F', 'C')]
    contrasts = []
    for left, right in pairs:
        row = {'contrast': f'{left}-{right}'}
        for view in ('clean', 'gaussian'):
            for key in ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins', 'aurc'):
                a, b = summaries[left][view][key], summaries[right][view][key]
                row[f'{view}_{key}_delta'] = a - b if a is not None and b is not None else None
        row['epoch40_accuracy_delta'] = summaries[left]['epoch40_accuracy'] - summaries[right]['epoch40_accuracy']
        row['last10_mean_accuracy_delta'] = summaries[left]['last10_mean_accuracy'] - summaries[right]['last10_mean_accuracy']
        row['clean_selection_sensitive'] = row['clean_accuracy_delta'] * row['last10_mean_accuracy_delta'] < 0
        contrasts.append(row)
    for e, d, b, a in [('E', 'D', 'B', 'A'), ('F', 'D', 'C', 'A')]:
        row = {'contrast': f'({e}-{d})-({b}-{a})'}
        for key in contrasts[0]:
            if key == 'contrast':
                continue
            if key == 'clean_selection_sensitive':
                row[key] = None
                continue
            if key.startswith(('clean_', 'gaussian_')):
                view, metric = key.split('_', 1)
                metric = metric.removesuffix('_delta')
                values = [summaries[c][view][metric] for c in (e, d, b, a)]
            else:
                values = [summaries[c][key.removesuffix('_delta')] for c in (e, d, b, a)]
            row[key] = values[0] - values[1] - values[2] + values[3] if all(v is not None for v in values) else None
        contrasts.append(row)
    write_csv(analysis / 'contrasts.csv', contrasts)
    fig, ax = plt.subplots(figsize=(9, 5))
    for cell in MATRIX:
        ax.plot(range(1, 41), [100 * r['validation']['accuracy'] for r in histories[cell]], label=f'{cell}: r={MATRIX[cell][0]}, w={MATRIX[cell][1]}')
    ax.set(xlabel='Epoch', ylabel='Clean Validation accuracy (%)', title='Round 27 APR sensitivity: seed 142, 40 epochs')
    ax.legend(ncol=2)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(analysis / 'validation-curves.png', dpi=180)
    plt.close(fig)
    lines = ['# Round 27 APR 比例与权重短程实验结果', '', f'完成时间：{now()}。种子 142，六组各 40 轮。', '',
        '| 组 | APR 比例 | 辅助权重 | 最佳轮 | Clean Acc (%) | Gaussian Acc (%) | Clean risk@90 (%) | Gaussian risk@90 (%) | 40轮 Acc (%) | 末十轮均值 (%) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cell, s in summaries.items():
        lines.append(f'| {cell} | {s["apr_fraction"]} | {s["aux_weight"]} | {s["selected_epoch"]} | '
            f'{100*s["clean"]["accuracy"]:.3f} | {100*s["gaussian"]["accuracy"]:.3f} | '
            f'{100*s["clean"]["risk_at_90"]:.3f} | {100*s["gaussian"]["risk_at_90"]:.3f} | '
            f'{100*s["epoch40_accuracy"]:.3f} | {100*s["last10_mean_accuracy"]:.3f} |')
    lines += ['', '差值单位为百分点；risk@90 差值为负表示改善。完整未舍入差值、计数及其他指标见 metrics.csv、contrasts.csv。', '',
        '| 比较 | Clean Acc Δ (pp) | Gaussian Acc Δ (pp) | Gaussian risk@90 Δ (pp) | 选轮敏感 |',
        '| --- | ---: | ---: | ---: | --- |']
    for c in contrasts:
        lines.append(f'| {c["contrast"]} | {100*c["clean_accuracy_delta"]:+.3f} | '
            f'{100*c["gaussian_accuracy_delta"]:+.3f} | {100*c["gaussian_risk_at_90_delta"]:+.3f} | '
            f'{"是" if c["clean_selection_sensitive"] else "否" if c["clean_selection_sensitive"] is False else "—"} |')
    lines += ['', '六组初始化、逐轮样本顺序和裁剪翻转摘要一致。每组 12,200 个 SGD 步和 48,800 次训练前向，未启用 SWA；最佳轮按干净 Validation 正确数首次最大选取。重载后同路径 logits 完全一致，CE 独立复算通过，Gaussian 只在选定模型后评估一次，未访问官方测试集。', '',
        '本结果仅为种子 142、原 200 轮调度前 40 轮及固定 Gaussian 开发视图上的描述性比较。单种子不能估计跨训练随机性，Gaussian 不构成独立确认；不能据此推断 200 轮排序、最佳 APR 比例或官方扰动效果。负结果与选轮敏感的比较均保留。六组完成后结束，不扩训。', '',
        f'训练与逐轮验证累计 {sum(s["training_validation_seconds"] for s in summaries.values())/3600:.3f} 小时；不包含冒烟、写盘和额外诊断。']
    (analysis / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(analysis / 'audit.json', {'pass': True, 'time': now(), 'cells': list(MATRIX),
        'paired_initialization_order_augmentation': True, 'source_and_input_hashes_verified': True,
        'independent_saved_logits_risk90_verified': True, 'total_epochs': 240,
        'total_sgd_steps': 73200, 'total_training_forwards': 292800, 'official_test_accessed': False,
        'files_sha256': {p.name: digest(p) for p in analysis.iterdir() if p.is_file()}})
    print(json.dumps({'event': 'analysis_complete', 'time': now(), 'analysis': str(analysis)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'smoke', 'train', 'report', 'all', 'smoke-resume-internal'), default='all')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'smoke-resume-internal':
        train_cell(args.output, 'B', stage='smoke', resume=True, smoke_replay=True)
        return
    if args.stage in ('prepare', 'all') and not args.resume:
        prepare(args.output)
    if args.stage in ('smoke', 'all') and not (args.output / 'smoke/verification.json').exists():
        smoke(args.output)
    if args.stage in ('train', 'all'):
        receipt = read_json(args.output / 'smoke/verification.json')
        if not receipt['pass'] or receipt['source_sha256'] != source_hashes():
            raise RuntimeError('The current sources have not passed smoke verification.')
        check_gpu_available()
        for cell in MATRIX:
            run = args.output / 'pilot' / cell / 'seed-142'
            if (run / 'summary.json').exists():
                if not args.resume:
                    raise FileExistsError(f'Completed cell exists: {cell}')
                continue
            train_cell(args.output, cell, resume=args.resume and (run / 'resume.pt').exists())
    if args.stage in ('report', 'all'):
        report(args.output)


if __name__ == '__main__':
    main()
