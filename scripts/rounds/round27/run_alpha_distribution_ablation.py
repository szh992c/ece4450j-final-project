"""Run and audit the Round 27 APR alpha-distribution pilot."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.special import softmax

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import array_digest, read_json
from src.round27_ablation import atomic_save
from src.round27_alpha_ablation import (
    BASELINE, DISTRIBUTIONS, NEW_DISTRIBUTIONS, PLAN, SOURCES_BOUND, prepare,
    source_hashes, train_distribution, verify_prepared, now,
)
from src.sure_training import build_sure


def check_gpu_available():
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid,process_name',
         '--format=csv,noheader'], text=True).strip()
    compute_jobs = [
        line for line in processes.splitlines()
        if int(line.split(',')[0].strip()) != os.getpid()
        and any(name in line.lower() for name in ('python', 'train', 'jupyter'))
    ]
    if compute_jobs:
        raise RuntimeError(f'GPU has another training process: {compute_jobs}')
    record = Path('outputs/experiments/round29/run-v5-speed/process.json')
    if sys.platform == 'win32' and record.exists():
        pid = read_json(record)['pid']
        active = subprocess.check_output(
            ['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], text=True)
        if str(pid) in active:
            raise RuntimeError('Round 29 queue process still exists; do not start competing work.')


def smoke(root):
    root = Path(root)
    verify_prepared(root)
    check_gpu_available()
    for distribution in NEW_DISTRIBUTIONS:
        train_distribution(root, distribution, stage='smoke', stop_after_epoch=1)
        subprocess.run(
            [sys.executable, '-u', '-m',
             'scripts.rounds.round27.run_alpha_distribution_ablation',
             '--output', str(root), '--stage', 'smoke-resume-internal',
             '--distribution', distribution],
            check=True)
    histories = {
        distribution: read_json(root / 'smoke' / distribution / 'seed-142' / 'history.json')
        for distribution in NEW_DISTRIBUTIONS
    }
    for distribution, history in histories.items():
        summary = read_json(root / 'smoke' / distribution / 'seed-142' / 'summary.json')
        if (not summary['complete'] or summary['epochs'] != 2
                or summary['distribution'] != distribution
                or summary['initial_state_sha256'] != read_json(root / 'protocol.json')['baseline_initial_state_sha256']
                or len(history) != 2):
            raise AssertionError(f'Smoke check failed for {distribution}.')
    reference = histories[NEW_DISTRIBUTIONS[0]]
    for distribution in NEW_DISTRIBUTIONS[1:]:
        for row, original in zip(histories[distribution], reference):
            for key in ('train_order_sha256', 'augmentation_sha256'):
                if row['train'][key] != original['train'][key]:
                    raise AssertionError(f'Smoke stream mismatch: {distribution}, {key}')
            if row['lr'] != original['lr'] or row['validation_model'] != 'online':
                raise AssertionError('Smoke schedule or validation path mismatch.')
    result = {
        'pass': True,
        'time': now(),
        'source_sha256': source_hashes(),
        'distributions': list(NEW_DISTRIBUTIONS),
        'epochs': 2,
        'resume_verified': True,
        'paired_order_and_augmentation': True,
        'official_test_accessed': False,
    }
    write_json(root / 'smoke/verification.json', result)
    print(json.dumps({'event': 'smoke_passed', 'time': now()}), flush=True)
    return result


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def independent_view_metrics(ids, targets, logits):
    probability = softmax(np.asarray(logits, np.float64), axis=1)
    errors = probability.argmax(axis=1) != targets
    confidence = probability.max(axis=1)
    keys = np.array([
        hashlib.sha256(f'round10-v1:{int(index)}'.encode()).hexdigest()
        for index in ids
    ])
    order = np.lexsort((keys, 1.0 - confidence))
    accepted = int(math.ceil(0.9 * len(errors)))
    risk90 = int(errors[order[:accepted]].sum()) / accepted
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum(
        abs(float((~errors[bins == b]).sum()) - float(confidence[bins == b].sum()))
        for b in range(15)
    ) / len(errors)
    return {
        'samples': len(errors),
        'accuracy': float((~errors).mean()),
        'risk_at_90': risk90,
        'accepted_at_90': accepted,
        'accepted_errors_at_90': int(errors[order[:accepted]].sum()),
        'total_errors': int(errors.sum()),
        'ece_15_bins': float(ece),
    }


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root = Path(root)
    protocol = verify_prepared(root)
    baseline_summary = read_json(BASELINE / 'summary.json')
    baseline_history = read_json(BASELINE / 'history.json')
    if digest(BASELINE / 'summary.json') != protocol['baseline_summary_sha256']:
        raise AssertionError('Uniform baseline summary changed.')
    if digest(BASELINE / 'history.json') != protocol['baseline_history_sha256']:
        raise AssertionError('Uniform baseline history changed.')
    runs = {'uniform': BASELINE}
    runs.update({
        distribution: root / 'pilot' / distribution / 'seed-142'
        for distribution in NEW_DISTRIBUTIONS
    })
    summaries, histories = {'uniform': baseline_summary}, {'uniform': baseline_history}
    for distribution in NEW_DISTRIBUTIONS:
        path = runs[distribution]
        summary = read_json(path / 'summary.json')
        history = read_json(path / 'history.json')
        if (not summary['complete'] or summary['epochs'] != 40
                or summary['total_sgd_steps'] != 12200
                or summary['total_training_forwards'] != 48800
                or len(history) != 40 or summary['selected_model'] != 'online'
                or summary['checkpoint_sha256'] != digest(path / 'best.pt')):
            raise AssertionError(f'Incomplete or invalid 40-epoch run: {distribution}')
        best = max(history, key=lambda row: row['validation']['correct'])
        if summary['selected_epoch'] != best['epoch']:
            raise AssertionError('Earliest best mismatch.')
        with np.load(path / 'training-ids.npz') as ids:
            for name, expected in (
                ('train', protocol['train_ids_sha256']),
                ('validation', protocol['validation_ids_sha256']),
                ('train_targets', protocol['train_targets_sha256']),
                ('validation_targets', protocol['validation_targets_sha256']),
            ):
                if array_digest(ids[name]) != expected:
                    raise AssertionError('IDs or labels drifted from protocol.')
        for view, filename in (
            ('clean', 'validation-logits.npz'),
            ('gaussian', 'gaussian-logits.npz'),
        ):
            with np.load(path / filename) as values:
                actual = independent_view_metrics(
                    values['ids'], values['targets'], values['logits'])
                for key, value in actual.items():
                    if abs(float(summary[view][key]) - float(value)) > 1e-12:
                        raise AssertionError(
                            f'Saved logits metric audit failed: {distribution}, {view}, {key}')
        summaries[distribution], histories[distribution] = summary, history

    for distribution in NEW_DISTRIBUTIONS:
        summary = summaries[distribution]
        if summary['initial_state_sha256'] != baseline_summary['initial_state_sha256']:
            raise AssertionError('Initial states are not paired.')
        for row, original in zip(histories[distribution], baseline_history):
            if (row['epoch'] != original['epoch'] or row['lr'] != original['lr']
                    or row['validation_model'] != 'online' or row['swa_bn'] is not None):
                raise AssertionError('Schedule/SWA isolation mismatch.')
            for key in ('train_order_sha256', 'augmentation_sha256'):
                if row['train'][key] != original['train'][key]:
                    raise AssertionError(
                        f'Paired training stream mismatch: {distribution}, {row["epoch"]}, {key}')
            for sam_pass in row['train']['sam_passes']:
                if (sam_pass['branches']['apr']['samples'] != 19496
                        or sam_pass['branches']['regmixup']['samples'] != 19496):
                    raise AssertionError('Auxiliary branch denominator mismatch.')

    analysis = root / 'analysis'
    analysis.mkdir(exist_ok=False)
    rows = []
    for distribution, summary in summaries.items():
        row = {
            'distribution': distribution,
            'alpha_mean_empirical': summary.get('alpha_empirical', {}).get(
                'mean_across_epochs', DISTRIBUTIONS[distribution]['mean']),
            'alpha_variance_theory': DISTRIBUTIONS[distribution]['variance'],
            'selected_epoch': summary['selected_epoch'],
            'epoch40_accuracy': summary['epoch40_accuracy'],
            'last10_mean_accuracy': summary['last10_mean_accuracy'],
            'training_validation_seconds': summary['training_validation_seconds'],
            'peak_cuda_allocated_bytes': summary['peak_cuda_allocated_bytes'],
        }
        for view in ('clean', 'gaussian'):
            row.update({
                f'{view}_{key}': summary[view][key]
                for key in ('samples', 'accuracy', 'risk_at_90', 'accepted_at_90',
                            'accepted_errors_at_90', 'total_errors', 'error_auroc',
                            'ece_15_bins', 'aurc')
            })
        rows.append(row)
    write_csv(analysis / 'metrics.csv', rows)
    contrasts = []
    for distribution in NEW_DISTRIBUTIONS:
        candidate, baseline = summaries[distribution], summaries['uniform']
        row = {'distribution': distribution, 'reference': 'uniform'}
        for view in ('clean', 'gaussian'):
            for key in ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins', 'aurc'):
                row[f'{view}_{key}_delta'] = candidate[view][key] - baseline[view][key]
        row['epoch40_accuracy_delta'] = (
            candidate['epoch40_accuracy'] - baseline['epoch40_accuracy'])
        row['last10_mean_accuracy_delta'] = (
            candidate['last10_mean_accuracy'] - baseline['last10_mean_accuracy'])
        row['clean_selection_sensitive'] = (
            row['clean_accuracy_delta'] * row['last10_mean_accuracy_delta'] < 0)
        contrasts.append(row)
    write_csv(analysis / 'contrasts.csv', contrasts)

    figure, axis = plt.subplots(figsize=(9, 5))
    for distribution, history in histories.items():
        axis.plot(
            range(1, 41),
            [100 * row['validation']['accuracy'] for row in history],
            label=f'{distribution}: mean={DISTRIBUTIONS[distribution]["mean"]}')
    axis.set(
        xlabel='Epoch',
        ylabel='Clean Validation accuracy (%)',
        title='APR alpha distribution: seed 142, 40 epochs',
    )
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(analysis / 'validation-curves.png', dpi=180)
    plt.close(figure)

    lines = [
        '# Round 27 APR alpha 分布短程消融',
        '',
        f'完成时间：{now()}。种子 142，三组各 40 轮；Uniform 复用既有 B 组基线，'
        'Truncated Normal 与 Beta(0.5, 0.5) 为本轮新训练。',
        '',
        '| 分布 | 参数 | Clean Acc (%) | Gaussian Acc (%) | Clean risk@90 (%) | '
        'Gaussian risk@90 (%) | 最佳轮 | 末十轮均值 (%) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for distribution in ('uniform', 'truncated_normal', 'beta_u_shaped'):
        summary = summaries[distribution]
        spec = DISTRIBUTIONS[distribution]
        lines.append(
            f'| {distribution} | {spec["parameters"]} | '
            f'{100*summary["clean"]["accuracy"]:.3f} | '
            f'{100*summary["gaussian"]["accuracy"]:.3f} | '
            f'{100*summary["clean"]["risk_at_90"]:.3f} | '
            f'{100*summary["gaussian"]["risk_at_90"]:.3f} | '
            f'{summary["selected_epoch"]} | '
            f'{100*summary["last10_mean_accuracy"]:.3f} |')
    lines += [
        '',
        '| 比较 | Clean Acc Δ (pp) | Gaussian Acc Δ (pp) | Gaussian risk@90 Δ (pp) | 选轮敏感 |',
        '| --- | ---: | ---: | ---: | --- |',
    ]
    for row in contrasts:
        lines.append(
            f'| {row["distribution"]} - uniform | '
            f'{100*row["clean_accuracy_delta"]:+.3f} | '
            f'{100*row["gaussian_accuracy_delta"]:+.3f} | '
            f'{100*row["gaussian_risk_at_90_delta"]:+.3f} | '
            f'{"是" if row["clean_selection_sensitive"] else "否"} |')
    lines += [
        '',
        '三组使用相同初始化、训练顺序、裁剪翻转、Mixup/APR 伙伴样本与逐图 Uniform 随机数消耗；'
        '每张图的 Uniform 随机数经确定性变换生成对应分布的一个 alpha，因此随机流保持配对。'
        '每组 12,200 个 SGD 步和 48,800 次训练前向，未启用 SWA；最佳轮按干净 Validation '
        '正确数首次最大选取。Gaussian 仅在选定模型后评估一次，未访问官方测试集。',
        '',
        '本结果仅为种子 142、原 200 轮调度前 40 轮及固定 Gaussian 开发视图上的描述性比较。'
        '单种子不能估计跨训练随机性，也不能据此推断 200 轮排序或官方扰动效果。',
        '',
        f'训练与逐轮验证累计 {sum(s["training_validation_seconds"] for s in summaries.values())/3600:.3f} 小时。',
        '',
        '![三组干净 Validation 曲线](analysis/validation-curves.png)',
    ]
    (analysis / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(analysis / 'audit.json', {
        'pass': True,
        'time': now(),
        'distributions': list(summaries),
        'paired_initialization_order_augmentation_partners': True,
        'source_and_input_hashes_verified': True,
        'independent_saved_logits_checked': True,
        'total_epochs': 120,
        'total_new_epochs': 80,
        'total_sgd_steps': 36600,
        'total_new_training_forwards': 97600,
        'official_test_accessed': False,
        'files_sha256': {
            path.name: digest(path) for path in analysis.iterdir() if path.is_file()
        },
    })
    print(json.dumps({
        'event': 'analysis_complete', 'time': now(), 'analysis': str(analysis),
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--stage',
        choices=('prepare', 'smoke', 'train', 'report', 'all',
                 'smoke-resume-internal'),
        default='all',
    )
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--distribution', choices=NEW_DISTRIBUTIONS)
    args = parser.parse_args()
    if args.stage == 'smoke-resume-internal':
        train_distribution(args.output, args.distribution, stage='smoke', resume=True)
        return
    if args.stage in ('prepare', 'all') and not args.resume:
        prepare(args.output)
    if args.stage in ('smoke', 'all') and not (
            args.output / 'smoke/verification.json').exists():
        smoke(args.output)
    if args.stage in ('train', 'all'):
        receipt = read_json(args.output / 'smoke/verification.json')
        if not receipt['pass'] or receipt['source_sha256'] != source_hashes():
            raise RuntimeError('The current sources have not passed smoke verification.')
        check_gpu_available()
        for distribution in NEW_DISTRIBUTIONS:
            run = args.output / 'pilot' / distribution / 'seed-142'
            if (run / 'summary.json').exists():
                if not args.resume:
                    raise FileExistsError(f'Completed run exists: {distribution}')
                continue
            train_distribution(
                args.output, distribution,
                resume=args.resume and (run / 'resume.pt').exists())
    if args.stage in ('report', 'all'):
        report(args.output)


if __name__ == '__main__':
    main()
