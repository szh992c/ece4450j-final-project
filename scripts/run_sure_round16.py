"""Run the fixed two-seed screen, then expand only after a passing audited gate."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round16_evaluation import CORRUPTION_DOMAINS, HISTORICAL, METHODS, VIEWS
from src.round16_execution import BASE, ROOT, WakeGuard, bounded, completed, now


def run_stage(module, args, logs, stage):
    logs.mkdir(parents=True, exist_ok=True)
    attempt = len(list(logs.glob(f'{stage}-*-command.json'))) + 1
    stem = logs / f'{stage}-{attempt:03d}'
    record = {'command': [sys.executable, '-u', '-m', module, *map(str, args)], 'started': now()}
    receipt = stem.with_name(stem.name + '-command.json')
    write_json(receipt, record)
    with stem.with_name(stem.name + '-stdout.txt').open('w', encoding='utf-8') as stdout, \
            stem.with_name(stem.name + '-stderr.txt').open('w', encoding='utf-8') as stderr:
        result = subprocess.run(record['command'], cwd=ROOT, stdout=stdout, stderr=stderr,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    record.update(finished=now(), returncode=result.returncode)
    write_json(receipt, record)
    if result.returncode:
        raise RuntimeError(f'{stage} failed with exit {result.returncode}. See {receipt}.')


def write_report(run_root, training, screening):
    result = completed(screening)
    gate = result['gate']
    verdict = ('通过扩展门槛，已完成五种子历史比较。' if gate['expand']
               else '未通过扩展门槛。本轮保留结果，FMFP 为下一轮候选。')
    lines = ['# 第十六轮 SURE 实验结果', '', verdict, '',
             '## 两种子筛选', '',
             'CINIC 历史开发集每个视图含 33,710 张原图及其对应视图。每种方法按自己的最终分类计算错误。', '',
             '| Seed | SURE−MSP M（pp） | SURE−MSP 干净 Accuracy（pp） |',
             '| --- | ---: | ---: |']
    for seed, m, accuracy in zip(gate['seeds'], gate['M_delta_per_seed'], gate['clean_accuracy_delta_per_seed']):
        lines.append(f'| {seed} | {100*m:+.4f} | {100*accuracy:+.4f} |')
    lines += [f"| 平均 | {100*gate['mean_M_delta']:+.4f} | {100*gate['mean_clean_accuracy_delta']:+.4f} |", '',
              f"M 门槛{'通过' if gate['risk_pass'] else '未通过'}，干净准确率门槛{'通过' if gate['accuracy_pass'] else '未通过'}。"
              '门槛只用于决定是否扩展。', '',
              '| Seed | 方法 | 视图 | Accuracy | Risk@80 | Risk@90 | Risk@95 | AURC | 高置信错误 / 高置信预测 | M |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for seed, points in zip(gate['seeds'], result['points']):
        for method in METHODS:
            m = points[method]['M']
            for view, label in zip(VIEWS, ('干净', '受扰')):
                point = points[method][view]
                values = ' | '.join(f'{100*point[k]:.4f}%' for k in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'aurc'))
                confidence = point['high_confidence']
                lines.append(f"| {seed} | {method} | {label} | {values} | {confidence['errors']:,} / {confidence['predictions']:,} | {100*m:.4f}% |")
    lines += ['', '高置信按各模型的分类 MSP ≥ 0.99 定义。干净及受扰视图的 `risk@90` 接受分母均为 30,339。', '',
              '[开发指标和答案变化明细](screening/development-metrics.csv) · [筛选门槛复算](screening/gate.json)', '']
    if gate['expand']:
        lines += ['## 五种子历史比较', '',
                  '表中风险比较采用 SURE−MSP，单位为百分点。区间条件于已筛选配方。逐种子值及 C25-A、集成的差值见各域完整结果。', '',
                  '| 数据域 | 指标 | 平均差（pp） | Seed t95（pp） | 配对组 bootstrap95（pp） |',
                  '| --- | --- | ---: | ---: | ---: |']
        for domain in (*HISTORICAL, *CORRUPTION_DOMAINS):
            stats = completed(run_root / 'statistics' / domain)
            metric = 'corrupted' if stats['official_corruption_single_view'] else 'M'
            row = stats['comparisons']['SURE minus MSP'][metric]
            intervals = [' 至 '.join(f'{100*x:+.4f}' for x in row[k]) for k in ('t95', 'paired_group_bootstrap95')]
            label = '受扰 risk@90' if metric == 'corrupted' else 'M'
            lines.append(f"| [{domain}](statistics/{domain}/statistics.json) | {label} | {100*row['mean']:+.4f} | {' | '.join(intervals)} |")
        lines.append('')
    lines += ['## 训练和推理成本', '',
              '| Seed | SURE 训练（分钟） | 最佳 checkpoint | 方法 | Batch 1 平均 / P95（ms） | Batch 128 平均 / P95（ms） |',
              '| --- | ---: | --- | --- | ---: | ---: |']
    for group in range(1, 6 if gate['expand'] else 3):
        seed = 100 * group + 42
        fit = completed(training / f'seed-{seed}')
        costs = completed(run_root / 'cost' / f'group-{group}')['costs']
        for method in METHODS:
            times = [' / '.join(f'{costs[method][str(size)][k]:.3f}' for k in ('mean_ms', 'p95_ms')) for size in (1, 128)]
            lines.append(f"| {seed} | {fit['training_seconds']/60:.2f} | 第 {fit['selected_epoch']} 轮，{fit['selected_model']} | "
                         f"{method} | {' | '.join(times)} |")
    lines += ['', '训练耗时为纳入训练曲线的各轮总和。推理测量从 CPU 图像开始，到 CPU 分类与风险分数为止。', '']
    (run_root / 'results.md').write_text('\n'.join(lines), encoding='utf-8')


def run(training, run_root, baseline):
    training, run_root, baseline = map(bounded, (training, run_root, baseline))
    logs = run_root / 'commands'
    audits = run_root / 'audits'
    evaluation = run_root / 'evaluation'
    screening = run_root / 'screening'
    costs = run_root / 'cost'
    status = run_root / 'status.json'
    run_root.mkdir(parents=True, exist_ok=True)
    phase = 'baseline audit'

    def child(script, args, output, stage):
        if (output / 'summary.json').exists():
            return completed(output)
        if output.exists() and '--resume' not in args:
            # Retain the incomplete attempt before retrying a stage from its inputs.
            incomplete = bounded(output)
            attempt = len(list(logs.glob(f'{stage}-*-command.json'))) + 1
            archived = bounded(run_root / 'interrupted' / f'{stage}-{attempt:03d}')
            archived.parent.mkdir(parents=True, exist_ok=True)
            incomplete.rename(archived)
        run_stage(f'scripts.{script}', [*args, '--output', output], logs, stage)
        return completed(output)

    def train(group):
        seed = 100 * group + 42
        directory = training / f'seed-{seed}'
        args = ['--seed', seed]
        if (directory / 'resume.pt').exists():
            args.append('--resume')
        result = child('train_sure_round16', args, directory, f'train-{seed}')
        if result['seed'] != seed or result['kind'] != 'round16-sure-trained-v1':
            raise ValueError('Expected one completed formal training for the specified seed.')
        child('audit_sure_round16', ['--training', directory], audits / 'training' / f'group-{group}', f'audit-training-{group}')

    def compare(domain, group):
        args = ['--domain', domain, '--group', group, '--training', training]
        directory = evaluation / domain / f'group-{group}'
        child('evaluate_sure_round16', args, directory, f'evaluate-{domain}-{group}')
        child('audit_sure_round16', ['--evaluation', directory], audits / domain / f'group-{group}', f'audit-{domain}-{group}')

    def status_row(state, **details):
        write_json(status, {'state': state, 'phase': phase, 'updated': now(), **details})

    with WakeGuard():
        try:
            status_row('running')
            completed(baseline)
            for group in (1, 2):
                phase = f'development seed {100 * group + 42}'
                status_row('running')
                directory = baseline / 'selection' / f'group-{group}'
                child('audit_sure_round16', ['--evaluation', directory], audits / 'baseline' / f'group-{group}', f'audit-baseline-{group}')
                train(group)
                compare('selection', group)
            phase = 'development gate'
            status_row('running')
            gate = child('analyze_sure_round16', ['--screening', '--evaluation', evaluation, '--audits', audits], screening, 'screening')
            if gate['expand']:
                for group in (3, 4, 5):
                    phase = f'expansion seed {100 * group + 42}'
                    status_row('running', expand=True)
                    train(group)
                for domain in (*HISTORICAL, *CORRUPTION_DOMAINS):
                    phase = f'five-seed historical comparison {domain}'
                    status_row('running', expand=True)
                    for group in range(1, 6):
                        compare(domain, group)
                    child('analyze_sure_round16', ['--domain', domain, '--evaluation', evaluation],
                          run_root / 'statistics' / domain, f'statistics-{domain}')
            phase = 'inference timing'
            status_row('running', expand=gate['expand'])
            for group in range(1, 6 if gate['expand'] else 3):
                child('benchmark_sure_round16', ['--training', training, '--group', group], costs / f'group-{group}', f'cost-{group}')
            phase = 'report'
            status_row('running', expand=gate['expand'])
            write_report(run_root, training, screening)
            phase = 'complete'
            status_row('complete', expand=gate['expand'], screening_summary_sha256=digest(screening / 'summary.json'),
                       report_sha256=digest(run_root / 'results.md'))
        except Exception as error:
            status_row('failed', error=type(error).__name__, message=str(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=BASE / 'runs/training-20261125')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=BASE / 'audits/baseline-20261125')
    args = parser.parse_args()
    run(args.training, args.output, args.baseline)
