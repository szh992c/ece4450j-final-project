"""Export mean risk-coverage figures from all five independently audited pipelines."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, verify_completed
from src.round14_reliability import METHODS, VIEWS


DOMAINS = ('cinic-valid', 'stl')
COLORS = ('#6c7786', '#8296b0', '#b28b59', '#986baf', '#6e9b55', '#a28b68',
          '#338fa3', '#68a4ae', '#00877e', '#46b7a4', '#b5b6b8')


def plot(evaluation, audit, output):
    summary = verify_completed(evaluation)
    verified = verify_completed(audit)
    if (verified.get('pass') is not True
            or verified['evaluation_summary_sha256'] != digest(evaluation / 'summary.json')
            or summary['complete_groups'] != 5):
        raise ValueError('Curves require the bound, passing all-five evaluation audit.')
    expected_output = ROOT / 'docs/experiments/round14/curves'
    if output.resolve() != expected_output.resolve() or output.exists():
        raise ValueError('Create a new round14/curves evidence export without replacing prior bytes.')
    inputs, per_domain = {}, {}
    for domain in DOMAINS:
        entries = summary['domains'][domain]
        if len(entries) != 5:
            raise ValueError('Curves require five complete seeds for each confirmation domain.')
        values, coverage = [], None
        for group in range(1, 6):
            folder = evaluation / domain / f'group-{group}'
            point = verify_completed(folder)
            if point != entries[group - 1]:
                raise ValueError('Curve group summary differs from the completed evaluation.')
            source = folder / 'risk-coverage.npz'
            if digest(source) != read_json(folder / 'manifest.json')['risk-coverage.npz']:
                raise ValueError('Raw curve differs from its original completed manifest.')
            with np.load(source, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['methods'], np.array(METHODS))
                np.testing.assert_array_equal(saved['views'], np.array(VIEWS))
                if coverage is None:
                    coverage = saved['coverage'].copy()
                else:
                    np.testing.assert_array_equal(coverage, saved['coverage'])
                risk = saved['risk'].copy()
            n = point['samples']
            if (risk.shape != (len(METHODS), 2, n) or coverage.shape != (n,)
                    or not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1))):
                raise ValueError('Risk-coverage arrays have invalid dimensions or values.')
            np.testing.assert_array_equal(coverage, np.arange(1, n + 1) / n)
            for index, method in enumerate(METHODS):
                for view, name in enumerate(VIEWS):
                    keep = int(np.ceil(.9 * n))
                    np.testing.assert_allclose(risk[index, view, keep - 1],
                                               point['metrics'][method][name]['risk_at_90'], rtol=0, atol=1e-14)
            values.append(risk)
            inputs[source.relative_to(ROOT).as_posix()] = {'sha256': digest(source),
                'manifest_sha256': digest(folder / 'manifest.json'),
                'summary_sha256': digest(folder / 'summary.json')}
        per_domain[domain] = (coverage, np.stack(values))
    output.mkdir(parents=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    rows = []
    for column, domain in enumerate(DOMAINS):
        coverage, values = per_domain[domain]
        n = len(coverage)
        # Keep actual observed rank positions, including the exact risk@90 rank.
        positions = np.unique(np.r_[np.linspace(0, n - 1, 201).round().astype(int),
                                    int(np.ceil(.9 * n)) - 1])
        mean, sd = values.mean(0), values.std(0, ddof=1)
        for view, name in enumerate(VIEWS):
            axis = axes[view, column]
            for index, method in enumerate(METHODS):
                axis.plot(100 * coverage[positions], 100 * mean[index, view, positions],
                    color=COLORS[index], linewidth=2.2 if method == 'C25-A' else 1.1,
                    linestyle='--' if method in ('C25-B', 'R1-B', 'Entropy') else '-',
                    alpha=.6 if method == 'Entropy' else 1., label=method)
                for position in positions:
                    rows.append({'domain': domain, 'method': method, 'view': name,
                        'n_seeds': 5, 'samples_per_seed': n, 'accepted_per_seed': int(position + 1),
                        'coverage': float(coverage[position]),
                        'risk_percent_mean': float(100 * mean[index, view, position]),
                        'risk_percent_sd': float(100 * sd[index, view, position])})
            axis.axvline(90, color='#bcc4cc', linewidth=.8, linestyle=':')
            axis.set(xlim=(0, 100), ylim=(0, max(5., 105 * mean[:, view].max())),
                     xlabel='Coverage (%)', ylabel='Risk (%)',
                     title=('CINIC historical confirmation' if domain == 'cinic-valid' else 'STL-10 (9 common classes)')
                           + (' / clean' if view == 0 else ' / paired perturbation'))
            axis.grid(axis='y', color='#e4e8ec', linewidth=.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=6, frameon=False)
    fig.savefig(output / 'risk-coverage.png', dpi=180)
    plt.close(fig)
    with (output / 'risk-coverage-summary.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = ('# 第十四轮风险与覆盖率\n\n'
            '图中每条线为五组完整 pipeline 在同一接受数量下的平均风险，分别呈现 CINIC 历史确认与 STL 九类的干净／配对受扰视图。'
            '风险分数排序、同分哈希和错误标签由正式评分审计核验；90% 覆盖率使用 `ceil(0.9N)` 的实际接受数量。\n\n'
            '![五组平均 risk-coverage](risk-coverage.png)\n\n'
            '[曲线摘要表](risk-coverage-summary.csv)保存每个绘图位置的实际接受数量、覆盖率、五组均值和样本标准差。'
            '标准差描述训练重复的离散程度；正式主比较的 t 区间和层次 bootstrap 区间见[结果报告](../results.md)。'
            '完整逐排名曲线与原始接受集合保留在本地评分目录，公开摘要不替代完整数组。\n\n'
            '[来源与导出摘要](plot-binding.json) · [固定计划](../plan.md)\n')
    (output / 'README.md').write_text(text, encoding='utf-8')
    binding = {'schema': 'round14-audited-risk-coverage-export-v1',
        'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'evaluation_summary_sha256': digest(evaluation / 'summary.json'),
        'evaluation_audit_summary_sha256': digest(audit / 'summary.json'),
        'source_script': Path(__file__).relative_to(ROOT).as_posix(), 'source_script_sha256': digest(Path(__file__)),
        'input_curves': inputs, 'output_files': {p.name: {'sha256': digest(p), 'bytes': p.stat().st_size}
                                               for p in output.iterdir() if p.is_file()},
        'seeds': [142, 242, 342, 442, 542], 'csv_rows': len(rows),
        'new_model_inference': False, 'new_bootstrap': False,
        'display_sampling': '201 uniformly spaced actual ranks plus exact ceil(.9N) rank; full curves remain local'}
    with (output / 'plot-binding.json').open('x', encoding='utf-8') as handle:
        json.dump(binding, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'risk_coverage_export': 'complete', 'source_curves': len(inputs), 'summary_rows': len(rows)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation', 'audit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    plot(args.evaluation.resolve(), args.audit.resolve(), args.output.resolve())
