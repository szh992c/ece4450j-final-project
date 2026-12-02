"""Audit and render the fixed-answer scoring experiment from saved records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from scripts.analyze_b3_fixed_answer import softmax, tie_keys
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run

SEEDS = (42, 43, 44)
GROUPS = ('single', 'A', 'B', 'C', 'D')
OLD = Path('outputs/experiments/b3-ensemble/analysis/b3-member-scaling-20261201-v1')


def build_report(output, source, audit):
    verify_run(OLD)
    metrics = pd.read_csv(output / 'metrics.csv')
    diagnostics = pd.read_csv(output / 'diagnostics.csv')
    with np.load(output / 'bootstrap.npz') as b:
        draws = b['draws'].copy()
        conditions = b['conditions'].tolist()
        comparisons = b['comparisons'].tolist()
    corruption = [x for x in conditions if x != 'clean']
    curves = {g: [] for g in GROUPS}
    cases = {'new_intercept': [], 'new_release': []}
    checks = 0
    for condition in conditions:
        with np.load(output / f'{condition}-decisions.npz') as saved, \
             np.load(source / condition / 'records.npz') as raw, \
             np.load(OLD / f'{condition}-decisions.npz') as old:
            ids, targets = saved['ids'], saved['targets']
            np.testing.assert_array_equal(ids, raw['original_image_id'])
            np.testing.assert_array_equal(targets, raw['targets'])
            np.testing.assert_array_equal(ids, old['ids'])
            probs = softmax(raw['member_logits'])
            np.testing.assert_array_equal(saved['predictions'], probs.argmax(axis=2))
            np.testing.assert_array_equal(saved['predictions'], old['predictions'])
            keys = tie_keys(ids)
            for si, seed in enumerate(SEEDS):
                answer = saved['predictions'][si]
                errors = answer != targets
                position = np.arange(len(ids))
                q = probs.mean(axis=0)
                ext = np.delete(probs, si, axis=0).mean(axis=0)
                expected = [1-probs[si, position, answer], 1-q[position, answer], 1-ext[position, answer]]
                for x in (q, ext):
                    competitors = x.copy()
                    competitors[position, answer] = -np.inf
                    expected.append(competitors.max(axis=1)-x[position, answer])
                accepted = {}
                for gi, group in enumerate(GROUPS):
                    score = saved['scores'][si*5+gi]
                    np.testing.assert_allclose(score, expected[gi], rtol=0, atol=1e-15)
                    if group in ('single', 'A'):
                        previous = old['scores'][si*4 + (0 if group == 'single' else 3)]
                        np.testing.assert_array_equal(score, previous)
                    order = np.lexsort((keys, score))
                    mask = np.zeros(len(ids), dtype=bool)
                    mask[order[:9000]] = True
                    np.testing.assert_array_equal(mask, saved['accepted'][si*5+gi])
                    row = metrics[(metrics.condition == condition) & (metrics.seed == seed) & (metrics.group == group)].iloc[0]
                    assert int((errors & mask).sum()) == row.accepted_errors_at_90
                    accepted[group] = mask
                    if condition != 'clean':
                        curves[group].append(np.cumsum(errors[order]) / np.arange(1, len(ids)+1))
                    checks += 1
                conf = probs[si, position, answer]
                consensus = np.all(probs.argmax(axis=2) == answer[None, :], axis=0)
                for group in GROUPS:
                    for threshold in (0., .95, .99):
                        for subset, part in (('all', np.ones(len(ids), dtype=bool)), ('consensus', consensus), ('disagreement', ~consensus)):
                            selected = errors & (conf >= threshold) & part
                            row = diagnostics[(diagnostics.condition == condition) & (diagnostics.seed == seed) & (diagnostics.group == group) & (diagnostics.threshold == threshold) & (diagnostics.subset == subset)].iloc[0]
                            values = (selected.sum(), (selected & ~accepted[group]).sum(),
                                      (selected & accepted['A'] & ~accepted[group]).sum(),
                                      (selected & ~accepted['A'] & accepted[group]).sum())
                            assert values == tuple(row[x] for x in ('errors','rejected','new_intercepted','new_released'))
                if seed == 42 and condition != 'clean':
                    for kind, mask in (('new_intercept', errors & accepted['A'] & ~accepted['B']),
                                       ('new_release', errors & ~accepted['A'] & accepted['B'])):
                        for i in np.flatnonzero(mask):
                            cases[kind].append({'condition': condition, 'id': int(ids[i]), 'target': int(targets[i]),
                                'prediction': int(answer[i]), 'msp': float(conf[i]),
                                'score_A': float(saved['scores'][si*5+1, i]),
                                'score_B': float(saved['scores'][si*5+2, i])})
    cases = {kind: min(rows, key=lambda row: (row['condition'], row['id'])) if rows else None for kind, rows in cases.items()}
    write_json(output / 'cases.json', cases)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    coverage = np.arange(1, 10001)/10000
    for g in GROUPS:
        ax.plot(coverage, np.mean(curves[g], axis=0)*100, label=g)
    ax.set(xlabel='覆盖率', ylabel='接受集错误率 (%)', xlim=(0, 1), title='风险—覆盖率：受扰条件及主模型平均')
    ax.legend(); ax.grid(alpha=.2); fig.savefig(output/'risk-coverage.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout='constrained', sharey=True)
    for ax, name in zip(axes, ('gaussian_noise','motion_blur','fog','jpeg_compression')):
        for g in GROUPS:
            values = [metrics[(metrics.condition == f'{name}-{sev}') & (metrics.group == g)].risk_at_90.mean()*100 for sev in (1,3,5)]
            ax.plot((1,3,5), values, marker='o', label=g)
        ax.set(title=name, xlabel='强度', xticks=(1,3,5)); ax.grid(alpha=.2)
    axes[0].set_ylabel('risk@90 (%)'); axes[-1].legend(); fig.savefig(output/'risk-by-severity.png', dpi=160); plt.close(fig)
    high = diagnostics[(diagnostics.condition != 'clean') & (diagnostics.threshold == .95) & (diagnostics.subset == 'all')]
    fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
    for i, seed in enumerate(SEEDS):
        values = [high[(high.seed == seed) & (high.group == g)].rejected.sum() for g in GROUPS]
        ax.bar(np.arange(5)+(i-1)*.25, values, width=.25, label=str(seed))
    ax.set(xticks=np.arange(5), xticklabels=GROUPS, ylabel='拦截高置信错误事件数', title='各主模型：12 个受扰条件合计')
    ax.legend(title='seed'); fig.savefig(output/'high-confidence.png', dpi=160); plt.close(fig)
    corrupt_rows = metrics[metrics.condition != 'clean']
    macro = corrupt_rows.groupby('group')[['risk_at_80','risk_at_90','risk_at_95','error_auroc','accuracy','ece_15_bins']].mean()
    pivot = corrupt_rows.groupby(['seed','group']).risk_at_90.mean().unstack()
    clean = metrics[metrics.condition == 'clean'].groupby('group').risk_at_90.mean()
    ci = np.quantile(draws[:, [conditions.index(x) for x in corruption], :, comparisons.index('B-A')].mean(axis=(1,2)), [.025,.975])
    interval_detail = {}
    for di, name in enumerate(comparisons):
        interval_detail[name] = {}
        for si, seed in enumerate(SEEDS):
            interval_detail[name][str(seed)] = {}
            for domain, indices in (('clean', [conditions.index('clean')]), ('corruption', [conditions.index(x) for x in corruption])):
                interval_detail[name][str(seed)][domain] = np.quantile(draws[:, indices, si, di].mean(axis=1), [.025,.975]).tolist()
        interval_detail[name]['mean'] = {}
        for domain, indices in (('clean', [conditions.index('clean')]), ('corruption', [conditions.index(x) for x in corruption])):
            interval_detail[name]['mean'][domain] = np.quantile(draws[:, indices, :, di].mean(axis=(1,2)), [.025,.975]).tolist()
    write_json(output/'intervals-detail.json', interval_detail)
    delta = macro.loc['B','risk_at_90'] - macro.loc['A','risk_at_90']
    gains = high.groupby('group').rejected.sum()
    passed = bool(delta <= -.001 and ci[1] < 0 and (pivot.B <= pivot.A).all()
                  and clean.B-clean.A <= .001 and gains.B > gains.A)
    lines = ['# B3 固定答案评分对照', '', '固定三个主模型的分类答案，比较单模型、A（三成员平均）、B（其余两成员平均）、C（三成员竞争类别差）和 D（其余两成员竞争类别差）。历史 CIFAR-10-C 测试条件仅作配对诊断；未新增训练或 GPU 推理。', '',
        '| 评分 | 受扰 accuracy | risk@80 | risk@90 | risk@95 | error AUROC | ECE15 | 干净 risk@90 |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for group in GROUPS:
        ece = '不适用' if group in ('C', 'D') else f'{macro.loc[group,"ece_15_bins"]:.4%}'
        lines.append(f'| {group} | {macro.loc[group,"accuracy"]:.4%} | {macro.loc[group,"risk_at_80"]:.4%} | {macro.loc[group,"risk_at_90"]:.4%} | {macro.loc[group,"risk_at_95"]:.4%} | {macro.loc[group,"error_auroc"]:.5f} | {ece} | {clean[group]:.4%} |')
    lines += ['', '| 主模型 | A risk@90 | B risk@90 | B−A (pp) |', '| --- | ---: | ---: | ---: |']
    for seed in SEEDS:
        lines.append(f'| {seed} | {pivot.loc[seed,"A"]:.4%} | {pivot.loc[seed,"B"]:.4%} | {(pivot.loc[seed,"B"]-pivot.loc[seed,"A"])*100:+.4f} |')
    lines += ['', f'主比较 B−A：{delta*100:+.4f} pp，95% 配对区间 [{ci[0]*100:+.4f}, {ci[1]*100:+.4f}] pp。{len(draws):,} 次类别分层原图重抽，所有条件和方法共享抽样；区间只反映固定模型的样本不确定性。预设保留条件：**{"通过" if passed else "未通过"}**。C、D 是排序分数，不计算概率 ECE。', '',
        '## 高置信错误与代价', '', '主模型 MSP≥0.95 且判错，以下为 12 条件的错误事件，同一原图跨条件重复计数。', '',
        '| 主模型 | A 拦截 | B 拦截 | B 新拦截 | B 新放行 |', '| --- | ---: | ---: | ---: | ---: |']
    for seed in SEEDS:
        a = high[(high.seed == seed)&(high.group == 'A')].rejected.sum()
        b = high[(high.seed == seed)&(high.group == 'B')]
        lines.append(f'| {seed} | {a} | {b.rejected.sum()} | {b.new_intercepted.sum()} | {b.new_released.sum()} |')
    lines.append('')
    allerr = diagnostics[(diagnostics.condition != 'clean') & (diagnostics.threshold == 0) & (diagnostics.subset == 'all') & (diagnostics.group == 'B')]
    for seed in SEEDS:
        x=allerr[allerr.seed==seed]
        lines.append(f'- seed {seed} 全部错误：B 新拦截 {x.new_intercepted.sum()}，新放行 {x.new_released.sum()}。')
    lines += ['', '## 配对案例（seed 42，B 相对 A）', '']
    for kind, title in (('new_intercept','新拦截'),('new_release','新放行')):
        row = cases[kind]
        lines.append(f'- {title}：{row["condition"]}，原图 ID {row["id"]}，真实类别 {row["target"]}，预测类别 {row["prediction"]}，MSP {row["msp"]:.4f}，A/B 风险 {row["score_A"]:.4f}/{row["score_B"]:.4f}。' if row else f'- {title}：零例。')
    lines += ['', '![风险覆盖率](risk-coverage.png)', '![扰动强度](risk-by-severity.png)', '![高置信错误](high-confidence.png)', '',
        '独立复算逐图评分、排序、接受错误与高置信转移；单模型及 A 逐值匹配原成员数实验。各条件详细指标、≥0.99、分歧分类及全部配对区间见运行目录。',
        '', '`python -m scripts.analyze_b3_score_variants --output <新目录> --bootstrap-repeats 2000 --bootstrap-seed 20261202`', '']
    (output/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    summary = {'pass': passed, 'cases': cases, 'checked_group_conditions': checks,
        'source_manifest_sha256': file_sha256(source/'manifest.json'),
        'source_audit_manifest_sha256': file_sha256(audit/'manifest.json'),
        'baseline_manifest_sha256': file_sha256(OLD/'manifest.json'),
        'analysis_source_sha256': file_sha256(Path('scripts/analyze_b3_score_variants.py')),
        'report_source_sha256': file_sha256(Path('scripts/report_b3_score_variants.py'))}
    write_json(output/'independent-audit.json', summary)
    return summary
