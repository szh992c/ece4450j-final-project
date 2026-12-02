"""Render a round22 report from its sealed evaluation and training records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from src.experiment_utils import Trajectory, finalize, verify_run
from src.cinic_confirmation import digest

SEEDS = (142, 242)
METHODS = ('sure', 'pair', 'pair_asymmetric')
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluation_summary = verify_run(args.evaluation)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    trajectory = Trajectory(args.output)
    trajectory.add('started')
    rows = json.loads((args.evaluation/'metrics.json').read_text(encoding='utf-8'))
    gate = json.loads((args.evaluation/'gate.json').read_text(encoding='utf-8'))
    def row(seed, condition, method):
        return rows[f'{seed}/{condition}/{method}']
    history = {}
    for seed in SEEDS:
        for method in METHODS:
            folder = args.run/'training'/method/f'seed-{seed}'
            verify_run(folder)
            history[seed, method] = json.loads((folder/'history.json').read_text(encoding='utf-8'))
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout='constrained')
    for method in ('pair','pair_asymmetric'):
        for key, ax in (('violation_fraction', axes[0]), ('wrong_endpoint_gradient_mean', axes[1])):
            records = [history[seed, method] for seed in SEEDS]
            vals = [[r['train']['round22_diagnostics'][key] for r in run] for run in records]
            x = [i+1 for i in range(len(vals[0])) if all(v[i] is not None for v in vals)]
            y = [np.mean([v[i-1] for v in vals]) for i in x]
            ax.plot(x, y, label=method)
    axes[0].set(title='有效对间隔违例比例', xlabel='epoch', ylabel='比例')
    axes[1].set(title='错误端 logits 梯度范数', xlabel='epoch', ylabel='每个有效端点均值')
    for ax in axes: ax.grid(alpha=.2); ax.legend()
    fig.savefig(args.output/'training-mechanism.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, condition in zip(axes, ('validation-clean', 'validation-augmented')):
        for method in METHODS:
            curves = []
            for seed in SEEDS:
                with np.load(args.evaluation / f'seed-{seed}' / method / f'{condition}.npz') as item:
                    curves.append(item['curve'].copy())
            curve = np.mean(curves, axis=0)
            ax.plot(np.arange(1, len(curve)+1)/len(curve), curve*100, label=method)
        ax.set(title=condition, xlabel='coverage', ylabel='risk (%)')
        ax.grid(alpha=.2); ax.legend()
    fig.savefig(args.output/'risk-coverage.png', dpi=160); plt.close(fig)
    lines = ['# 第 22 轮：SURE 单向同图排序', '',
        '两种子、12,000 Train、60 轮；比较 SURE、原双向排序和只更新错误端的排序。分类答案和风险使用各模型自身输出。历史 CIFAR-10-C 为配对诊断。', '',
        '| 组别 | 干净 accuracy | 干净 risk@90 | 模拟受扰 accuracy | 模拟受扰 risk@90 | 模拟受扰 AUROC | 模拟受扰 ECE15 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        clean = [row(s,'validation-clean',method) for s in SEEDS]
        aug = [row(s,'validation-augmented',method) for s in SEEDS]
        mean = lambda data, name: float(np.mean([r[name] for r in data]))
        lines.append(f'| {method} | {mean(clean,"accuracy"):.4%} | {mean(clean,"risk90"):.4%} | {mean(aug,"accuracy"):.4%} | {mean(aug,"risk90"):.4%} | {mean(aug,"auroc"):.5f} | {mean(aug,"ece15"):.4%} |')
    ci = gate['ci95']
    lines += ['', f"单向−双向受扰 risk@90：平均 {gate['mean_delta']*100:+.4f} pp；两个 seed 分别为 {gate['risk_delta_by_seed'][0]*100:+.4f}、{gate['risk_delta_by_seed'][1]*100:+.4f} pp；95% 类别内近重复组配对区间 [{ci[0]*100:+.4f}, {ci[1]*100:+.4f}] pp。",
        f"工程门槛：{'通过' if gate['engineering_pass'] else '未通过'}；区间跨零：{'是' if gate['statistically_uncertain'] else '否'}。区间仅反映这两个固定模型及历史开发数据的样本不确定性。", '',
        '## 高置信预测', '', 'H、E 和接受错误为两个种子的受扰预测事件总数。', '', '| 组别 | 阈值 | 受扰预测 H | 错误 E | E/H | 接受集高置信错误 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        for threshold in (0.95, 0.99):
            data = [row(s,'validation-augmented',method)[f'high_{threshold}'] for s in SEEDS]
            h, e = sum(x['H'] for x in data), sum(x['E'] for x in data)
            rate = f'{e/h:.3%}' if h else '未定义'
            lines.append(f'| {method} | {threshold} | {h} | {e} | {rate} | {sum(x["accepted_high_errors"] for x in data)} |')
    historical = sorted({k.split('/')[1] for k in rows if not k.split('/')[1].startswith('validation-') and k.split('/')[1] != 'test-clean'})
    lines += ['', '## CIFAR-10-C 宏平均', '', '| 组别 | accuracy | risk@90 | AUROC |', '| --- | ---: | ---: | ---: |']
    for method in METHODS:
        rr = [row(s,c,method) for s in SEEDS for c in historical]
        lines.append(f'| {method} | {np.mean([x["accuracy"] for x in rr]):.4%} | {np.mean([x["risk90"] for x in rr]):.4%} | {np.mean([x["auroc"] for x in rr]):.5f} |')
    with np.load(args.evaluation/'bootstrap.npz') as boot:
        ds = boot['history']
        conditions = boot['history_conditions'].tolist()
        mask = [i for i,c in enumerate(conditions) if c != 'test-clean']
        delta = (ds[:, mask, :, 2] - ds[:, mask, :, 1]).mean(axis=(1,2))
        lo, hi = np.quantile(delta, [.025,.975])
    lines += ['', f'历史 CIFAR-10-C 单向−双向 risk@90 配对区间：[{lo*100:+.4f}, {hi*100:+.4f}] pp；全部条件共用每次原图抽样。', '',
        '## 接受错误转移', '', '每种方法使用自己的预测；新拦截／新放行统计各自接受集合中的错误事件差异。', '']
    for seed in SEEDS:
        a_path = args.evaluation / f'seed-{seed}' / 'pair' / 'validation-augmented.npz'
        b_path = args.evaluation / f'seed-{seed}' / 'pair_asymmetric' / 'validation-augmented.npz'
        with np.load(a_path) as a, np.load(b_path) as b:
            np.testing.assert_array_equal(a['ids'], b['ids'])
            a_bad = a['errors'] & a['accepted']
            b_bad = b['errors'] & b['accepted']
            removed = int((a_bad & ~b_bad).sum())
            added = int((b_bad & ~a_bad).sum())
            correct_to_wrong = int((~a['errors'] & b['errors']).sum())
            wrong_to_correct = int((a['errors'] & ~b['errors']).sum())
            lines.append(f'- seed {seed}：接受错误移除 {removed}、新增 {added}；分类正确→错误 {correct_to_wrong}，错误→正确 {wrong_to_correct}。')
    lines += ['', '## 排序梯度诊断', '', '只累计排序启用的第 7–60 轮。', '', '| 组别 | seed | 有效对合计 | 间隔违例合计 | 正确端平均梯度 | 错误端平均梯度 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in ('pair', 'pair_asymmetric'):
        for seed in SEEDS:
            diag = [r['train']['round22_diagnostics'] for r in history[seed,method]]
            valid = sum(x['valid_pairs'] for x in diag)
            violation = sum(x['violations'] for x in diag)
            avg = lambda key: sum((x[key] or 0)*x['valid_pairs'] for x in diag) / valid if valid else 0.
            lines.append(f'| {method} | {seed} | {valid} | {violation} | {avg("correct_endpoint_gradient_mean"):.6g} | {avg("wrong_endpoint_gradient_mean"):.6g} |')
    lines += ['', '![训练机制](training-mechanism.png)', '![风险覆盖率](risk-coverage.png)', '',
        '每个条件和 seed 的指标、高置信阈值、逐图预测与配对抽样见封存评价。训练梯度均值来自每批排序损失对 logits 的梯度，受该批有效对数量归一化影响。',
        '', '第十七轮权重复核：' + '；'.join(
            f"{name} {'逐位一致' if item['weights_bitwise_equal'] else '不逐位一致'}（旧／新选轮 {item['old_epoch']}/{item['new_epoch']}）"
            for name, item in evaluation_summary['round17_replay'].items()) + '。',
        '', '在项目根目录用一个新运行名复现：`python -m scripts.round22_workflow --run-name pilot-reproduction --mode all`。', '']
    (args.output/'results.md').write_text('\n'.join(lines), encoding='utf-8')
    finalize(args.output, {'kind':'round22-report', 'evaluation_sha256':digest(args.evaluation/'summary.json'),
                           'source_sha256':digest(Path(__file__)), 'gate':gate}, trajectory)
    print(json.dumps({'output': str(args.output), 'gate': gate}, ensure_ascii=True), flush=True)


if __name__ == '__main__': main()
