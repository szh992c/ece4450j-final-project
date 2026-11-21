"""Plot all retained quality/call candidates and any measured risk-cost tradeoff."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.conditional_auxiliary_evidence import ROOT, bounded, read, check_sources, verify_stage, verify_audit
from src.evaluate_baselines import write_json, file_sha256
from src.experiment_utils import verify_run


def analyze(run, output):
    run, output = bounded(run), bounded(output)
    if not output.is_relative_to(ROOT / 'outputs/experiments/round13/analysis'):
        raise ValueError('Analysis must use a new grouped round13 directory.')
    check_sources(run)
    if (run / 'summary.json').exists():
        verify_run(run)
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})
    stages = [stage for stage in ('develop', 'confirm') if (run / stage / 'stage-receipt.json').exists()]
    summaries = {}
    for stage in stages:
        result = verify_stage(run, stage)
        if not (run / 'summary.json').exists():
            verify_audit(run, stage)
        points, calls = read(run / stage / 'metrics.json'), read(run / stage / 'calls.json')
        candidates = [name for name in points if name.startswith('C')]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        names = ['MSP', 'R0', 'R1-43', 'R1-44', *candidates]
        for j, view in enumerate(('clean', 'augmented')):
            axes[0].bar(np.arange(len(names)) + (j - .5) * .35,
                        [100 * points[name][view]['at_90']['risk'] for name in names], .35,
                        label='干净' if j == 0 else '受扰', color='#526579' if j == 0 else '#007C83')
        axes[0].set_xticks(range(len(names)), names, rotation=45, ha='right')
        axes[0].set_ylabel('risk@90 (%)')
        axes[0].set_title('同一90%接受预算')
        axes[0].legend()
        for seed, color in ((43, '#007C83'), (44, '#B85C18')):
            chosen = [name for name in candidates if name.endswith(str(seed))]
            for j, view in enumerate(('clean', 'augmented')):
                axes[1].plot([100 * calls[name][view]['rate'] for name in chosen],
                    [100 * (points[name]['M'] - points[f'R1-{seed}']['M']) for name in chosen],
                    'o-' if j == 0 else 's--', color=color, label=f'{seed} ' + ('干净调用率' if j == 0 else '受扰调用率'))
        axes[1].axhline(.2, color='#B85C18', ls=':', label='M容忍上限 +0.20pp')
        axes[1].set_xlabel('实际辅助调用率 (%)')
        axes[1].set_ylabel('M − 对应完整R1 (pp)')
        axes[1].set_title('调用与质量变化')
        axes[1].legend(fontsize=8)
        fig.savefig(output / (stage + '-quality-calls.png'), dpi=180)
        plt.close(fig)
        summaries[stage] = {'summary': result, 'M': {name: row['M'] for name, row in points.items()}, 'calls': calls}
    if (run / 'benchmark/stage-receipt.json').exists():
        cost = verify_stage(run, 'benchmark')
        verify_audit(run, 'benchmark')
        points = read(run / 'confirm/metrics.json')
        primary = read(run / 'develop/frozen-routing.json')['selection']['primary']
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for pool, marker in (('dev', 'o'), ('historical', 's'), ('valid', '^')):
            for name in ('MSP', 'R0', 'R1-43', 'conditional'):
                method = primary if name == 'conditional' else name
                ax.scatter(cost['pools'][pool][name]['1']['mean_ms'], 100 * points[method]['M'], marker=marker,
                           color='#007C83' if name == 'conditional' else '#526579')
                ax.annotate(name + '/' + pool, (cost['pools'][pool][name]['1']['mean_ms'], 100 * points[method]['M']), fontsize=8)
        ax.set_xlabel('完整单图平均时延 (ms)')
        ax.set_ylabel('valid M (%)')
        ax.set_title('确认风险与同轮成本；向左下更好')
        fig.savefig(output / 'risk-cost.png', dpi=180)
        plt.close(fig)
        summaries['benchmark'] = cost
    write_json(output / 'analysis.json', {'run': str(run), 'stages': summaries,
        'source_config_sha256': file_sha256(run / 'config.json'), 'new_model_fits': 0,
        'figures': {p.name: file_sha256(p) for p in output.glob('*.png')}})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run, args.output)


if __name__ == '__main__':
    main()
