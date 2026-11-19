"""Scientific figures and SHA-bound explanatory image sets from frozen scores."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw

from scripts.organize_experiments import read, write, sha
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.experiment_utils import Trajectory, finalize


ROOT = Path(__file__).absolute().parents[1]
METHODS = ('R0', 'R1-43', 'R1-44', 'R2')
VIEWS = ('clean', 'augmented')
COLORS = {'R0': '#666666', 'R1-43': '#0072B2', 'R1-44': '#009E73', 'R2': '#D55E00', 'formal_rm': '#CC79A7'}


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def case_pixels(run, partition, view, ids):
    if partition == 'confirmation':
        records = read(run / 'confirmation/included.json')
        first = 1_000_000
        for original in ids:
            source = Path(records[int(original) - first]['path'])
            with Image.open(source) as image:
                rgb = np.asarray(image, np.uint8)
            if view == 'augmented':
                rgb = (apply_augmentation(rgb, make_augmentation_plan(int(original), 20261155)).numpy()
                       .transpose(1, 2, 0) * 255).round().clip(0, 255).astype(np.uint8)
            yield original, rgb
        return
    data = arrays(ROOT / 'outputs/early-exit-round8-20261116-111742-084042/reliability-inputs.npz')
    index = {int(original): row for row, original in enumerate(data['ids'])}
    for original in ids:
        values = data[view][index[int(original)]].transpose(1, 2, 0)
        rgb = values if values.dtype == np.uint8 else (values * 255).round().clip(0, 255).astype(np.uint8)
        yield original, rgb


def export_cases(run, output, stage, data, score_sets):
    base = output / 'cases' / stage
    base.mkdir(parents=True)
    ids = data['ids']
    selections = []
    for j, view in enumerate(VIEWS):
        errors = data['errors'][j].astype(bool)
        high = data['x_R0'][j, :, 0] >= .99
        all_wrong = errors & (data['aux43_logits'][j].argmax(1) != data['targets']) & (data['aux44_logits'][j].argmax(1) != data['targets'])
        masks = {'high-confidence-errors': errors & high, 'all-three-wrong': all_wrong}
        for method, scores in score_sets.items():
            if method not in METHODS:
                continue
            if stage == 'fit':
                accepted = np.zeros(len(ids), bool)
                oof = arrays(run / 'fit/oof-predictions.npz')
                from scripts.audit_cross_layer_round10 import independent_acceptance
                for fold in range(5):
                    rows = np.flatnonzero(oof['fold'] == fold)
                    accepted[rows] = independent_acceptance(ids[rows], scores[j, rows]).astype(bool)
            else:
                from scripts.audit_cross_layer_round10 import independent_acceptance
                accepted = independent_acceptance(ids, scores[j]).astype(bool)
            masks[method + '-false-rejected-correct'] = ~errors & ~accepted
        for category, mask in masks.items():
            chosen = ids[mask]
            folder = base / view / category
            folder.mkdir(parents=True)
            for original, rgb in case_pixels(run, stage, view, chosen):
                image_path = folder / f'id{int(original)}.png'
                Image.fromarray(rgb).save(image_path)
                row = int(np.flatnonzero(ids == original)[0])
                selections.append({'partition': stage, 'view': view, 'category': category, 'original_image_id': int(original),
                    'image': image_path.relative_to(output).as_posix(), 'sha256': sha(image_path),
                    'pixel_sha256': __import__('hashlib').sha256(rgb.tobytes()).hexdigest(),
                    'target': int(data['targets'][row]), 'original_prediction': int(data['final_logits'][j, row].argmax()),
                    'aux43_prediction': int(data['aux43_logits'][j, row].argmax()),
                    'aux44_prediction': int(data['aux44_logits'][j, row].argmax()),
                    'original_MSP': float(data['x_R0'][j, row, 0]),
                    'error_scores': {m: float(values[j, row]) for m, values in score_sets.items()}})
    write(base / 'case-index.json', selections)
    # A small, deterministic contact sheet; the complete image collection remains saved.
    preview = selections[:24]
    if preview:
        canvas = Image.new('RGB', (6 * 150, 4 * 165), 'white')
        draw = ImageDraw.Draw(canvas)
        for index, case in enumerate(preview):
            x, y = (index % 6) * 150, (index // 6) * 165
            with Image.open(output / case['image']) as image:
                canvas.paste(image.resize((112, 112), Image.Resampling.NEAREST), (x + 15, y + 5))
            draw.text((x + 4, y + 121), f"id {case['original_image_id']} {case['view']}", fill='black')
            draw.text((x + 4, y + 139), f"true {case['target']} main {case['original_prediction']}", fill='black')
        canvas.save(output / (stage + '-case-preview.png'))
    return len(selections)


def analyze(run, audit, output):
    result = read(audit / 'audit.json')
    if result['status'] != 'passed' or result['source_summary_sha256'] != sha(run / 'summary.json'):
        raise ValueError('Analysis requires the successful independent audit of this completed run.')
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11})
    fit_metrics = [read(run / f'fit/fold-{i}/metrics.json') for i in range(5)]
    names = [m for m in ('R0', 'R1-43', 'R1-44', 'R2', 'formal_rm')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
    for j, view in enumerate(VIEWS):
        axes[0].bar(np.arange(len(names)) + (j - .5) * .34,
                    [np.mean([p[m][view]['at_90']['risk'] for p in fit_metrics]) * 100 for m in names],
                    width=.34, label='干净' if j == 0 else '固定受扰', color='#0072B2' if j == 0 else '#D55E00')
    axes[0].set(xticks=np.arange(len(names)), xticklabels=names, ylabel='五折 risk@90（%）', title='Fit：所有固定对照')
    for method in METHODS[1:]:
        axes[1].plot(range(5), [(p[method]['M'] - p['R0']['M']) * 100 for p in fit_metrics],
                     marker='o', label=method, color=COLORS[method])
    axes[1].axhline(0, color='black', lw=.8)
    axes[1].axhline(-.20, color='black', ls='--', lw=.8)
    axes[1].set(xticks=range(5), xlabel='固定折', ylabel='M差值（百分点）', title='相对R0；负值表示漏错减少')
    axes[0].legend()
    axes[1].legend()
    fig.savefig(output / 'fit-quality.png', dpi=180)
    plt.close(fig)
    stages = ['policy', 'check'] + (['confirmation'] if (run / 'confirmation/input.npz').exists() else [])
    fig, axes = plt.subplots(1, len(stages), figsize=(5 * len(stages), 4.4), layout='constrained', squeeze=False)
    for axis, stage in zip(axes[0], stages):
        metrics = read(run / stage / 'metrics.json')
        displayed = [m for m in names if m in metrics]
        axis.bar(displayed, [metrics[m]['M'] * 100 for m in displayed], color=[COLORS[m] for m in displayed])
        axis.set(title=stage, ylabel='M：两域 risk@90均值（%）')
        axis.tick_params(axis='x', rotation=25)
    fig.savefig(output / 'stage-quality.png', dpi=180)
    plt.close(fig)
    case_counts = {}
    for stage in ['fit', *stages]:
        data = arrays(run / stage / 'input.npz')
        saved = arrays(run / ('fit/oof-predictions.npz' if stage == 'fit' else stage + '/predictions.npz'))
        scores = {m: saved[m] for m in names if m in saved}
        case_counts[stage] = export_cases(run, output, stage, data, scores)
    analysis = {'status': 'passed', 'source': str(run), 'audit': str(audit),
                'source_summary_sha256': sha(run / 'summary.json'), 'source_manifest_sha256': sha(run / 'manifest.json'),
                'audit_summary_sha256': sha(audit / 'summary.json'), 'case_counts': case_counts,
                'selection_used_for_tuning': False, 'class_predictions_always_seed42': True,
                'figures': ['fit-quality.png', 'stage-quality.png'], 'stages': stages}
    write(output / 'analysis.json', analysis)
    finalize(output, {'kind': 'independent-model-round11-analysis-v1', **analysis}, trajectory)
    print(analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run.absolute(), args.audit.absolute(), args.output.absolute())


if __name__ == '__main__':
    main()
