"""Export audited fixed comparisons, complete explanatory sets and figures."""

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.audit_cross_layer_round10 import independent_acceptance
from scripts.organize_experiments import read, write, sha
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.baselines import risk_coverage_curve
from src.confirmation_evidence import verify_independent_audit
from src.experiment_utils import Trajectory, finalize, verify_run


ROOT = Path(__file__).absolute().parents[1]
METHODS = ('formal_rm', 'R0', 'R1-43', 'R1-44', 'MSP', 'Margin', 'Entropy')
VIEWS = ('clean', 'augmented')
COLORS = {'formal_rm': '#CC79A7', 'R0': '#777777', 'R1-43': '#0072B2', 'R1-44': '#009E73',
          'MSP': '#999999', 'Margin': '#D55E00', 'Entropy': '#E69F00'}
LABELS = {'formal_rm': '正式 RM', **{name: name for name in METHODS if name != 'formal_rm'}}


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def explanation_masks(data, predictions, view):
    errors = data['errors'][view].astype(bool)
    primary = data['final_logits'][view].argmax(1)
    aux43, aux44 = data['aux43_logits'][view].argmax(1), data['aux44_logits'][view].argmax(1)
    all_wrong = errors & (aux43 != data['targets']) & (aux44 != data['targets'])
    high = data['x_R0'][view, :, 0] >= .99
    masks = {'high-confidence-errors': errors & high, 'all-three-wrong': all_wrong,
             'all-three-same-wrong': all_wrong & (primary == aux43) & (primary == aux44)}
    accepted = {}
    for name in ('formal_rm', 'R0', 'R1-43', 'R1-44'):
        mask = independent_acceptance(data['ids'], predictions[name][view]).astype(bool)
        np.testing.assert_array_equal(mask, predictions[name + '_accepted'][view])
        accepted[name] = mask
        masks[name + '-false-rejected-correct'] = ~errors & ~mask
    for name in ('R1-43', 'R1-44'):
        for reference in ('R0', 'formal_rm'):
            new_reject = accepted[reference] & ~accepted[name]
            refill = ~accepted[reference] & accepted[name]
            prefix = name + '-minus-' + reference + '-'
            masks.update({prefix + 'new-rejected-errors': new_reject & errors,
                prefix + 'new-rejected-correct': new_reject & ~errors,
                prefix + 'refilled-errors': refill & errors, prefix + 'refilled-correct': refill & ~errors})
    summary = {'main_errors': int(errors.sum()), 'aux43_errors': int((aux43 != data['targets']).sum()),
        'aux44_errors': int((aux44 != data['targets']).sum()), 'all_three_wrong': int(all_wrong.sum()),
        'all_three_same_wrong': int(masks['all-three-same-wrong'].sum())}
    for name, mask in (('high_confidence_errors', high & errors), ('high_confidence_correct', high & ~errors)):
        summary[name] = {'count': int(mask.sum()), 'aux43_disagreements': int((mask & (primary != aux43)).sum()),
            'aux44_disagreements': int((mask & (primary != aux44)).sum()),
            'accepted_at_90': {method: int((mask & value).sum()) for method, value in accepted.items()}}
    return masks, summary


def quality_figures(run, output, data, predictions):
    metrics, differences = read(run / 'confirm/metrics.json'), read(run / 'confirm/comparisons.json')
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11})
    names = list(METHODS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    positions = np.arange(len(names))
    for j, view in enumerate(VIEWS):
        axes[0].bar(positions + (j - .5) * .36, [metrics[name][view]['at_90']['risk'] * 100 for name in names],
                    width=.36, label='干净' if j == 0 else '固定受扰', color='#0072B2' if j == 0 else '#D55E00')
    axes[0].set(xticks=positions, xticklabels=[LABELS[n] for n in names], ylabel='接受图片的错误率（%）',
                title='各域固定接受 62,436 / 69,373 张')
    axes[0].tick_params(axis='x', rotation=25)
    axes[0].legend()
    values = [metrics[name]['M'] * 100 for name in names]
    bars = axes[1].bar(positions, values, color=[COLORS[n] for n in names])
    axes[1].bar_label(bars, labels=[f'{v:.3f}' for v in values], padding=3, fontsize=9)
    axes[1].set(xticks=positions, xticklabels=[LABELS[n] for n in names], ylabel='M（%）',
                title='干净／受扰 risk@90 等权平均', ylim=(28.8, 30.5))
    axes[1].tick_params(axis='x', rotation=25)
    fig.savefig(output / 'quality-at90.png', dpi=180)
    plt.close(fig)
    pairs = ['R1-43 minus formal_rm', 'R1-43 minus R0', 'R1-44 minus formal_rm', 'R1-44 minus R0']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout='constrained')
    for axis, field, title in zip(axes, (*VIEWS, 'M'), ('干净', '固定受扰', '两域平均 M')):
        for index, pair in enumerate(pairs):
            record = differences[pair]
            low, high = np.array(record['intervals'][field]) * 100
            point = record['point'][field] * 100
            axis.errorbar(point, index, xerr=[[max(0, point - low)], [max(0, high - point)]],
                          fmt='o', capsize=4, color=COLORS[pair.split(' minus ')[0]])
        axis.axvline(0, color='black', lw=.8)
        axis.axvline(-.20 if field == 'M' else .10 if field == 'clean' else 0,
                     color='gray', ls='--', lw=.8)
        axis.set(yticks=range(len(pairs)), yticklabels=[p.replace(' minus ', ' − ').replace('formal_rm', '正式 RM') for p in pairs],
                 xlabel='风险差值（百分点）；负值更好', title=title)
        axis.invert_yaxis()
    fig.suptitle('按类别／近重复组配对 bootstrap：2,000 次、固定模型')
    fig.savefig(output / 'paired-differences.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    from scipy.special import expit
    for j, view in enumerate(VIEWS):
        for name in ('formal_rm', 'R0', 'R1-43', 'R1-44'):
            coverage, risk = risk_coverage_curve(1 - data['errors'][j], predictions[name][j])
            indices = np.unique(np.r_[np.linspace(0, len(coverage) - 1, 1000, dtype=int), len(coverage) - 1])
            axes[0, j].plot(coverage[indices] * 100, risk[indices] * 100, label=LABELS[name], color=COLORS[name])
            probability = predictions[name][j] if name == 'formal_rm' else expit(predictions[name][j])
            bucket = np.minimum((probability * 15).astype(int), 14)
            xs, ys = [], []
            for index in range(15):
                mask = bucket == index
                if mask.any():
                    xs.append(float(probability[mask].mean()))
                    ys.append(float(data['errors'][j, mask].mean()))
            axes[1, j].plot(xs, ys, marker='o', ms=3, color=COLORS[name], label=LABELS[name])
        axes[0, j].axvline(90, color='gray', ls='--', lw=.8)
        axes[0, j].set(xlabel='接受比例（%）', ylabel='接受错误率（%）', title='干净' if j == 0 else '固定受扰')
        axes[0, j].legend()
        axes[1, j].plot([0, 1], [0, 1], color='gray', ls='--')
        axes[1, j].set(xlabel='平均预测错误概率', ylabel='实际错误比例', title='15 等宽箱校准诊断')
        axes[1, j].legend()
    fig.savefig(output / 'curves-and-calibration.png', dpi=180)
    plt.close(fig)
    return ['quality-at90.png', 'paired-differences.png', 'curves-and-calibration.png']


def cost_figure(run, output):
    if not (run / 'benchmark/summary.json').exists():
        return []
    cost = read(run / 'benchmark/summary.json')['pools']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    methods = ('RM-Clean', 'R0', 'candidate')
    for j, pool in enumerate(('dev', 'historical')):
        for axis, batch in zip(axes, ('1', '128')):
            values = [cost[pool][method][batch]['mean_ms'] for method in methods]
            bars = axis.bar(np.arange(3) + (j - .5) * .35, values, width=.35,
                            label='开发计时池' if j == 0 else '历史计时池', color='#0072B2' if j == 0 else '#D55E00')
            axis.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3)
            axis.set(xticks=np.arange(3), xticklabels=('正式 RM', 'R0', 'R1-43'),
                     ylabel='完整调用平均耗时（ms）', title='batch ' + batch)
            axis.legend()
    fig.suptitle('预处理、传输、全部前向与评分；每池两个独立进程各五块')
    fig.savefig(output / 'complete-inference-cost.png', dpi=180)
    plt.close(fig)
    return ['complete-inference-cost.png']


def analyze(run, output):
    completed = verify_run(run)
    quality = verify_independent_audit(run, 'quality')
    if completed['benchmark_performed']:
        verify_independent_audit(run, 'cost')
    output = output.absolute()
    if (not output.is_relative_to(ROOT / 'outputs/experiments/round12/analysis')
            or not output.resolve().is_relative_to((ROOT / 'outputs/experiments/round12/analysis').resolve())):
        raise ValueError('Analysis must use a separate round12 analysis directory.')
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    data = arrays(run / 'confirm/input.npz')
    predictions = arrays(run / 'confirm/predictions.npz')
    included = read(run / 'select/included.json')
    figures = quality_figures(run, output, data, predictions) + cost_figure(run, output)
    sets, diagnostics, cases = {}, {}, []
    for view_index, view in enumerate(VIEWS):
        masks, diagnostics[view] = explanation_masks(data, predictions, view_index)
        sets[view] = {category: {'count': int(mask.sum()), 'ids': data['ids'][mask].tolist()} for category, mask in masks.items()}
        selected = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        folder = output / 'cases/images' / view
        folder.mkdir(parents=True)
        for count, row in enumerate(selected):
            original = int(data['ids'][row])
            with Image.open(included[row]['path']) as image:
                rgb = np.asarray(image, np.uint8)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != included[row]['pixel_sha256']:
                raise ValueError('Explanation source pixels differ from the audited selection.')
            if view == 'augmented':
                rgb = (apply_augmentation(rgb, make_augmentation_plan(original, 20261155)).numpy().transpose(1, 2, 0)
                       * 255).round().clip(0, 255).astype(np.uint8)
            image_path = folder / f'id{original}.png'
            Image.fromarray(rgb).save(image_path)
            categories = [name for name, mask in masks.items() if mask[row]]
            cases.append({'view': view, 'original_image_id': original, 'categories': categories,
                'image': image_path.relative_to(output).as_posix(), 'sha256': sha(image_path),
                'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
                'source_pixel_sha256': included[row]['pixel_sha256'], 'source_id': included[row]['source_id'],
                'group_id': int(data['groups'][row]), 'target': int(data['targets'][row]),
                'original_prediction': int(data['final_logits'][view_index, row].argmax()),
                'aux43_prediction': int(data['aux43_logits'][view_index, row].argmax()),
                'aux44_prediction': int(data['aux44_logits'][view_index, row].argmax()),
                'original_MSP': float(data['x_R0'][view_index, row, 0]),
                'error_scores': {name: float(predictions[name][view_index, row]) for name in METHODS},
                'accepted_at_90': {name: bool(predictions[name + '_accepted'][view_index, row]) for name in METHODS}})
            if count % 5000 == 0:
                print({'explanation_view': view, 'exported': count, 'selected': len(selected)}, flush=True)
        trajectory.add('explanation_view_saved', view=view, original_view_cases=len(selected))
    write(output / 'case-sets.json', sets)
    write(output / 'case-index.json', cases)
    write(output / 'explanation-summary.json', diagnostics)
    priority = ('high-confidence-errors', 'all-three-same-wrong', 'R1-43-false-rejected-correct',
                'R1-43-minus-formal_rm-new-rejected-errors', 'R1-43-minus-formal_rm-refilled-errors',
                'R1-43-minus-formal_rm-refilled-correct')
    previews, used = [], set()
    for category in priority:
        for view in VIEWS:
            choices = [case for case in cases if case['view'] == view and category in case['categories']
                       and (view, case['original_image_id']) not in used][:2]
            for case in choices:
                previews.append({**case, 'preview_category': category})
                used.add((view, case['original_image_id']))
    if previews:
        canvas = Image.new('RGB', (6 * 200, 4 * 178), 'white')
        draw = ImageDraw.Draw(canvas)
        font_path = Path('C:/Windows/Fonts/msyh.ttc')
        font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()
        for index, case in enumerate(previews[:24]):
            x, y = index % 6 * 200, index // 6 * 178
            with Image.open(output / case['image']) as image:
                canvas.paste(image.resize((100, 100), Image.Resampling.NEAREST), (x + 45, y + 4))
            draw.text((x + 4, y + 108), f"ID {case['original_image_id']} {case['view']}", font=font, fill='black')
            draw.text((x + 4, y + 128), f"类别 {case['target']} 预测 {case['original_prediction']} MSP {case['original_MSP']:.3f}", font=font, fill='black')
            text = case['preview_category'].replace('R1-43-minus-formal_rm-', '').replace('R1-43-', '')
            draw.text((x + 4, y + 148), text, font=font, fill='black')
        canvas.save(output / 'case-preview.png')
        write(output / 'case-preview-index.json', previews[:24])
        figures.append('case-preview.png')
    result = {'kind': 'round12-independent-confirmation-analysis-v1', 'status': 'passed',
        'source': str(run), 'source_summary_sha256': sha(run / 'summary.json'),
        'source_manifest_sha256': sha(run / 'manifest.json'), 'quality_audit_sha256': sha(run / 'quality-audit.json'),
        'executed_source_sha256': sha(Path(__file__)), 'originals': len(included), 'cases': len(cases),
        'category_memberships': sum(row['count'] for group in sets.values() for row in group.values()),
        'figures': figures, 'quality_pass': quality['quality_pass'], 'selection_used_for_tuning': False,
        'class_predictions_always_seed42': True, 'augmented_PNGs_are_display_only_uint8_roundings': True}
    write(output / 'analysis.json', result)
    finalize(output, result, trajectory)
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run.absolute(), args.output.absolute())


if __name__ == '__main__':
    main()
