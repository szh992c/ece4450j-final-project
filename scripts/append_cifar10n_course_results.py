"""Author the verified Round 29 appendix in an imported PPT Master workspace."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def load_results():
    evidence = ROOT / 'docs/experiments/round29/evidence'
    result = json.loads((evidence / 'cifar10n-test-results.json').read_text(encoding='utf-8'))
    audit = json.loads((evidence / 'cifar10n-independent-audit.json').read_text(encoding='utf-8'))
    assert audit['pass'] and audit['prediction_rows'] == 60000
    assert audit['validation_replay_exact_all_six']
    for row, checked in zip(result['per_seed'], audit['per_model']):
        assert (row['method'], row['seed'], row['correct'], row['samples']) == (
            checked['method'], checked['seed'], checked['correct'], checked['samples'])
        assert row['samples'] == 10000
        assert math.isclose(row['accuracy_pct'], 100 * row['correct'] / row['samples'])
    for row in result['main_table']:
        values = [r['accuracy_pct'] for r in result['per_seed'] if r['method'] == row['method']]
        assert math.isclose(mean(values), row['mean_accuracy_pct'])
        assert math.isclose(stdev(values), row['sample_std_accuracy_pp'])
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(
        result['paired']['paired_t_95_ci_pp'], audit['paired_t_95_ci_pp']))
    return result


def result_rows(result):
    names = {'ce': 'CE', 'sure': 'SURE', 'sure_apr': 'SURE-APR'}
    rows = [['Method', 'Seed 142 (%)', 'Seed 242 (%)', 'Mean (%)', 'Sample SD (pp)']]
    for item in result['main_table']:
        values = [next(r['accuracy_pct'] for r in result['per_seed']
                       if r['method'] == item['method'] and r['seed'] == seed) for seed in (142, 242)]
        rows.append([names[item['method']], *(f'{v:.2f}' for v in values),
                     f"{item['mean_accuracy_pct']:.3f}", f"{item['sample_std_accuracy_pp']:.3f}"])
    return rows


def update_markdown(result):
    rows = result_rows(result)
    table = '\n'.join(['| ' + ' | '.join(rows[0]) + ' |', '| --- | ---: | ---: | ---: | ---: |',
                       *['| ' + ' | '.join(row) + ' |' for row in rows[1:]]])
    appendix = f"""
<!-- pagebreak -->

## Appendix A. CIFAR-10N Worst label-noise extension (Round 29)

This separately retrained extension asks whether M1 (SURE-APR) improves classification when training labels contain real human errors. CIFAR-10N changes training labels; CIFAR-10-C changes test images. These results extend the main clean-training study under a different, fixed recipe. Animal-10N remains pending.

**Data and selection.** Official CIFAR-10N `worse_label` labels [14] were bound by original image index; `clean_label` matched the original CIFAR-10 labels item by item. The existing group-isolated split retained 38,992 Train and 3,901 Validation images. Training, CRL correctness history and checkpoint selection used noisy labels. Clean training labels were used only for alignment and noise-rate audits. The full training pool contains 20,104 incorrect labels out of 50,000 (40.208%); retained Train and Validation contain 15,719 and 1,529, respectively. Each run selected the earliest checkpoint with the highest noisy-validation accuracy. All six models were frozen before testing on the official 10,000 clean CIFAR-10 test images.

**Matched training.** CE, SURE and SURE-APR used randomly initialized CIFAR ResNet-18, seeds 142/242, batch 128 and 200 epochs, with paired backbone initialization and sample order. SGD used learning rate 0.1, momentum 0.9 and weight decay 5e-4. SURE variants retained Cosine(8), Beta(10,10) RegMixup, CRL, SAM (rho=0.05) and SWA from epoch 121 (learning rate 0.05). The noisy-label objective was `CE + 1.0 Auxiliary + 0.2 CRL`, distinct from the main study's 0.5/0.5 weights. SURE-APR replaced half the auxiliary batch: `Auxiliary = 0.5 RegMixup + 0.5 APR` for an even batch. APR inherited the phase-source noisy label; augmentation and sample shuffling used independent random streams. CIFAR crop/flip and [-1,1] normalization were retained; APR operated in denormalized [0,1] pixels. Both SURE variants retained four training forwards per step. Test inference used normalization and one forward, with no APR or test-time augmentation. SIRC-Norm does not change class predictions and was not a separate accuracy comparison.

Table A1. Official clean-test Top-1 accuracy after noisy-label training; sample SD uses ddof=1 across two seeds.

{table}

**Paired comparison and limits.** SURE-APR minus SURE was +2.18 and +1.86 percentage points for seeds 142 and 242, respectively: mean +2.02 pp, sample SD 0.226 pp. The paired t 95% interval is [-0.013, +4.053] pp (n=2, df=1). Both observed differences are positive, but the interval crosses zero; evidence is insufficient for a statistically established improvement. This is an exploratory, single-dataset method comparison. Without a matched clean-label training control, it does not quantify the loss caused by label noise, establish cross-dataset generalization, or infer Gaussian corruption robustness. Test results were not used to reselect checkpoints or change this batch's recipe or seeds.

<!-- pagebreak -->

## Appendix A (continued). Verification and training records

Table A2. Selected checkpoints and recorded training costs. Test denominators are 10,000 per model.

| Method | Seed | Correct | Best epoch | Epoch time (h) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    names = {'ce': 'CE', 'sure': 'SURE', 'sure_apr': 'SURE-APR'}
    for r in result['per_seed']:
        appendix += (f"| {names[r['method']]} | {r['seed']} | {r['correct']} | {r['best_epoch']} | "
                     f"{r['total_epoch_hours']:.3f} | {r['peak_allocated_gib']:.3f} |\n")
    appendix += """
Epoch time sums training, validation, SWA batch-normalization updates and other recorded work within epochs; checkpoint writing outside epochs may be excluded. Runs span the original and optimized execution paths, so these records do not support a method-speed comparison. Memory is PyTorch peak allocated memory, not whole-device usage.

![Round 29 training loss and noisy-validation accuracy](../experiments/round29/evidence/cifar10n-training-curves.png)

Figure A1. All six 200-epoch training trajectories; Validation uses the original noisy labels. Checkpoints were selected using Validation, not these test results.

**Verification and evidence.** All six selected checkpoints replayed their recorded validation accuracy and loss exactly. Official test pixels and labels matched item by item. Independent CSV recomputation verified 60,000 prediction records, each class's 1,000-image denominator, confusion matrices, accuracy and paired statistics; 27 evaluation-artifact hashes were checked. These checks establish consistency with the saved artifacts, not a generalization guarantee.

The repository contains [results and checkpoint/configuration/prediction hashes](../experiments/round29/evidence/cifar10n-test-results.json), [independent audit](../experiments/round29/evidence/cifar10n-independent-audit.json), [per-class accuracy](../experiments/round29/evidence/cifar10n-per-class.csv), [confusion matrices](../experiments/round29/evidence/cifar10n-confusion-matrices.json) and the [single-dataset protocol amendment](../experiments/round29/dataset-evaluation-amendment.md). Per-image predictions remain under `outputs/experiments/round29/run-v5-speed/evaluation/cifar10n-six-models/`; run and audit commands are in `scripts/rounds/round29/README.md`.
"""
    report = ROOT / 'docs/course/final-report.md'
    original = report.read_text(encoding='utf-8').split('\n<!-- pagebreak -->\n\n## Appendix A.')[0]
    if '[14]' not in original:
        original += '\n\n[14] UCSC REAL. CIFAR-10N human annotation labels and original-index alignment. https://github.com/UCSC-REAL/cifar-10-100n\n'
    report.write_text(original.rstrip() + '\n' + appendix, encoding='utf-8', newline='\n')

    source = ROOT / 'docs/course/presentation.md'
    text = source.read_text(encoding='utf-8')
    old = ('Label-noise robustness and cross-dataset generalization remain untested. '
           "SURE's Animal-10N and Food-101N experiments require training on their own noisy datasets.")
    new = ('A separate two-seed CIFAR-10N experiment is in Appendix A8; its improvement interval crosses zero. '
           'Cross-dataset generalization remains untested.')
    text = text.replace(old, new)
    text = text.replace('Updated: 2026-12-11 | 11 main slides + 7 hidden Q&A slides',
                        'Updated: 2026-12-12 | 11 main slides + 8 hidden Q&A slides')
    text = text.replace('补充未验证标签噪声及跨数据集泛化。', '指出 A8 的两种子标签噪声扩展及区间跨零；跨数据集仍未验证。')
    text = text.replace('第 12–18 页在正常放映时隐藏，PDF 保留全部 18 页。', '第 12–19 页在正常放映时隐藏，PDF 保留全部 19 页；A8 为 Round 29 标签噪声扩展。')
    text = text.replace('We have not validated label-noise robustness or cross-dataset generalization. Those are future extensions requiring dataset-specific training and matched baselines.',
                        'Appendix A8 reports a separately retrained two-seed CIFAR-10N comparison. Its paired interval crosses zero. Animal-10N and Food-101N remain untested; cross-dataset claims require dataset-specific training and matched baselines.')
    text = text.replace('第 10 页明确未验证标签噪声与跨数据集泛化。', '第 10 页指向 A8 的 CIFAR-10N 两种子结果，并保留跨数据集未验证边界。')
    question = ('| 标签噪声扩展是否显著？A8 | SURE-APR reaches 84.160% mean accuracy versus 82.140% for SURE. '
                'Paired gains are +2.18 and +1.86 percentage points. The two-seed paired t interval is [-0.013, +4.053] points and crosses zero, so the result is exploratory. Train and validation labels are noisy; the official test labels are clean. The auxiliary and CRL weights are 1.0 and 0.2, unlike the main study. |\n')
    if '| 标签噪声扩展是否显著？' not in text:
        text = text.replace('| Historical 数据是否用于开发？', question + '| Historical 数据是否用于开发？')
    paragraphs = re.findall(r'^> (.+)$', text.split('## Final spoken script')[1].split('## Q&A preparation')[0], re.M)
    counts = [len(p.split()) for p in paragraphs]
    total = sum(counts)
    text = re.sub(r'正文按空白分词为 \d+ 词（Part I \d+，Part II \d+）',
                  f'正文按空白分词为 {total} 词（Part I {sum(counts[:5])}，Part II {sum(counts[5:])}）', text)
    seconds = round(total / 130 * 60)
    text = re.sub(r'纯口播约 \d+ 分 \d+ 秒', f'纯口播约 {seconds//60} 分 {seconds%60} 秒', text, count=1)
    if '\n- A8：' not in text:
        text += ('\n- A8：[Round 29 结果](../experiments/round29/cifar10n-results.md)与[独立复核](../experiments/round29/evidence/cifar10n-independent-audit.json)。'
                 '六模型均已冻结后测试，均值与样本标准差按两种子计算，配对 t 区间跨零；Animal 尚未完成。'
                 '使用 [附录构建器](../../scripts/append_cifar10n_course_results.py) 对原生 PPT 导入工作区追加，命令见复现清单。\n')
    ending = '\r\n' if b'\r\n' in source.read_bytes() else '\n'
    source.write_text(text, encoding='utf-8', newline=ending)
    return paragraphs, total


def author_workspace(workspace, result, paragraphs):
    directory = workspace / 'authoring-svg-flat'
    path = directory / 'slide_10.svg'
    text = path.read_text(encoding='utf-8')
    text = text.replace('Not yet tested: label-noise robustness or cross-dataset generalization',
                        'CIFAR-10N: two-seed extension in A8; its gain interval crosses zero')
    text = text.replace('Animal-10N / Food-101N would require dataset-specific training',
                        'Cross-dataset generalization remains untested (Animal / Food pending)')
    path.write_text(text, encoding='utf-8')
    path = directory / 'slide_11.svg'
    text = path.read_text(encoding='utf-8').replace(
        'Backup: A1 Scoring  |  A2 Conditions  |  A3 Fixed-answer  |  A4 Ablations  |  A5 Compute  |  A6 Blind  |  A7 Round 28',
        'Backup: A1 Scores | A2 Conditions | A3 Fixed-answer | A4 Ablations | A5 Compute | A6 Blind | A7 Round 28 | A8 Label noise')
    path.write_text(text, encoding='utf-8')
    (workspace / 'notes/slide_10.md').write_text(paragraphs[9] + '\n', encoding='utf-8')
    tree = ET.parse(directory / 'slide_18.svg')
    root = tree.getroot()
    for child in list(root):
        root.remove(child)

    def rect(x, y, w, h, color):
        ET.SubElement(root, f'{{{SVG}}}rect', x=str(x), y=str(y), width=str(w), height=str(h), fill=color)

    def label(value, x, y, size=22, color='#0F2537', bold=False):
        group = ET.SubElement(root, f'{{{SVG}}}g', **{
            'id': f'appendix-text-{len(root)}',
            'data-pptx-bounds': f'{x} {y-size} {1232-x} {size*1.4}'})
        node = ET.SubElement(group, f'{{{SVG}}}text', x=str(x), y=str(y), **{
            'font-family': 'Segoe UI', 'font-size': str(size), 'fill': color,
            'font-weight': 'bold' if bold else 'normal'})
        node.text = value

    rect(0, 0, 1280, 720, '#FFFFFF')
    rect(0, 0, 1280, 6, '#D97706')
    label('APPENDIX A8  |  ROUND 29  |  LABEL-NOISE EXTENSION', 48, 35, 14, '#B45309', True)
    label('CIFAR-10N Worst: separately retrained, then frozen and tested', 48, 78, 28, bold=True)
    label('Official clean-test Top-1  |  ResNet-18  |  200 epochs  |  batch 128  |  seeds 142 / 242', 48, 118, 19, '#475569')

    rows = result_rows(result)
    x, y, widths, row_height = 48, 148, [296, 220, 220, 220, 228], 54
    group = ET.SubElement(root, f'{{{SVG}}}g', id='cifar10n-results', **{
        'data-pptx-replace-with': 'table', 'data-pptx-native-authority': 'json'})
    cells = []
    for i, row in enumerate(rows):
        color = '#FFFFFF' if i == 0 else '#065F46' if i == 3 else '#0F2537'
        fill = '#0F2537' if i == 0 else '#ECFDF5' if i == 3 else '#F1F5F9' if i == 2 else '#FFFFFF'
        cells.append([{'text': v, 'fill': fill, 'color': color, 'bold': i in (0, 3),
                       'align': 'l' if j == 0 else 'ctr', 'font_size': 21}
                      for j, v in enumerate(row)])
        offset = x
        for j, (v, w) in enumerate(zip(row, widths)):
            ET.SubElement(group, f'{{{SVG}}}rect', x=str(offset), y=str(y+i*row_height),
                          width=str(w), height=str(row_height), fill=fill, stroke='#CBD5E1', **{'stroke-width': '1'})
            node = ET.SubElement(group, f'{{{SVG}}}text', x=str(offset+12 if j == 0 else offset+w/2),
                                 y=str(y+i*row_height+35), fill=color, **{'font-size': '21',
                                 'text-anchor': 'start' if j == 0 else 'middle',
                                 'font-weight': 'bold' if i in (0, 3) else 'normal'})
            node.text = v
            offset += w
    metadata = ET.Element(f'{{{SVG}}}metadata', type='application/json')
    metadata.text = json.dumps({'schema': 'ppt-master.semantic-table.v2', 'x': x, 'y': y,
        'width': sum(widths), 'height': row_height*4, 'rows': cells, 'column_widths': widths,
        'row_heights': [row_height]*4, 'header_rows': 1, 'strict_grid': True,
        'defaults': {'cell': {'valign': 'middle', 'padding_left': 12, 'padding_right': 12,
                             'padding_top': 6, 'padding_bottom': 6},
                     'run': {'font_family': 'Segoe UI', 'font_size': 21}}})
    group.insert(0, metadata)
    label('APR - SURE: +2.18 / +1.86 pp; mean +2.02 pp', 48, 402, 26, '#065F46', True)
    label('Paired t 95% CI: [-0.013, +4.053] pp (n=2, df=1). Crosses zero: exploratory evidence.', 48, 437, 21, '#B45309')
    label('Protocol: 38,992 Train / 3,901 Val with noisy labels; 10,000 official clean test images.', 48, 486, 21)
    label('Earliest highest-Val checkpoint; all six frozen before testing. Sample SD uses ddof=1.', 48, 516, 21)
    label('Noise recipe: CE + 1.0 Auxiliary + 0.2 CRL; Auxiliary = 0.5 RegMixup + 0.5 APR.', 48, 546, 21)
    label('APR keeps the phase-source noisy label; same four training forwards and one test forward.', 48, 576, 21)
    label('No matched clean-training control; no noise-loss estimate or cross-dataset claim. Animal pending.', 48, 621, 20, '#475569')
    label('Audit: 60,000 CSV predictions, official test alignment and six validation replays verified.', 48, 651, 20, '#475569')
    rect(48, 682, 1184, 1, '#CBD5E1')
    label('Source: docs/experiments/round29/evidence/cifar10n-test-results.json + independent audit', 48, 704, 12, '#475569')
    label('A8', 1200, 704, 12, '#1E3A5F', True)
    tree.write(directory / 'appendix_cifar10n.svg', encoding='utf-8', xml_declaration=True)
    notes = ('This is a separate noisy-label training experiment, not a CIFAR-10-C corruption test. '
             'SURE-APR achieved 84.160 percent mean accuracy versus 82.140 for SURE, with paired gains of 2.18 and 1.86 percentage points. '
             'The two-seed paired t interval crosses zero, so this is exploratory evidence. '
             'Training, CRL and validation selection used noisy labels; all six checkpoints were frozen before official clean-test evaluation. '
             'The noise recipe uses auxiliary and CRL weights of 1.0 and 0.2, unlike the main study; Animal and a matched clean-training control remain pending.')
    (workspace / 'notes/appendix_cifar10n.md').write_text(notes + '\n', encoding='utf-8')
    plan = {'schema': 'ppt-master.roundtrip-page-plan.v1', 'pages': [
        *[{'source_slide': i} for i in range(1, 19)],
        {'source_slide': 18, 'svg': 'appendix_cifar10n.svg'}]}
    (workspace / 'page_plan.json').write_text(json.dumps(plan, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    assert workspace.is_relative_to(ROOT) and (workspace / 'sources/source.pptx').is_file()
    result = load_results()
    paragraphs, words = update_markdown(result)
    author_workspace(workspace, result, paragraphs)
    print(json.dumps({'status': 'authored', 'slides': 19, 'main_slides': 11,
                      'hidden_slides': list(range(12, 20)), 'spoken_words': words}))


if __name__ == '__main__':
    main()
