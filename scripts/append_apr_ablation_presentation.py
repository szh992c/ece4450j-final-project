"""Append A10 to a 20-slide native workspace using frozen Round 27 evidence."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/experiments/round27/evidence'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def load_results():
    audit = json.loads((EVIDENCE / 'apr-ablation-audit.json').read_text(encoding='utf-8'))
    final = json.loads((EVIDENCE / 'apr-ablation-final-artifact-audit.json').read_text(encoding='utf-8'))
    protocol = json.loads((EVIDENCE / 'apr-ablation-protocol.json').read_text(encoding='utf-8'))
    if not (audit['pass'] and final['pass'] and audit['paired_initialization_order_augmentation']):
        raise ValueError('Frozen experiment audits must pass before authoring A10.')
    for name in ('metrics.csv', 'contrasts.csv'):
        if hashlib.sha256((EVIDENCE / ('apr-ablation-' + name)).read_bytes()).hexdigest() != audit['files_sha256'][name]:
            raise ValueError(f'Frozen evidence hash differs: {name}')
    if (protocol['seed'], protocol['epochs'], protocol['train_samples'], protocol['validation_samples']) != (142, 40, 38992, 3901):
        raise ValueError('A10 requires the matched single-seed, 40-epoch protocol.')
    if protocol['official_test_accessed'] or protocol['gaussian']['sigma_pixel_units'] != 0.1:
        raise ValueError('A10 must use the fixed Gaussian development view without test access.')
    with (EVIDENCE / 'apr-ablation-metrics.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if [r['cell'] for r in rows] != list('ABCDEF'):
        raise ValueError('A10 requires six ordered configurations.')
    checked = final['checkpoint_and_selected_logits_independently_verified']
    for row, replay in zip(rows, checked, strict=True):
        cell = row['cell']
        for key in ('apr_fraction', 'aux_weight'):
            if float(row[key]) != protocol['matrix'][cell][key]:
                raise ValueError(f'{cell}: configuration differs from protocol.')
        if (cell, int(row['selected_epoch'])) != (replay['cell'], replay['earliest_best_epoch']):
            raise ValueError(f'{cell}: selected checkpoint differs from independent audit.')
        for domain in ('clean', 'gaussian'):
            n = int(row[domain + '_samples'])
            accepted = int(row[domain + '_accepted_at_90'])
            correct = n - int(row[domain + '_total_errors'])
            if n != 3901 or accepted != math.ceil(0.9 * n):
                raise ValueError(f'{cell}: metric denominator differs.')
            for actual, expected in ((float(row[domain + '_accuracy']), correct/n),
                                     (float(row[domain + '_risk_at_90']), int(row[domain + '_accepted_errors_at_90'])/accepted)):
                if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f'{cell}: saved accuracy/risk fails count recomputation.')
        if replay['correct'] != 3901-int(row['clean_total_errors']) or not replay['pass']:
            raise ValueError(f'{cell}: clean validation replay differs.')
    return rows


def table_rows(rows):
    values = [['Cell', 'APR (%)', 'Aux weight', 'Clean Acc (%)', 'Gaussian Acc (%)', 'Gaussian risk@90 (%)']]
    for row in rows:
        values.append([row['cell'] + (' *' if row['cell'] == 'B' else ''),
                       f"{100*float(row['apr_fraction']):.0f}", f"{float(row['aux_weight']):.1f}",
                       *[f"{100*float(row[key]):.3f}" for key in
                         ('clean_accuracy', 'gaussian_accuracy', 'gaussian_risk_at_90')]])
    return values


def author_workspace(workspace):
    directory = workspace / 'authoring-svg-flat'
    if len(list(directory.glob('slide_*.svg'))) != 20 or (workspace / 'page_plan.json').exists():
        raise ValueError('Import a fresh 20-slide source; this operation appends A10 once.')
    rows = load_results()
    tree = ET.parse(directory / 'slide_20.svg')
    root = tree.getroot()
    # A9 contains only slide-local objects; this copied skeleton is entirely rebuilt.
    if any('layout:' in n.get('data-pptx-source-ref', '') or 'master:' in n.get('data-pptx-source-ref', '') for n in root.iter()):
        raise ValueError('The new page must preserve inherited source objects.')
    for child in list(root):
        root.remove(child)
    root.set('font-family', 'Segoe UI')

    def rect(x, y, w, h, color):
        ET.SubElement(root, f'{{{SVG}}}rect', x=str(x), y=str(y), width=str(w), height=str(h), fill=color)

    def label(value, y, size=21, color='#0F2537', bold=False, x=48):
        group = ET.SubElement(root, f'{{{SVG}}}g', id=f'apr-text-{len(root)}', **{
            'data-pptx-bounds': f'{x} {y-size} {1232-x} {size*1.4}'})
        ET.SubElement(group, f'{{{SVG}}}text', x=str(x), y=str(y), **{
            'font-size': str(size), 'fill': color, 'font-weight': 'bold' if bold else 'normal'}).text = value

    rect(0, 0, 1280, 720, '#FFFFFF')
    rect(0, 0, 1280, 6, '#D97706')
    label('APPENDIX A10  |  ROUND 27  |  APR RATIO / AUXILIARY WEIGHT', 35, 14, '#B45309', True)
    label('50% APR has the lowest Gaussian validation risk in this short run', 78, 28, bold=True)
    label('Matched seed 142, 40 epochs, no SWA  |  38,992 Train / 3,901 Val  |  MSP scoring', 116, 19, '#475569')
    label('Fixed Gaussian Val view: sigma = 0.10 in [0,1] pixels  |  Clean-Val selection  |  Lower risk is better', 143, 19, '#475569')

    values = table_rows(rows)
    x, y, widths, height = 48, 166, [100, 134, 142, 222, 266, 320], 42
    group = ET.SubElement(root, f'{{{SVG}}}g', id='apr-ablation-results', **{
        'data-pptx-replace-with': 'table', 'data-pptx-native-authority': 'json'})
    cells = []
    for i, row in enumerate(values):
        highlight = i == 2
        fill = '#0F2537' if i == 0 else '#ECFDF5' if highlight else '#F1F5F9' if i % 2 == 0 else '#FFFFFF'
        color = '#FFFFFF' if i == 0 else '#065F46' if highlight else '#0F2537'
        cells.append([{'text': v, 'fill': fill, 'color': color, 'bold': i == 0 or highlight,
                       'align': 'l' if j == 0 else 'ctr' if i == 0 else 'r', 'font_size': 20}
                      for j, v in enumerate(row)])
        offset = x
        for j, (v, w) in enumerate(zip(row, widths, strict=True)):
            ET.SubElement(group, f'{{{SVG}}}rect', x=str(offset), y=str(y+i*height),
                          width=str(w), height=str(height), fill=fill, stroke='#CBD5E1', **{'stroke-width': '1'})
            anchor = 'start' if j == 0 else 'middle' if i == 0 else 'end'
            tx = offset+12 if j == 0 else offset+w/2 if i == 0 else offset+w-12
            ET.SubElement(group, f'{{{SVG}}}text', x=str(tx), y=str(y+i*height+28), fill=color,
                          **{'font-size': '20', 'text-anchor': anchor,
                             'font-weight': 'bold' if i == 0 or highlight else 'normal'}).text = v
            offset += w
    metadata = ET.Element(f'{{{SVG}}}metadata', type='application/json')
    metadata.text = json.dumps({'schema': 'ppt-master.semantic-table.v2', 'x': x, 'y': y,
        'width': sum(widths), 'height': height*7, 'rows': cells, 'column_widths': widths,
        'row_heights': [height]*7, 'header_rows': 1, 'strict_grid': True,
        'defaults': {'cell': {'valign': 'middle', 'padding_left': 12, 'padding_right': 12,
                             'padding_top': 4, 'padding_bottom': 4},
                     'run': {'font_family': 'Segoe UI', 'font_size': 20}}})
    group.insert(0, metadata)
    a, b = rows[:2]
    acc_gain = 100*(float(b['gaussian_accuracy'])-float(a['gaussian_accuracy']))
    risk_gain = 100*(float(b['gaussian_risk_at_90'])-float(a['gaussian_risk_at_90']))
    label('* B matches the main training recipe: CE + 0.25 RegMixup + 0.25 APR + 0.5 CRL.', 491, 21, '#065F46', True)
    label(f'B vs A: Gaussian Acc +{acc_gain:.3f} pp, risk@90 {risk_gain:.3f} pp. E has the highest clean Acc.', 525, 21)
    label('All APR or double auxiliary weight does not consistently improve Gaussian robustness.', 558, 21)
    label('50% was fixed before this later check. One seed and 40 epochs do not establish an optimum.', 600, 21, '#B45309')
    label('Main study: 5 seeds x 200 epochs, SWA + SIRC-Norm. This check uses new runs and no official test.', 634, 20, '#475569')
    label('Clean comparisons depend on epoch selection. Gaussian is a development view, not CIFAR-10-C.', 663, 20, '#475569')
    rect(48, 682, 1184, 1, '#CBD5E1')
    label('Source: round27/evidence/apr-ablation-metrics.csv, protocol and independent artifact audits', 704, 12, '#475569')
    label('A10', 704, 12, '#1E3A5F', True, x=1198)
    tree.write(directory / 'appendix_apr_ablation.svg', encoding='utf-8', xml_declaration=True)
    note = ('We fixed 50 percent APR and an auxiliary weight of 0.5 for the original main study, '
            'giving clean cross-entropy plus 0.25 RegMixup, 0.25 APR and 0.5 correctness ranking. '
            'This later sensitivity check compares six matched configurations at seed 142 for 40 epochs, '
            'using new runs, MSP scoring and no SWA, with checkpoints selected only by the earliest highest clean validation accuracy. '
            f'B has Gaussian validation accuracy of {100*float(b["gaussian_accuracy"]):.3f} percent '
            f'and risk at 90 percent coverage of {100*float(b["gaussian_risk_at_90"]):.3f} percent, '
            f'with a risk reduction of {-risk_gain:.3f} percentage points from A on the same fixed Gaussian development view. '
            'E has the highest clean accuracy, and clean comparisons depend on epoch selection, while all APR or doubling the auxiliary weight does not consistently improve Gaussian robustness. '
            'These results support the recipe within this short run but do not establish an optimum or significance across seeds, '
            'and they are separate from the five-seed, 200-epoch main study with SWA and SIRC-Norm and its official CIFAR-10-C evaluation.')
    (workspace / 'notes/appendix_apr_ablation.md').write_text(note+'\n', encoding='utf-8')
    plan = {'schema': 'ppt-master.roundtrip-page-plan.v1', 'pages': [
        *[{'source_slide': i} for i in range(1, 21)],
        {'source_slide': 20, 'svg': 'appendix_apr_ablation.svg'}]}
    (workspace / 'page_plan.json').write_text(json.dumps(plan, indent=2)+'\n', encoding='utf-8')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not workspace.is_relative_to(ROOT) or not (workspace/'sources/source.pptx').is_file():
        raise ValueError('Use an imported native workspace inside this repository.')
    values = author_workspace(workspace)
    print(json.dumps({'status': 'authored', 'slides': 21, 'main_slides': 11, 'table': values}))


if __name__ == '__main__':
    main()
