"""Fill native evidence objects in the hand-authored bilingual slide sources.

The main agent authors the page compositions and wording. This helper only
replaces explicitly named evidence objects with complete source-bound native
Chart/Table payloads and matching SVG previews, without creating slide files.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET
import re
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
NS = {'s': SVG}
FONT = 'Arial, Microsoft YaHei'
BLUE, TEAL, GRAY, ORANGE = '#17324D', '#007C83', '#526579', '#B85C18'
PALE, LINE, WHITE = '#EFF4F8', '#CDD7E0', '#FFFFFF'
METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Entropy')
ALIASES = {
    'zh': ['MSP（最高类别概率）', 'Margin（前两类分数差）', 'DOCTOR-α（概率集中度）', '三成员 Deep Ensemble',
           '仅干净图拟合评分器', '主模型四信号评分', '始终调用辅助 A', '始终调用辅助 B',
           '按需辅助 A（本方法）', '按需辅助 B（预定复验）', 'Entropy（附加对照）'],
    'en': ['MSP (highest class probability)', 'Margin (top-two score gap)', 'DOCTOR-α (probability concentration)',
           'Three-member Deep Ensemble', 'Scorer fitted on clean views only', 'Four-signal primary scorer',
           'Always consult auxiliary A', 'Always consult auxiliary B', 'Conditional auxiliary A (ours)',
           'Conditional auxiliary B (replication)', 'Entropy (supplementary)'],
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text(parent, value, x, y, size, color, align='start', bold=False):
    node = ET.SubElement(parent, f'{{{SVG}}}text', {'x': f'{x:g}', 'y': f'{y:g}', 'font-size': str(size),
        'fill': color, 'text-anchor': align, 'font-weight': 'bold' if bold else 'normal'})
    parts = str(value).split('\n')
    node.text = parts[0]
    for line in parts[1:]:
        ET.SubElement(node, f'{{{SVG}}}tspan', {'x': f'{x:g}', 'dy': str(size * 1.18)}).text = line


def table(key, rows, widths, x, y, height, size=28, highlight=(), *, text_columns=(0,)):
    width = sum(widths)
    group = ET.Element(f'{{{SVG}}}g', {'id': key, 'data-pptx-bounds': f'{x} {y} {width} {height}',
        'data-pptx-replace-with': 'table'})
    payload = {'schema': 'ppt-master.semantic-table.v2', 'name': key, 'x': x, 'y': y, 'width': width, 'height': height,
        'strict_grid': True, 'header_rows': 1, 'column_widths': widths, 'row_heights': [1] * len(rows),
        'style': {'font_family': FONT, 'band_row': False},
        'defaults': {'cell': {'valign': 'middle', 'padding': 10, 'borders': {
            'left': {'style': 'none'}, 'right': {'style': 'none'}, 'top': {'style': 'none'},
            'bottom': {'style': 'solid', 'color': LINE, 'width': 1}}},
            'run': {'font_size': size, 'color': GRAY}}, 'rows': []}
    preview = ET.SubElement(group, f'{{{SVG}}}g')
    rh = height / len(rows)
    for i, values in enumerate(rows):
        fill = PALE if i == 0 or i in highlight else WHITE
        color = BLUE if i == 0 else TEAL if i in highlight else GRAY
        cx, cells = float(x), []
        for j, (value, cw) in enumerate(zip(values, widths)):
            align = 'l' if j in text_columns else 'r'
            cells.append({'text': str(value), 'fill': fill, 'color': color, 'bold': i == 0 or i in highlight, 'align': align})
            ET.SubElement(preview, f'{{{SVG}}}rect', {'x': f'{cx:g}', 'y': f'{y+i*rh:g}',
                'width': f'{cw:g}', 'height': f'{rh:g}', 'fill': fill})
            ET.SubElement(preview, f'{{{SVG}}}line', {'x1': f'{cx:g}', 'x2': f'{cx+cw:g}',
                'y1': f'{y+(i+1)*rh:g}', 'y2': f'{y+(i+1)*rh:g}', 'stroke': LINE, 'stroke-width': '1'})
            tx = cx + 10 if align == 'l' else cx + cw - 10
            line_count = len(str(value).split('\n'))
            by = y+(i+.5)*rh + size*.34 - (line_count-1)*size*.59
            text(preview, value, tx, by, size, color, 'start' if align == 'l' else 'end', i == 0 or i in highlight)
            cx += cw
        payload['rows'].append(cells)
    ET.SubElement(group, f'{{{SVG}}}metadata', {'type': 'application/json'}).text = json.dumps(payload, ensure_ascii=False)
    return group, payload


def chart(key, categories, series, x, y, width, height, minimum, maximum, major, colors, *, value_format='0.000', plot=None):
    px, py, pw, ph = plot if plot else (x + 48, y + 46, width - 72, height - 94)
    group = ET.Element(f'{{{SVG}}}g', {'id': key, 'data-pptx-bounds': f'{x} {y} {width} {height}', 'data-pptx-replace-with': 'chart'})
    tick_format = '0.00' if major == .25 else '0.0' if maximum <= 1 else '0'
    payload = {'name': key, 'type': 'column', 'grouping': 'clustered', 'x': x, 'y': y, 'width': width, 'height': height,
        'categories': categories, 'series': [{'name': name, 'values': values} for name, values in series],
        'plot_area': {'x': px, 'y': py, 'width': pw, 'height': ph}, 'gap_width': 100, 'overlap': 0,
        'show_legend': True, 'legend_position': 'top',
        'data_labels': {'show_value': True, 'position': 'outEnd', 'number_format': value_format, 'font_size': 24},
        'axes': {'value': {'minimum': minimum, 'maximum': maximum, 'major_unit': major, 'number_format': tick_format},
                 'category': {'visible': True, 'label_position': 'low'}},
        'style': {'font_family': FONT, 'colors': colors, 'axis_font_size': 24, 'legend_font_size': 24,
            'text_color': GRAY, 'axis_color': LINE, 'grid_color': '#E4EAF0',
            'chart_area_fill': WHITE, 'plot_area_fill': WHITE}}
    preview = ET.SubElement(group, f'{{{SVG}}}g', {'id': key + '-chartArea'})
    preview.append(ET.Comment(f' chart-plot-area: object={key} | {px},{py},{px+pw},{py+ph} '))
    zero = py + (maximum / (maximum-minimum))*ph
    tick = minimum
    while tick <= maximum + 1e-9:
        yy = py+(maximum-tick)/(maximum-minimum)*ph
        ET.SubElement(preview, f'{{{SVG}}}line', {'id': f'{key}-grid-{tick:g}', 'x1': f'{px:g}', 'x2': f'{px+pw:g}',
            'y1': f'{yy:g}', 'y2': f'{yy:g}', 'stroke': '#E4EAF0', 'stroke-width': '1'})
        text(preview, f'{tick:.2f}' if major == .25 else f'{tick:.1f}' if maximum <= 1 else f'{tick:.0f}', px-12, yy+8, 24, GRAY, 'end')
        tick += major
    ET.SubElement(preview, f'{{{SVG}}}line', {'id': key+'-axis-value', 'x1': f'{px:g}', 'x2': f'{px:g}',
        'y1': f'{py:g}', 'y2': f'{py+ph:g}', 'stroke': LINE, 'stroke-width': '1'})
    ET.SubElement(preview, f'{{{SVG}}}line', {'id': key+'-axis-category', 'x1': f'{px:g}', 'x2': f'{px+pw:g}',
        'y1': f'{zero:g}', 'y2': f'{zero:g}', 'stroke': LINE, 'stroke-width': '1'})
    slots = pw/len(categories)
    bar_width = slots/(len(series)+1)
    for i, category in enumerate(categories):
        text(preview, category, px+(i+.5)*slots, py+ph+38, 24, GRAY, 'middle')
        left = px+i*slots+bar_width/2
        for j, (_, values) in enumerate(series):
            value = float(values[i])
            yy = py+(maximum-value)/(maximum-minimum)*ph
            bx = left+j*bar_width
            ET.SubElement(preview, f'{{{SVG}}}rect', {'x': f'{bx:g}', 'y': f'{min(yy,zero):g}', 'width': f'{bar_width:g}',
                'height': f'{abs(yy-zero):g}', 'fill': colors[j]})
            places = len(value_format.split('.')[-1]) if '.' in value_format else 0
            text(preview, f'{value:.{places}f}', bx+bar_width/2, yy+28 if value < 0 else yy-8, 24, GRAY, 'middle')
    # The legend is evidence chrome, with one line per declared series.
    spacing = width/max(len(series), 1)
    for j, (name, _) in enumerate(series):
        bx = x+12+j*spacing
        ET.SubElement(group, f'{{{SVG}}}rect', {'x': f'{bx:g}', 'y': f'{y+9:g}', 'width': '20', 'height': '20', 'fill': colors[j]})
        text(group, name, bx+30, y+27, 24, GRAY)
    ET.SubElement(group, f'{{{SVG}}}metadata', {'type': 'application/json'}).text = json.dumps(payload, ensure_ascii=False)
    return group, payload


def data():
    paths = ['docs/experiments/round14/evidence/analysis-summary.json', 'docs/experiments/round14/evidence/all-quality.csv',
        'docs/experiments/round14/evidence/classification-calibration.csv', 'docs/experiments/round14/evidence/benchmark-summary.json',
        'docs/experiments/round14/evidence/evaluation-summary.json', 'docs/experiments/round14/evidence/seed-differences.csv',
        'docs/experiments/round14/cost-events/events.json', 'docs/experiments/round14/results.md',
        'docs/research/early-exit-round14-assessment.md',
        'docs/experiments/shared/history/maintenance-20261122-followup/early-exit-evidence.json',
        'outputs/presentations/narrative-20261123/error-analysis/error-analysis.json']
    values = [read(ROOT / p) if p.endswith('.json') else None for p in paths]
    analysis, _, _, cost, sealed, _, events, _, _, early, errors = values
    for filename, expected in sealed['source_sha256'].items():
        if sha(ROOT / filename) != expected:
            raise ValueError(f'Sealed scientific source changed: {filename}')
    with (ROOT / paths[1]).open(encoding='utf-8') as stream:
        quality = list(csv.DictReader(stream))
    with (ROOT / paths[2]).open(encoding='utf-8') as stream:
        classification = list(csv.DictReader(stream))
    return {'schema': 'presentation-narrative-evidence-v1',
        'method_name_zh': errors['method_name']['zh'], 'method_name_en': errors['method_name']['en'],
        'aliases': {lang: dict(zip(METHODS, labels)) for lang, labels in ALIASES.items()},
        'analysis': analysis['domains'], 'error_analysis': errors, 'quality': quality,
        'classification': classification, 'cost': cost, 'cost_events': events['domains'], 'early_exit': early,
        'source_sha256': {p: sha(ROOT / p) for p in paths}, 'sealed_execution_source_sha256': sealed['source_sha256'],
        'new_training': False, 'new_inference': False, 'new_timing': False, 'new_bootstrap': False}


def objects(bound, locale):
    L = lambda zh, en: zh if locale == 'zh' else en
    labels = bound['aliases'][locale]
    domains = ['cinic-valid', 'stl']
    M = lambda d, m: bound['analysis'][d]['method_M'][m]['mean']*100
    SD = lambda d, m: bound['analysis'][d]['method_M'][m]['sd']*100
    result = {}
    main_methods = ['MSP', 'Margin', 'DOCTOR', 'R1-A', 'C25-A', 'Deep Ensemble']
    rows = [[L('方法', 'Method'), 'CINIC M (%)', 'STL M (%)']]
    rows += [[labels[m], *(f'{M(d,m):.3f}' for d in domains)] for m in main_methods]
    result[6] = [table('main-comparison', rows, [620, 266, 266], 64, 208, 322, 28, (5,))]
    series = [(name, [v*100 for v in bound['analysis'][d]['comparisons']['C25-A minus MSP']['M']['per_seed']]) for name, d in zip(['CINIC', 'STL'], domains)]
    result[7] = [chart('seed-gains', ['142', '242', '342', '442', '542'], series, 64, 185, 1152, 340, -1, 0, .25, [TEAL, BLUE], plot=(140, 227, 1040, 245))]
    fields = ['newly_blocked_errors', 'newly_admitted_errors', 'shared_accepted_errors', 'net_fewer_errors']
    row_labels = [L('新拦下：MSP接受 → 本方法拒答', 'Newly blocked: MSP accepts → ours rejects'),
                  L('新放回：MSP拒答 → 本方法接受', 'Newly admitted: MSP rejects → ours accepts'),
                  L('仍漏掉：两法都接受的错误', 'Still missed: errors accepted by both'),
                  L('净少漏错 = 新拦下 − 新放回', 'Net fewer errors = blocked − admitted')]
    rows = [[L('错误的接受变化', 'Change in error acceptance'), L('CINIC 平均个数', 'CINIC mean count'), L('STL 平均个数', 'STL mean count')]]
    rows += [[label, *(f'{bound["error_analysis"]["domains"][d]["five_seeds_two_views_mean"][field]:,.1f}' for d in domains)] for label, field in zip(row_labels, fields)]
    result[8] = [table('error-accounting', rows, [620, 266, 266], 64, 208, 300, 28, (1,4))]
    ms = lambda d,m: bound['cost_events'][d]['batches']['1']['shared_block_sensitivity_mean_ms'][m]
    latency_labels = ['MSP', L('完整辅助', 'Always'), L('按需辅助', 'Conditional')]
    series = [(label, [ms(d,m) for d in domains]) for label, m in zip(latency_labels, ['MSP','R1-A','C25-A'])]
    result[10] = [chart('latency-comparison', ['CINIC', 'STL'], series, 64, 183, 550, 318, 0, 8, 2, [GRAY, BLUE, TEAL], value_format='0.00', plot=(109, 239, 468, 200))]
    rows = [[L('方法（五组均值 ± SD）', 'Method (mean ± seed SD)'), 'CINIC M (%)', 'STL M (%)']]
    rows += [[labels[m], *(f'{M(d,m):.3f} ± {SD(d,m):.3f}' for d in domains)] for m in METHODS]
    result[13] = [table('full-comparison', rows, [620,266,266], 64, 184, 420, 24, (9,10))]
    q = lambda d,m: next(row for row in bound['quality'] if row['domain']==d and row['method']==m and row['view']=='clean')
    rows = [[L('干净视图 · 五组均值', 'Clean views · five-seed mean'), 'AUROC ↑', 'AURC ↓', L('Accuracy %', 'Accuracy %')]]
    for d, name in zip(domains,['CINIC','STL']):
        for m in ['MSP','C25-A','Deep Ensemble']:
            a = q(d,m)
            label = name + ' · ' + {'MSP':'MSP','C25-A':L('按需辅助','Conditional auxiliary'),'Deep Ensemble':'Ensemble'}[m]
            rows.append([label,f'{float(a["AUROC_mean"]):.4f}',f'{float(a["AURC_mean"]):.4f}',f'{float(a["accuracy_percent_mean"]):.3f}'])
    result[14] = [table('diagnostic-metrics', rows, [632,173,173,174], 64, 180, 301, 28, (2,5))]
    cp = lambda d: bound['cost']['comparisons'][d]['C25-A']
    rows = [[L('成本证据', 'Cost evidence'), 'CINIC', 'STL']]
    rows.append([L('原始单图节省 %', 'Original batch-1 saving %'),*(f'{cp(d)["mean_saving"]*100:.2f}' for d in domains)])
    rows.append([L('原始节省 95% 区间 %', 'Original saving 95% interval %'),*(f'[{cp(d)["saving95"][0]*100:.2f}, {cp(d)["saving95"][1]*100:.2f}]' for d in domains)])
    rows.append([L('P95 增幅区间上界 %', 'P95 increase: interval upper bound %'),*(f'{cp(d)["p95_increase95"][1]*100:.2f}' for d in domains)])
    rows.append([L('共同去异常块后节省 %（仅点数）', 'Saving after shared block removal % (point only)'),*(f'{bound["cost_events"][d]["batches"]["1"]["shared_block_sensitivity_ratios"]["C25-A"]["saving_vs_R1"]*100:.2f}' for d in domains)])
    rows.append([L('实际辅助调用 % · 计时池', 'Auxiliary calls % · timing pool'),*(f'{bound["cost"]["domains"][d]["aggregate"]["C25-A"]["1"]["call_fraction"]*100:.2f}' for d in domains)])
    rows.append([L('batch 128 单请求均值 ms', 'Batch 128 request mean ms'),*(f'{bound["cost"]["domains"][d]["aggregate"]["C25-A"]["128"]["mean_ms"]:.3f}' for d in domains)])
    result[15] = [table('raw-cost',rows,[620,266,266],64,177,301,24,(4,))]
    rows = [[L('历史尝试', 'Historical attempt'), 'ΔM (pp)', L('单图节省', 'Latency saving'), L('当时判定', 'Then-current outcome')],
        [L('第7轮 · 提前分类', 'Round 7 · early classification'), '+0.178', '16.20%', L('质量失败', 'Quality failed')],
        [L('第8轮 · 公平同评分', 'Round 8 · equal final scoring'), '+0.028', '10.13%', L('成本目标未过', 'Cost target missed')],
        [L('第9轮 · 2%提前拒答', 'Round 9 · 2% early rejection'), '−0.148', L('未正式计时', 'No formal timing'), L('收益目标未过', 'Gain target missed')]]
    result[16] = [table('early-exit-history', rows, [450,150,200,352],64,196,236,28,text_columns=(0,2,3))]
    return result


def fill(project, locale, bound, pages):
    expected = objects(bound, locale)
    evidence = {}
    for page in pages:
        if page not in expected:
            continue
        matching = list((project/'svg_output').glob(f'{page:02}_*.svg'))
        if len(matching) != 1:
            raise ValueError(f'The main agent must first author exactly one page {page}.')
        path = matching[0]
        root = ET.parse(path).getroot()
        for fragment, payload in expected[page]:
            key = fragment.get('id')
            old = root.find(f's:g[@id="{key}"]', NS)
            if old is not None:
                position = list(root).index(old)
                root.remove(old)
            else:
                footer = root.find('s:g[@id="footer"]', NS)
                if footer is None:
                    raise ValueError('Hand-authored page must include its final footer.')
                position = list(root).index(footer)
            root.insert(position, fragment)
            evidence[key] = {'page': page, 'payload': payload}
        path.write_bytes(ET.tostring(root, encoding='utf-8', xml_declaration=True))
    receipt = project / 'native-evidence.json'
    prior = read(receipt) if receipt.exists() else {}
    prior.update(evidence)
    write(receipt, prior)
    # Shared data artifact is independent of the two native layouts.
    write(project/'sources/narrative-data.json', bound)
    print(json.dumps({'status':'filled','locale':locale,'objects':list(evidence)},ensure_ascii=False),flush=True)


def finalize_export(project, locale, source):
    """Set appendix visibility in a new copy without rewriting other ZIP parts."""
    source = source.resolve()
    if not source.is_relative_to(project/'exports') or not source.is_file():
        raise ValueError('Finalize a real export from this presentation workspace.')
    destination = project/'deliverables'/f'current-method-{locale}.pptx'
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        raise ValueError('Preserve the finalized deck; archive it before a revision.')
    changed = []
    with ZipFile(source) as before, ZipFile(destination, 'w') as after:
        for entry in before.infolist():
            content = before.read(entry.filename)
            matching = re.fullmatch(r'ppt/slides/slide(\d+)\.xml', entry.filename)
            if matching and 12 <= int(matching.group(1)) <= 16:
                if ET.fromstring(content).get('show') is not None:
                    raise ValueError('The source export already has a visibility override.')
                content, count = re.subn(rb'<p:sld(?=\s|>)', b'<p:sld show="0"', content, count=1)
                if count != 1:
                    raise ValueError('The standard slide root could not be identified.')
                changed.append(entry.filename)
            after.writestr(entry, content)
    with ZipFile(source) as before, ZipFile(destination) as after:
        if before.namelist() != after.namelist():
            raise ValueError('Finalization changed package members.')
        for name in before.namelist():
            if name not in changed and before.read(name) != after.read(name):
                raise ValueError('Finalization rewrote an unrelated package part.')
        if len(changed) != 5:
            raise ValueError('Exactly five appendix slides must be hidden.')
    receipt = {'schema':'presentation-narrative-export-finalization-v1','status':'passed',
        'source':source.relative_to(ROOT).as_posix(),'source_sha256':sha(source),
        'final':destination.relative_to(ROOT).as_posix(),'final_sha256':sha(destination),
        'slides':16,'main_slides':11,'hidden_slides':[12,13,14,15,16],
        'changed_parts':changed,'all_other_parts_unchanged':True}
    write(destination.with_suffix('.finalization.json'),receipt)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--language', choices=('zh','en'), required=True)
    parser.add_argument('--pages', type=int, nargs='+')
    parser.add_argument('--finalize-export', type=Path,
                        help='Finalize an exported deck, setting only appendix visibility.')
    args = parser.parse_args()
    project = args.project.resolve()
    if not project.is_relative_to(ROOT/'outputs/presentations') or not (project/'design_spec.md').is_file():
        raise ValueError('Use a planned presentation workspace.')
    if args.finalize_export:
        if args.pages:
            parser.error('Finalize after authoring/export, separately from filling pages.')
        finalize_export(project, args.language, args.finalize_export)
    else:
        if not args.pages:
            parser.error('Specify the hand-authored evidence pages to fill.')
        fill(project, args.language, data(), args.pages)


if __name__ == '__main__':
    main()
