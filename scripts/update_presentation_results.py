"""Update the imported bilingual deck from preserved experimental evidence.

Run after ppt-master's source-preserving import into the two 20261122
workspaces. This edits authoring SVGs and notes, never models or predictions.
Native PowerPoint tables/charts remain JSON-authoritative editable objects.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / 'docs/presentations/current-method-20261120'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
NS = {'s': SVG}
BLUE, TEAL, GRAY, ORANGE = '#17324D', '#007C83', '#526579', '#B85C18'
PALE, LINE = '#EFF4F8', '#CDD7E0'
FONT = 'Arial, Microsoft YaHei'
SEEDS = [142, 242, 342, 442, 542]
METHODS = ['MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean',
           'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Entropy']
LOGICAL_IDS = {}
SOURCE_PATHS = [
    'docs/experiments/round14/evidence/analysis-summary.json',
    'docs/experiments/round14/evidence/benchmark-summary.json',
    'docs/experiments/round14/evidence/all-quality.csv',
    'docs/experiments/round14/evidence/classification-calibration.csv',
    'docs/experiments/round14/evidence/sources-summary.json',
    'docs/experiments/round14/evidence/seed-differences.csv',
    'docs/experiments/round14/evidence/cost-summary.csv',
    'docs/experiments/round14/evidence/evaluation-summary.json',
    'docs/experiments/round14/cost-events/events.json',
    'docs/experiments/round14/results.md',
    'docs/experiments/round14/review.md',
    'docs/research/early-exit-round14-assessment.md',
    'docs/experiments/shared/history/maintenance-20261122-followup/early-exit-evidence.json',
    'outputs/experiments/round12/analysis/final-20261119/case-preview-index.json',
]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def evidence():
    analysis = read_json(SOURCE_PATHS[0])
    cost = read_json(SOURCE_PATHS[1])
    sources = read_json(SOURCE_PATHS[4])
    events = read_json(SOURCE_PATHS[8])
    early = read_json(SOURCE_PATHS[12])
    execution = read_json(SOURCE_PATHS[7])['source_sha256']
    for name, expected in execution.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Sealed execution source differs: {name}')
    for name, record in early['source_files'].items():
        if digest(ROOT / name) != record['sha256']:
            raise ValueError(f'Historical evidence differs: {name}')
    for domain in analysis['domains'].values():
        for comparison in domain['comparisons'].values():
            for view in ('clean', 'augmented', 'M'):
                values = comparison[view]['per_seed']
                mean, sd = statistics.mean(values), statistics.stdev(values)
                half = 2.7764451051977987 * sd / math.sqrt(5)
                if abs(mean - comparison[view]['mean']) > 1e-13:
                    raise ValueError('Saved mean differs from per-seed values.')
                if max(abs(a-b) for a, b in zip((mean-half, mean+half), comparison[view]['t95'])) > 1e-12:
                    raise ValueError('Saved t interval differs from df=4 reconstruction.')
    return {
        'schema': 'round14-presentation-evidence-v1',
        'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'primary': 'C25-A', 'replication': 'C25-B', 'main_seeds': SEEDS,
        'seed_groups': [[s, s+1, s+2] for s in SEEDS],
        'domains': analysis['domains'], 'cost_comparisons': cost['comparisons'],
        'cost_aggregate': {d: v['aggregate'] for d, v in cost['domains'].items()},
        'cost_sensitivity': events['domains'], 'source_preparation': sources,
        'early_exit': {k: early[k] for k in ('round7', 'round8', 'round9', 'round10')},
        'source_sha256': {name: digest(ROOT / name) for name in SOURCE_PATHS},
        'sealed_execution_source_sha256': execution,
        'new_training': False, 'new_scoring': False, 'new_timing': False,
        'new_bootstrap': False, 'sensitivity_has_new_intervals': False,
    }


def find(root, identity, *, physical=False):
    if not physical and id(root) in LOGICAL_IDS and identity.startswith('shape-'):
        index = int(identity.split('-')[1])
        identity = 'round14-subtitle' if index == 3 else f'shape-{index-1}' if index >= 4 else identity
    result = root.find(f'.//*[@id="{identity}"]')
    if result is None:
        raise ValueError(f'Missing imported object {identity}')
    return result


def text(root, identity, value, *, x=None, y=None, width=None, size=None, color=None, physical=False):
    shape = find(root, identity, physical=physical)
    previous = shape.find('.//s:text', NS)
    if previous is None:
        raise ValueError(f'{identity} is not a text shape')
    attrs = {k: v for k, v in previous.attrib.items() if not k.startswith('data-')}
    attrs.pop('{http://www.w3.org/XML/1998/namespace}space', None)
    if x is not None:
        attrs['x'] = str(x)
    if y is not None:
        attrs['y'] = str(y)
    if size is not None:
        attrs['font-size'] = str(size)
    if color is not None:
        attrs['fill'] = color
    attrs['font-family'] = FONT
    parent = next(p for p in shape.iter() if previous in list(p))
    position = list(parent).index(previous)
    parent.remove(previous)
    current = ET.Element(f'{{{SVG}}}text', attrs)
    lines = value.split('\n')
    current.text = lines[0]
    leading = round(float(attrs.get('font-size', 24)) * 1.25, 2)
    for line in lines[1:]:
        ET.SubElement(current, f'{{{SVG}}}tspan', {'x': attrs['x'], 'dy': str(leading)}).text = line
    parent.insert(position, current)
    if not shape.get('data-pptx-frame') and shape.get('data-pptx-bounds'):
        tx, ty, tw, th = [float(v) for v in shape.get('data-pptx-bounds').split()]
        tx, ty = float(attrs['x']), float(attrs['y'])-float(attrs['font-size'])
        shape.set('data-pptx-bounds', f'{tx:g} {ty:g} {(width or tw):g} {leading*len(lines)+6:g}')
    if shape.get('data-pptx-frame') and (width is not None or x is not None or y is not None):
        tx, ty, tw, th = [float(v) for v in shape.get('data-pptx-frame').split()]
        if x is not None:
            tx = x if attrs.get('text-anchor') != 'end' else x - tw
        if y is not None:
            ty = y - float(attrs['font-size'])
        if width is not None:
            tw = width
            if attrs.get('text-anchor') == 'end':
                tx = float(attrs['x']) - tw
            elif attrs.get('text-anchor') == 'middle':
                tx = float(attrs['x']) - tw/2
        th = max(th, leading * len(lines) + 6)
        shape.set('data-pptx-frame', f'{tx:g} {ty:g} {tw:g} {th:g}')
        geometry = shape.find('s:path', NS)
        if geometry is not None and geometry.get('fill') == 'none' and geometry.get('stroke') == 'none':
            geometry.set('d', f'M {tx:g} {ty:g} L {tx+tw:g} {ty:g} L {tx+tw:g} {ty+th:g} L {tx:g} {ty+th:g} Z')


def widen_frame(root, identity, width):
    """Give imported text a little space without changing its line model."""
    shape = find(root, identity)
    x, y, _, height = map(float, shape.get('data-pptx-frame').split())
    shape.set('data-pptx-frame', f'{x:g} {y:g} {width:g} {height:g}')
    geometry = shape.find('s:path', NS)
    if geometry is not None and geometry.get('fill') == 'none' and geometry.get('stroke') == 'none':
        geometry.set('d', f'M {x:g} {y:g} L {x+width:g} {y:g} L {x+width:g} {y+height:g} L {x:g} {y+height:g} Z')


def new_text(root, identity, value, x, y, *, size=24, color=GRAY, bold=False, width=None):
    width = min(1136, 1208-x) if width is None else width
    height = size*1.25*len(value.split('\n')) + 6
    group = ET.SubElement(root, f'{{{SVG}}}g', {
        'id': identity, 'data-pptx-bounds': f'{x} {y-size} {width} {height}'})
    element = ET.SubElement(group, f'{{{SVG}}}text', {
        'x': str(x), 'y': str(y), 'font-family': FONT, 'font-size': str(size),
        'fill': color, 'font-weight': 'bold' if bold else 'normal'})
    lines = value.split('\n')
    element.text = lines[0]
    for line in lines[1:]:
        ET.SubElement(element, f'{{{SVG}}}tspan', {'x': str(x), 'dy': str(size*1.25)}).text = line
    return group


def remove(root, identity):
    element = find(root, identity)
    next(p for p in root.iter() if element in list(p)).remove(element)


def footer(root, value, page, locale):
    nodes = root.findall('.//s:text', NS)
    candidates = [t for t in nodes if float(t.get('y', '0')) >= 660]
    left = min(candidates, key=lambda e: float(e.get('x', '0')))
    right = max(candidates, key=lambda e: float(e.get('x', '0')))
    def identity(element):
        return next(p for p in root.iter() if element in list(p)).get('id')
    text(root, identity(left), value, width=1040, size=18, physical=True)
    counter = f'{page:02} / 08' if page <= 8 else (f'备份 {page-8} / 4' if locale == 'zh' else f'Appendix {page-8} / 4')
    text(root, identity(right), counter, width=135, size=18, physical=True)


def table(root, identity, rows, widths, *, x=72, y=205, height=320, size=28, highlights=()):
    group = find(root, identity)
    for child in list(group):
        group.remove(child)
    width = sum(widths)
    group.set('data-pptx-frame', f'{x} {y} {width} {height}')
    group.set('data-pptx-native-authority', 'json')
    group.set('data-pptx-replace-with', 'table')
    group.attrib.pop('data-pptx-fallback-sha256', None)
    payload = {
        'schema': 'ppt-master.semantic-table.v2', 'name': identity,
        'x': x, 'y': y, 'width': width, 'height': height, 'strict_grid': True,
        'header_rows': 1, 'column_widths': widths, 'row_heights': [1]*len(rows),
        'style': {'font_family': FONT, 'band_row': False},
        'defaults': {'cell': {'valign': 'middle', 'padding': 8,
            'borders': {'bottom': {'style': 'solid', 'color': LINE, 'width': 1}}},
            'run': {'font_size': size, 'color': GRAY}}, 'rows': []}
    rh = height / len(rows)
    for row_index, values in enumerate(rows):
        cells = []
        cx = x
        color = BLUE if row_index == 0 else TEAL if row_index in highlights else GRAY
        fill = PALE if row_index == 0 or row_index in highlights else '#F7F9FB'
        for column, (value, cw) in enumerate(zip(values, widths)):
            cells.append({'text': str(value), 'fill': fill, 'color': color,
                          'bold': row_index == 0 or row_index in highlights,
                          'align': 'l' if column == 0 else 'r'})
            ET.SubElement(group, f'{{{SVG}}}rect', {'x': str(cx), 'y': str(y+row_index*rh),
                'width': str(cw), 'height': str(rh), 'fill': fill, 'stroke': LINE, 'stroke-width': '1'})
            align = 'start' if column == 0 else 'end'
            tx = cx+10 if column == 0 else cx+cw-10
            t = ET.SubElement(group, f'{{{SVG}}}text', {'x': str(tx),
                'y': str(y+(row_index+.5)*rh+size*.35), 'font-size': str(size),
                'font-family': FONT, 'fill': color, 'text-anchor': align,
                'font-weight': 'bold' if row_index == 0 or row_index in highlights else 'normal'})
            t.text = str(value)
            cx += cw
        payload['rows'].append(cells)
    ET.SubElement(group, f'{{{SVG}}}metadata', {'type': 'application/json'}).text = json.dumps(payload, ensure_ascii=False)


def chart(root, identity, categories, series, *, maximum, minimum=0, colors=None):
    group = find(root, identity)
    metadata = group.find('s:metadata', NS)
    payload = json.loads(metadata.text)
    payload['categories'], payload['series'] = categories, series
    payload.pop('plot_area', None)
    payload['axes']['value'].update({'minimum': minimum, 'maximum': maximum,
                                     'major_unit': (maximum-minimum)/4, 'font_size': 22})
    payload['axes']['category']['font_size'] = 24
    payload['style']['font_size'] = 24
    if colors:
        payload['style']['colors'] = colors
    payload['gap_width'] = 80
    group.attrib.pop('data-pptx-fallback-sha256', None)
    for child in list(group):
        group.remove(child)
    ET.SubElement(group, f'{{{SVG}}}metadata', {'type': 'application/json'}).text = json.dumps(payload, ensure_ascii=False)
    # Native JSON owns the final chart. A minimal complete preview keeps source
    # inspection usable; all deliverable visuals come from PowerPoint itself.
    x, y, w, h = [payload[v] for v in ('x', 'y', 'width', 'height')]
    px, py, pw, ph = x+95, y+35, w-120, h-80
    colors = payload['style']['colors']
    if payload['type'] == 'bar':
        for i, category in enumerate(categories):
            cy = py + (i+.5)*ph/len(categories)
            value = series[0]['values'][i]
            length = abs(value)/(maximum-minimum)*pw
            ET.SubElement(group, f'{{{SVG}}}rect', {'x': str(px+pw-length), 'y': str(cy-20),
                'width': str(length), 'height': '40', 'fill': colors[0]})
            ET.SubElement(group, f'{{{SVG}}}text', {'x': str(px-10), 'y': str(cy+7),
                'font-family': FONT, 'font-size': '24', 'fill': BLUE, 'text-anchor': 'end'}).text = category
            ET.SubElement(group, f'{{{SVG}}}text', {'x': str(px+pw-8), 'y': str(cy+7),
                'font-family': FONT, 'font-size': '24', 'fill': '#FFFFFF', 'text-anchor': 'end'}).text = f'{value:.3f}'
    else:
        cluster = pw/len(categories)
        bw = cluster/(len(series)+2)
        for i, category in enumerate(categories):
            for k, entry in enumerate(series):
                value = entry['values'][i]
                bh = (value-minimum)/(maximum-minimum)*ph
                bx = px+i*cluster+(k+.5)*bw
                ET.SubElement(group, f'{{{SVG}}}rect', {'x': str(bx), 'y': str(py+ph-bh),
                    'width': str(bw*.8), 'height': str(bh), 'fill': colors[k]})
                ET.SubElement(group, f'{{{SVG}}}text', {'x': str(bx+bw*.4), 'y': str(py+ph-bh-8),
                    'font-family': FONT, 'font-size': '22', 'fill': colors[k], 'text-anchor': 'middle'}).text = f'{value:.3f}'
            ET.SubElement(group, f'{{{SVG}}}text', {'x': str(px+(i+.5)*cluster), 'y': str(py+ph+32),
                'font-family': FONT, 'font-size': '24', 'fill': BLUE, 'text-anchor': 'middle'}).text = category


def compact_page(root, native_id):
    """Retain the imported title, footer and table skeleton, remove old prose."""
    protected = {find(root, native_id), find(root, 'shape-2'), find(root, 'shape-3')}
    for t in root.findall('.//s:text', NS):
        if float(t.get('y', '0')) >= 660:
            protected.add(t)
    for child in list(root):
        if child.tag.endswith('rect'):
            continue
        if not any(p is child or p in set(child.iter()) for p in protected):
            root.remove(child)


def localize(locale, zh, en):
    return zh if locale == 'zh' else en


def update_pages(project, locale, data):
    authoring = project / 'authoring-svg-flat'
    if (project / 'composition-receipt.json').exists():
        raise FileExistsError('Compose into a fresh imported workspace; revisions need a new source import.')
    roots = {i: ET.parse(authoring / f'slide_{i:02}.svg').getroot() for i in range(1, 12)}
    roots[12] = deepcopy(roots[9])
    if locale == 'en':
        for page in (2, 3, 4, 5, 6, 9, 12):
            LOGICAL_IDS[id(roots[page])] = True
            new_text(roots[page], 'round14-subtitle', '', 72, 141, size=24)
    L = lambda zh, en: localize(locale, zh, en)
    settext = lambda page, ident, value, **kw: text(roots[page], f'shape-{ident}', value, **kw)
    domain_names = ['CINIC', 'STL']
    domains = ['cinic-valid', 'stl']
    M = lambda d, method: data['domains'][d]['method_M'][method]['mean']*100
    delta = lambda d: data['domains'][d]['comparisons']['C25-A minus MSP']['M']['mean']*100

    widen_frame(roots[1], 'shape-5', 412 if locale == 'zh' else 672)
    settext(1, 7, L('按需辅助的分类错误检测', 'Error detection with\nan auxiliary on demand'), width=700)
    settext(1, 8, L('五组完整训练 · C25-A主版 · 原预测不变', 'Five pipelines · C25-A · Fixed primary answer'), width=700)
    settext(1, 11, L('CINIC · 五组平均M差', 'CINIC · Mean M difference'), width=350)
    settext(1, 12, f'{delta("cinic-valid"):.3f}')
    settext(1, 13, L('百分点 · C25-A减MSP', 'pp · C25-A minus MSP'), width=350)
    settext(1, 15, f'{M("cinic-valid", "MSP"):.3f}% → {M("cinic-valid", "C25-A"):.3f}%', width=350)
    settext(1, 16, L(f'STL九类：{delta("stl"):.3f} pp', f'STL nine classes: {delta("stl"):.3f} pp'), width=350, size=22)
    settext(1, 17, L('两域5/5组均改善', '5/5 groups improve in each'), width=350)
    footer(roots[1], L('第十四轮 · 五组训练与STL九类确认 · 2026-11-22', 'Round 14 · Five pipelines and STL nine-class test · 2026-11-22'), 1, locale)

    settext(2, 2, L('分类与识错是两个任务', 'Classification and error detection'), width=1136, size=48)
    settext(2, 3, L('同一主预测，用评分决定接受集合', 'Scores select which primary predictions to accept'), width=1136)
    settext(2, 8, L('最终类别来自每组主模型', 'Each group keeps its primary label'), width=490, size=30)
    settext(2, 15, L('CINIC：59,308 / 65,897；STL：6,455 / 7,172', 'Accepted: CINIC 59,308 / 65,897; STL 6,455 / 7,172'), width=1136, size=30)
    footer(roots[2], L('Ensemble平均三成员概率并重算类别／错误；其余方法保留主预测', 'Ensemble averages three members and recomputes labels/errors; other methods keep the primary label'), 2, locale)

    settext(3, 2, L('C25按需调用独立辅助', 'C25 calls the auxiliary on demand'), width=1136)
    settext(3, 3, L('完整主前向后，R0严格大于开发q75阈值才调用辅助', 'After the full primary pass, call the auxiliary only when R0 exceeds the development q75 cutoff'), width=1136, size=24)
    settext(3, 15, L('主模型', 'Primary'), width=255)
    settext(3, 16, L('完整前向 + R0', 'Full forward + R0'), width=264)
    settext(3, 22, L('辅助 A', 'Auxiliary A'), width=255)
    settext(3, 23, L('仅处理被调用图像', 'Routed images only'), width=264)
    settext(3, 27, 'R0 / R1-A', width=228)
    settext(3, 28, L('4维 / 8维评分', '4 / 8 feature score'), width=230)
    settext(3, 31, L('错误分数', 'Error score'), width=238)
    settext(3, 32, L('接受／拒答', 'Accept / reject'), width=238)
    gate = find(roots[3], 'shape-13')
    gate.find('s:path', NS).set('d', 'M 254 314 L 254 346 L 397 346 L 397 370')
    gate.set('data-pptx-frame', '254 314 143 56')
    new_text(roots[3], 'c25-call-gate', 'R0 > q75', 340, 337, size=22, color=TEAL, width=190)
    settext(3, 34, L('A为主版，B为预定复验；每组重拟和校准', 'A is primary; B is fixed replication; refit each group'), width=1136)
    settext(3, 35, L('Ensemble平均main/A/B概率，使用自己的类别与错误标签', 'Ensemble averages main/A/B probabilities and uses its own labels and errors'), width=1136)
    footer(roots[3], L('C25保持main类别；调用阈值取开发两视图75%分位的较高者', 'C25 keeps the primary label; use the higher 75th-percentile cutoff from the two development views'), 3, locale)

    settext(4, 2, L('四个主模型特征＋四个辅助信号', 'Four primary features and four auxiliary signals'), width=1136, size=46)
    settext(4, 3, L('辅助支持信号均以当前主预测类别为参照', 'Auxiliary support signals refer to the current primary prediction'), width=1136)
    settext(4, 19, L('Fit专用Scaler + L2 LR，C = 0.1', 'Fit-only Scaler + L2 logistic regression, C = 0.1'), width=1136)
    settext(4, 20, L('Fit：2,926原图，两视图各权重0.5；RM-Clean只用clean', 'Fit: 2,926 originals, weight 0.5 per view; RM-Clean uses clean views only'), width=1136)
    footer(roots[4], L('R0使用主四特征；R1使用全部八维；各组Scaler仅在Fit拟合', 'R0 uses four primary features; R1 uses all eight; each Scaler fits only on Fit'), 4, locale)

    settext(5, 2, L('五组训练与评分前封存', 'Five pipelines and a frozen evaluation'), width=1136)
    settext(5, 3, L('15个ResNet-18，各200 epoch；共用固定近重复分组划分', '15 ResNet-18 models · 200 epochs each · Shared grouped split'), width=1136)
    settext(5, 10, 'Train 38,992; Validation 3,901; Fit 2,926', width=1010, size=30)
    settext(5, 11, L('开发留出2,921；精确像素与pHash≤4连通组隔离', 'Holdout 2,921; exact pixels and pHash distance ≤4 define isolated groups'), width=1010)
    replacements = {
        13: L('142/143/144起的五组', '142/143/144, then +100'),
        14: L('共15次主干训练', 'Five groups, 15 models'),
        15: L('每组重拟Scaler、LR与阈值', 'Refit each Scaler, LR and cutoff'),
        16: L('先封存权重与纳入清单', 'Seal weights and inclusion lists'),
        17: L('再统一评分，保留全部seed', 'Score all groups without replacing seeds'),
        20: L('CINIC历史集 + STL九类', 'CINIC + STL nine classes'),
        21: L('65,897 / 7,172 原图', '65,897 / 7,172 originals'),
        22: L('STL剔除monkey；十类输出', 'No monkey; keep ten outputs'),
        23: 'Seed t95 + group bootstrap',
        24: L('10,000次，方法／视图共享权重', '10,000 draws, shared across methods/views'),
    }
    for ident, value in replacements.items():
        settext(5, ident, value, width=510, size=30 if ident in (13, 14, 20, 21) else 24)
    settext(5, 26, L('float32 · SGD/Cosine200 · Validation最早最佳checkpoint', 'Float32 · SGD/Cosine200 · Earliest best clean-Validation checkpoint'), width=1136, size=28)
    footer(roots[5], L('固定划分与所测条件；CINIC为历史比较，STL为本轮外部确认', 'Fixed split and tested conditions; CINIC is historical comparison, STL is round-14 external confirmation'), 5, locale)

    settext(6, 2, L('五组平均接受风险下降', 'Mean accepted risk falls across five groups'), width=1136)
    settext(6, 3, L('同90%接受预算 · M为干净／配对受扰risk@90平均 · 五组均值%', '90% acceptance · M averages clean/paired-augmented risk@90 · Five-group mean'), width=1136)
    rows = [[L('方法', 'Method'), 'CINIC M%', 'STL M%']]
    for method in ('MSP', 'R0', 'R1-A', 'C25-A'):
        rows.append([method, f'{M("cinic-valid", method):.3f}', f'{M("stl", method):.3f}'])
    rows.append(['Δ C25-A − MSP (pp)', f'{delta("cinic-valid"):.3f}', f'{delta("stl"):.3f}'])
    table(roots[6], 'shape-5', rows, [298, 195, 195], size=28, highlights=(4, 5))
    chart(roots[6], 'shape-12', domain_names, [{'name': 'C25-A minus MSP', 'values': [delta(d) for d in domains]}], minimum=-1, maximum=0)
    settext(6, 9, L('五组平均差值', 'Mean across five groups'), width=360, size=24, x=848)
    settext(6, 10, L('C25-A − MSP，pp；负值更好', 'C25-A − MSP · pp · Lower is better'), width=420, size=18)
    settext(6, 13, L('两域5/5组均改善，预定平均收益标准通过', 'All five groups improve in both domains; the primary criterion passes'), width=1136, size=30)
    settext(6, 14, 't95: CINIC [−0.836, −0.502]; STL [−0.866, −0.395] pp', width=1136)
    settext(6, 15, 'Bootstrap95: CINIC [−0.791, −0.558]; STL [−0.840, −0.419] pp', width=1136)
    footer(roots[6], L('t：seed层df=4；bootstrap：seed＋类别内近重复组，10,000次', 't: seed level, df=4; bootstrap: seeds and within-class near-duplicate groups, 10,000 draws'), 6, locale)

    settext(7, 2, L('按需辅助减少完整R1的耗时', 'Conditional calls reduce full-R1 latency'), width=1136)
    settext(7, 3, L('共同去异常块后点均值 · batch1 · ms · 无新区间', 'Shared-block sensitivity · Batch 1 · ms · No new intervals'), width=1136)
    for ident in (5, 6, 7, 8):
        remove(roots[7], f'shape-{ident}')
    remove(roots[7], 'shape-13')
    for group in list(roots[7].iter()):
        if group.tag.endswith('g') and group.get('data-pptx-source-ref') and len(group) == 0:
            next(p for p in roots[7].iter() if group in list(p)).remove(group)
    for index, (label, color) in enumerate(zip(['MSP', 'R1-A', 'C25-A'], [GRAY, BLUE, TEAL])):
        group = new_text(roots[7], f'cost-legend-{index}', label, 176+index*220, 208, color=color)
        ET.SubElement(group, f'{{{SVG}}}rect', {'x': str(145+index*220), 'y': '190', 'width': '18', 'height': '18', 'fill': color})
    series = []
    for method, color in zip(['MSP', 'R1-A', 'C25-A'], [GRAY, BLUE, TEAL]):
        values = [data['cost_sensitivity'][d]['batches']['1']['shared_block_sensitivity_mean_ms'][method] for d in domains]
        series.append({'name': method, 'values': values, 'data_labels': {
            'show_value': True, 'position': 'outside_end', 'number_format': '0.000',
            'font_size': 24, 'color': color, 'font_family': FONT}})
    chart(roots[7], 'shape-10', domain_names, series, maximum=8, colors=[GRAY, BLUE, TEAL])
    settext(7, 14, L('相对R1-A节省 · CINIC', 'Saved vs. R1-A · CINIC'), width=310, x=898)
    settext(7, 15, '34.7%', size=82, width=310)
    settext(7, 16, 'STL: 38.3%', size=38, width=310)
    settext(7, 17, L('相对MSP：1.40× / 1.33×', 'Vs. MSP: 1.40× / 1.33×'), width=310, size=24)
    settext(7, 19, L('主模型始终完整前向', 'Full primary forward'), width=310, size=26)
    settext(7, 20, L('节省来自少调用辅助', 'Fewer auxiliary calls'), width=310, size=24)
    settext(7, 22, L('原始节省98.10%／42.61%受睡眠／慢请求影响；正式数据保留', 'Raw savings of 98.10% / 42.61% include sleep/slow requests; all formal data are retained'), width=1136, size=24)
    footer(roots[7], L('仅事后共同去块描述；原始区间与P95见备份，不能视为新确认', 'Post-hoc shared-block description; original intervals/P95 in appendix; this is not a new confirmation'), 7, locale)

    settext(8, 2, L('平均识错收益稳定，质量仍有代价', 'Stable detection gains with a quality tradeoff'), width=1136, size=46)
    settext(8, 3, L('主比较C25-A减MSP；质量保持另以完整R1-A为参照', 'Primary comparison: C25-A minus MSP; quality preservation uses full R1-A'), width=1136)
    settext(8, 5, L('CINIC / STL · 平均M差', 'CINIC / STL · Mean M difference'), width=550)
    settext(8, 6, '−0.669 / −0.631', size=56, width=580)
    settext(8, 7, L('两套95%区间上界均小于0', 'Both 95% interval upper bounds are below zero'), width=580)
    settext(8, 9, L('C25-A减完整R1-A · M差', 'C25-A minus full R1-A · M difference'), width=515)
    settext(8, 10, '+0.023 / +0.087', size=52, width=515, color=ORANGE)
    settext(8, 11, L('质量保持：两域均未通过', 'Quality preservation fails in both domains'), width=515, color=ORANGE)
    settext(8, 13, L('CINIC干净差区间上界超过+0.10 pp', 'CINIC clean-risk interval exceeds the +0.10 pp limit'), width=1136, size=30)
    settext(8, 14, L('STL干净风险增加；M层次区间上界为+0.209 pp', 'STL clean risk rises; the hierarchical M interval reaches +0.209 pp'), width=1136, size=28)
    settext(8, 16, L('适用范围：本次固定划分、五组训练和STL共同九类', 'Scope: this fixed split, five training groups and nine shared STL classes'), width=1136)
    settext(8, 17, L('early-exit已做历史尝试，现有候选未通过质量／成本联合验收', 'Prior early-exit candidates did not pass quality and cost together'), width=1136)
    footer(roots[8], L('平均收益已确认；完整R1质量保持未过，后续改法另立实验', 'Mean gain is supported; full-R1 quality preservation fails; changed methods need a new experiment'), 8, locale)

    compact_page(roots[9], 'shape-5')
    settext(9, 2, L('备份：全部baseline与项目对照', 'Appendix: all baselines and project methods'), width=1136, size=46)
    settext(9, 3, L('M与SD单位% · 每个方法均报告五组 · A主版／B预定复验', 'M and SD in percent · Five groups per method · A primary / B fixed replication'), width=1136)
    rows = [[L('方法', 'Method'), 'CINIC M%', 'SD', 'STL M%', 'SD']]
    for method in METHODS:
        row = ['DOCTOR-α' if method == 'DOCTOR' else method]
        for d in domains:
            row += [f'{data["domains"][d]["method_M"][method][k]*100:.3f}' for k in ('mean', 'sd')]
        rows.append(row)
    table(roots[9], 'shape-5', rows, [320, 232, 160, 264, 160], y=179, height=432, size=26, highlights=(9,))
    new_text(roots[9], 'all-methods-label-note', L('Ensemble改变类别；其余方法保持main类别。Entropy作为附加对照。', 'Ensemble changes labels; the other methods keep primary labels. Entropy is an extra comparator.'), 72, 641, size=20)
    footer(roots[9], L('AUROC／AURC、accuracy、分类与识错校准另表保存；主结论固定C25-A减MSP', 'AUROC/AURC, accuracy and class/error calibration are saved separately; primary claim is C25-A minus MSP'), 9, locale)

    settext(10, 2, L('备份：原始成本与统计口径', 'Appendix: original timing and statistical scope'), width=1136, size=44)
    settext(10, 3, L('原始全量测量 · 单位ms · batch1表为汇总P95 · 调用率包含实际辅助', 'All original requests · ms · Batch-1 P95 is pooled · Calls include actual auxiliary forwards'), width=1136)
    rows = [[L('方法/域', 'Method/domain'), L('均值', 'Mean'), 'P95', L('调用%', 'Calls %')]]
    costs = data['cost_aggregate']
    # Aggregate is keyed by method, then string batch size.
    for d, short in zip(domains, domain_names):
        for method in ('MSP', 'R0', 'R1-A', 'C25-A'):
            value = costs[d][method]['1']
            rows.append([f'{method}/{short}', f'{value["mean_ms"]:.3f}',
                         f'{value["p95_ms"]:.3f}', f'{value["call_fraction"]*100:.2f}'])
    table(roots[10], 'shape-5', rows, [232, 112, 112, 102], x=72, y=179, height=403, size=24, highlights=(4, 8))
    rows = [['batch128', 'CINIC ms', 'STL ms']]
    for method in ('MSP', 'R1-A', 'C25-A'):
        rows.append([method, *[f'{costs[d][method]["128"]["mean_ms"]:.3f}' for d in domains]])
    table(roots[10], 'shape-6', rows, [180, 177, 177], x=674, y=179, height=210, size=24, highlights=(3,))
    settext(10, 7, L('原始节省95% / P95增幅95%', 'Raw saving95 / P95 increase95'), y=437, width=534, size=22)
    settext(10, 8, 'CINIC: [33.75, 99.75]%', y=478, width=534, size=22)
    settext(10, 9, 'STL: [37.57, 61.10]%', y=515, width=534, size=22)
    settext(10, 10, L('P95上界：−17.59% / −22.39%', 'P95 upper: −17.59% / −22.39%'), y=552, width=534, size=22)
    settext(10, 12, L('CPU已解码输入至CPU决定，含实际辅助；每域1,024原图池', 'Decoded CPU input to CPU decision, including actual auxiliary; 1,024 originals per domain'), width=1136, size=22)
    settext(10, 13, L('20进程×5块；长请求保留，去块点数见第7页，不重抽区间', '20 processes × 5 blocks; slow requests retained; slide 7 removes shared blocks without new intervals'), width=1136, size=20)
    footer(roots[10], L('节省/P95判据使用五组统计；完整batch、吞吐与共享驻留显存见来源', 'Saving/P95 criteria use five-seed statistics; sources retain all batches, throughput and shared resident memory'), 10, locale)

    settext(11, 3, L('第十二轮历史案例；旧主模型42与辅助43，标签airplane', 'Round-12 historical cases; old primary 42 and auxiliary 43; all labels: airplane'), width=1136)
    if locale == 'zh':
        for identity in ('shape-9', 'shape-16', 'shape-23'):
            widen_frame(roots[11], identity, 220)
    settext(11, 26, L('历史案例说明净收益机制，不代表第十四轮五组统计', 'Historical cases explain net gains; they are not round-14 five-group statistics'), width=1136)
    footer(roots[11], L('历史第十二轮 · 固定ID案例；未据案例调参', 'Historical round 12 · Fixed-ID cases; no case-based tuning'), 11, locale)

    compact_page(roots[12], 'shape-5')
    settext(12, 2, L('备份：early-exit的尝试与后续价值', 'Appendix: early-exit trials and next steps'), width=1136, size=46)
    settext(12, 3, L('第7–9轮真实尝试；各行使用自己的基线／数据，不能横向比较', 'Prior trials · Each row has its own baseline and dataset'), width=1136)
    rows = [[L('轮次', 'Round'), L('机制', 'Mechanism'), 'ΔM (pp)', L('单图节省', 'Latency saved'), L('判定', 'Outcome')],
            [L('第7轮', '7'), L('layer3提前分类', 'Layer3 classification'), '+0.178', '16.20%', L('质量未过', 'Quality failed')],
            [L('第8轮', '8'), L('同评分公平优化', 'Same-score optimization'), '+0.028', '10.13%', L('质量／成本未过', 'Quality/cost failed')],
            [L('第9轮', '9'), L('2%提前拒答', '2% early rejection'), '−0.148', L('未正式计时', 'Not timed'), L('Policy未过', 'Policy failed')]]
    table(roots[12], 'shape-5', rows, [125, 340, 170, 205, 296], y=195, height=270, size=26)
    new_text(roots[12], 'early-current-c25', L('当前C25先跑完main，只跳过辅助调用', 'Current C25 completes the primary pass and skips some auxiliary calls'), 72, 515, size=30, color=BLUE)
    new_text(roots[12], 'early-next-study', L('下一步：单出口 + 一种蒸馏方案，质量过线后再计时', 'Next: one exit and one distillation method; test quality before latency'), 72, 568, size=28, color=TEAL)
    new_text(roots[12], 'early-evidence-scope', L('旧出口头seed共用主干；已用数据不能充当新的外部确认', 'Old exit-head seeds share one backbone; reused data cannot provide fresh external confirmation'), 72, 623, size=22)
    footer(roots[12], L('已有真实条件前向加速；现有候选未通过质量／成本联合验收', 'Actual conditional forwards ran faster; existing candidates did not pass quality and cost together'), 12, locale)

    source_map = {
        1: [SOURCE_PATHS[0], SOURCE_PATHS[9]], 2: [SOURCE_PATHS[0], SOURCE_PATHS[7]],
        3: ['src/round14_reliability.py', SOURCE_PATHS[9]],
        4: ['src/round14_reliability.py', SOURCE_PATHS[9]],
        5: [SOURCE_PATHS[4], SOURCE_PATHS[9]], 6: [SOURCE_PATHS[0], SOURCE_PATHS[5]],
        7: [SOURCE_PATHS[8], SOURCE_PATHS[1]], 8: [SOURCE_PATHS[0], SOURCE_PATHS[9]],
        9: [SOURCE_PATHS[0], SOURCE_PATHS[2], SOURCE_PATHS[3]],
        10: [SOURCE_PATHS[1], SOURCE_PATHS[6], SOURCE_PATHS[8]],
        11: ['docs/experiments/publication/round12.md', SOURCE_PATHS[13]],
        12: [SOURCE_PATHS[12], SOURCE_PATHS[11]],
    }
    notes = speaker_notes(locale, data)
    roster = []
    for page, root in roots.items():
        stem = f'slide_{page:02}' if page <= 11 else 'slide_12_early_exit'
        ET.ElementTree(root).write(authoring / f'{stem}.svg', encoding='utf-8', xml_declaration=False)
        original_note = (project / 'notes/slide_11.md').read_text(encoding='utf-8') if page == 11 else ''
        body = notes[page-1] + ('\n\n' + original_note if original_note else '')
        label = '来源' if locale == 'zh' else 'Sources'
        body += '\n\n' + label + ': ' + '; '.join(source_map[page]) + '\n'
        (project / 'notes' / f'{stem}.md').write_text(body, encoding='utf-8')
        roster.append({'page': page, 'source_slide': page if page <= 11 else 9,
                       'svg': stem+'.svg', 'status': 'edited' if page <= 11 else 'new copy',
                       'sources': source_map[page], 'svg_sha256': digest(authoring / f'{stem}.svg')})
    write_json(project / 'page_plan.json', {'schema': 'ppt-master.roundtrip-page-plan.v1',
        'pages': [{'source_slide': p['source_slide'], **({'svg': p['svg']} if p['page'] == 12 else {})} for p in roster]})
    write_json(project / 'composition-receipt.json', {'status': 'completed', 'locale': locale,
        'authorization': 'User requested presentation PPT/PDF revision; retain existing bilingual design and synchronize current results.',
        'main_slides': 8, 'appendix_slides': 4, 'narration': False, 'new_animation': False,
        'notes_updated': True, 'native_data_updated': True, 'roster': roster,
        'source_pptx_sha256': digest(project / 'sources/source.pptx'),
        'evidence_sha256': data['source_sha256']})


def speaker_notes(locale, data):
    if locale == 'zh':
        return [
            '我们研究分类器给出答案后，如何更好地识别错误。C25只在主评分较高时调用辅助，最终类别仍来自主模型。固定五组完整训练后，C25-A相对MSP的平均M在CINIC下降0.668881个百分点，在STL共同九类下降0.630519个百分点。两域五组全部改善，seed层t区间和层次配对区间上界均低于零。',
            '分类给出类别，识错评分决定哪些预测被接受。CINIC有65,897原图，每视图接受59,308张；STL有7,172原图，接受6,455张，均为ceil(0.9N)。risk@90的分母是接受图数，M平均干净和配对受扰风险。MSP及项目评分方法保持每组main类别，Deep Ensemble平均三个成员概率并重算类别和错误标签。离线90%接受预算与冻结阈值的实际覆盖是不同统计。',
            '每张图先完成主ResNet-18前向并计算R0。R0严格大于CINIC train开发两视图各自75%顺序统计量的较高者时，才对被调用图像运行辅助A；被调用行用R1-A分数，其他行用R0。辅助支持特征只改变错误评分，返回类别仍是main预测。A是正式版本，B是预定复验，各组独立拟合与校准。C25不是主干提前退出，所有图像都支付完整主前向。',
            '主四特征为MSP、熵、原始logit margin和pooled表示范数。辅助四信号是对main类别的概率与margin、主辅JS差异以及预测一致性。R0/R1使用固定L2逻辑回归，C为0.1；Scaler仅在该组Fit数据拟合，clean与配对受扰各权重0.5。每组Fit有2,926原图，RM-Clean只用这些原图的干净视图。错误标签始终来自实际返回类别，分歧不能直接等同错误。',
            '五组main/A/B seed为142/143/144、242/243/244、342/343/344、442/443/444和542/543/544，十五个ResNet-18各训练200 epoch。实际设置是float32、batch128、SGD lr0.1、momentum0.9、weight decay0.0005、Cosine200，GPU crop32 padding4和flip0.5，选择干净Validation最早最佳checkpoint。精确像素与pHash64距离不超过4建立完整连通组，跨类别组和触及旧外部来源的训练组保守排除；划分seed20261171，配对受扰seed20261155。十五个权重、Scaler/LR、阈值和纳入清单先封存，再统一评分。STL排除monkey、car映射automobile，RGB整图Pillow bilinear到32×32，保留十类概率且frog预测计错；每类独立组均不少于400。',
            'CINIC的MSP与C25-A平均M为31.131551%与30.462669%，STL为20.018590%与19.388071%。主差值为−0.668881与−0.630519个百分点，五组差值标准差为0.134433与0.189783个百分点。seed层95%双侧t区间df为4，CINIC为[−0.835802,−0.501960]，STL为[−0.866166,−0.394872]个百分点。10,000次seed与类别内近重复组层次bootstrap分别为[−0.790833,−0.558442]与[−0.839793,−0.419481]，所有方法、seed和两视图共享图片权重。两域均达到预定平均收益标准，未替换退化seed，实际也没有M退化seed。',
            '图表使用已测请求的事后共同去块点均值，CINIC删块3、STL删块6，均从该域所有方法、五组与两视图共同移除；没有新计时或新区间。C25-A相对完整R1-A节省34.691512%与38.325958%，相对MSP仍耗时1.401552与1.326058倍。原始节省98.100063%与42.614370%分别受约22,303.5秒的Windows睡眠记录和46.37秒的未知慢请求影响，原始数据及预定区间保留。计时从已解码CPU输入至CPU决定，包含预处理、传输和真实辅助前向，不含解码、排队或启动。去块点数说明异常影响，不能替代稳定性能确认。',
            '相对MSP平均识错收益在五组及两域都有支持，但相对完整R1-A的质量保持目标未通过。CINIC的M差均值为+0.022594个百分点，干净差t与层次区间上界分别为+0.135646与+0.1220，超过+0.10的要求。STL的M差为+0.086754，层次上界为+0.209237，干净差均值+0.238575且区间上界明显超过+0.10；M门槛为+0.20。结论限于本次固定划分、五组训练和所测类别。下一步若组合early-exit，需重拟可靠性、重校准，并使用未参与搜索的数据确认。',
            '表格完整列出文献基线MSP、Margin、DOCTOR-α和三成员Deep Ensemble，以及RM-Clean、R0、完整R1-A/B和C25-A/B，Entropy作附加对照。所有数值为五组M均值和样本标准差，单位为百分比。Ensemble的分类答案可以改变，不能把它的全部收益归为固定答案的评分改善。AUROC、AURC、risk-coverage、accuracy和分类概率校准与识错概率校准分别在完整来源表中保存。主结论始终围绕预定C25-A减MSP。',
            '表格保留原始全量计时均值与汇总池P95，单图CINIC R1-A均值因睡眠异常升至224.334247毫秒。正式C25-A节省95%区间为CINIC[33.751886%,99.752766%]、STL[37.571408%,61.103208%]；P95增幅区间为[−24.744659%,−17.593726%]和[−31.316225%,−22.392903%]，此门槛使用五组各自P95均值之比而非表中的汇总P95。成本池每域1,024原图，五组各两个进程、每进程五块，共20进程、100块、2,048,000单图和40,000个batch128请求。所有方法共同驻留三个成员，shared resident为130.656738MiB，峰值allocated单图201.324707MiB、batch128为482.656738MiB，不代表单独部署最低显存。完整来源还保留调用率、吞吐、全部batch和抽样，不能因异常或质量失败省略原始成本。',
            '以下是第十二轮旧主模型42与辅助43的历史案例，保留它们是为了说明新拒错与补回错相抵的机制。这些案例及其旧数字不用于证明第十四轮五组表现。高置信预测仍可能错误，主辅分歧也不能直接作为拒答规则。',
            '第七轮layer3高置信提前分类是真实条件前向，旧历史集M相对当时A-LR增加0.177778个百分点，单图节省16.199392%；三个seed只重复出口头训练，共用旧主干。第八轮统一末层评分与计时合同后，历史节省10.129123%，未达15%点值门槛，M差为+0.027778个百分点且95%上界+0.122222，未证明+0.10非劣。第九轮最好的2%早拒改善0.148148个百分点，未达0.20门槛，停在Policy，没有正式计时。建议下一轮固定一个出口，比较CE与一种蒸馏训练，先验收实际分类和接受风险，再测真实时延与P95。旧数据已使用，新的外部确认须有未参与搜索的来源；本页建议尚未实施。',
        ]
    return [
        'We study how a classifier can detect errors in an answer it has already produced. C25 calls an auxiliary only for higher primary error scores and keeps the primary class. Across five full training pipelines, C25-A reduces mean M versus MSP by 0.668881 percentage points on CINIC and 0.630519 on the nine shared STL classes. All five groups improve in each domain, and both seed-t and hierarchical paired interval upper bounds are below zero.',
        'Classification supplies the category; an error score selects the accepted predictions. CINIC contains 65,897 originals with 59,308 accepted per view, and STL contains 7,172 with 6,455 accepted, both ceil(0.9N). Risk@90 divides accepted errors by accepted images, and M averages clean and paired-augmented risk. Project scores and simple baselines keep each group’s primary prediction; Deep Ensemble averages three member probability vectors and recomputes labels and errors. The offline budget differs from actual coverage under a frozen cutoff.',
        'Every image completes the primary ResNet-18 pass and R0 calculation. Call auxiliary A only when R0 strictly exceeds the higher of the two development-view 75th-percentile order statistics; routed rows use R1-A and other rows use R0. The final category still comes from the primary prediction. A is the primary version and B is fixed replication, with separate fitting and calibration for each group. C25 skips auxiliary work after a full primary pass.',
        'The four primary features are MSP, entropy, the raw-logit top-two margin and the pooled-feature norm. Auxiliary inputs measure support probability and margin for the primary class, JS divergence and prediction agreement. Fixed L2 logistic regression uses C=0.1; each Scaler fits only on that group’s Fit originals, with weight 0.5 for each clean and augmented view. Fit has 2,926 originals, while RM-Clean uses their clean views only. Error labels must correspond to the actual returned prediction.',
        'The main/A/B seeds are 142/143/144, 242/243/244, 342/343/344, 442/443/444 and 542/543/544; all fifteen ResNet-18 models train for 200 epochs. Settings are float32, batch128, SGD lr0.1, momentum0.9, weight decay0.0005, Cosine200, GPU crop32 padding4 and flip0.5, with the earliest best clean-Validation checkpoint. Exact pixels and pHash64 distance at most4 define connected groups; cross-class groups and training groups touching old external sources are conservatively excluded, using split seed20261171 and paired-augmentation seed20261155. We seal weights, Scalers, thresholds and inclusion lists before scoring. STL excludes monkey, maps car to automobile, uses full-RGB Pillow bilinear resize to32×32 and retains ten output probabilities; frog predictions count as errors and each shared class retains at least400 independent groups.',
        'Mean M is31.131551% for MSP and30.462669% for C25-A on CINIC, and20.018590% versus19.388071% on STL. The paired mean differences are−0.668881 and−0.630519 percentage points, with seed SD0.134433 and0.189783 points. Two-sided seed-t95 intervals with df4 are[−0.835802,−0.501960] and[−0.866166,−0.394872]. The10,000-draw hierarchical intervals resampling seeds and within-class near-duplicate groups are[−0.790833,−0.558442] and[−0.839793,−0.419481], sharing image weights across methods, seeds and paired views. Both domains pass the predetermined average-gain criterion, and every seed is retained.',
        'The chart uses post-hoc point means after jointly removing CINIC block3 and STL block6 from every method, seed and view in the corresponding domain. No new timing or intervals were generated; C25-A saves34.691512% and38.325958% versus full R1-A, while still taking1.401552 and1.326058 times MSP latency. Original savings98.100063% and42.614370% include a22,303.5-second Windows sleep record and an unexplained46.37-second request; all original measurements and predetermined intervals are retained. Timing covers decoded CPU input to CPU decision, including preparation, transfer and actual auxiliary forwards, excluding decoding, queueing and startup. These sensitivity points explain anomalies and do not establish stable performance independently.',
        'The mean error-detection gain versus MSP is supported in both domains across five groups, but quality preservation versus full R1-A fails. On CINIC, mean M difference is+0.022594 points, while clean-risk t and hierarchical upper bounds exceed the+0.10-point limit. On STL, mean M difference is+0.086754 points, the hierarchical upper bound reaches+0.209237 against a+0.20 limit, and clean risk also exceeds its tolerance. Scope is this fixed split, five training groups and the tested classes. Combining early exit with C25 requires new reliability fitting, calibration and external evidence not used for search.',
        'The complete comparison includes MSP, Margin, DOCTOR-alpha and a three-member Deep Ensemble, plus RM-Clean, R0, full R1-A/B and C25-A/B; Entropy is supplementary. Values are five-group mean M and sample SD, in percent. Ensemble can change classification, so its gain cannot all be attributed to score ranking for a fixed answer. Full sources separately retain AUROC, AURC, risk-coverage, accuracy, class-probability calibration and error-probability calibration. The primary claim remains C25-A minus MSP.',
        'The table retains all original timing means and pooled P95; the CINIC R1-A single-image mean reaches224.334247ms because of the sleep record. Formal saving95 intervals are[33.751886%,99.752766%] on CINIC and[37.571408%,61.103208%] on STL; P95 increase95 is[−24.744659%,−17.593726%] and[−31.316225%,−22.392903%], using the ratio of mean within-seed P95 rather than the pooled values shown. Pools have1,024 originals per domain; five groups, two processes per group and five blocks per process give20 processes,100 blocks,2,048,000 single-image and40,000 batch128 requests. All methods share three resident members:130.656738MiB shared resident,201.324707MiB peak allocated for batch1 and482.656738MiB for batch128, which is not the minimum memory for a standalone C25 deployment. Sources retain all calls, throughput, batches and sampling, including unfavorable or anomalous measurements.',
        'These historical round-12 cases use the old primary42 and auxiliary43 and explain newly rejected versus refilled errors. They do not establish round-14 five-group performance. High-confidence predictions may remain wrong, and disagreement alone is not a rejection rule.',
        'Round7 executed true layer3 conditional early classification: versus its then-current A-LR, historical M increased0.177778 percentage points while latency fell16.199392%; three seeds repeated exit-head training on one frozen backbone. Round8 equalized final scoring and timing contracts; historical saving10.129123% missed its15% point criterion, and M difference+0.027778 had upper95 bound+0.122222, failing to establish+0.10-point noninferiority. Round9’s best2% early rejection improved M by0.148148 points, below its0.20 criterion, and stopped at Policy without formal timing. A bounded next study should fix one exit and compare CE with one distillation method, verifying actual labels and accepted risk before measuring latency and P95. Reused historical data cannot supply fresh external confirmation, and this suggested study has not run.',
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--locale', choices=('zh', 'en', 'both'), default='both')
    parser.add_argument('--workspace-date', default='20261122')
    args = parser.parse_args()
    data = evidence()
    locales = ('zh', 'en') if args.locale == 'both' else (args.locale,)
    for locale in locales:
        project = ROOT / f'outputs/presentations/current_method_{locale}_{args.workspace_date}'
        if not project.is_dir() or not project.resolve().is_relative_to(ROOT):
            raise ValueError('Import the source PPTX to the specified workspace first.')
        update_pages(project, locale, data)
        write_json(project / 'round14-results.json', data)
        print(f'{locale}: updated 12 pages and notes; sealed evidence unchanged.', flush=True)


if __name__ == '__main__':
    main()
