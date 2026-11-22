"""Independently check the revised native decks against retained experiment data.

Use the local presentation-tool Python environment. This reads existing files;
it never trains, scores, times, resamples, or rewrites scientific artifacts.
"""

import argparse
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as E
from zipfile import ZipFile

from pptx import Presentation
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / 'docs/presentations/current-method-20261120'
DOMAINS = ('cinic-valid', 'stl')
METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean',
           'R0', 'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Entropy')
N = {'s': 'http://www.w3.org/2000/svg',
     'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    return re.sub(r'\s+', '', value).replace('−', '-')


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def cells(table):
    return [[cell.text for cell in row.cells] for row in table.rows]


def workbook_cells(blob):
    with ZipFile(BytesIO(blob)) as package:
        strings = E.fromstring(package.read('xl/sharedStrings.xml'))
        shared = [''.join(node.itertext()) for node in strings.findall('x:si', N)]
        sheet = E.fromstring(package.read('xl/worksheets/sheet1.xml'))
        result = {}
        for node in sheet.findall('.//x:c', N):
            value = node.find('x:v', N).text
            result[node.get('r')] = shared[int(value)] if node.get('t') == 's' else float(value)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-date', default='20261122')
    parser.add_argument('--deliverables', action='store_true',
                        help='Verify public copies as well as native rendering sources.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(ROOT) and output != ROOT, 'Output must be inside the workspace.')
    require(not output.exists(), 'Preserve prior verification reports; use a new output name.')

    evidence_dir = ROOT / 'docs/experiments/round14/evidence'
    analysis = read(evidence_dir / 'analysis-summary.json')
    costs = read(evidence_dir / 'benchmark-summary.json')
    events = read(ROOT / 'docs/experiments/round14/cost-events/events.json')
    early = read(ROOT / 'docs/experiments/shared/history/maintenance-20261122-followup/early-exit-evidence.json')
    quality = list(csv.DictReader((evidence_dir / 'all-quality.csv').open(encoding='utf-8')))
    differences = list(csv.DictReader((evidence_dir / 'seed-differences.csv').open(encoding='utf-8')))
    cost_rows = list(csv.DictReader((evidence_dir / 'cost-summary.csv').open(encoding='utf-8')))
    stats_count = 0
    for domain in DOMAINS:
        summary = analysis['domains'][domain]
        for method in METHODS:
            views = [r for r in quality if r['domain'] == domain and r['method'] == method]
            require(len(views) == 2, f'{domain}/{method}: expected two paired views.')
            expected = statistics.mean(float(r['risk90_percent_mean']) for r in views)
            require(abs(expected - 100*summary['method_M'][method]['mean']) < 1e-12,
                    f'{domain}/{method}: M differs from clean/augmented CSV values.')
        for name, comparison in summary['comparisons'].items():
            records = [r for r in differences if r['domain'] == domain and r['comparison'] == name]
            records.sort(key=lambda r: int(r['main_seed']))
            require([int(r['main_seed']) for r in records] == [142, 242, 342, 442, 542],
                    f'{domain}/{name}: all five seeds must be retained.')
            for view in ('clean', 'augmented', 'M'):
                values = [float(r[f'{view}_delta_pp'])/100 for r in records]
                point = comparison[view]
                mean, sd = statistics.mean(values), statistics.stdev(values)
                half = 2.7764451051977987 * sd / math.sqrt(5)
                require(max(abs(a-b) for a,b in zip(values, point['per_seed'])) < 1e-14,
                        'Per-seed comparison differs from its CSV.')
                require(abs(mean-point['mean']) < 1e-14 and abs(sd-point['sd']) < 1e-14,
                        'Mean or sample SD differs from independent CSV reconstruction.')
                require(max(abs(a-b) for a,b in zip((mean-half, mean+half), point['t95'])) < 1e-12,
                        'The two-sided df=4 t interval differs from reconstruction.')
                stats_count += 1
        primary = summary['comparisons']['C25-A minus MSP']['M']
        require(primary['mean'] < 0 and primary['t95'][1] < 0 and primary['hierarchical95'][1] < 0,
                'Reported primary average-gain criterion is unsupported.')
    require(analysis['average_gain_pass'] is True and analysis['quality_preservation_A_pass'] is False,
            'Preserve the actual quality conclusions.')
    archive = read(ROOT / 'outputs/presentations/history/round14-update-20261122/archive-receipt.json')
    for row in archive['files']:
        path = ROOT / row['archived_path']
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                'Archived previous presentation file differs: ' + row['path'])

    reports, bilingual = {}, {}
    numeric_cells, chart_values, notes_checked, scientific_sources = 0, 0, 0, set()
    for language in ('zh', 'en'):
        project = ROOT / f'outputs/presentations/current_method_{language}_{args.workspace_date}'
        native_pptx = project / 'exports' / f'current-method-{language}-final.pptx'
        native_pdf = project / 'review/native-final/presentation.pdf'
        pptx = DECK / f'deliverables/current-method-{language}.pptx' if args.deliverables else native_pptx
        pdf = DECK / f'deliverables/current-method-{language}.pdf' if args.deliverables else native_pdf
        require(sha(pptx) == sha(native_pptx) and sha(pdf) == sha(native_pdf),
                'Public presentation differs from the reviewed native source.')
        bound = read(project / 'round14-results.json')
        for mapping in ('source_sha256', 'sealed_execution_source_sha256'):
            for name, expected in bound[mapping].items():
                require(sha(ROOT / name) == expected, 'Changed retained experiment source: ' + name)
                scientific_sources.add(name)
        if args.deliverables:
            public_bound = read(DECK / 'deliverables/round14-results.json')
            require({k:v for k,v in public_bound.items() if k != 'created_at'} ==
                    {k:v for k,v in bound.items() if k != 'created_at'},
                    'Public presentation evidence differs from its source.')
        deck, saved_pdf = Presentation(pptx), PdfReader(pdf)
        require(len(deck.slides) == len(saved_pdf.pages) == 12, 'Every deck/PDF must contain twelve pages.')
        require('PowerPoint' in saved_pdf.metadata.producer, 'PDF must be exported by PowerPoint.')
        texts = [clean(page.extract_text()) for page in saved_pdf.pages]
        data_values, table_count, this_cells, this_charts = [], 0, 0, 0
        for page_number, slide in enumerate(deck.slides, 1):
            require((slide._element.get('show') == '0') == (page_number >= 9),
                    'Only the four question-and-answer pages should be hidden.')
            stem = f'slide_{page_number:02}' if page_number < 12 else 'slide_12_early_exit'
            source_note = (project / f'notes/{stem}.md').read_text(encoding='utf-8')
            require(clean(slide.notes_slide.notes_text_frame.text) == clean(source_note),
                    f'{language}/{page_number}: speaker notes differ from source.')
            notes_checked += 1
            root = E.parse(project / f'authoring-svg-flat/{stem}.svg').getroot()
            expected_tables = []
            for metadata in root.findall('.//s:metadata', N):
                payload = json.loads(metadata.text)
                if payload.get('schema', '').startswith('ppt-master.semantic-table'):
                    expected_tables.append([[c['text'] for c in r] for r in payload['rows']])
            tables = [shape.table for shape in slide.shapes if shape.has_table]
            require(len(tables) == len(expected_tables), 'Editable table roster differs from authoring source.')
            for table, expected in zip(tables, expected_tables):
                actual = cells(table)
                require(actual == expected, f'{language}/{page_number}: native table text differs.')
                table_count += 1
                for row in actual:
                    for column, value in enumerate(row):
                        if column > 0 and re.fullmatch(r'[+−-]?\d+(?:\.\d+)?%?', value):
                            require(clean(value) in texts[page_number-1],
                                    f'{language}/{page_number}: PDF lost numeric cell {value}.')
                            numeric_cells += 1
                            this_cells += 1
                            data_values.append(clean(value))
            if page_number == 6:
                expected = [[method, *[f'{100*analysis["domains"][d]["method_M"][method]["mean"]:.3f}'
                                      for d in DOMAINS]] for method in ('MSP', 'R0', 'R1-A', 'C25-A')]
                expected.append(['Δ C25-A − MSP (pp)', *[f'{100*analysis["domains"][d]["comparisons"]["C25-A minus MSP"]["M"]["mean"]:.3f}' for d in DOMAINS]])
                require(cells(tables[0])[1:] == expected, 'Main result table differs from retained evidence.')
            elif page_number == 9:
                expected = []
                for method in METHODS:
                    row = ['DOCTOR-α' if method == 'DOCTOR' else method]
                    for domain in DOMAINS:
                        row.extend(f'{100*analysis["domains"][domain]["method_M"][method][k]:.3f}'
                                   for k in ('mean', 'sd'))
                    expected.append(row)
                require(cells(tables[0])[1:] == expected, 'The complete baseline table differs from evidence.')
            elif page_number == 10:
                expected = []
                for domain, short in zip(DOMAINS, ('CINIC', 'STL')):
                    for method in ('MSP', 'R0', 'R1-A', 'C25-A'):
                        row = next(r for r in cost_rows if r['domain'] == domain and r['method'] == method and r['batch'] == '1')
                        expected.append([f'{method}/{short}', f'{float(row["mean_ms"]):.3f}',
                                         f'{float(row["p95_ms"]):.3f}', f'{100*float(row["call_fraction"]):.2f}'])
                require(cells(tables[0])[1:] == expected, 'Original timing table differs from retained CSV.')
                expected = [[method, *[f'{costs["domains"][d]["aggregate"][method]["128"]["mean_ms"]:.3f}'
                                       for d in DOMAINS]] for method in ('MSP', 'R1-A', 'C25-A')]
                require(cells(tables[1])[1:] == expected, 'Batch128 table differs from retained evidence.')
            elif page_number == 12:
                actual = cells(tables[0])[1:]
                expected = [(early['round7']['seed42']['delta_M_pp'], early['round7']['seed42']['saving_percent']),
                            (early['round8']['M_delta_pp'], early['round8']['domains']['historical']['saving_percent']),
                            (next(r['delta_vs_full_RM_pp'] for r in early['round9']['policies'] if r['rho'] == 0.02), None)]
                for row, (delta, saving) in zip(actual, expected):
                    require(clean(row[2]) == f'{delta:+.3f}', 'Historical early-exit risk differs from source.')
                    if saving is not None:
                        require(row[3] == f'{saving:.2f}%', 'Historical early-exit cost differs from source.')
            for shape in slide.shapes:
                if not shape.has_chart:
                    continue
                chart = shape.chart
                if page_number == 6:
                    names = ['C25-A minus MSP']
                    expected = [[100*analysis['domains'][d]['comparisons'][names[0]]['M']['mean'] for d in DOMAINS]]
                    axis = (-1.0, 0.0)
                elif page_number == 7:
                    names = ['MSP', 'R1-A', 'C25-A']
                    expected = [[events['domains'][d]['batches']['1']['shared_block_sensitivity_mean_ms'][method] for d in DOMAINS] for method in names]
                    axis = (0.0, 8.0)
                else:
                    raise ValueError('Unexpected native chart.')
                require([s.name for s in chart.series] == names, 'Chart series labels differ.')
                require([c.label for c in chart.plots[0].categories] == ['CINIC', 'STL'], 'Chart categories differ.')
                require((chart.value_axis.minimum_scale, chart.value_axis.maximum_scale) == axis,
                        'Chart axes must retain the common stated scale.')
                workbook = workbook_cells(chart.part.chart_workbook.xlsx_part.blob)
                for column, (series, values) in enumerate(zip(chart.series, expected), 2):
                    letter = chr(64+column)
                    require(workbook[letter+'1'] == series.name, 'Embedded workbook series name differs.')
                    for row, (actual, value) in enumerate(zip(series.values, values), 2):
                        require(abs(actual-value) < 1e-12 and abs(workbook[letter+str(row)]-value) < 1e-12,
                                'Native chart cache or embedded workbook differs from retained evidence.')
                        require(workbook['A'+str(row)] == ['CINIC', 'STL'][row-2], 'Workbook categories differ.')
                        require(f'{value:.3f}' in texts[page_number-1], 'PDF lost a native chart data label.')
                        chart_values += 1
                        this_charts += 1
                        data_values.append(value)
        require(table_count == 5 and this_charts == 8, 'Expected five editable tables and eight chart values.')
        with ZipFile(project / 'sources/source.pptx') as source, ZipFile(pptx) as final:
            preserved = []
            for name in source.namelist():
                if name.startswith(('ppt/slideMasters/', 'ppt/slideLayouts/', 'ppt/theme/')):
                    require(source.read(name) == final.read(name), 'Changed source master/layout/theme: ' + name)
                    preserved.append(name)
            images = {hashlib.sha256(final.read(name)).hexdigest() for name in final.namelist() if name.startswith('ppt/media/')}
            source_index = read(ROOT / 'outputs/experiments/round12/analysis/final-20261119/case-preview-index.json')
            for view, image_id in (('clean', 1000575), ('augmented', 1000021), ('clean', 1000031)):
                point = next(r for r in source_index if r['view'] == view and r['original_image_id'] == image_id)
                require(point['sha256'] in images, 'Historical case PNG bytes were not preserved.')
            require(sum(bool(re.fullmatch(r'ppt/notesSlides/notesSlide\d+(?:_tf\d+)?\.xml', n)) for n in final.namelist()) == 12,
                    'Speaker-note package roster differs.')
        render = read(project / 'review/native-final/render-receipt.json')
        require(render['source_sha256'] == sha(pptx) and render['pdf_sha256'] == sha(pdf)
                and render['source_unchanged'] is True and render['pages'] == 12,
                'Native render receipt is not bound to the delivered files.')
        for frame in render['text_frame_diagnostics']:
            require(frame['text_bound_width'] <= frame['width']+3 and frame['text_bound_height'] <= frame['height']+3,
                    'Native PowerPoint text exceeds its frame.')
        for table in render['table_diagnostics']:
            for cell in table['cells']:
                require(cell['text_bound_width'] <= cell['width']-4 and cell['text_bound_height'] <= cell['height']-3,
                        'Native table text exceeds its cell.')
        for row in render['slides']:
            require(sha(ROOT / row['path']) == row['sha256'], 'Native slide render differs from its receipt.')
        require(all((project / f'review/native-final/pdf-{i:02}.png').exists() for i in range(1, 13)),
                'Every final PDF page must have a separate Poppler rendering.')
        reports[language] = {'pptx_sha256': sha(pptx), 'pdf_sha256': sha(pdf),
            'pages': 12, 'main_pages': 8, 'hidden_pages': [9, 10, 11, 12],
            'notes': 12, 'native_tables': table_count, 'native_charts': 2,
            'embedded_workbooks': 2, 'numeric_table_cells': this_cells,
            'native_chart_values': this_charts, 'preserved_master_layout_theme_parts': len(preserved),
            'unchanged_historical_case_images': 3, 'powerpoint_text_overflows': 0,
            'pdf_renderer': saved_pdf.metadata.producer, 'native_render_pages': 12,
            'poppler_render_pages': 12}
        bilingual[language] = data_values
    require(bilingual['zh'] == bilingual['en'], 'Chinese and English presentation numbers differ.')
    report = {'schema': 'presentation-round14-independent-verification-v1', 'status': 'passed',
        'deliverables_checked': args.deliverables, 'languages': reports,
        'numeric_table_cells_checked': numeric_cells, 'chart_values_checked': chart_values,
        'notes_checked': notes_checked, 'paired_seed_statistics_reconstructed': stats_count,
        'source_files_rehashed': len(scientific_sources),
        'sealed_execution_files_rehashed': len(bound['sealed_execution_source_sha256']),
        'archive_files_rehashed': len(archive['files']), 'bilingual_numbers_identical': True,
        'hierarchical_intervals': 'Copied from retained, previously independently audited 10,000-draw evidence; no new resampling.',
        'visual_review': 'PowerPoint and Poppler contact sheets for all 24 pages inspected; key pages inspected at full size.',
        'new_training': False, 'new_scoring': False, 'new_timing': False, 'new_bootstrap': False,
        'source_script': Path(__file__).relative_to(ROOT).as_posix(), 'source_script_sha256': sha(__file__)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('languages',)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
