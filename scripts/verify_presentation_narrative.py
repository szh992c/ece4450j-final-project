"""Verify the 16-page teaching decks against retained scientific evidence.

Reads the final native PPTX, its PowerPoint PDF, source SVGs, embedded XLSX
workbooks and the independently reconstructed acceptance ledger. It performs
no model training/inference, timing or new resampling. Run with the local
presentation-tool Python environment.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import posixpath
import re
import statistics
import xml.etree.ElementTree as E
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pptx import Presentation
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'docs/experiments/round14/evidence'
BUILD = ROOT/'outputs/presentations/narrative-20261123'
METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0',
           'R1-A', 'R1-B', 'C25-A', 'C25-B', 'Entropy')
DOMAINS = ('cinic-valid', 'stl')
N = {'s': 'http://www.w3.org/2000/svg',
     'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
     'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
     'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
     'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
     'rel': 'http://schemas.openxmlformats.org/package/2006/relationships'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def near(value, expected, detail, tolerance=1e-10):
    require(abs(float(value)-float(expected)) <= tolerance, detail)


def clean(value):
    return re.sub(r'\s+', '', str(value)).replace('−', '-')


def csv_rows(filename):
    with Path(filename).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def workbook(blob):
    with ZipFile(BytesIO(blob)) as package:
        shared = []
        if 'xl/sharedStrings.xml' in package.namelist():
            tree = E.fromstring(package.read('xl/sharedStrings.xml'))
            shared = [''.join(node.itertext()) for node in tree.findall('x:si', N)]
        sheet = E.fromstring(package.read('xl/worksheets/sheet1.xml'))
        cells = {}
        for node in sheet.findall('.//x:c', N):
            if node.get('t') == 'inlineStr':
                value = ''.join(node.find('x:is', N).itertext())
            else:
                raw = node.find('x:v', N).text
                value = shared[int(raw)] if node.get('t') == 's' else float(raw)
            cells[node.get('r')] = value
    return cells


def resolve_part(part, target):
    return posixpath.normpath(posixpath.join(posixpath.dirname(part), target))


def check_chart(package, shape, payload):
    chart = shape.chart
    require([str(c) for c in chart.plots[0].categories] == payload['categories'], 'Native chart category order.')
    require(len(chart.series) == len(payload['series']), 'Native series count.')
    part = str(chart.part.partname).lstrip('/')
    tree = E.fromstring(package.read(part))
    rid = tree.find('c:externalData', N).get(f'{{{N["r"]}}}id')
    relationships = E.fromstring(package.read(posixpath.dirname(part)+'/_rels/'+posixpath.basename(part)+'.rels'))
    target = next(node.get('Target') for node in relationships if node.get('Id') == rid)
    embedded = resolve_part(part, target)
    cells = workbook(package.read(embedded))
    count = 0
    for j, (native, expected) in enumerate(zip(chart.series, payload['series'])):
        require(native.name == expected['name'], 'Native series name.')
        column = chr(ord('B')+j)
        require(cells[column+'1'] == expected['name'], 'XLSX series name.')
        require(len(native.values) == len(expected['values']), 'Chart value length.')
        for i, (value, source) in enumerate(zip(native.values, expected['values'])):
            near(value, source, 'Chart cache differs from evidence.')
            near(cells[column+str(i+2)], source, 'Embedded workbook differs from evidence.')
            require(str(cells['A'+str(i+2)]) == expected['categories'][i] if 'categories' in expected else
                    str(cells['A'+str(i+2)]) == payload['categories'][i], 'XLSX category differs.')
            count += 1
    if payload['name'] == 'seed-gains':
        require(tree.find('c:chart/c:plotArea/c:catAx/c:tickLblPos', N).get('val') == 'low',
                'Negative-chart seed labels must sit below the bars.')
        for series in tree.findall('.//c:ser', N):
            require(series.find('c:invertIfNegative', N).get('val') == '0', 'Negative bars must keep series colors.')
    return count


def table_cells(table):
    return [[cell.text for cell in row.cells] for row in table.rows]


def iter_shapes(shapes):
    for shape in shapes:
        yield shape
        if shape.shape_type == 6:
            yield from iter_shapes(shape.shapes)


def expected_tables(analysis, errors, quality, costs, events):
    result = {}
    method_mean = lambda d,m: analysis['domains'][d]['method_M'][m]['mean']*100
    method_sd = lambda d,m: analysis['domains'][d]['method_M'][m]['sd']*100
    order = ('MSP', 'Margin', 'DOCTOR', 'R1-A', 'C25-A', 'Deep Ensemble')
    result[6] = [[f'{method_mean(d,m):.3f}' for d in DOMAINS] for m in order]
    fields = ('newly_blocked_errors', 'newly_admitted_errors', 'shared_accepted_errors', 'net_fewer_errors')
    result[8] = [[f'{errors["domains"][d]["five_seeds_two_views_mean"][field]:,.1f}' for d in DOMAINS] for field in fields]
    result[13] = [[f'{method_mean(d,m):.3f} ± {method_sd(d,m):.3f}' for d in DOMAINS] for m in METHODS]
    result[14] = []
    for d in DOMAINS:
        for m in ('MSP','C25-A','Deep Ensemble'):
            row = next(r for r in quality if r['domain']==d and r['method']==m and r['view']=='clean')
            result[14].append([f'{float(row["AUROC_mean"]):.4f}', f'{float(row["AURC_mean"]):.4f}',
                               f'{float(row["accuracy_percent_mean"]):.3f}'])
    cp = lambda d: costs['comparisons'][d]['C25-A']
    result[15] = [
        [f'{cp(d)["mean_saving"]*100:.2f}' for d in DOMAINS],
        [f'[{cp(d)["saving95"][0]*100:.2f}, {cp(d)["saving95"][1]*100:.2f}]' for d in DOMAINS],
        [f'{cp(d)["p95_increase95"][1]*100:.2f}' for d in DOMAINS],
        [f'{events["domains"][d]["batches"]["1"]["shared_block_sensitivity_ratios"]["C25-A"]["saving_vs_R1"]*100:.2f}' for d in DOMAINS],
        [f'{costs["domains"][d]["aggregate"]["C25-A"]["1"]["call_fraction"]*100:.2f}' for d in DOMAINS],
        [f'{costs["domains"][d]["aggregate"]["C25-A"]["128"]["mean_ms"]:.3f}' for d in DOMAINS],
    ]
    result[16] = [['+0.178','16.20%'],['+0.028','10.13%'],['−0.148',None]]
    return result


def verify(args):
    analysis = read(EVIDENCE/'analysis-summary.json')
    errors = read(BUILD/'error-analysis/error-analysis.json')
    ledger = csv_rows(BUILD/'error-analysis/error-accounting.csv')
    quality = csv_rows(EVIDENCE/'all-quality.csv')
    classification = csv_rows(EVIDENCE/'classification-calibration.csv')
    differences = csv_rows(EVIDENCE/'seed-differences.csv')
    costs = read(EVIDENCE/'benchmark-summary.json')
    events = read(ROOT/'docs/experiments/round14/cost-events/events.json')
    early = read(ROOT/'docs/experiments/shared/history/maintenance-20261122-followup/early-exit-evidence.json')
    sealed = read(EVIDENCE/'evaluation-summary.json')['source_sha256']
    for path, expected in sealed.items():
        require(sha(ROOT/path)==expected, f'Sealed execution source changed: {path}')
    for path, expected in errors['source_sha256'].items():
        require(sha(ROOT/path)==expected, f'Raw acceptance-analysis source changed: {path}')
    require(len(ledger)==20 and errors['status']=='passed', 'Complete current acceptance ledger required.')
    statistics_checked = 0
    for d in DOMAINS:
        description = errors['domains'][d]
        rows = [r for r in ledger if r['domain']==d]
        require(len(rows)==10, 'Every seed and paired view must remain.')
        for r in rows:
            blocked, admitted, shared = (int(r[k]) for k in ('newly_blocked_errors','newly_admitted_errors','shared_accepted_errors'))
            require(blocked+shared==int(r['baseline_accepted_errors']), 'MSP integer error accounting.')
            require(admitted+shared==int(r['method_accepted_errors']), 'Method integer error accounting.')
            near(100*(admitted-blocked)/int(r['accepted']), r['risk_difference_pp'], 'Ledger risk denominator.')
        for field, value in description['five_seeds_two_views_mean'].items():
            near(statistics.mean(float(r[field]) for r in rows), value, f'Mean acceptance event differs: {field}')
        comparison = analysis['domains'][d]['comparisons']['C25-A minus MSP']['M']
        near(description['five_seeds_two_views_mean']['risk_difference_pp'], comparison['mean']*100,
             'Net newly blocked errors do not reconcile with the formal primary result.')
        for name, point in analysis['domains'][d]['comparisons'].items():
            records = sorted((r for r in differences if r['domain']==d and r['comparison']==name), key=lambda r:int(r['main_seed']))
            require([int(r['main_seed']) for r in records]==[142,242,342,442,542], 'Missing predetermined seeds.')
            for view in ('clean','augmented','M'):
                values = [float(r[f'{view}_delta_pp'])/100 for r in records]
                mean, sd = statistics.mean(values), statistics.stdev(values)
                half = 2.7764451051977987*sd/math.sqrt(5)
                for x,y in zip(values,point[view]['per_seed']): near(x,y,'Seed difference from CSV.')
                near(mean,point[view]['mean'],'Independent seed mean.')
                near(sd,point[view]['sd'],'Independent sample SD.')
                for x,y in zip((mean-half,mean+half),point[view]['t95']): near(x,y,'Independent df4 t95.')
                statistics_checked += 1
        require(comparison['mean']<0 and comparison['t95'][1]<0 and comparison['hierarchical95'][1]<0,
                'Planned average gain must pass in both domains.')
        require(not analysis['domains'][d]['comparisons']['C25-A minus R1-A']['quality_preservation_pass'],
                'The quality-retention limitation must stay visible.')
        for m in METHODS:
            rows = [r for r in quality if r['domain']==d and r['method']==m]
            require(len(rows)==2, 'M needs clean and paired perturbed views.')
            near(statistics.mean(float(r['risk90_percent_mean']) for r in rows),
                 100*analysis['domains'][d]['method_M'][m]['mean'], 'M independently reconstructed from quality CSV.')
        for view in ('clean','augmented'):
            for method, classifier in (('C25-A','main'),('Deep Ensemble','Deep Ensemble')):
                row = next(r for r in quality if r['domain']==d and r['method']==method and r['view']==view)
                candidates = [r for r in classification if r['domain']==d and r['view']==view and r['classifier']==classifier]
                # The archived ensemble classifier uses its original display key.
                if not candidates and classifier=='Deep Ensemble':
                    candidates = [r for r in classification if r['domain']==d and r['view']==view and r['classifier']=='ensemble']
                require(len(candidates)==1,'Classification calibration row missing.')
                near(row['accuracy_percent_mean'],candidates[0]['accuracy_percent_mean'], 'Classifier/error-label consistency.')
    require(early['pass'], 'Early-exit history verification failed.')
    near(early['round7']['seed42']['delta_M_pp'], .17777777777777715, 'Round7 result.')
    near(early['round7']['seed42']['saving_percent'],16.199391898892767,'Round7 cost.')

    expected = expected_tables(analysis,errors,quality,costs,events)
    languages = {}
    all_sources = {}
    chart_objects = []
    table_values = chart_values = 0
    for lang in ('zh','en'):
        project = ROOT/f'outputs/presentations/risk_guided_auxiliary_{lang}_20261123'
        final = project/f'deliverables/current-method-{lang}.pptx'
        render_dir = args.render_dir_en if lang == 'en' and args.render_dir_en else args.render_dir
        native = project/render_dir
        pdf = native/'presentation.pdf'
        receipt = read(native/'render-receipt.json')
        require(receipt['status']=='passed' and receipt['source_sha256']==sha(final), 'Native rendering source must be final.')
        require(receipt['source_unchanged'] and receipt['read_only'] and not receipt['with_window'], 'Read-only native rendering contract.')
        require(sha(pdf)==receipt['pdf_sha256'], 'PDF no longer matches PowerPoint rendering.')
        deck, document = Presentation(final), PdfReader(pdf)
        require(len(deck.slides)==len(document.pages)==16, '16 slides and PDF pages required.')
        require(deck.slide_width==12192000 and deck.slide_height==6858000, '16:9 1280x720 canvas.')
        notes_count = charts_count = tables_count = 0
        bound = read(project/'sources/narrative-data.json')
        require(bound['analysis']==analysis['domains'] and bound['error_analysis']==errors, 'Native layout evidence differs from source.')
        if all_sources:
            require(bound==all_sources, 'Bilingual scientific data differs.')
        else:
            all_sources=bound
        formal = errors['method_name']['zh' if lang=='zh' else 'en']
        with ZipFile(final) as package:
            require(package.testzip() is None, 'PPTX ZIP integrity.')
            for i,(slide,page) in enumerate(zip(deck.slides,document.pages),1):
                hidden = slide._element.get('show')=='0'
                require(hidden==(i>=12), f'Appendix visibility mismatch on slide{i}.')
                path = next((project/'svg_output').glob(f'{i:02}_*.svg'))
                tree = E.parse(path).getroot()
                slide_xml = E.fromstring(package.read(f'ppt/slides/slide{i}.xml'))
                slide_text = '\n'.join(n.text or '' for n in slide_xml.findall('.//a:t',N))
                pdf_text = page.extract_text()
                require(slide.has_notes_slide,'Every page needs speaker notes.')
                notes = slide.notes_slide.notes_text_frame.text
                source_notes = (project/'notes'/path.with_suffix('.md').name).read_text(encoding='utf-8')
                require(clean(notes)==clean(source_notes),'Speaker notes differ from finalized source.')
                notes_count += 1
                for text in (slide_text,pdf_text,notes):
                    require(re.search(r'\bC25\b|\bR[01](?:-[AB])?\b',text,re.I) is None,'Archive abbreviations leak into teaching deck.')
                    require('\ufffd' not in text,'Replacement character in output.')
                if i in (8,9):
                    require(re.search(r'round\s*12|第十二轮',slide_text+pdf_text+notes,re.I) is None,'Historical cases leak into current analysis.')
                if i==1:
                    require(clean(formal) in clean(slide_text) and clean(formal) in clean(pdf_text),'Formal method name on cover.')
                for title in tree.findall('s:g[@id="title"]/s:text',N):
                    require(clean(''.join(title.itertext())) in clean(pdf_text),'Slide title missing from PDF.')
                native_objects=[s for s in slide.shapes if s.has_table or s.has_chart]
                groups=[g for g in tree.findall('s:g',N) if g.get('data-pptx-replace-with')]
                require(len(native_objects)==len(groups),'Native evidence object count differs.')
                for marker,shape in zip(groups,native_objects):
                    payload=json.loads(marker.find('s:metadata',N).text)
                    require(marker.get('data-pptx-fallback-sha256'),'Current SVG-first baseline missing.')
                    if marker.get('data-pptx-replace-with')=='chart':
                        require(shape.has_chart,'Chart converted to an image.')
                        chart_values+=check_chart(package,shape,payload); charts_count+=1
                        chart_objects.append({'file':path.relative_to(ROOT).as_posix(),
                                              'object':marker.get('id'),'payload':payload})
                    else:
                        require(shape.has_table,'Table converted to an image.')
                        cells=table_cells(shape.table)
                        require(cells==[[str(c['text']) for c in row] for row in payload['rows']], 'Native table differs from complete payload.')
                        for actual,wanted in zip(cells[1:],expected[i]):
                            for offset,value in enumerate(wanted,1):
                                if value is None:
                                    require('未正式计时' in actual[offset] if lang=='zh' else 'No formal timing' in actual[offset], 'Round9 unmeasured cost must be identified.')
                                else:
                                    require(clean(actual[offset])==clean(value),'Native table numeric evidence differs.')
                                    require(clean(value) in clean(pdf_text),'Table value missing in PDF.')
                                    table_values+=1
                        tables_count+=1
                for case in errors['cases']:
                    if case['original_id'] in ((4003521,) if i==2 else (3017752,3064278,3058460) if i==9 else ()):
                        image_path=project/'images'/case['image_filename']
                        require(sha(image_path)==case['image_sha256'],'Current case PNG source changed.')
                        image=np.array(Image.open(image_path).convert('RGB'))
                        require(image.shape==(32,32,3),'Research example is not an intact RGB32 image.')
                        require(hashlib.sha256(image.tobytes()).hexdigest()==case['pixel_sha256'],'Case pixel digest differs.')
                        photographs=[s for s in iter_shapes(slide.shapes) if s.shape_type==13]
                        require(any(hashlib.sha256(s.image.blob).hexdigest()==case['image_sha256'] for s in photographs), 'PPTX case image bytes differ.')
                        require(str(case['original_id']) in notes and str(case['original_id']) in slide_text, 'Case source identity missing.')
                        domain_pixels=ROOT/'outputs/experiments/round14/runs/sources-20261121'/('cinic-pixels.npy' if case['domain']=='cinic-valid' else 'stl-pixels.npy')
                        originals=np.load(domain_pixels,mmap_mode='r',allow_pickle=False)
                        require(np.array_equal(originals[case['pixel_row']],image),'Displayed image differs from actual experiment input.')
            require(charts_count==3 and tables_count==6 and notes_count==16,'Full editable teaching deck coverage.')
        languages[lang]={'pptx':final.relative_to(ROOT).as_posix(),'pptx_sha256':sha(final),
            'pdf':pdf.relative_to(ROOT).as_posix(),'pdf_sha256':sha(pdf),'slides':16,'main_slides':11,
            'hidden_slides':[12,13,14,15,16],'native_charts':charts_count,'native_tables':tables_count,
            'notes':notes_count,'render_receipt':(native/'render-receipt.json').relative_to(ROOT).as_posix()}

    geometry = read(BUILD/'chart-verification-v2.json')
    require(geometry['status']=='passed' and len(geometry['objects'])==len(chart_objects)==6,
            'Every final chart needs its current coordinate receipt.')
    for expected_chart in chart_objects:
        matches = [r for r in geometry['objects'] if r['file']==expected_chart['file']
                   and r['object']==expected_chart['object']]
        require(len(matches)==1,'Chart coordinate receipt missing or duplicated.')
        record = matches[0]
        require(record['geometry_verified'] and record['svg_sha256']==sha(ROOT/record['file']),
                'Coordinate verification belongs to an earlier SVG revision.')
        axis = expected_chart['payload']['axes']['value']
        require(record['scale']==[axis['minimum'],axis['maximum']], 'Coordinate receipt uses a different scale.')
        if 'coordinate_receipt' in record:
            require(record['coordinate_receipt_sha256']==sha(ROOT/record['coordinate_receipt']),
                    'Coordinate receipt bytes changed.')

    if args.deliverables:
        public=ROOT/'docs/presentations/current-method-20261120/deliverables'
        for lang,item in languages.items():
            for ext in ('pptx','pdf'):
                require(sha(public/f'current-method-{lang}.{ext}')==item[f'{ext}_sha256'], 'Public delivery differs from verified final.')
        require(sha(ROOT/'docs/course/deliverables/presentation-final.pptx')==languages['zh']['pptx_sha256'], 'Course PPTX is stale.')
        require(sha(ROOT/'docs/course/deliverables/presentation.pdf')==languages['zh']['pdf_sha256'], 'Course PDF is stale.')
        old=read(ROOT/'outputs/presentations/history/narrative-20261123/prior-public/docs/course/deliverables/manifest.json')
        for item in old['files']:
            if item['file'] not in ('presentation.pdf','presentation-final.pptx'):
                require(sha(ROOT/'docs/course/deliverables'/item['file'])==item['sha256'],'An unrelated course PDF changed.')
        archived=read(ROOT/'outputs/presentations/history/narrative-20261123/archive-manifest.json')
        require(archived['status']=='passed' and len(archived['files'])==archived['count'],
                'Prior archive count does not match its retained files.')
        for item in archived['files']:
            target=ROOT/item['archive']
            require(target.resolve().is_relative_to(ROOT) and target.stat().st_size==item['bytes'] and sha(target)==item['sha256'], 'Prior archive file integrity.')
        require(read(public/'prior-version-archive.json')==archived,'Public archive receipt differs from the verified local archive.')
        require(read(public/'narrative-data.json')==all_sources,'Public evidence data differs from the bilingual source.')
        require(read(public/'chart-verification.json')==geometry,'Public chart coordinates are stale.')
        for filename in ('error-analysis.json','error-accounting.csv'):
            require(sha(public/filename)==sha(BUILD/'error-analysis'/filename), 'Public error analysis differs from its source.')
        for lang,item in languages.items():
            project=ROOT/f'outputs/presentations/risk_guided_auxiliary_{lang}_20261123'
            require(sha(public/f'speaker-notes-{lang}.md')==sha(project/'notes/total.md'), 'Public full notes are stale.')
            require(read(public/f'current-method-{lang}.render.json')==read(ROOT/item['render_receipt']),
                    'Public rendering receipt belongs to an earlier deck.')
            require(read(public/f'current-method-{lang}.export.json')==read(project/f'deliverables/current-method-{lang}.finalization.json'),
                    'Public finalization receipt belongs to an earlier deck.')
        presentation_docs=ROOT/'docs/presentations/current-method-20261120'
        for path in [presentation_docs/f for f in ('README.md','briefing.md','solution.md','talk-zh.md','talk-en.md','verification.md','error-analysis.md')]+[ROOT/'docs/course/presentation.md']:
            require(re.search(r'\bC25\b|\bR[01](?:-[AB])?\b',path.read_text(encoding='utf-8'),re.I) is None,
                    f'Experiment abbreviations remain in the current presentation document: {path.name}')

    return {'schema':'presentation-narrative-independent-verification-v1','status':'passed',
        'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'method_name':{k:errors['method_name'][k] for k in ('zh','en')},'scientific_result_version':'round14',
        'languages':languages,'numeric_table_cells_checked':table_values,'chart_cache_and_workbook_values_checked':chart_values,
        'independent_seed_statistics_checked':statistics_checked,'sealed_execution_files_checked':len(sealed),
        'raw_source_digests_checked':len(errors['source_sha256']),'acceptance_slices_checked':len(ledger),
        'current_chart_coordinate_objects_checked':len(chart_objects),
        'prior_archive_files_checked':len(archived['files']) if args.deliverables else 0,
        'scores_previously_independently_reconstructed':errors['independent_reconstruction']['scores_checked'],
        'acceptance_booleans_previously_reconstructed':errors['independent_reconstruction']['acceptance_booleans_checked'],
        'bilingual_data_identical':True,'public_copies_checked':args.deliverables,
        'source_sha256':{path.relative_to(ROOT).as_posix():sha(path) for path in
            (EVIDENCE/'analysis-summary.json',BUILD/'error-analysis/error-analysis.json',BUILD/'error-analysis/error-accounting.csv',Path(__file__))},
        'new_training':False,'new_inference':False,'new_timing':False,'new_bootstrap':False,
        'limits':['Actual team timed rehearsal has not been recorded.',
                  'Examples preserve the low resolution of real RGB32 inputs.',
                  'Shared-block timing sensitivity has point estimates only, without new intervals.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-dir',default='native-render-2')
    parser.add_argument('--render-dir-en',help='English render directory when it differs from the shared selection.')
    parser.add_argument('--deliverables',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    require(output.is_relative_to(ROOT) and output!=ROOT and not output.exists(),'Preserve verification records; use a new in-workspace output.')
    result=verify(args)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','numeric_table_cells_checked','chart_cache_and_workbook_values_checked',
                    'independent_seed_statistics_checked','sealed_execution_files_checked','raw_source_digests_checked')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
