"""Append a native A11 calibration table from the verified main-study replay."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/experiments/round27/evidence'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
DISPLAY_METHODS = [('Plain MSP','r16_msp'),('3-member ensemble','r16_ensemble'),
                   ('SURE','r16_sure'),('Clean-APR (+ SIRC)','sure_apr_sirc_norm')]


def load_results():
    summary = json.loads((EVIDENCE/'main-remeasurement-summary.json').read_text(encoding='utf-8'))
    audit = json.loads((EVIDENCE/'main-remeasurement-audit.json').read_text(encoding='utf-8'))
    if not (audit['pass'] and not summary['outside_tolerance'] and audit['all_count_differences_explained_by_threshold_crossing']
            and summary['metric_rows']==750 and audit['prediction_files_verified']==625):
        raise ValueError('A11 requires the complete five-seed main-study replay and independent audit.')
    for name,value in audit['published_sha256'].items():
        if hashlib.sha256((EVIDENCE/name).read_bytes()).hexdigest()!=value:
            raise ValueError(f'Main-study replay evidence differs: {name}')
    with (EVIDENCE/'main-remeasurement-per-seed.csv').open(encoding='utf-8',newline='') as handle:
        rows=list(csv.DictReader(handle))
    for scope in ('clean','historical_12','confirmatory_replay_12'):
        for _,method in DISPLAY_METHODS:
            values=[float(r['ece_15_bins']) for r in rows if r['scope']==scope and r['method']==method]
            if len(values)!=5:raise ValueError('A11 must show all five fixed main-study seeds.')
            recorded=summary['aggregates'][scope][method]['ece_15_bins']
            if not (math.isclose(mean(values),recorded['mean'],abs_tol=1e-12) and
                    math.isclose(stdev(values),recorded['sample_sd'],abs_tol=1e-12)):
                raise ValueError('ECE mean/SD does not match per-seed evidence.')
    return summary


def table_rows(summary):
    values=[['Method','Clean ECE (%)','Historical ECE (%)','Confirmatory replay ECE (%)']]
    for label,method in DISPLAY_METHODS:
        values.append([label,*[f"{100*summary['aggregates'][scope][method]['ece_15_bins']['mean']:.3f}"
                     for scope in ('clean','historical_12','confirmatory_replay_12')]])
    return values


def author(workspace):
    directory=workspace/'authoring-svg-flat'
    if len(list(directory.glob('slide_*.svg')))!=21 or (workspace/'page_plan.json').exists():
        raise ValueError('Import a fresh 21-slide deck, then append A11 once.')
    summary=load_results(); values=table_rows(summary)
    tree=ET.parse(directory/'slide_21.svg');root=tree.getroot()
    if any('layout:' in n.get('data-pptx-source-ref','') or 'master:' in n.get('data-pptx-source-ref','') for n in root.iter()):
        raise ValueError('Inherited native content must be retained on a new page.')
    for child in list(root):root.remove(child)
    root.set('font-family','Segoe UI')
    def rect(x,y,w,h,color):
        ET.SubElement(root,f'{{{SVG}}}rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=color)
    def text(value,y,size=21,color='#0F2537',bold=False,x=48):
        group=ET.SubElement(root,f'{{{SVG}}}g',id=f'main-metric-text-{len(root)}',**{
            'data-pptx-bounds':f'{x} {y-size} {1232-x} {size*1.4}'})
        ET.SubElement(group,f'{{{SVG}}}text',x=str(x),y=str(y),**{'font-size':str(size),
            'fill':color,'font-weight':'bold' if bold else 'normal'}).text=value
    rect(0,0,1280,720,'#FFFFFF');rect(0,0,1280,6,'#D97706')
    text('APPENDIX A11  |  MAIN-STUDY REPLAY  |  CALIBRATION',35,14,'#B45309',True)
    text('Clean-APR lowers ECE; SIRC changes ranking, not probabilities',78,28,bold=True)
    text('Original frozen models: seeds 142 / 242 / 342 / 442 / 542  |  No training or checkpoint selection',116,19,'#475569')
    text('ECE15: full-population top-label calibration  |  Lower is better  |  Each condition has 10,000 images',145,19,'#475569')
    widths=[332,232,268,352];x,y,height=48,171,54
    group=ET.SubElement(root,f'{{{SVG}}}g',id='main-ece-results',**{
        'data-pptx-replace-with':'table','data-pptx-native-authority':'json'})
    cells=[]
    for i,row in enumerate(values):
        fill='#0F2537' if i==0 else '#ECFDF5' if i==4 else '#F1F5F9' if i%2==0 else '#FFFFFF'
        color='#FFFFFF' if i==0 else '#065F46' if i==4 else '#0F2537'
        cells.append([{'text':v,'fill':fill,'color':color,'bold':i in (0,4),'font_size':21,
                       'align':'l' if j==0 else 'ctr' if i==0 else 'r'} for j,v in enumerate(row)])
        offset=x
        for j,(v,w) in enumerate(zip(row,widths,strict=True)):
            ET.SubElement(group,f'{{{SVG}}}rect',x=str(offset),y=str(y+i*height),width=str(w),
                          height=str(height),fill=fill,stroke='#CBD5E1',**{'stroke-width':'1'})
            tx=offset+12 if j==0 else offset+w/2 if i==0 else offset+w-12
            ET.SubElement(group,f'{{{SVG}}}text',x=str(tx),y=str(y+i*height+35),fill=color,**{
                'font-size':'21','text-anchor':'start' if j==0 else 'middle' if i==0 else 'end',
                'font-weight':'bold' if i in (0,4) else 'normal'}).text=v
            offset+=w
    meta=ET.Element(f'{{{SVG}}}metadata',type='application/json')
    meta.text=json.dumps({'schema':'ppt-master.semantic-table.v2','x':x,'y':y,'width':sum(widths),
        'height':height*5,'rows':cells,'column_widths':widths,'row_heights':[height]*5,'header_rows':1,
        'strict_grid':True,'defaults':{'cell':{'valign':'middle','padding_left':12,'padding_right':12,
        'padding_top':5,'padding_bottom':5},'run':{'font_family':'Segoe UI','font_size':21}}})
    group.insert(0,meta)
    delta=[]
    for scope in ('historical_12','confirmatory_replay_12'):
        m=summary['aggregates'][scope]
        delta.append(100*(m['sure_apr_sirc_norm']['ece_15_bins']['mean']-m['r16_sure']['ece_15_bins']['mean']))
    text(f'APR vs SURE: ECE {delta[0]:+.3f} pp historical, {delta[1]:+.3f} pp confirmatory replay.',480,23,'#065F46',True)
    text('SIRC preserves class probabilities: identical ECE, accuracy, NLL and Brier on each checkpoint.',518,21)
    text('15 equal-width bins: ECE = sum |correct count - confidence sum| / N. All images are included.',554,21)
    text('Compute ECE per condition and seed, then average equally. These are not pooled-image ECEs.',586,21)
    text('750 metric rows / 625 prediction files checked; original-versus-replay numeric drift is recorded.',626,20,'#475569')
    text('The original confirmatory conditions are now exposed; this replay is not a new blind evaluation.',659,20,'#B45309')
    rect(48,682,1184,1,'#CBD5E1')
    text('Source: round27/evidence/main-remeasurement-summary.json, metrics, ECE bins and independent audit',704,12,'#475569')
    text('A11',704,12,'#1E3A5F',True,x=1198)
    tree.write(directory/'appendix_main_metrics.svg',encoding='utf-8',xml_declaration=True)
    note=('We reloaded the original five-seed main-study checkpoints without retraining, reselection or gate fitting. '
          'ECE uses every prediction, the classifier maximum-softmax probability and 15 equal-width bins, '
          'with separate condition and seed calculations averaged equally. '
          f'Clean-APR has clean, historical and confirmatory replay ECE of {values[4][1]}, {values[4][2]} and {values[4][3]} percent, respectively, '
          'while SIRC changes only the risk ranking, so its ECE, accuracy, NLL and Brier remain identical on the same checkpoint. '
          'We independently checked 750 metric rows and 625 saved prediction files, recording numerical differences from the original artifacts. '
          'The original confirmatory conditions are now exposed, so this is a reproducibility replay and not a new blind test or evidence of universal calibration improvement.')
    (workspace/'notes/appendix_main_metrics.md').write_text(note+'\n',encoding='utf-8')
    (workspace/'page_plan.json').write_text(json.dumps({'schema':'ppt-master.roundtrip-page-plan.v1',
        'pages':[*[{'source_slide':i} for i in range(1,22)],{'source_slide':21,'svg':'appendix_main_metrics.svg'}]},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'authored','slides':22,'main_slides':11,'table':values}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,required=True)
    args=parser.parse_args();workspace=args.workspace.resolve()
    if not workspace.is_relative_to(ROOT) or not (workspace/'sources/source.pptx').is_file():
        raise ValueError('Use an imported native workspace inside the repository.')
    author(workspace)


if __name__=='__main__':main()
