"""Verify current course file digests and saved Round 27 aggregates using Python 3.11."""

import csv
import hashlib
import json
import math
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/experiments/round27/evidence'
SEEDS = {142, 242, 342, 442, 542}
DOMAINS = {'cifar-clean'} | {
    f'{corruption}-{severity}'
    for corruption in ('gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression')
    for severity in (1, 3, 5)
}
METHODS = {
    'r16_msp', 'r16_ensemble', 'r16_sure', 'r16_sure_sirc_norm',
    'sure_apr_msp', 'sure_apr_sirc_norm', 'sure_apr_sirc_centroid',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_number(actual, expected, label):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
          f'{label} differs from saved evidence: {actual} vs {expected}')


def verify_round29_appendix(manifest):
    evidence = ROOT / 'docs/experiments/round29/evidence'
    result = read_json(evidence / 'cifar10n-test-results.json')
    audit = read_json(evidence / 'cifar10n-independent-audit.json')
    check(audit['pass'] and audit['prediction_rows'] == 60000,
          'Round 29 independent audit must cover all six official-test predictions.')
    check({(r['method'], r['seed']) for r in result['per_seed']} ==
          {(method, seed) for method in ('ce', 'sure', 'sure_apr') for seed in (142, 242)},
          'Round 29 appendix must contain three methods and exactly the two requested seeds.')
    report = (ROOT / 'docs/course/final-report.md').read_text(encoding='utf-8')
    for item in result['main_table']:
        rows = [r for r in result['per_seed'] if r['method'] == item['method']]
        values = []
        for row in rows:
            check(row['samples'] == 10000, 'Round 29 official test denominator differs.')
            accuracy = 100 * row['correct'] / row['samples']
            check_number(accuracy, row['accuracy_pct'], 'Round 29 per-seed accuracy')
            values.append(accuracy)
        check_number(mean(values), item['mean_accuracy_pct'], 'Round 29 mean')
        check_number(stdev(values), item['sample_std_accuracy_pp'], 'Round 29 sample SD')
        check(f"{item['mean_accuracy_pct']:.3f}" in report,
              'Report appendix is missing the verified method mean.')
    differences = [next(r['accuracy_pct'] for r in result['per_seed']
                        if r['method'] == 'sure_apr' and r['seed'] == seed) -
                   next(r['accuracy_pct'] for r in result['per_seed']
                        if r['method'] == 'sure' and r['seed'] == seed) for seed in (142, 242)]
    center = mean(differences)
    half_width = audit['t_critical_df1'] * stdev(differences) / math.sqrt(2)
    for actual, saved in zip((center-half_width, center+half_width), result['paired']['paired_t_95_ci_pp']):
        check_number(actual, saved, 'Round 29 paired t interval')
    script = (ROOT / 'docs/course/presentation.md').read_text(encoding='utf-8')
    spoken = re.findall(r'^> (.+)$', script.split('## Final spoken script')[1].split('## Q&A preparation')[0], re.M)
    check(len(spoken) == 11, 'Current presentation must retain 11 spoken paragraphs.')
    drawing_ns = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
    slide_count = next(item['pages'] for item in manifest['files'] if item['file'] == 'presentation-final.pptx')
    with zipfile.ZipFile(ROOT / 'docs/course/deliverables/presentation-final.pptx') as package:
        slides = [ET.fromstring(package.read(f'ppt/slides/slide{i}.xml')) for i in range(1, slide_count+1)]
        check([i for i, slide in enumerate(slides, 1) if slide.get('show', '1') == '0'] == list(range(12, slide_count+1)),
              'All appendix pages must be hidden, while all 11 main slides remain visible.')
        text = ' '.join(slides[18].itertext())
        for value in ('APPENDIX A8', '84.160', '82.140', '+2.02', '-0.013', '+4.053', 'Crosses zero'):
            check(value in text, f'A8 is missing the verified result or limit: {value}')
        check(len(slides[18].findall('.//a:tbl', drawing_ns)) == 1, 'A8 results must be an editable native table.')
        for index, paragraph in enumerate(spoken, 1):
            relations = ET.fromstring(package.read(f'ppt/slides/_rels/slide{index}.xml.rels'))
            target = next(rel.get('Target') for rel in relations if rel.get('Type', '').endswith('/notesSlide'))
            note = ET.fromstring(package.read(posixpath.normpath(posixpath.join('ppt/slides', target))))
            note_text = ' '.join(t.text or '' for t in note.findall('.//a:t', drawing_ns))
            check(paragraph in note_text, f'Slide {index} notes differ from the current spoken script.')
    for name, count in (('final-report.pdf', 12), ('presentation.pdf', slide_count), ('presentation-final.pptx', slide_count)):
        entry = next(item for item in manifest['files'] if item['file'] == name)
        check(entry['pages'] == count, f'Current appendix page count differs for {name}.')
    return {'models': 6, 'prediction_records_in_saved_audit': 60000,
            'statistics_recomputed': True, 'native_table_and_notes_checked': True}


def verify_cifar10c_overview(manifest):
    evidence_path = ROOT / 'docs/course/data/cifar10c-overview-evidence.json'
    evidence = read_json(evidence_path)
    historical = {domain.rsplit('-', 1)[0] for domain in DOMAINS if domain != 'cifar-clean'}
    blind = read_json(EVIDENCE / 'phase2-blind-summary.json')
    check(set(evidence['historical']) == historical, 'Overview historical corruption set differs.')
    check(set(evidence['confirmatory']) == set(blind['corruptions']), 'Overview confirmatory set differs.')
    check(evidence['severities'] == [1, 3, 5] and evidence['conditions_per_group'] == 12,
          'Overview must show the actual selected severities and condition count.')
    check(evidence['labels_unchanged'] and evidence['samples_per_condition'] == 10000,
          'Overview image-label relationship or denominator differs.')
    for asset in evidence['assets']:
        check(sha256(ROOT/asset['file']) == asset['sha256'] and asset['pixels_exact'],
              f'Overview source image binding differs: {asset["file"]}')
    with zipfile.ZipFile(ROOT/'docs/course/deliverables/presentation-final.pptx') as package:
        ns = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
              'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
        for index, count in ((2, 5), (8, 4), (20, 12)):
            slide = ET.fromstring(package.read(f'ppt/slides/slide{index}.xml'))
            check(len(slide.findall('.//p:pic', ns)) == count, f'Slide {index} dataset images differ.')
        a9 = ' '.join(ET.fromstring(package.read('ppt/slides/slide20.xml')).itertext())
        for term in ('APPENDIX A9', 'Historical / development', 'Confirmatory / after freeze',
                     'Gaussian noise', 'Motion blur', 'Fog', 'JPEG compression', 'Shot noise',
                     'Defocus blur', 'Frost', 'Elastic transform', 'Gaussian 1', 'Gaussian 3', 'Gaussian 5'):
            check(term in a9, f'A9 is missing a dataset condition or explanation: {term}')
        slide2 = ' '.join(ET.fromstring(package.read('ppt/slides/slide2.xml')).itertext())
        check('Labels stay unchanged' in slide2 and '12 conditions' in slide2,
              'Main dataset page must explain unchanged labels and selected groups.')
        for term in ('Research question:', 'Can one model identify unreliable predictions under corruption',
                     'as well as a three-member ensemble, using one forward pass?',
                     'TRAIN: clean CIFAR-10', 'TEST ONLY: CIFAR-10-C',
                     'Clean Val selects checkpoints and calibrates scores'):
            check(term in slide2, f'Slide 2 must state the RQ and training/test boundary: {term}')
        check(slide2.index('Can one model') < slide2.index('TRAIN: clean CIFAR-10'),
              'Slide 2 must introduce the research question before the dataset protocol.')
    return {'source_images_checked': len(evidence['assets']), 'selected_conditions_checked': 24,
            'main_and_appendix_images_checked': True}


def main():
    manifest = read_json(ROOT / 'docs/course/deliverables/manifest.json')
    files = manifest['files']
    check(len({entry['file'] for entry in files}) == len(files),
          'Deliverable manifest contains duplicate filenames.')
    for entry in files:
        path = ROOT / 'docs/course/deliverables' / entry['file']
        check(path.is_file(), f'Missing deliverable: {path}')
        check(path.stat().st_size == entry['bytes'], f'Deliverable size differs: {path}')
        check(sha256(path) == entry['sha256'], f'Deliverable SHA-256 differs: {path}')

    summary = read_json(EVIDENCE / 'phase2-summary.json')
    audit = read_json(EVIDENCE / 'phase2-audit.json')
    timing = read_json(EVIDENCE / 'phase2-timing-summary.json')
    check(set(summary['seeds']) == SEEDS, 'Round 27 seeds differ from the five-seed protocol.')
    check(sha256(EVIDENCE / 'phase2-summary.json') ==
          audit['evaluation_audit']['eval_summary_sha256'], 'Summary differs from the saved audit binding.')
    check(sha256(EVIDENCE / 'phase2-metrics.csv') ==
          audit['evaluation_audit']['eval_metrics_sha256'], 'Metrics differ from the saved audit binding.')
    check(sha256(EVIDENCE / 'phase2-timing-summary.json') ==
          audit['timing_audit']['timing_summary_sha256'], 'Timing summary differs from the saved audit binding.')

    with (EVIDENCE / 'phase2-metrics.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == 455, 'Expected 455 rows for seven methods, five seeds and 13 conditions.')
    expected_keys = {(method, seed, domain) for method in METHODS for seed in SEEDS for domain in DOMAINS}
    actual_keys = {(row['method'], int(row['seed']), row['domain']) for row in rows}
    check(actual_keys == expected_keys, 'Metric rows have missing, duplicate or unexpected protocol entries.')

    metrics = ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc',
               'risk_at_80', 'risk_at_90', 'risk_at_95')
    grouped = defaultdict(list)
    for row in rows:
        method, domain = row['method'], row['domain']
        total_errors = int(row['total_errors'])
        check_number(float(row['accuracy']), 1 - total_errors / 10000,
                     f'{method}/{row["seed"]}/{domain} accuracy')
        group = 'clean' if domain == 'cifar-clean' else 'corrupted_12_macro'
        grouped[(group, method)].append(row)
        if domain == 'gaussian_noise-3':
            grouped[('gaussian_noise_3', method)].append(row)
        for threshold in ('95', '99'):
            errors, predictions = (int(row[f'hc{threshold}_{field}']) for field in ('errors', 'predictions'))
            check(0 <= errors <= total_errors and errors <= predictions <= 10000,
                  f'Invalid high-confidence counts in {method}/{row["seed"]}/{domain}.')

    for (group, method), sample in grouped.items():
        saved_metrics = summary['summary_table'][group][method]
        for metric in metrics:
            check_number(mean(float(row[metric]) for row in sample), saved_metrics[metric],
                         f'{group}/{method}/{metric}')
        counts = summary['high_confidence_totals'][group][method]
        check(counts['events'] == 10000 * len(sample), f'Event denominator differs in {group}/{method}.')
        for threshold in ('95', '99'):
            for field in ('errors', 'predictions'):
                key = f'hc{threshold}_{field}'
                check(sum(int(row[key]) for row in sample) == counts[key],
                      f'High-confidence total differs in {group}/{method}/{key}.')
            check_number(counts[f'hc{threshold}_errors'] / counts[f'hc{threshold}_predictions'],
                         counts[f'hc{threshold}_error_rate'], f'{group}/{method}/hc{threshold}_error_rate')

    check(audit['pass'] is True, 'Saved full-model audit records a failure.')
    check(audit['evaluation_audit']['rows_verified'] == 195,
          'Saved full-model audit row count differs.')
    check(audit['timing_audit']['requests_verified'] == timing['total_requests'] == 196575,
          'Saved timing request counts differ.')

    # Verify confirmatory single-shot blind evaluation evidence & audit bindings
    blind_summary = read_json(EVIDENCE / 'phase2-blind-summary.json')
    blind_audit = read_json(EVIDENCE / 'phase2-blind-audit.json')
    check(set(blind_summary['seeds']) == SEEDS, 'Blind seeds differ from the five-seed protocol.')
    check(sha256(EVIDENCE / 'phase2-blind-summary.json') ==
          blind_audit['eval_summary_sha256'], 'Blind summary differs from the saved blind audit binding.')
    check(sha256(EVIDENCE / 'phase2-blind-metrics.csv') ==
          blind_audit['eval_metrics_sha256'], 'Blind metrics differ from the saved blind audit binding.')
    check(blind_audit['pass'] is True, 'Saved blind audit records a failure.')

    with (EVIDENCE / 'phase2-blind-metrics.csv').open(newline='', encoding='utf-8') as handle:
        blind_rows = list(csv.DictReader(handle))
    blind_methods = {
        'r16_msp', 'r16_ensemble', 'r16_sure', 'r16_sure_sirc_norm',
        'sure_apr_msp', 'sure_apr_sirc_norm',
    }
    blind_domains = {
        f'{c}-{s}'
        for c in ('shot_noise', 'defocus_blur', 'frost', 'elastic_transform')
        for s in (1, 3, 5)
    }
    check(len(blind_rows) == 360, 'Expected 360 blind rows for six methods, five seeds and 12 conditions.')
    check(blind_audit['rows_verified'] == 360, 'Saved blind audit row count differs.')
    check({(r['method'], int(r['seed']), r['domain']) for r in blind_rows}
          == {(m, s, d) for m in blind_methods for s in SEEDS for d in blind_domains},
          'Blind metric rows have missing, duplicate or unexpected protocol entries.')
    blind_grouped = defaultdict(list)
    for row in blind_rows:
        blind_grouped[row['method']].append(row)
    for method, sample in blind_grouped.items():
        saved_m = blind_summary['summary_table']['blind_12_macro'][method]
        for metric in metrics:
            check_number(mean(float(r[metric]) for r in sample), saved_m[metric],
                         f'blind_12_macro/{method}/{metric}')

    # Verify Round 28 post-hoc orthogonal ablation evidence & audit bindings
    r28_evidence = ROOT / 'docs/experiments/round28/evidence'
    r28_summary = read_json(r28_evidence / 'round28-summary.json')
    r28_audit = read_json(r28_evidence / 'round28-audit.json')
    check(set(r28_summary['seeds']) == SEEDS, 'Round 28 seeds differ from the five-seed protocol.')
    check(sha256(r28_evidence / 'round28-summary.json') == r28_audit['eval_summary_sha256'],
          'Round 28 summary differs from the saved audit binding.')
    check(sha256(r28_evidence / 'round28-metrics.csv') == r28_audit['eval_metrics_sha256'],
          'Round 28 metrics differ from the saved audit binding.')
    check(r28_audit['pass'] is True, 'Saved Round 28 audit records a failure.')
    check(r28_audit['rows_verified'] == 750, 'Saved Round 28 audit row count differs.')

    with (r28_evidence / 'round28-metrics.csv').open(newline='', encoding='utf-8') as handle:
        r28_rows = list(csv.DictReader(handle))
    check(len(r28_rows) == 750, 'Expected 750 Round 28 rows for six methods, five seeds and 25 domains.')
    r28_grouped = defaultdict(list)
    for row in r28_rows:
        grp = 'clean' if row['domain'] == 'cifar-clean' else (
            'historical_12_macro' if row['domain_group'] == 'historical' else 'blind_diagnostic_12_macro'
        )
        r28_grouped[(grp, row['method'])].append(row)
    for (grp, method), sample in r28_grouped.items():
        saved_m = r28_summary['summary_table'][grp][method]
        for metric in metrics:
            check_number(mean(float(r[metric]) for r in sample), saved_m[metric],
                         f'round28/{grp}/{method}/{metric}')

    round29 = verify_round29_appendix(manifest)
    overview = verify_cifar10c_overview(manifest)
    print(json.dumps({
        'status': 'passed',
        'deliverable_digests_checked': len(files),
        'saved_metric_rows_checked': len(rows),
        'saved_blind_metric_rows_checked': len(blind_rows),
        'saved_round28_metric_rows_checked': len(r28_rows),
        'methods': len(METHODS),
        'seeds': len(SEEDS),
        'conditions': len(DOMAINS),
        'blind_conditions': len(blind_domains),
        'saved_audit_bindings_checked': True,
        'round29_appendix': round29,
        'cifar10c_overview': overview,
        'model_evaluation_rerun': False,
        'timing_requests_reaggregated': False,
    }, indent=2))


if __name__ == '__main__':
    main()
