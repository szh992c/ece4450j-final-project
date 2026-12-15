"""Verify current course file digests and saved Round 27 aggregates using Python 3.11."""

import argparse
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
from pypdf import PdfReader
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


def verify_round29_statistics():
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


def verify_apr_mechanism():
    payload = read_json(EVIDENCE / 'apr-mechanism-diagnostic.json')
    check(payload['kind'] == 'round27-apr-mechanism-diagnostic-v1',
          'Unexpected APR mechanism diagnostic schema.')
    check(set(payload['seeds']) == SEEDS and payload['samples'] == 3901,
          'APR mechanism diagnostic seed or sample scope differs.')
    check(payload['checkpoint_sha256'] and len(payload['checkpoint_sha256']) == 10,
          'APR mechanism diagnostic must bind ten frozen checkpoints.')
    rows = payload['rows']
    views = ('clean', 'amp_swap', 'amp_mix_0.5', 'phase_swap')
    metrics = ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins',
               'nll', 'mean_msp', 'agreement_with_clean')
    check(len(rows) == len(SEEDS) * 2 * len(views),
          'APR mechanism diagnostic row count differs.')
    by_key = {(row['seed'], row['method'], row['view']): row for row in rows}
    check(set(by_key) == {
        (seed, method, view)
        for seed in SEEDS for method in ('sure', 'sure_apr') for view in views
    }, 'APR mechanism diagnostic has missing or duplicate rows.')
    with (EVIDENCE / 'apr-mechanism-diagnostic.csv').open(newline='', encoding='utf-8') as handle:
        csv_rows = list(csv.DictReader(handle))
    check(len(csv_rows) == len(rows), 'APR mechanism CSV row count differs.')
    for csv_row in csv_rows:
        saved = by_key[(int(csv_row['seed']), csv_row['method'], csv_row['view'])]
        for metric in metrics:
            check_number(float(csv_row[metric]), float(saved[metric]),
                         f'APR mechanism CSV {metric}')

    summary = payload['summary']
    seed_order = sorted(SEEDS)
    for method in ('sure', 'sure_apr'):
        for view in views:
            sample = [by_key[(seed, method, view)] for seed in seed_order]
            for metric in metrics:
                check_number(mean(float(row[metric]) for row in sample),
                             summary['by_method_view'][method][view][metric],
                             f'APR mechanism {method}/{view}/{metric}')
    for view in ('amp_swap', 'amp_mix_0.5', 'phase_swap'):
        gaps = {
            method: [
                by_key[(seed, method, 'clean')]['accuracy'] -
                by_key[(seed, method, view)]['accuracy']
                for seed in seed_order
            ]
            for method in ('sure', 'sure_apr')
        }
        paired = [left - right for left, right in zip(gaps['sure_apr'], gaps['sure'])]
        saved = summary['paired_gaps'][view]
        check_number(mean(gaps['sure']), saved['sure_accuracy_gap_mean'],
                     f'APR mechanism {view} SURE gap')
        check_number(mean(gaps['sure_apr']), saved['sure_apr_accuracy_gap_mean'],
                     f'APR mechanism {view} SURE+APR gap')
        check_number(mean(paired), saved['paired_difference_mean'],
                     f'APR mechanism {view} paired difference')
        check(len(paired) == 5 and all(
            math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
            for a, b in zip(paired, saved['paired_difference_apr_minus_sure'])),
            f'APR mechanism {view} paired differences differ.')
        consistent = sum(value > 0 for value in paired) if view == 'phase_swap' else sum(
            value < 0 for value in paired)
        check(consistent == saved['seeds_consistent_with_mechanism'],
              f'APR mechanism {view} consistency count differs.')
    report = (ROOT / 'docs/course/final-report.md').read_text(encoding='utf-8')
    for value in ('40.88%', '63.16%', '87.87%', '91.80%', '21.73%', '14.29%'):
        check(value in report, f'Report is missing APR mechanism diagnostic value {value}.')
    return True


def verify_alpha_distribution():
    audit = read_json(EVIDENCE / 'apr-alpha-distribution-audit.json')
    check(audit['pass'] is True and audit['official_test_accessed'] is False,
          'Alpha-distribution audit does not record a passed validation-only run.')
    check(audit['total_epochs'] == 120 and audit['total_new_epochs'] == 80,
          'Alpha-distribution epoch audit differs.')
    publications = {
        'metrics.csv': 'apr-alpha-distribution-metrics.csv',
        'contrasts.csv': 'apr-alpha-distribution-contrasts.csv',
        'validation-curves.png': 'apr-alpha-distribution-validation-curves.png',
        'results.md': 'apr-alpha-distribution-run-results.md',
    }
    check(set(audit['files_sha256']) == set(publications),
          'Alpha-distribution audit file set differs.')
    for original, published in publications.items():
        path = EVIDENCE / published
        check(path.is_file(), f'Missing published alpha-distribution file: {path.name}')
        check(sha256(path) == audit['files_sha256'][original],
              f'Published alpha-distribution file differs from audit: {path.name}')
    with (EVIDENCE / 'apr-alpha-distribution-metrics.csv').open(
            newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == 3 and {row['distribution'] for row in rows} == {
        'uniform', 'truncated_normal', 'beta_u_shaped',
    }, 'Alpha-distribution metrics must contain three distributions.')
    by_name = {row['distribution']: row for row in rows}
    for row in rows:
        for view in ('clean', 'gaussian'):
            check(int(row[f'{view}_samples']) == 3901,
                  'Alpha-distribution validation denominator differs.')
            check(int(row[f'{view}_accepted_at_90']) == 3511,
                  'Alpha-distribution accepted count differs.')
            check_number(
                1.0 - int(row[f'{view}_total_errors']) / int(row[f'{view}_samples']),
                float(row[f'{view}_accuracy']), f'{row["distribution"]}/{view}/accuracy')
            check_number(
                int(row[f'{view}_accepted_errors_at_90']) / int(row[f'{view}_accepted_at_90']),
                float(row[f'{view}_risk_at_90']), f'{row["distribution"]}/{view}/risk@90')
    with (EVIDENCE / 'apr-alpha-distribution-contrasts.csv').open(
            newline='', encoding='utf-8') as handle:
        contrasts = list(csv.DictReader(handle))
    check({row['distribution'] for row in contrasts} == {'truncated_normal', 'beta_u_shaped'},
          'Alpha-distribution contrasts must compare two new distributions with Uniform.')
    for contrast in contrasts:
        candidate = by_name[contrast['distribution']]
        reference = by_name['uniform']
        for view in ('clean', 'gaussian'):
            for key in ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins', 'aurc'):
                expected = float(candidate[f'{view}_{key}']) - float(reference[f'{view}_{key}'])
                check_number(float(contrast[f'{view}_{key}_delta']), expected,
                             f'Alpha contrast {contrast["distribution"]}/{view}/{key}')
        expected_sensitive = (
            float(contrast['clean_accuracy_delta']) *
            float(contrast['last10_mean_accuracy_delta']) < 0)
        check((contrast['clean_selection_sensitive'] == 'True') == expected_sensitive,
              'Alpha contrast selection sensitivity differs.')

    report = (ROOT / 'docs/course/final-report.md').read_text(encoding='utf-8')
    labels = {
        'uniform': 'Uniform(0, 1)',
        'truncated_normal': 'Truncated normal',
        'beta_u_shaped': 'Beta(0.5, 0.5)',
    }
    lines = report.splitlines()
    for name, label in labels.items():
        row = by_name[name]
        errors = int(row['gaussian_accepted_errors_at_90'])
        expected = (
            f"| {label} | {float(row['alpha_variance_theory']):.4f} | "
            f"{row['selected_epoch']} | {float(row['clean_accuracy']):.3%} | "
            f"{errors:,} | {errors / 3511:.2%} |")
        check(expected in lines, f'Report Table 14 differs for {name}.')
    return True


PPTX_NS = {
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
}
DECK_PATH = ROOT / 'docs/course/deliverables/presentation-final.pptx'
DECK_PAGES = 19


def xml_text(node):
    return ' '.join(' '.join(node.itertext()).split())


def native_table(package, page):
    slide = ET.fromstring(package.read(f'ppt/slides/slide{page}.xml'))
    tables = slide.findall('.//a:tbl', PPTX_NS)
    check(len(tables) == 1, f'Slide {page} must contain exactly one native table.')
    return [[' '.join(''.join(t.text or '' for t in cell.findall('.//a:t', PPTX_NS)).split())
             for cell in row.findall('a:tc', PPTX_NS)]
            for row in tables[0].findall('a:tr', PPTX_NS)]


def native_chart(package, page):
    relations = ET.fromstring(package.read(f'ppt/slides/_rels/slide{page}.xml.rels'))
    targets = [rel.get('Target') for rel in relations if rel.get('Type', '').endswith('/chart')]
    check(len(targets) == 1, f'Slide {page} must contain exactly one native chart.')
    chart_path = posixpath.normpath(posixpath.join('ppt/slides', targets[0]))
    chart = ET.fromstring(package.read(chart_path))
    series = []
    for element in chart.findall('.//c:ser', PPTX_NS):
        name = next((v.text for v in element.findall('.//c:tx//c:v', PPTX_NS)), None)
        categories = [v.text for v in element.findall('.//c:cat//c:v', PPTX_NS)]
        values = [float(v.text) for v in element.findall('.//c:val//c:v', PPTX_NS)]
        series.append((name, categories, values))
    return series


def formatted_metrics(saved):
    return [f"{saved['accuracy']:.3%}", f"{saved['error_auroc']:.5f}",
            f"{saved['ece_15_bins']:.3%}", f"{saved['aurc']:.5f}",
            f"{saved['risk_at_90']:.3%}"]


def verify_group2_deck(manifest, summary, blind_summary, timing):
    pptx_entry = next(item for item in manifest['files'] if item['file'] == 'presentation-final.pptx')
    pdf_entry = next(item for item in manifest['files'] if item['file'] == 'presentation.pdf')
    check(pptx_entry['pages'] == pdf_entry['pages'] == DECK_PAGES,
          'Group 2 deliverables must have 19 pages.')
    check(pptx_entry['main_slides'] == 12 and pptx_entry['appendix_slides'] == 7
          and pptx_entry['hidden_slides'] == [], 'Group 2 page structure differs from the supplied deck.')
    check(len(PdfReader(ROOT / 'docs/course/deliverables/presentation.pdf').pages) == DECK_PAGES,
          'Exported PDF page count differs from the PPTX.')
    receipt = read_json(ROOT / manifest['presentation_verification']['path'])
    check(receipt['status'] == 'passed' and receipt['pages'] == DECK_PAGES
          and receipt['source_sha256'] == pptx_entry['sha256']
          and receipt['pdf_sha256'] == pdf_entry['sha256'],
          'Native PowerPoint render receipt does not bind the current deliverables.')

    with zipfile.ZipFile(DECK_PATH) as package:
        slides = [ET.fromstring(package.read(f'ppt/slides/slide{i}.xml')) for i in range(1, DECK_PAGES+1)]
        check([slide.get('show', '1') for slide in slides] == ['1']*DECK_PAGES,
              'No Group 2 deck page may be hidden.')
        slide2 = xml_text(slides[1])
        for term in ('Training on CIFAR-10', '38,992 clean training images',
                     '3,901 clean validation images', '12 development and 12 new conditions',
                     'Risk@90 is the error rate among the 9,000 most confident predictions'):
            check(term in slide2, f'Slide 2 is missing the protocol: {term}')
        slide19 = xml_text(slides[18])
        check('APPENDIX A7' in slide19 and
              'Remove groups touching old external sources or crossing classes' in slide19,
              'A7 is missing the corrected exclusion rule.')

        expected_a1 = [
            ['Method', 'Accuracy', 'Error AUROC', 'ECE15', 'AURC', 'Risk@90'],
            ['Standard ResNet-18', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['r16_msp'])],
            ['Three-model ensemble', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['r16_ensemble'])],
            ['SURE', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['r16_sure'])],
            ['SURE + SIRC-Norm', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['r16_sure_sirc_norm'])],
            ['SURE + APR (MSP)', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['sure_apr_msp'])],
            ['SURE + APR + SIRC-Norm', *formatted_metrics(blind_summary['summary_table']['blind_12_macro']['sure_apr_sirc_norm'])],
        ]
        check(native_table(package, 13) == expected_a1, 'A1 differs from saved blind metrics.')

        expected_a2 = [['Corruption', 'Level 1', 'Level 3', 'Level 5']]
        for name, corruption in [('Shot noise', 'shot_noise'), ('Defocus blur', 'defocus_blur'),
                                 ('Frost', 'frost'), ('Elastic transform', 'elastic_transform')]:
            cells = [name]
            for severity in (1, 3, 5):
                key = f'{corruption}-{severity}'
                values = blind_summary['per_corruption'][key]
                cells.append(f"{values['r16_sure']['risk_at_90'] * 100:.2f} / "
                             f"{values['sure_apr_msp']['risk_at_90'] * 100:.2f}")
            expected_a2.append(cells)
        check(native_table(package, 14) == expected_a2, 'A2 differs from per-corruption blind metrics.')

        timing_rows = {
            'Standard ResNet-18': 'r16_msp', 'Three-model ensemble': 'r16_ensemble',
            'SURE': 'r16_sure', 'SURE + APR (MSP)': 'sure_apr_msp',
            'SURE + APR + SIRC-Norm': 'sure_apr_sirc_norm',
        }
        expected_a3 = [['Method', 'Passes', 'Mean (ms)', 'P95 (ms)', 'Images/s', 'Peak (MiB)']]
        for name, method in timing_rows.items():
            saved = timing['method_means'][method]
            passes = '3' if method == 'r16_ensemble' else '1'
            expected_a3.append([name, passes, f"{saved['batch1_mean_ms']:.3f}",
                                f"{saved['batch1_p95_ms']:.3f}",
                                f"{saved['batch128_throughput_images_per_second']:,.1f}",
                                f"{saved['peak_cuda_allocated_mib']:.1f}"])
        check(native_table(package, 15) == expected_a3, 'A3 differs from saved timing metrics.')

        def interval(values):
            def number(value):
                value *= 100
                if abs(value) < 1:
                    return f'{value:+.3f}'.replace('-', '−').replace('+', '+')
                return f'{value:+.2f}'.replace('-', '−')
            return '[' + ', '.join(number(value) for value in values) + ']'

        development = summary['bootstrap_12_corrupted']
        blind = blind_summary['paired_bootstrap_blind_12']
        expected_a4 = [
            ['Conditions', 'Candidate minus reference', 'Risk@90 (pp)', '95% interval (pp)'],
            ['Development', 'SURE + APR (MSP) minus SURE', '−3.69',
             interval(development['sure_apr_msp_minus_r16_sure']['risk90_ci95'])],
            ['New', 'SURE + APR (MSP) minus SURE', '−2.21',
             interval(blind['sure_apr_msp_minus_r16_sure']['risk90_ci95'])],
            ['Development', 'SURE + APR + SIRC-Norm minus SURE + APR (MSP)', '−0.015',
             interval(development['sure_apr_sirc_norm_minus_sure_apr_msp']['risk90_ci95'])],
            ['New', 'SURE + APR + SIRC-Norm minus SURE + APR (MSP)', '−0.022',
             interval(blind['sure_apr_sirc_norm_minus_sure_apr_msp']['risk90_ci95'])],
        ]
        check(native_table(package, 16) == expected_a4, 'A4 differs from paired bootstrap evidence.')

        split = read_json(ROOT / 'outputs/experiments/round14/runs/sources-20261121/summary.json')
        counts = split['split_counts']
        expected_a7 = [
            ['Training pool', 'Images', 'Role in the main experiment'],
            ['Clean training', f"{counts['train']:,}", 'Train both models and generate auxiliary examples.'],
            ['Clean validation', f"{counts['validation']:,}",
             'Select the earliest checkpoint with the best accuracy.'],
            ['Reserved partitions', f"{counts['fit'] + counts['holdout']:,}",
             f"Set aside {counts['fit']:,} fit and {counts['holdout']:,} holdout images."],
            ['Excluded images', f"{split['training_excluded']:,}",
             'Remove groups touching old external sources or crossing classes.'],
        ]
        check(native_table(package, 19) == expected_a7, 'A7 differs from the saved split summary.')

        historical_risk = {
            'Clean': lambda method: summary['summary_table']['clean'][method]['risk_at_90'],
            'Level 1': lambda method: summary['per_corruption']['gaussian_noise-1'][method]['risk_at_90'],
            'Level 3': lambda method: summary['per_corruption']['gaussian_noise-3'][method]['risk_at_90'],
            'Level 5': lambda method: summary['per_corruption']['gaussian_noise-5'][method]['risk_at_90'],
        }
        actual = native_chart(package, 3)
        expected = [
            ('Standard ResNet-18', ['Clean', 'Level 1', 'Level 3', 'Level 5'],
             [historical_risk[cat]('r16_msp') for cat in ['Clean', 'Level 1', 'Level 3', 'Level 5']]),
            ('SURE (ResNet-18)', ['Clean', 'Level 1', 'Level 3', 'Level 5'],
             [historical_risk[cat]('r16_sure') for cat in ['Clean', 'Level 1', 'Level 3', 'Level 5']]),
        ]
        check(len(actual) == len(expected), 'Slide 3 chart series count differs.')
        for (a_name, a_cats, a_values), (e_name, e_cats, e_values) in zip(actual, expected):
            check(a_name == e_name and a_cats == e_cats
                  and all(math.isclose(x, y, rel_tol=0, abs_tol=1e-12) for x, y in zip(a_values, e_values)),
                  'Slide 3 chart values differ from saved historical metrics.')

        expected_map = {
            'Standard ResNet-18': 'r16_msp', 'SURE': 'r16_sure', 'SURE + APR': 'sure_apr_msp',
        }
        actual = native_chart(package, 8)
        check(len(actual) == 3, 'Slide 8 chart series count differs.')
        for name, categories, values in actual:
            method = expected_map[name]
            expected_values = [summary['summary_table']['corrupted_12_macro'][method]['risk_at_90'],
                               blind_summary['summary_table']['blind_12_macro'][method]['risk_at_90']]
            check(categories == ['Development', 'New conditions']
                  and all(round(x, 5) == round(y, 5) for x, y in zip(values, expected_values)),
                  'Slide 8 chart values differ from saved main metrics.')

        with (EVIDENCE / 'apr-ablation-metrics.csv').open(newline='', encoding='utf-8') as handle:
            pilot = {(float(row['aux_weight']), float(row['apr_fraction'])): float(row['gaussian_risk_at_90'])
                     for row in csv.DictReader(handle)}
        actual = native_chart(package, 10)
        check(len(actual) == 2, 'Slide 10 chart series count differs.')
        categories = ['0% APR', '50% APR', '100% APR']
        expected_weights = (0.5, 1.0)
        for (name, actual_categories, values), weight in zip(actual, expected_weights):
            fractions = (0.0, 0.5, 1.0)
            expected_values = [pilot[(weight, fraction)] for fraction in fractions]
            check(name == f'Aux weight = {weight:.1f}' and actual_categories == categories
                  and all(round(x, 5) == round(y, 5) for x, y in zip(values, expected_values)),
                  'Slide 10 chart values differ from the APR pilot evidence.')

    return {'pages': DECK_PAGES, 'native_tables_checked': [13, 14, 15, 16, 19],
            'native_charts_checked': [3, 8, 10], 'blind_methods_checked': 6,
            'split_counts_recomputed': True}


def verify_report_tables(grouped, blind_grouped):
    report = (ROOT / 'docs/course/final-report.md').read_text(encoding='utf-8')
    methods = {'r16_msp': 'Standard ResNet-18', 'r16_ensemble': 'Ensemble (3 passes)',
               'r16_sure': 'SURE', 'sure_apr_msp': 'SURE + APR'}
    for number, group in [(6, 'clean'), (7, 'corrupted_12_macro'), (8, 'blind')]:
        table = report.split(f'Table {number}. ', 1)[1].split('\n\n')[1]
        for method, name in methods.items():
            sample = blind_grouped[method] if group == 'blind' else grouped[group, method]
            acc, auroc, ece, aurc, risk = (
                mean(float(row[key]) for row in sample)
                for key in ('accuracy', 'error_auroc', 'ece_15_bins', 'aurc', 'risk_at_90'))
            expected = f'| {name} | {acc:.3%} | {auroc:.5f} | {ece:.3%} | {aurc:.5f} | {risk:.3%} |'
            check(expected in table.splitlines(), f'Report table {number} differs for {name}.')

    with (EVIDENCE / 'apr-ablation-metrics.csv').open(newline='', encoding='utf-8') as handle:
        pilot = list(csv.DictReader(handle))
    check(len(pilot) == 6 and {(float(r['apr_fraction']), float(r['aux_weight'])) for r in pilot}
          == {(f, w) for f in (0, .5, 1) for w in (.5, 1)}, 'Incomplete APR ablation grid.')
    for row in pilot:
        errors = int(row['gaussian_accepted_errors_at_90'])
        check(int(row['gaussian_accepted_at_90']) == 3511, 'Incorrect pilot coverage.')
        check_number(errors / 3511, float(row['gaussian_risk_at_90']), 'Gaussian validation risk')
        expected = (f"| {float(row['apr_fraction']):.0%} | {row['aux_weight']} | {row['selected_epoch']} | "
                    f"{float(row['clean_accuracy']):.2%} | {errors:,} | {errors / 3511:.2%} |")
        check(expected in report.splitlines(), f"Report table 13 differs for cell {row['cell']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true',
                        help='Check report files, saved evidence and tables independently of the slides.')
    args = parser.parse_args()
    manifest = read_json(ROOT / 'docs/course/deliverables/manifest.json')
    files = manifest['files']
    if args.report_only:
        required = {'final-report.pdf', 'individual-contributions.pdf', 'ai-use-statement.pdf'}
        files = [entry for entry in files if entry['file'] in required]
        check({entry['file'] for entry in files} == required, 'Missing report deliverable in manifest.')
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

    verify_report_tables(grouped, blind_grouped)
    verify_apr_mechanism()
    verify_alpha_distribution()
    if args.report_only:
        verify_round29_statistics()
        print(json.dumps({'status': 'passed', 'scope': 'report-only', 'digests': len(files),
                          'clean_and_development_rows': len(rows), 'new_rows': len(blind_rows),
                          'tables_checked': [6, 7, 8, 13, 14], 'round29_statistics': True,
                          'apr_mechanism_diagnostic': True, 'alpha_distribution_ablation': True,
                          'model_evaluation_rerun': False}, indent=2))
        return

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

    deck = verify_group2_deck(manifest, summary, blind_summary, timing)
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
        'group2_deck': deck,
        'model_evaluation_rerun': False,
        'timing_requests_reaggregated': False,
    }, indent=2))


if __name__ == '__main__':
    main()
