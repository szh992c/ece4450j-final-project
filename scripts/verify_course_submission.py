"""Verify current course file digests and saved Round 27 aggregates using Python 3.11."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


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
        'model_evaluation_rerun': False,
        'timing_requests_reaggregated': False,
    }, indent=2))


if __name__ == '__main__':
    main()
