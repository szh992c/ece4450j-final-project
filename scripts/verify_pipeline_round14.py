"""Verify report values, original evidence bindings, archives and reproduction."""

import argparse
import csv
from pathlib import Path
import re

import numpy as np

from scripts.finalize_pipeline_round14 import movement_map
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round14_execution import (ROOT, execution_sources, finish_stage, start_stage, verify_completed)
from src.round14_reliability import METHODS


DOCS = ROOT / 'docs/experiments/round14'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def verify(sources, training, fitting, evaluation, analysis, benchmark, audits, continuation, output):
    inputs = {'sources': sources, 'training': training, 'fitting': fitting, 'evaluation': evaluation,
              'analysis': analysis, 'benchmark': benchmark}
    config = {'kind': 'round14-delivery-execution-v1', 'source_sha256': execution_sources(),
              'input_summaries': {name: digest(path / 'summary.json') for name, path in inputs.items()},
              'report_binding_sha256': digest(DOCS / 'report-binding.json')}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    trajectory = start_stage(output, config)
    summaries = {name: verify_completed(path) for name, path in inputs.items()}
    required = {'sources': ('sources', 'source_summary_sha256'), 'training': ('training', 'training_summary_sha256'),
                'fit': ('fitting', 'fitting_summary_sha256'), 'evaluation': ('evaluation', 'evaluation_summary_sha256'),
                'statistics': ('analysis', 'analysis_summary_sha256'), 'cost': ('benchmark', 'cost_summary_sha256')}
    audit_rows = {}
    for name, (key, field) in required.items():
        audit = verify_completed(audits / name)
        if audit.get('pass') is not True or audit[field] != digest(inputs[key] / 'summary.json'):
            raise ValueError('Final report requires each independently bound passing audit: ' + name)
        audit_rows[name] = digest(audits / name / 'summary.json')
    if (summaries['training']['complete_members'] != 15 or summaries['training']['total_epochs'] != 3000
            or summaries['evaluation']['complete_groups'] != 5 or len(summaries['evaluation']['domains']) != 15
            or summaries['analysis']['bootstrap_draws'] != 10000 or summaries['benchmark']['blocks'] != 100):
        raise ValueError('The complete registered experiment scope changed.')
    binding = read_json(DOCS / 'report-binding.json')
    for name, path in inputs.items():
        expected = {'path': path.relative_to(ROOT).as_posix(), 'summary_sha256': digest(path / 'summary.json'),
                    'manifest_sha256': digest(path / 'manifest.json')}
        if binding['inputs'][name] != expected:
            raise ValueError('Public report input differs from its completed source.')
    for name, item in binding['copies'].items():
        source, copy = ROOT / item['source'], DOCS / name
        if digest(source) != item['sha256'] or digest(copy) != item['sha256'] or copy.stat().st_size != item['bytes']:
            raise ValueError('Public evidence copy does not match the verified original bytes.')
    for name, expected in binding['figures'].items():
        if digest(DOCS / name) != expected:
            raise ValueError('A report figure changed after its report binding.')
    if (digest(DOCS / 'results.md') != binding['results_sha256']
            or digest(DOCS / 'review.md') != binding['review_sha256']
            or binding['average_gain_pass'] != summaries['analysis']['average_gain_pass']
            or binding['primary_cost_pass'] != summaries['benchmark']['primary_cost_pass']):
        raise ValueError('The final report/verdict is detached from its bindings.')
    # Independently reconstruct every public mean/SD from completed group metrics.
    quality = read_csv(DOCS / 'evidence/all-quality.csv')
    expected_quality = {(domain, method, view) for domain, entries in summaries['evaluation']['domains'].items()
                        for method in METHODS for view in ('clean', 'augmented')
                        if not (entries[0]['official_corruption_single_view'] and view == 'augmented')}
    if len(quality) != len(expected_quality) or {(r['domain'], r['method'], r['view']) for r in quality} != expected_quality:
        raise ValueError('Public quality table omits or duplicates a declared domain/method/view.')
    quality_fields = 0
    for row in quality:
        points = summaries['evaluation']['domains'][row['domain']]
        method, view = row['method'], row['view']
        values = [point['metrics'][method][view] for point in points]
        expected = {'risk90_percent_mean': 100 * np.mean([p['risk_at_90'] for p in values]),
                    'risk90_percent_sd': 100 * np.std([p['risk_at_90'] for p in values], ddof=1),
                    'AURC_mean': np.mean([p['aurc'] for p in values]),
                    'accuracy_percent_mean': 100 * np.mean([p['accuracy'] for p in values]),
                    'error_ECE15_percent_mean': 100 * np.mean([p['error_calibration']['ece15'] for p in values]),
                    'error_brier_mean': np.mean([p['error_calibration']['brier'] for p in values]),
                    'error_NLL_mean': np.mean([p['error_calibration']['nll'] for p in values])}
        for field, value in expected.items():
            np.testing.assert_allclose(float(row[field]), value, rtol=0, atol=1e-12)
            quality_fields += 1
        if int(row['samples_per_seed']) != points[0]['samples']:
            raise ValueError('Public quality denominator differs from the evaluation.')
    classification = read_csv(DOCS / 'evidence/classification-calibration.csv')
    expected_classes = {(domain, family, view) for domain, entries in summaries['evaluation']['domains'].items()
                        for family in ('main', 'Deep Ensemble') for view in ('clean', 'augmented')
                        if not (entries[0]['official_corruption_single_view'] and view == 'augmented')}
    if (len(classification) != len(expected_classes)
            or {(r['domain'], r['classifier'], r['view']) for r in classification} != expected_classes):
        raise ValueError('Public classification calibration table is incomplete or duplicated.')
    class_fields = 0
    for row in classification:
        points = [point['classification'][row['classifier']][row['view']]
                  for point in summaries['evaluation']['domains'][row['domain']]]
        expected = {'accuracy_percent_mean': 100 * np.mean([p['accuracy'] for p in points]),
                    'accuracy_percent_sd': 100 * np.std([p['accuracy'] for p in points], ddof=1),
                    'class_ECE15_percent_mean': 100 * np.mean([p['ece15'] for p in points]),
                    'class_NLL_mean': np.mean([p['nll'] for p in points]),
                    'class_multiclass_brier_mean': np.mean([p['multiclass_brier'] for p in points])}
        for name, value in expected.items():
            np.testing.assert_allclose(float(row[name]), value, rtol=0, atol=1e-12)
            class_fields += 1
        if int(row['output_classes']) != 10:
            raise ValueError('Classification probabilities must retain all ten outputs.')
    cost_rows = read_csv(DOCS / 'evidence/cost-summary.csv')
    expected_cost = {(domain, method, batch) for domain in ('cinic-valid', 'stl')
                     for method in METHODS if method != 'Entropy' for batch in ('1', '128')}
    if len(cost_rows) != len(expected_cost) or {(r['domain'], r['method'], r['batch']) for r in cost_rows} != expected_cost:
        raise ValueError('Public timing table is incomplete or duplicated.')
    for row in cost_rows:
        point = summaries['benchmark']['domains'][row['domain']]['aggregate'][row['method']][row['batch']]
        for key, value in point.items():
            np.testing.assert_allclose(float(row[key]), value, rtol=1e-12, atol=1e-12)
    report = (DOCS / 'results.md').read_text(encoding='utf-8')
    for domain, name in [('cinic-valid', 'CINIC 历史确认'), ('stl', 'STL-10 九类')]:
        for comparison, item in summaries['analysis']['domains'][domain]['comparisons'].items():
            p = item['M']
            expected = f'| {name}／{comparison} | {100*p["mean"]:+.4f} | {100*p["sd"]:.4f} |'
            if expected not in report:
                raise ValueError('Rendered report mean or standard deviation differs from its source.')
            for interval_name in ('t95', 'hierarchical95'):
                ci = p[interval_name]
                if f'[{100*ci[0]:+.4f}, {100*ci[1]:+.4f}]' not in report:
                    raise ValueError('Rendered report interval differs from its independent statistics.')
    # Final full tests/dependencies are rerun by the continuation immediately
    # before fitting; command receipts bind the exact final executable sources.
    commands = continuation / 'commands'
    verified_commands = {}
    for name in ('final-tests', 'final-dependencies', 'final-source-snapshot'):
        receipts = sorted(commands.glob(name + '-attempt-*.json'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
        if not receipts:
            raise ValueError('Final reproducibility evidence is missing: ' + name)
        receipt = read_json(receipts[-1])
        log = receipts[-1].with_suffix('.log')
        if receipt['exit_code'] != 0 or digest(log) != receipt['log_sha256']:
            raise ValueError('Final reproducibility command did not pass: ' + name)
        verified_commands[name] = {'receipt_sha256': digest(receipts[-1]), 'log_sha256': digest(log)}
    test_paths = sorted(commands.glob('final-tests-attempt-*.log'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
    test_log = test_paths[-1].read_text(encoding='utf-8')
    match = re.search(r'^Ran (\d+) tests in ', test_log, re.M)
    if match is None or not re.search(r'^OK\s*$', test_log, re.M):
        raise ValueError('Final full test evidence lacks a successful test count.')
    dependency_log = sorted(commands.glob('final-dependencies-attempt-*.log'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))[-1]
    if 'No broken requirements found.' not in dependency_log.read_text(encoding='utf-8'):
        raise ValueError('The final dependency check does not report a consistent environment.')
    snapshot_log = sorted(commands.glob('final-source-snapshot-attempt-*.log'), key=lambda p: int(p.stem.rsplit('-', 1)[1]))[-1]
    if json_load(snapshot_log) != execution_sources():
        raise ValueError('Final tested source snapshot differs from the current execution sources.')
    finalization = ROOT / 'outputs/experiments/round14/audits' / ('finalization-' + continuation.name.removeprefix('continuation-'))
    archived = verify_completed(finalization)
    before = read_json(finalization / 'registry-before.json')
    registry = read_json(ROOT / 'docs/experiments/runs.json')
    if registry['runs'][:len(before['runs'])] != before['runs'] or registry['relocations'] != before['relocations']:
        raise ValueError('Original run registry or recovery mappings changed.')
    for row in registry['runs']:
        if not (ROOT / row['current_path']).exists() or not (ROOT / row['current_entry']).exists():
            raise ValueError('A registered current artifact is missing: ' + row['name'])
    if archived['movement_receipts'] != movement_map() or read_json(DOCS / 'recovery-map.json')['mappings'] != movement_map():
        raise ValueError('Final archive mappings differ from independently rehashed moved files.')
    from scripts.verify_conditional_auxiliary_round13 import verified_navigation
    if verified_navigation(output):
        raise ValueError('Project navigation contains unresolved links after round14 registration.')
    project_links = read_json(output / 'links.json')['accessible']
    links, missing = 0, []
    for path in DOCS.rglob('*.md'):
        for target in re.findall(r'!?\[[^\]\n]*\]\(([^\n)]*)\)', path.read_text(encoding='utf-8')):
            if target.startswith(('http:', 'https:', '#')):
                continue
            target = target.strip('<>').split('#', 1)[0]
            if not (path.parent / target).resolve().exists():
                missing.append({'document': path.relative_to(ROOT).as_posix(), 'target': target})
            links += 1
    write_json(output / 'round14-links.json', {'checked': links, 'missing': missing})
    if missing:
        raise ValueError('A round14 report/archive/reproduction link is missing.')
    result = {'kind': 'round14-independent-delivery-verification-v1', 'pass': True,
              'complete_training_members': 15, 'audits': audit_rows, 'full_tests': int(match.group(1)),
              'pip_check': 'passed', 'command_bindings': verified_commands, 'report_copies_verified': len(binding['copies']),
              'quality_mean_fields_recomputed': quality_fields, 'class_calibration_fields_recomputed': class_fields,
              'cost_rows_verified': len(cost_rows), 'links_verified': links,
              'project_links_verified': project_links,
              'prior_registry_rows_preserved': len(before['runs']), 'prior_relocations_preserved': len(before['relocations']),
              'movement_receipts_verified': len(archived['movement_receipts']), 'deleted_files': 0,
              'report_binding_sha256': digest(DOCS / 'report-binding.json')}
    finish_stage(output, result, trajectory)
    print({'delivery': 'passed', 'tests': result['full_tests'], 'links': links}, flush=True)
    return result


def json_load(path):
    import json
    return json.loads(path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    import json
    import sys
    if sys.argv[1:] == ['--snapshot-only']:
        print(json.dumps(execution_sources(), ensure_ascii=False, sort_keys=True))
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis', 'benchmark', 'audits', 'continuation', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    verify(*[getattr(args, name).resolve() for name in ('sources', 'training', 'fitting', 'evaluation', 'analysis',
                                                     'benchmark', 'audits', 'continuation', 'output')])
