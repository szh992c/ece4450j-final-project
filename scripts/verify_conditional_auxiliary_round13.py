"""Reconcile final report, raw counts, source protection, tests and navigation."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

import numpy as np

from scripts.audit_cross_layer_round10 import independent_acceptance
from scripts.update_experiment_navigation import check_links
from src.asset_paths import AssetResolver
from src.conditional_auxiliary_evidence import ROOT, bounded_run, read, verify_stage, verify_audit
from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import verify_run


RUN = ROOT / 'outputs/experiments/round13/runs/conditional-auxiliary-20261120'
ENGINEERING = ROOT / 'outputs/experiments/round13/history/post-timing-engineering-20261120'
COMMANDS = ROOT / 'outputs/experiments/round13/audits/continuation-verification-20261120'


def verified_navigation(output):
    """Resolve immutable report snapshots in their SHA-bound original directory."""
    raw = output / 'links-physical.json'
    missing = check_links(raw)
    publication = ROOT / 'docs/experiments/publication'
    copies = {item['path']: item for item in read(publication / 'manifest.json')['copies']}
    checked_snapshots, unresolved = [], []
    for item in missing:
        path = ROOT / item['document']
        if path.name != 'results-original.md' or not path.is_relative_to(publication):
            unresolved.append(item)
            continue
        record = copies.get(path.relative_to(publication).as_posix())
        if (not record or file_sha256(path) != record['sha256']
                or file_sha256(ROOT / record['source']) != record['sha256']):
            raise ValueError('Original report snapshot is detached from its source.')
        target = (ROOT / record['source']).parent / unquote(item['target'])
        if not target.exists():
            unresolved.append(item)
        else:
            checked_snapshots.append({**item, 'source_document': record['source'],
                'resolved_source_target': str(target.absolute()), 'snapshot_sha256': record['sha256']})
    physical = read(raw)
    write_json(output / 'links.json', {'status': 'passed' if not unresolved else 'failed',
        'checked_local_links': physical['checked_local_links'],
        'accessible': physical['accessible'] + len(checked_snapshots),
        'immutable_snapshot_links_resolved_from_source': checked_snapshots,
        'missing': unresolved, 'raw_physical_check_retained': raw.name})
    return unresolved


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def verify(output):
    output = Path(output).absolute()
    audit_root = ROOT / 'outputs/experiments/round13/audits'
    if not output.resolve().is_relative_to(audit_root.resolve()):
        raise ValueError('Final delivery verification must use grouped audits.')
    output.mkdir(parents=True, exist_ok=False)
    run = bounded_run(RUN)
    summary = verify_run(run)
    stages = {stage: verify_stage(run, stage) for stage in ('develop','confirm','benchmark')}
    audits = {stage: verify_audit(run, stage) for stage in stages}
    baseline = read(ENGINEERING / 'registry-before.json')
    registry = read(ROOT / 'docs/experiments/runs.json')
    if (registry['runs'][:len(baseline['runs'])] != baseline['runs']
            or registry['relocations'] != baseline['relocations']):
        raise ValueError('Historical registry rows or relocation mappings changed.')
    for row in registry['runs']:
        target = ROOT / row['current_entry']
        if not (ROOT / row['current_path']).exists() or not target.exists():
            if target != output / 'delivery-verification.json':
                raise ValueError('Registered artifact is absent: ' + str(target))
    previous_run = ROOT / read(run / 'config.json')['source_run']
    previous = verify_run(previous_run)
    round12_binding = read(ROOT / 'docs/experiments/round12/report-binding.json')
    if (file_sha256(previous_run / 'summary.json') != round12_binding['run_summary_sha256']
            or file_sha256(previous_run / 'manifest.json') != round12_binding['run_manifest_sha256']):
        raise ValueError('Round12 completed run changed.')
    resolver = AssetResolver()
    source_assets = 0
    for name, checksum in read(run / 'config.json')['input_sha256'].items():
        if Path(name).suffix != '.py':
            resolver.resolve(name,checksum)
            source_assets += 1
    snapshots = read(ENGINEERING / 'sources-before.json')['files']
    for item in snapshots.values():
        if file_sha256(ROOT / item['snapshot']) != item['sha256']:
            raise ValueError('Pre-revision source snapshot changed.')
    migration = read(ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2/migration-plan.json')
    zip_count = 0
    for name, item in migration['protected_files'].items():
        if Path(name).suffix.lower() == '.zip':
            if file_sha256(ROOT / name) != item['sha256']:
                raise ValueError('Protected course ZIP changed.')
            zip_count += 1
    accepted_checks = 0
    for stage in ('develop','confirm'):
        data = arrays(run / stage / 'input.npz')
        predictions = arrays(run / stage / 'predictions.npz')
        points = read(run / stage / 'metrics.json')
        denominator = int(np.ceil(.9 * len(data['ids'])))
        for method, point in points.items():
            integer_error_total = 0
            for view_index, view in enumerate(('clean','augmented')):
                mask = independent_acceptance(data['ids'],predictions[method][view_index]).astype(bool)
                errors = int(np.sum(data['errors'][view_index,mask]))
                integer_error_total += errors
                if (int(mask.sum()) != denominator or point[view]['at_90']['accepted_errors'] != errors
                        or not np.array_equal(mask,predictions[method+'_accepted'][view_index])):
                    raise ValueError('Report integer errors or denominator disagree with saved acceptance.')
                accepted_checks += len(mask)
            if point['M'] != integer_error_total / (2 * denominator):
                raise ValueError('Report M disagrees with exact integer denominator.')
    binding = read(ROOT / 'docs/experiments/round13/report-binding.json')
    if (binding['source_summary_sha256'] != file_sha256(run / 'summary.json')
            or binding['results_sha256'] != file_sha256(ROOT / 'docs/experiments/round13/results.md')):
        raise ValueError('Round13 report is detached from completed results.')
    analysis = ROOT / 'outputs/experiments/round13/analysis/final-20261120'
    for name, checksum in binding['analysis_files_sha256'].items():
        if file_sha256(analysis / name) != checksum:
            raise ValueError('Bound analysis artifact changed.')
    command_records = {}
    for name in ('final-tests','final-dependency-check','confirm-audit-publication-recovery','benchmark','cost-audit','finish','analysis','report'):
        receipt_path = COMMANDS / (name+'-command.json')
        receipt = read(receipt_path)
        log = COMMANDS / (name+'.log')
        if receipt['exit_code'] != 0 or file_sha256(log) != receipt['log_sha256']:
            raise ValueError('Final command verification failed: '+name)
        command_records[name] = {'receipt_sha256':file_sha256(receipt_path), 'log_sha256':receipt['log_sha256']}
    test_log = (COMMANDS / 'final-tests.log').read_text(encoding='utf-8-sig')
    match = re.search(r'^Ran (\d+) tests in ',test_log,re.M)
    if not match or not re.search(r'^OK\s*$',test_log,re.M):
        raise ValueError('Final complete test log lacks a successful test count.')
    if 'No broken requirements found.' not in (COMMANDS / 'final-dependency-check.log').read_text(encoding='utf-8-sig'):
        raise ValueError('Final dependency check did not pass.')
    sources = {path.relative_to(ROOT).as_posix(): file_sha256(path)
               for folder in ('scripts','src','tests') for path in (ROOT/folder).rglob('*.py')
               if '__pycache__' not in path.parts}
    read_sources = read(COMMANDS / 'final-test-sources.json')
    if read_sources['files_sha256'] != sources:
        raise ValueError('Current sources differ from final complete test evidence.')
    write_json(output / 'delivery-verification.json',{'status':'running'})
    if verified_navigation(output):
        raise ValueError('Local report/navigation links are missing.')
    result = {'schema':'round13-delivery-verification-v1','status':'passed',
        'generated_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'source_summary_sha256':file_sha256(run/'summary.json'),
        'quality_pass':stages['confirm']['pass'],'cost_pass':stages['benchmark']['pass'],
        'full_tests_run':int(match.group(1)),'pip_check':'passed','accepted_mask_values_checked':accepted_checks,
        'raw_timing_requests_reconstructed':audits['benchmark']['raw_calls_recomputed'],
        'recorded_timing_decisions_replayed':audits['benchmark']['recorded_predictions_acceptance_calls_replayed'],
        'prior_registry_rows_unchanged':len(baseline['runs']),
        'prior_relocations_unchanged':len(baseline['relocations']),
        'registry_rows_resolved':len(registry['runs']),'course_ZIPs_verified':zip_count,
        'frozen_non_python_sources_verified':source_assets,
        'pre_engineering_snapshots_verified':len(snapshots),
        'round12_manifest_and_summary_unchanged':True,
        'round12_quality_pass':previous['quality_pass'],
        'report_and_analysis_bindings_verified':True,
        'commands':command_records,'final_python_sources_sha256':sources,
        'local_links_accessible':read(output/'links.json')['accessible'],
        'isolated_specification_review':'not_completed_due_service_limits',
        'demo_and_old_course_packages_upgraded':False}
    write_json(output/'delivery-verification.json',result)
    print({'status':'passed','tests':result['full_tests_run'],'cost_pass':result['cost_pass'],
           'registry_rows':result['registry_rows_resolved'],'links':result['local_links_accessible']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    verify(args.output)


if __name__ == '__main__':
    main()
