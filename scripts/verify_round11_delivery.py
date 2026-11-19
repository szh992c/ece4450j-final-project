"""Final source/record/case/link receipts, preserving original failures and bytes."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image

from scripts.organize_experiments import read, sha, write, verify_final
from scripts.update_experiment_navigation import check_links
from src.experiment_utils import verify_run


ROOT = Path(__file__).absolute().parents[1]
RUN = ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119'
VERIFY = ROOT / 'outputs/experiments/shared/audits/round11-verification-20261119'
MIGRATION = ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2'


def source_versions(output):
    output.mkdir(parents=True, exist_ok=False)
    plan = read(MIGRATION / 'migration-plan.json')
    frozen = read(RUN / 'config.json')['input_sha256']
    originals = {name: row['sha256'] for name, row in plan['snapshots'].items()}
    current = {}
    paths = [ROOT / 'requirements.txt']
    paths.extend(p for directory in ('src', 'scripts', 'tests') for p in (ROOT / directory).rglob('*')
                 if p.is_file() and p.suffix in ('.py', '.mjs', '.ps1', '.md'))
    for source in sorted(set(paths)):
        logical = source.relative_to(ROOT).as_posix()
        checksum = sha(source)
        snapshot = output / 'snapshots' / logical
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot)
        if sha(snapshot) != checksum:
            raise ValueError('Final implementation source snapshot changed during copying.')
        current[logical] = {'sha256': checksum, 'snapshot': snapshot.relative_to(ROOT).as_posix(),
                            'pre_migration_sha256': originals.get(logical),
                            'round11_executed_sha256': frozen.get(str(source)),
                            'changed_after_round11_execution': str(source) in frozen and frozen[str(source)] != checksum}
    result = {'schema': 'round11-final-source-versions-v1', 'recorded_at': datetime.now().astimezone().isoformat(),
              'label': 'post-failure implementation; not used to rerun this experiment',
              'original_run_config_sha256': sha(RUN / 'config.json'),
              'original_run_source_revisions_sha256': sha(RUN / 'source-revisions.json'),
              'original_run_manifest_sha256': sha(RUN / 'manifest.json'),
              'files': current, 'classifier_or_LR_retraining': False}
    write(output / 'source-versions.json', result)
    return result


def verify_cases():
    analysis = ROOT / 'outputs/experiments/round11/analysis/final-20261119'
    verify_run(analysis)
    indices = sorted((analysis / 'cases').glob('*/case-index.json'))
    count, originals = 0, set()
    expected = read(analysis / 'analysis.json')['case_counts']
    for index in indices:
        records = read(index)
        assert len(records) == expected[index.parent.name]
        for row in records:
            image = analysis / row['image']
            if sha(image) != row['sha256']:
                raise ValueError('Explanatory case image SHA changed.')
            with Image.open(image) as source:
                if source.mode != 'RGB' or source.size != (32, 32):
                    raise ValueError('Case image dimensions/mode changed.')
                pixels = np.asarray(source, np.uint8)
            if hashlib.sha256(pixels.tobytes()).hexdigest() != row['pixel_sha256']:
                raise ValueError('Case pixel SHA changed.')
            if row['category'] == 'high-confidence-errors':
                assert row['target'] != row['original_prediction'] and row['original_MSP'] >= .99
            if row['category'] == 'all-three-wrong':
                assert all(row['target'] != row[key] for key in ('original_prediction', 'aux43_prediction', 'aux44_prediction'))
            if row['category'].endswith('false-rejected-correct'):
                assert row['target'] == row['original_prediction']
            originals.add((row['partition'], row['original_image_id']))
            count += 1
    return {'records_checked': count, 'unique_partition_originals': len(originals), 'all_saved_case_bytes_and_pixels_verified': True,
            'display_pixels_are_uint8_visualizations_of_fixed_inputs': True}


def commands_verified():
    names = ('baseline-tests-command.json', 'fit-command.json', 'policy-command.json', 'check-command.json',
             'confirm-command.json', 'final-tests-command.json', 'final-tests-v2-command.json', 'pip-check-command.json')
    commands = {}
    for name in names:
        command = read(VERIFY / name)
        log = VERIFY / command['log']
        if sha(log).lower() != command['log_sha256'].lower():
            raise ValueError('Original command output log changed.')
        commands[name] = command
    unit = commands['final-tests-v2-command.json']
    log = (VERIFY / unit['log']).read_text(encoding='utf-16' if (VERIFY / unit['log']).read_bytes().startswith(b'\xff\xfe') else 'utf-8-sig')
    match = re.search(r'Ran\s+(\d+)\s+tests', log)
    assert unit['exit_code'] == 0 and match and 'OK' in log
    assert commands['pip-check-command.json']['exit_code'] == 0
    assert commands['confirm-command.json']['exit_code'] == 1
    return commands, int(match.group(1))


def deliver(output):
    source_versions(output)
    migration = verify_final(ROOT, MIGRATION)
    summary = verify_run(RUN)
    assert summary['stop_stage'] == 'confirmation_input_contract_failed'
    assert not summary['independent_confirmation_performed'] and not summary['benchmark_executed']
    compatibility = read(ROOT / 'outputs/experiments/shared/audits/compatibility-final-20261119/compatibility.json')
    assert compatibility['status'] == 'passed'
    statistical_audit = read(ROOT / 'outputs/experiments/round11/audits/completed-run-20261119/audit.json')
    assert statistical_audit['status'] == 'passed' and statistical_audit['source_summary_sha256'] == sha(RUN / 'summary.json')
    cases = verify_cases()
    commands, test_count = commands_verified()
    diff = subprocess.run(['git', '-c', 'core.safecrlf=false', 'diff', '--check'], cwd=ROOT, capture_output=True, text=True)
    if diff.returncode:
        raise ValueError('Git whitespace validation failed.')
    write(VERIFY / 'diff-check.json', {'argv': ['git', '-c', 'core.safecrlf=false', 'diff', '--check'],
                                     'exit_code': diff.returncode, 'stdout': diff.stdout, 'stderr': diff.stderr})
    result = {'status': 'passed', 'completed_at': datetime.now().astimezone().isoformat(),
        'outcome': 'internal Fit/Policy/Check passed; official confirmation input contract failed; independent quality unconfirmed',
        'run': RUN.relative_to(ROOT).as_posix(), 'run_manifest_sha256': sha(RUN / 'manifest.json'),
        'run_summary_sha256': sha(RUN / 'summary.json'), 'original_failure_sha256': sha(RUN / 'failure.json'),
        'migration': {k: v for k, v in migration.items() if k != 'editable_document_revisions'},
        'statistical_audit': {'feature_values': statistical_audit['feature_values'], 'score_values': statistical_audit['score_values'],
                             'fields': statistical_audit['fields'], 'LR_models_checked': statistical_audit['LR_models_checked'],
                             'bootstrap_draws': statistical_audit['bootstrap_draws'],
                             'summary_sha256': sha(ROOT / 'outputs/experiments/round11/audits/completed-run-20261119/summary.json')},
        'source_failure_audit_sha256': sha(ROOT / 'outputs/experiments/round11/audits/cinic-source-failure-20261119/source-failure-audit.json'),
        'compatibility_sha256': sha(ROOT / 'outputs/experiments/shared/audits/compatibility-final-20261119/compatibility.json'),
        'final_source_versions': (output / 'source-versions.json').relative_to(ROOT).as_posix(),
        'final_source_versions_sha256': sha(output / 'source-versions.json'),
        'current_execution_sources_sha256': sha(ROOT / 'docs/experiments/execution-sources.json'),
        'full_unittest_tests': test_count, 'pip_check': 'passed', 'commands': commands, 'cases': cases,
        'original_fit_policy_check_stage_receipts_missing': True,
        'confirmation_retry': False, 'classifier_retraining': False, 'demo_upgrade': False, 'course_package_upgrade': False,
        'negative_and_failed_records_retained': True, 'diff_check': 'passed'}
    write(VERIFY / 'delivery-verification.json', result)
    missing = check_links(VERIFY / 'links-final.json')
    if missing:
        raise ValueError('Updated current document links are not all accessible.')
    result['current_local_links'] = read(VERIFY / 'links-final.json')['accessible']
    result['current_link_verification_sha256'] = sha(VERIFY / 'links-final.json')
    write(VERIFY / 'delivery-verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('commands', 'migration')}, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-output', type=Path, default=VERIFY / 'final-source-versions')
    args = parser.parse_args()
    deliver(args.source_output.absolute())


if __name__ == '__main__':
    main()
