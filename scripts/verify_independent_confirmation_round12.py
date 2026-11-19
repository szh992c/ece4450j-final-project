"""Independently reconcile delivery evidence and historical protection hashes."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from PIL import Image

from scripts.audit_cross_layer_round10 import independent_acceptance
from scripts.organize_experiments import read, sha, write
from scripts.update_experiment_navigation import check_links
from src.asset_paths import AssetResolver, logical_path
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.confirmation_evidence import source_bindings, trajectory_events, verify_independent_audit
from src.experiment_utils import verify_run


ROOT = Path(__file__).absolute().parents[1]
RUN = ROOT / 'outputs/experiments/round12/runs/independent-confirmation-20261119'
ANALYSIS = ROOT / 'outputs/experiments/round12/analysis/final-20261119'
VERIFY = ROOT / 'outputs/experiments/round12/audits/verification-20261119'
HISTORY = ROOT / 'outputs/experiments/round12/history/engineering-review-20261119'
MIGRATION = ROOT / 'outputs/experiments/shared/audits/directory-migration-20261119-v2'
METHODS = ('formal_rm', 'R0', 'R1-43', 'R1-44', 'MSP', 'Margin', 'Entropy')


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def log_text(path):
    raw = path.read_bytes()
    return raw.decode('utf-16' if raw.startswith(b'\xff\xfe') else 'utf-8-sig')


def preserved(run, pending_delivery):
    config, _ = source_bindings(run)
    resolver = AssetResolver()
    assets = 0
    for name, checksum in config['input_sha256'].items():
        if Path(name).suffix != '.py':
            resolver.resolve(name, checksum)
            assets += 1
    original = ROOT / config['source_run']
    old_summary = verify_run(original)
    if old_summary['stop_stage'] != 'confirmation_input_contract_failed':
        raise ValueError('The original round11 source/input failure changed.')
    plan = read(MIGRATION / 'migration-plan.json')
    mapping = AssetResolver()
    protected = 0
    for move in plan['moves']:
        if move['category'] == 'documentation':
            continue
        for record in move['files']:
            tail = '/' + record['relative'] if record['relative'] else ''
            mapping.resolve(move['source'] + tail, record['sha256'])
            protected += 1
    zip_count = 0
    for name, record in plan['protected_files'].items():
        if Path(name).suffix.lower() == '.zip':
            if sha(ROOT / name) != record['sha256'] or (ROOT / name).stat().st_size != record['bytes']:
                raise ValueError('A protected course ZIP changed.')
            zip_count += 1
    previous = read(HISTORY / 'registry-before.json')
    registry = read(ROOT / 'docs/experiments/runs.json')
    if registry['runs'][:144] != previous['runs'] or registry['relocations'] != previous['relocations']:
        raise ValueError('The prior 144 rows or 279 relocation mappings changed.')
    if len(previous['runs']) != 144 or len(previous['relocations']) != 279:
        raise ValueError('Unexpected historical registry baseline.')
    for row in registry['runs']:
        entry = ROOT / row['current_entry']
        if (not (ROOT / row['current_path']).exists()
                or (not entry.exists() and entry != pending_delivery)):
            raise ValueError('A registry current entity no longer resolves.')
    snapshots = read(HISTORY / 'sources-before.json')
    for record in snapshots['files'].values():
        if sha(ROOT / record['snapshot']) != record['sha256']:
            raise ValueError('Pre-engineering review source snapshot changed.')
    return {'frozen_non_python_assets_verified': assets, 'historical_migrated_files_verified': protected,
        'course_ZIPs_verified': zip_count, 'prior_registry_rows_unchanged': 144, 'prior_relocations_unchanged': 279,
        'registry_rows_resolved': len(registry['runs']), 'round11_failure_and_manifest_unchanged': True,
        'original_prepare_and_scoring_snapshots_preserved': True}


def check_cases(run, analysis):
    saved = verify_run(analysis)
    if saved['source_summary_sha256'] != sha(run / 'summary.json'):
        raise ValueError('Case analysis is detached from the completed run.')
    data = arrays(run / 'confirm/input.npz')
    predictions = arrays(run / 'confirm/predictions.npz')
    included = read(run / 'select/included.json')
    sets = read(analysis / 'case-sets.json')
    diagnostics = read(analysis / 'explanation-summary.json')
    expected = {}
    for j, view in enumerate(('clean', 'augmented')):
        error = data['errors'][j].astype(bool)
        main = data['final_logits'][j].argmax(1)
        a, b = data['aux43_logits'][j].argmax(1), data['aux44_logits'][j].argmax(1)
        high = data['x_R0'][j, :, 0] >= .99
        common = error & (a != data['targets']) & (b != data['targets'])
        masks = {'high-confidence-errors': high & error, 'all-three-wrong': common,
                 'all-three-same-wrong': common & (a == main) & (b == main)}
        accepted = {method: independent_acceptance(data['ids'], predictions[method][j]).astype(bool)
                    for method in ('formal_rm', 'R0', 'R1-43', 'R1-44')}
        masks.update({method + '-false-rejected-correct': ~error & ~keep for method, keep in accepted.items()})
        for method in ('R1-43', 'R1-44'):
            for reference in ('R0', 'formal_rm'):
                new, refill = accepted[reference] & ~accepted[method], ~accepted[reference] & accepted[method]
                prefix = method + '-minus-' + reference + '-'
                masks.update({prefix + 'new-rejected-errors': new & error, prefix + 'new-rejected-correct': new & ~error,
                              prefix + 'refilled-errors': refill & error, prefix + 'refilled-correct': refill & ~error})
        expected[view] = masks
        reconstructed = {category: {'count': int(mask.sum()), 'ids': data['ids'][mask].tolist()} for category, mask in masks.items()}
        if sets[view] != reconstructed:
            raise ValueError('Saved explanatory image sets differ from independent reconstruction.')
        summary = {'main_errors': int(error.sum()), 'aux43_errors': int((a != data['targets']).sum()),
            'aux44_errors': int((b != data['targets']).sum()), 'all_three_wrong': int(common.sum()),
            'all_three_same_wrong': int(masks['all-three-same-wrong'].sum())}
        for name, mask in (('high_confidence_errors', high & error), ('high_confidence_correct', high & ~error)):
            summary[name] = {'count': int(mask.sum()), 'aux43_disagreements': int((mask & (main != a)).sum()),
                'aux44_disagreements': int((mask & (main != b)).sum()),
                'accepted_at_90': {method: int((mask & accepted[method]).sum()) for method in accepted}}
        if summary != diagnostics[view]:
            raise ValueError('High-confidence/common-error diagnostic counts changed.')
    indices = {int(original): row for row, original in enumerate(data['ids'])}
    records = read(analysis / 'case-index.json')
    observed, categories = set(), Counter()
    for count, record in enumerate(records):
        original, view = record['original_image_id'], record['view']
        if (view, original) in observed:
            raise ValueError('Explanatory case images were duplicated within a view.')
        observed.add((view, original))
        row, j = indices[original], ('clean', 'augmented').index(view)
        expected_categories = [name for name, mask in expected[view].items() if mask[row]]
        if record['categories'] != expected_categories:
            raise ValueError('Case image category membership differs from raw predictions.')
        for category in expected_categories:
            categories[view, category] += 1
        for field, value in (('target', data['targets'][row]), ('group_id', data['groups'][row]),
                            ('original_prediction', data['final_logits'][j, row].argmax()),
                            ('aux43_prediction', data['aux43_logits'][j, row].argmax()),
                            ('aux44_prediction', data['aux44_logits'][j, row].argmax())):
            if record[field] != int(value):
                raise ValueError('Case image labels or predictions changed.')
        if record['original_MSP'] != float(data['x_R0'][j, row, 0]):
            raise ValueError('Case image confidence changed.')
        for method in METHODS:
            if (record['error_scores'][method] != float(predictions[method][j, row])
                    or record['accepted_at_90'][method] != bool(predictions[method + '_accepted'][j, row])):
                raise ValueError('Case image scores or acceptance changed.')
        image_path = analysis / record['image']
        if not image_path.resolve().is_relative_to(analysis.resolve()) or sha(image_path) != record['sha256']:
            raise ValueError('Case image file checksum or boundary changed.')
        with Image.open(included[row]['path']) as source:
            source_rgb = np.asarray(source, np.uint8)
        if hashlib.sha256(source_rgb.tobytes()).hexdigest() != record['source_pixel_sha256']:
            raise ValueError('Case source pixels changed.')
        expected_pixels = source_rgb if j == 0 else (
            apply_augmentation(source_rgb, make_augmentation_plan(original, 20261155)).numpy().transpose(1, 2, 0)
            * 255).round().clip(0, 255).astype(np.uint8)
        with Image.open(image_path) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError('Case image display mode or size changed.')
            pixels = np.asarray(image, np.uint8)
        np.testing.assert_array_equal(pixels, expected_pixels)
        if hashlib.sha256(pixels.tobytes()).hexdigest() != record['pixel_sha256']:
            raise ValueError('Case display pixel checksum changed.')
        if count % 10000 == 0:
            print({'case_images_checked': count, 'total': len(records)}, flush=True)
    for view, masks in expected.items():
        for name, mask in masks.items():
            if categories[view, name] != int(mask.sum()):
                raise ValueError('The explanatory image collection omitted category members.')
    if saved['cases'] != len(records) or saved['category_memberships'] != sum(categories.values()):
        raise ValueError('Case summary denominators changed.')
    return {'case_images_recomputed': len(records), 'category_memberships_recomputed': sum(categories.values()),
        'all_source_and_display_pixels_verified': True, 'high_confidence_and_common_errors_recomputed': True}


def command_records():
    commands = {}
    for name in ('baseline-tests-command.json', 'prepare-command.json', 'select-command.json',
                 'selection-audit-command.json', 'confirm-command.json', 'quality-audit-command.json',
                 'cost-audit-command.json', 'finish-command.json', 'analysis-command.json',
                 'report-command.json', 'final-tests-command.json', 'pip-check-command.json'):
        record = read(VERIFY / name)
        if record['exit_code'] != 0 or sha(VERIFY / record['log']).lower() != record['log_sha256'].lower():
            raise ValueError('A required actual command/log did not pass or changed.')
        commands[name] = record
    test_log = log_text(VERIFY / commands['final-tests-command.json']['log'])
    count = re.search(r'Ran\s+(\d+)\s+tests', test_log)
    if not count or 'OK' not in test_log or int(count[1]) < 217:
        raise ValueError('The complete test suite result is missing or incomplete.')
    if 'No broken requirements found.' not in log_text(VERIFY / commands['pip-check-command.json']['log']):
        raise ValueError('Dependency verification did not pass.')
    return commands, int(count[1])


def source_snapshot(folder):
    folder.mkdir(parents=True, exist_ok=False)
    paths = [ROOT / 'requirements.txt', ROOT / 'docs/experiments/round12/plan.md']
    paths += sorted(p for group in ('src', 'scripts', 'tests') for p in (ROOT / group).rglob('*.py'))
    bindings = {}
    for path in paths:
        snapshot = folder / logical_path(path)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, snapshot)
        if sha(snapshot) != sha(path):
            raise ValueError('Final source snapshot copy mismatch.')
        bindings[logical_path(path)] = {'sha256': sha(path), 'snapshot': logical_path(snapshot)}
    write(folder / 'source-versions.json', {'schema': 'round12-delivery-source-versions-v1',
        'created_at': datetime.now().astimezone().isoformat(), 'files': bindings,
        'original_execution_versions_preserved_in_run': True, 'selection_and_scoring_repeated': False})
    return {'files': len(bindings), 'manifest': logical_path(folder / 'source-versions.json'), 'sha256': sha(folder / 'source-versions.json')}


def verify(output):
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise FileExistsError('A completed or opened delivery audit cannot be overwritten.')
    else:
        output.mkdir(parents=True, exist_ok=False)
    trajectory = trajectory_events(RUN)
    completed = verify_run(RUN)
    if not completed['quality_pass'] or not completed['benchmark_performed']:
        raise ValueError('Delivery claims do not match the measured confirmation.')
    audits = {phase: verify_independent_audit(RUN, phase) for phase in ('selection', 'quality', 'cost')}
    protections = preserved(RUN, output / 'delivery-verification.json')
    cases = check_cases(RUN, ANALYSIS)
    binding = read(ROOT / 'docs/experiments/round12/report-binding.json')
    for field, path in (('run_summary_sha256', RUN / 'summary.json'), ('run_manifest_sha256', RUN / 'manifest.json'),
                        ('metrics_sha256', RUN / 'confirm/metrics.json'), ('comparisons_sha256', RUN / 'confirm/comparisons.json'),
                        ('analysis_summary_sha256', ANALYSIS / 'summary.json'), ('results_sha256', ROOT / 'docs/experiments/round12/results.md')):
        if binding[field] != sha(path):
            raise ValueError('The result report is detached from its source evidence.')
    commands, tests = command_records()
    diff = subprocess.run(['git', 'diff', '--check'], cwd=ROOT, capture_output=True, text=True)
    write(output / 'diff-check.json', {'exit_code': diff.returncode, 'stdout': diff.stdout, 'stderr': diff.stderr})
    if diff.returncode:
        raise ValueError('Git whitespace verification failed.')
    # The index links to this very audit; an explicit running receipt exists
    # before link checking, and receives a passed status only at the end.
    write(output / 'delivery-verification.json', {'status': 'running', 'all_required_evidence_complete': False,
        'run_summary_sha256': sha(RUN / 'summary.json')})
    for row in read(ROOT / 'docs/experiments/runs.json')['runs']:
        if not (ROOT / row['current_entry']).exists():
            raise ValueError('A registered current entry does not exist after the delivery receipt was opened.')
    if check_links(output / 'links.json'):
        raise ValueError('Updated local document links are not all accessible.')
    sources = source_snapshot(output / 'final-source-versions')
    result = {'status': 'passed', 'schema': 'round12-delivery-verification-v1',
        'created_at': datetime.now().astimezone().isoformat(), 'run_summary_sha256': sha(RUN / 'summary.json'),
        'run_manifest_sha256': sha(RUN / 'manifest.json'), 'trajectory_events': len(trajectory), 'audits': audits,
        'preserved': protections, 'cases': cases, 'full_unittest_tests': tests, 'pip_check': 'passed',
        'local_links_accessible': read(output / 'links.json')['accessible'], 'commands': commands, 'final_sources': sources,
        'LR_refits': 0, 'classifier_training': False, 'demo_upgraded': False, 'course_package_upgraded': False,
        'original_source_binding_omissions_preserved_as_limitation': True, 'all_negative_failure_history_preserved': True,
        'benchmark_outer_log_recording_failure': logical_path(VERIFY / 'benchmark-recording-recovery.json')}
    write(output / 'delivery-verification.json', result)
    print({k: v for k, v in result.items() if k not in ('commands', 'audits')}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.output.absolute())


if __name__ == '__main__':
    main()
