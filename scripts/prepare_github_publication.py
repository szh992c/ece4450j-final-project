"""Publish small audited evidence copies and adapt links without altering freezes."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from urllib.parse import unquote


ROOT = Path(__file__).absolute().parents[1]
OUTPUT = ROOT / 'docs/experiments/publication'
R10 = ROOT / 'outputs/experiments/round10/runs/cross-layer-round10-20261119-003000'
R11 = ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119'
R12 = ROOT / 'outputs/experiments/round12/runs/independent-confirmation-20261119'
A10 = ROOT / 'outputs/experiments/round10/analysis/cross-layer-round10-analysis-20261119-delivery'
A11 = ROOT / 'outputs/experiments/round11/analysis/final-20261119'
A12 = ROOT / 'outputs/experiments/round12/analysis/final-20261119'
LINK = re.compile(r'(!?\[[^\]\n]*\]\()([^\n)]*)(\))')
FINAL_VERIFY = ROOT / 'outputs/experiments/round12/audits/delivery-20261119/final-verification.json'
FINAL_VERIFY_SHA256 = '5b21d2a57916ac5252e0b2aba7f2ef6634ff3ef5b1683d16686383fedc7b834c'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def completed_bindings(folder, expected_manifest=None):
    """Use the original completion manifest as the per-file expected digest."""
    summary, manifest = read(folder / 'summary.json'), folder / 'manifest.json'
    checksum = digest(manifest)
    if checksum != summary['manifest_sha256'] or (expected_manifest is not None and checksum != expected_manifest):
        raise ValueError('A completion manifest changed from its recorded original digest.')
    records = read(manifest)
    result = {}
    for name, expected in records.items():
        target = (folder / name).absolute()
        if '..' in Path(name).parts or not target.resolve().is_relative_to(folder.resolve()):
            raise ValueError('A completion manifest path escapes its original run.')
        result[target] = {'sha256': expected, 'binding': str(manifest.relative_to(ROOT))}
    return result


def validate_copy_source(path, bindings, unbound):
    path = Path(path).absolute()
    record = bindings.get(path)
    if record is None:
        if path not in unbound:
            raise ValueError('Publication source has no completed evidence binding.')
        return {'status': 'historical_binding_absent', 'reason': unbound[path]}
    if digest(path) != record['sha256']:
        raise ValueError('A publication source changed from its original completed evidence digest.')
    return {'status': 'historical_digest_verified', 'expected_sha256': record['sha256'], 'binding': record['binding']}


def merge_bindings(bindings, additions):
    for path, record in additions.items():
        previous = bindings.get(path)
        if previous is not None and previous['sha256'] != record['sha256']:
            raise ValueError('Conflicting original evidence digests cannot replace each other.')
        if previous is None:
            bindings[path] = record


def bound_config(path, bindings):
    validate_copy_source(path, bindings, {})
    return read(path)


def original_evidence_bindings():
    if digest(FINAL_VERIFY) != FINAL_VERIFY_SHA256:
        raise ValueError('The pinned final round12 verification record changed.')
    final = read(FINAL_VERIFY)
    delivery_path = FINAL_VERIFY.parent / 'delivery-verification.json'
    if digest(delivery_path) != final['prior_delivery_verification_sha256']:
        raise ValueError('Final confirmation verification is detached from its original delivery audit.')
    delivery = read(delivery_path)
    bindings = {}
    merge_bindings(bindings, completed_bindings(R12, delivery['run_manifest_sha256']))
    config = bound_config(R12 / 'config.json', bindings)
    for folder, checksum in ((R12, delivery['run_manifest_sha256']), (R11, config['source_run_manifest_sha256'])):
        merge_bindings(bindings, completed_bindings(folder, checksum))
    for path, checksum, anchor in (
        (R12 / 'summary.json', delivery['run_summary_sha256'], delivery_path),
        (R11 / 'summary.json', config['source_run_summary_sha256'], R12 / 'config.json'),
        (FINAL_VERIFY, FINAL_VERIFY_SHA256, FINAL_VERIFY),
        (delivery_path, final['prior_delivery_verification_sha256'], FINAL_VERIFY),
    ):
        merge_bindings(bindings, {path: {'sha256': checksum, 'binding': str(anchor.relative_to(ROOT))}})
    for logical, checksum in config['input_sha256'].items():
        target = ROOT / logical
        merge_bindings(bindings, {target: {'sha256': checksum, 'binding': str((R12 / 'config.json').relative_to(ROOT))}})
    for logical, checksum in final['document_files_sha256'].items():
        if logical.replace('\\', '/') == 'docs/experiments/round12/results.md':
            merge_bindings(bindings, {ROOT / logical: {'sha256': checksum, 'binding': str(FINAL_VERIFY.relative_to(ROOT))}})
    v10 = ROOT / 'outputs/experiments/round10/audits/cross-layer-round10-verification-20261119'
    for folder in (v10, A10, A11, A12,
                   ROOT / 'outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery',
                   ROOT / 'outputs/experiments/round11/audits/completed-run-20261119'):
        merge_bindings(bindings, completed_bindings(folder))
    verification = read(v10 / 'verification.json')
    row = next(row for row in verification['completed_run_artifacts']
               if Path(row['path']).name == R10.name)
    merge_bindings(bindings, completed_bindings(R10, row['manifest_sha256']))
    merge_bindings(bindings, {R10 / 'summary.json': {'sha256': row['top_summary_sha256'], 'binding': str((v10 / 'verification.json').relative_to(ROOT))}})
    for name, checksum in row['nested_summary_sha256'].items():
        merge_bindings(bindings, {R10 / name: {'sha256': checksum, 'binding': str((v10 / 'verification.json').relative_to(ROOT)),
                              'historical_limitation': 'original manifest omitted nested summary; prior independent audit bound it separately'}})
    for name in ('selection', 'quality', 'cost'):
        pointer = R12 / (name + '-audit.json')
        validate_copy_source(pointer, bindings, {})
        record = read(pointer)
        merge_bindings(bindings, {Path(record['audit_path']): {'sha256': record['audit_sha256'], 'binding': str(pointer.relative_to(ROOT))}})
    for command_name, record in delivery['commands'].items():
        path = ROOT / 'outputs/experiments/round12/audits/verification-20261119' / command_name
        # Commands have their complete original content recorded by the pinned audit.
        if read(path) != record:
            raise ValueError('An original command record differs from the pinned delivery verification.')
        merge_bindings(bindings, {path: {'sha256': digest(path), 'binding': str(delivery_path.relative_to(ROOT))}})
        log = path.parent / record['log']
        merge_bindings(bindings, {log: {'sha256': record['log_sha256'], 'binding': str(path.relative_to(ROOT))}})
    final_command_path = ROOT / 'outputs/experiments/round12/audits/verification-20261119/final-tests-v2-command.json'
    if read(final_command_path) != final['final_test_command']:
        raise ValueError('The final test command differs from the pinned final verification.')
    merge_bindings(bindings, {final_command_path: {'sha256': digest(final_command_path), 'binding': str(FINAL_VERIFY.relative_to(ROOT))}})
    merge_bindings(bindings, {final_command_path.parent / final['final_test_command']['log']: {
        'sha256': final['final_test_command']['log_sha256'], 'binding': str(FINAL_VERIFY.relative_to(ROOT))}})
    v11 = read(ROOT / 'outputs/experiments/shared/audits/round11-verification-20261119/delivery-verification.json')
    source_failure = ROOT / 'outputs/experiments/round11/audits/cinic-source-failure-20261119/source-failure-audit.json'
    merge_bindings(bindings, {source_failure: {'sha256': v11['source_failure_audit_sha256'],
        'binding': 'outputs/experiments/shared/audits/round11-verification-20261119/delivery-verification.json'}})
    unbound = {ROOT / f'docs/experiments/{eid}/results.md': 'navigation-adjusted historical report; original document bytes preserved separately, no new scientific result'
               for eid in ('round10', 'round11')}
    recovery = ROOT / 'outputs/experiments/round12/audits/verification-20261119/benchmark-recording-recovery.json'
    unbound[recovery] = 'post-measurement recording explanation; no original completed manifest, original worker records remain bound in run'
    return bindings, unbound


def prepare():
    if OUTPUT.exists():
        raise FileExistsError('An existing publication bundle cannot be overwritten.')
    bindings, unbound = original_evidence_bindings()
    if not read(R12 / 'confirm/summary.json')['pass']:
        raise ValueError('The frozen confirmation did not pass its predeclared gate.')
    OUTPUT.mkdir(parents=True)
    copied, mapped = [], {}

    def copy(source, destination):
        source, target = Path(source), OUTPUT / destination
        evidence = validate_copy_source(source, bindings, unbound)
        target.parent.mkdir(parents=True, exist_ok=True)
        checksum = digest(source)
        shutil.copyfile(source, target)
        if digest(target) != checksum:
            raise ValueError('Publication evidence copy differs from its source bytes.')
        mapped[source.absolute()] = target
        copied.append({'path': target.relative_to(OUTPUT).as_posix(), 'source': source.relative_to(ROOT).as_posix(),
                       'bytes': source.stat().st_size, 'sha256': checksum, 'original_evidence': evidence})

    small = [
        (R10 / 'summary.json', 'round10/run-summary.json'),
        (R10 / 'fit/summary.json', 'round10/fit-summary.json'),
        (ROOT / 'outputs/experiments/round10/audits/cross-layer-round10-audit-20261119-delivery/audit.json', 'round10/audit.json'),
        (R11 / 'summary.json', 'round11/run-summary.json'),
        (R11 / 'fit/summary.json', 'round11/fit-summary.json'),
        (R11 / 'policy/summary.json', 'round11/policy-summary.json'),
        (R11 / 'policy/metrics.json', 'round11/policy-metrics.json'),
        (R11 / 'check/summary.json', 'round11/check-summary.json'),
        (R11 / 'check/metrics.json', 'round11/check-metrics.json'),
        (R11 / 'check/comparisons.json', 'round11/check-comparisons.json'),
        (R11 / 'failure.json', 'round11/input-failure.json'),
        (ROOT / 'outputs/experiments/round11/audits/completed-run-20261119/audit.json', 'round11/audit.json'),
        (ROOT / 'outputs/experiments/round11/audits/cinic-source-failure-20261119/source-failure-audit.json', 'round11/source-failure-audit.json'),
        (R12 / 'summary.json', 'round12/run-summary.json'),
        (R12 / 'select/selection.json', 'round12/selection.json'),
        (R12 / 'confirm/summary.json', 'round12/quality-summary.json'),
        (R12 / 'confirm/metrics.json', 'round12/metrics.json'),
        (R12 / 'confirm/comparisons.json', 'round12/comparisons.json'),
        (R12 / 'cutoffs.json', 'round12/cutoffs.json'),
        (R12 / 'benchmark/summary.json', 'round12/cost-summary.json'),
        (A12 / 'explanation-summary.json', 'round12/explanation-summary.json'),
        (ROOT / 'outputs/experiments/round12/audits/selection-20261119/audit.json', 'round12/selection-audit.json'),
        (ROOT / 'outputs/experiments/round12/audits/quality-20261119/audit.json', 'round12/quality-audit.json'),
        (ROOT / 'outputs/experiments/round12/audits/cost-20261119/audit.json', 'round12/cost-audit.json'),
        (ROOT / 'outputs/experiments/round12/audits/delivery-20261119/delivery-verification.json', 'round12/delivery-verification.json'),
        (ROOT / 'outputs/experiments/round12/audits/delivery-20261119/final-verification.json', 'round12/final-verification.json'),
        (ROOT / 'outputs/experiments/round12/audits/verification-20261119/final-tests-v2-command.json', 'round12/test-command.json'),
        (ROOT / 'outputs/experiments/round12/audits/verification-20261119/final-tests-v2.log', 'round12/test-output.txt'),
        (ROOT / 'outputs/experiments/round12/audits/verification-20261119/pip-check-command.json', 'round12/pip-check-command.json'),
        (ROOT / 'outputs/experiments/round12/audits/verification-20261119/pip-check.log', 'round12/pip-check-output.txt'),
        (ROOT / 'outputs/experiments/round12/audits/verification-20261119/benchmark-recording-recovery.json', 'round12/benchmark-recording-recovery.json'),
    ]
    for source, name in small:
        copy(source, 'evidence/' + name)
    for eid, folder, figures in (
        ('round10', A10, ('quality-and-gaps.png', 'inner-learning-curves.png')),
        ('round11', A11, ('fit-quality.png', 'stage-quality.png')),
        ('round12', A12, ('quality-at90.png', 'paired-differences.png', 'curves-and-calibration.png',
                          'complete-inference-cost.png', 'case-preview.png')),
    ):
        for name in figures:
            copy(folder / name, f'assets/{eid}/{name}')
    for original, mirror in ((R12 / 'selection-audit.json', 'selection-audit.json'),
                             (R12 / 'quality-audit.json', 'quality-audit.json'),
                             (R12 / 'cost-audit.json', 'cost-audit.json')):
        mapped[original] = OUTPUT / 'evidence/round12' / mirror
    # Historical logical aliases still resolve locally; accept their exact entity.
    entity_map = {path.resolve(): target for path, target in mapped.items()}
    displays = []
    for eid in ('round10', 'round11', 'round12'):
        original = ROOT / f'docs/experiments/{eid}/results.md'
        copy(original, f'evidence/{eid}/results-original.md')
        target = OUTPUT / (eid + '.md')
        def adapt(match):
            text = match[2].strip()
            if text.startswith(('#', 'http:', 'https:', 'mailto:', 'app:', 'plugin:')):
                return match[0]
            path_text = text[1:text.index('>')] if text.startswith('<') and '>' in text else text
            path_text = re.split(r'\s+[\"\']', path_text, maxsplit=1)[0]
            path_part, sep, anchor = path_text.partition('#')
            source = Path(os.path.abspath(original.parent / unquote(path_part)))
            destination = mapped.get(source) or entity_map.get(source.resolve())
            if destination is None and source.is_relative_to(ROOT) and source.exists() and source.parts[len(ROOT.parts)] != 'outputs':
                destination = source
            if destination is None:
                return '`' + match[1].lstrip('!')[1:-2] + '（完整产物仅本地）`'
            relative = Path(os.path.relpath(destination, target.parent)).as_posix()
            if sep:
                relative += '#' + anchor
            return match[1] + relative + match[3]
        header = ('> GitHub展示副本：仅重绑定链接，原报告和冻结设置不改字节。'
                  f'［[原文快照](evidence/{eid}/results-original.md) · [副本摘要](manifest.json)］\n\n')
        target.write_text(header + LINK.sub(adapt, original.read_text(encoding='utf-8')), encoding='utf-8', newline='\n')
        displays.append({'path': target.relative_to(OUTPUT).as_posix(), 'source': original.relative_to(ROOT).as_posix(),
                         'source_sha256': digest(original), 'display_sha256': digest(target),
                         'adaptation': 'links only; no numerical or scientific settings changed'})
    write(OUTPUT / 'manifest.json', {'schema': 'github-audited-display-copies-v1',
        'created_at': datetime.now().astimezone().isoformat(), 'copies': copied, 'display_reports': displays,
        'new_model_training': False, 'new_candidate_scoring': False,
        'full_raw_predictions_bootstrap_and_timing_not_in_repository': True,
        'source_reports_and_frozen_assets_unchanged': True})
    print({'publication_copies': len(copied), 'display_reports': len(displays),
           'copied_bytes': sum(row['bytes'] for row in copied), 'output': str(OUTPUT)})


if __name__ == '__main__':
    prepare()
