"""Publish the bound cost audit recovery and its independent precision evidence."""

import argparse
import json
from pathlib import Path
import shutil

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, execution_sources, verify_completed


def publish(continuation):
    complete = verify_completed(continuation)
    if (complete['kind'] != 'round14-complete-audited-pipelines-v1'
            or complete['complete_members'] != 15 or complete['source_sha256'] != execution_sources()
            or read_json(continuation / 'status.json')['status'] != 'complete'):
        raise ValueError('Precision evidence requires the unchanged completed round14 continuation.')
    base = ROOT / 'outputs/experiments/round14'
    support = base / 'audits/continuation-20261121'
    audited_path = base / 'audits/formal-20261121/cost'
    checked = verify_completed(audited_path)
    benchmark = ROOT / complete['stages']['benchmark']['path']
    if (checked.get('pass') is not True or checked['requests_recomputed'] != 2088000
            or checked['cost_summary_sha256'] != digest(benchmark / 'summary.json')
            or checked['experiment_gates_changed'] is not False
            or checked['formal_measurements_changed'] is not False or checked['new_timing'] is not False
            or checked['auditor_sha256'] != digest(ROOT / 'scripts/audit_round14_cost_precision.py')
            or checked['reference_auditor_sha256'] != digest(ROOT / 'scripts/audit_pipeline_cost_round14.py')):
        raise ValueError('Precision evidence is detached from the passing compensated original-data audit.')
    regression = read_json(support / 'cost-precision-regression.json')
    diagnostic = read_json(support / 'cost-mean-roundoff-diagnostic.json')
    original = read_json(support / 'cost-precision-original-draw-check.json')
    recovery = read_json(support / 'cost-precision-recovery-command.json')
    if (regression.get('pass') is not True or regression['tests_run'] != 2
            or original.get('pass') is not True or original['draws_checked'] != 10000
            or diagnostic['original_matmul_draws_exactly_reproduced'] is not True
            or diagnostic['formal_data_changed'] is not False or recovery['exit_code'] != 0
            or recovery['benchmark_summary_sha256'] != digest(benchmark / 'summary.json')
            or recovery['experiment_gates_changed'] is not False
            or recovery['formal_source_files_changed'] is not False or recovery['new_timing'] is not False):
        raise ValueError('Precision regression, original draw or recovery evidence does not pass.')
    regression_log = support / 'cost-precision-regression.txt'
    recovery_log = support / 'cost-precision-recovery-command.txt'
    if (digest(regression_log) != regression['test_log_sha256']
            or digest(recovery_log) != recovery['log_sha256']):
        raise ValueError('Precision test or recovery log changed after its command receipt.')
    failure = recovery['original_failure_receipt']
    original_log = continuation / 'commands' / f"cost-audit-attempt-{failure['attempt']}.log"
    if failure['exit_code'] == 0 or digest(original_log) != failure['log_sha256']:
        raise ValueError('The original audit failure is not retained under its command receipt.')
    history = recovery['original_failure_history']
    original_receipt = Path(history['receipt'])
    moved = read_json(original_receipt)
    if moved['Status'] != 'verified' or Path(moved['Destination']) != Path(history['destination']):
        raise ValueError('The original failed audit lacks a verified native-move receipt.')
    for item in moved['Files']:
        path = Path(history['destination']) / item['Relative']
        if path.stat().st_size != item['Bytes'] or digest(path) != item['SHA256']:
            raise ValueError('The retained original cost audit failure changed after its move.')
    sources = [(audited_path / 'summary.json', 'compensated-audit.json'),
               (audited_path / 'config.json', 'compensated-audit-config.json'),
               (ROOT / 'scripts/audit_round14_cost_precision.py', 'compensated-auditor-source.py'),
               (ROOT / 'tests/round14_supplemental/test_cost_precision.py', 'regression-test-source.py'),
               (support / 'cost-precision-regression.json', 'regression.json'), (regression_log, 'regression-output.txt'),
               (support / 'cost-mean-roundoff-diagnostic.json', 'original-draw-diagnostic.json'),
               (support / 'cost-precision-original-draw-check.json', 'original-draw-check.json'),
               (support / 'cost-precision-recovery-command.json', 'recovery-command.json'),
               (recovery_log, 'recovery-output.txt'), (original_log, 'original-audit-failure.txt'),
               (original_receipt, 'original-audit-failure-move.json')]
    for filename, expected, exported in (
            ('cost-mean-roundoff-diagnostic-source.py', diagnostic['source_script_sha256'], 'diagnostic-source.py'),
            ('cost-precision-original-draw-source.py', original['source_script_sha256'], 'original-draw-check-source.py'),
            ('cost-precision-recovery-source.py', recovery['source_script_sha256'], 'recovery-source.py')):
        source = support / 'preflight-sources' / filename
        if digest(source) != expected:
            raise ValueError('Precision verification source differs from its preserved actual bytes.')
        sources.append((source, exported))
    for name in ('scripts/audit_round14_cost_precision.py', 'tests/round14_supplemental/test_cost_precision.py'):
        if digest(ROOT / name) != regression['source_sha256'][name]:
            raise ValueError('Auditor or regression source changed after passing checks.')
    output = ROOT / 'docs/experiments/round14/cost-precision'
    if output.exists():
        raise FileExistsError('Existing public precision evidence must retain its original bytes.')
    if any(source.stat().st_size > 5 * 1024 * 1024 for source, _ in sources):
        raise ValueError('A precision evidence copy exceeds the small-file publication boundary.')
    output.mkdir()
    copies = {}
    for source, name in sources:
        target = output / name
        shutil.copyfile(source, target)
        checksum = digest(source)
        if digest(target) != checksum:
            raise ValueError('Public precision evidence copy differs from its verified source.')
        copies[name] = {'source': source.relative_to(ROOT).as_posix(), 'sha256': checksum,
                        'bytes': source.stat().st_size}
    text = ('# 第十四轮成本独立审计精度与恢复证据\n\n'
            '原固定绝对容差在长请求的加权均值上触发浮点求和差异。'
            '[原审计失败](original-audit-failure.txt)及[移动凭证](original-audit-failure-move.json)完整保留；'
            '随后在同一正式数据上执行补充高精度审计，无新计时或判据变更。\n\n'
            '[通过的完整审计](compensated-audit.json)重建 2,088,000 个请求、所有抽样与真实决定重放，'
            '[实际审计源码](compensated-auditor-source.py)和[配置](compensated-audit-config.json)另行绑定。'
            '[2 项回归](regression.json)与[原输出](regression-output.txt)包括原容差失败、'
            '高精度通过、篡改拒绝和常规均值精度检查。\n\n'
            '[原始 10,000 次抽样诊断](original-draw-diagnostic.json)与'
            '[补充入口真实抽样核验](original-draw-check.json)记录首组全部受影响字段的高精度差异。'
            '[恢复命令](recovery-command.json)和[原输出](recovery-output.txt)保存单次恢复执行与来源摘要。\n\n'
            '数值审计确认原始数据和统计计算一致；'
            '[Windows睡眠证据](../delivery/windows-sleep-evidence.json)解释CINIC长请求，'
            'STL的46.37秒请求原因仍未知。'
            '[精度说明](../cost-audit-precision.md)、[成本异常与敏感性](../cost-observations/README.md)'
            '分别呈现算术证据与成本解释范围。\n\n'
            '[逐文件绑定](publication-binding.json) · [正式结果](../results.md) · [交付](../delivery/README.md)\n')
    (output / 'README.md').write_text(text, encoding='utf-8')
    binding = {'schema': 'round14-cost-precision-publication-v1', 'copies': copies,
               'source_script': Path(__file__).relative_to(ROOT).as_posix(),
               'source_script_sha256': digest(Path(__file__)), 'readme_sha256': digest(output / 'README.md'),
               'continuation_summary_sha256': digest(continuation / 'summary.json'),
               'cost_audit_summary_sha256': digest(audited_path / 'summary.json'),
               'cost_summary_sha256': digest(benchmark / 'summary.json'),
               'formal_source_files_changed': False, 'experiment_gates_changed': False, 'new_timing': False}
    with (output / 'publication-binding.json').open('x', encoding='utf-8') as handle:
        json.dump(binding, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'precision_evidence': 'published', 'copies_verified': len(copies), 'new_timing': False}, flush=True)
    return binding


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuation', type=Path, required=True)
    args = parser.parse_args()
    publish(args.continuation.resolve())
