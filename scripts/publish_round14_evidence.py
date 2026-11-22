"""Export small final delivery evidence after the complete round14 continuation."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil

import numpy as np

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, execution_sources, verify_completed
from src.round14_reliability import METHODS, VIEWS


DOCS = ROOT / 'docs/experiments/round14'


def verify_curve_export(evaluation, audit):
    folder = DOCS / 'curves'
    binding = read_json(folder / 'plot-binding.json')
    if (binding['evaluation_summary_sha256'] != digest(evaluation / 'summary.json')
            or binding['evaluation_audit_summary_sha256'] != digest(audit / 'summary.json')
            or binding['source_script_sha256'] != digest(ROOT / binding['source_script'])
            or binding['seeds'] != [142, 242, 342, 442, 542]):
        raise ValueError('Curve export differs from the audited evaluation or its source.')
    for name, point in binding['output_files'].items():
        path = folder / name
        if digest(path) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Curve export bytes changed after export.')
    with (folder / 'risk-coverage-summary.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    checked, seen = 0, set()
    for domain in ('cinic-valid', 'stl'):
        curves, coverage = [], None
        for group in range(1, 6):
            source = evaluation / domain / f'group-{group}/risk-coverage.npz'
            point = binding['input_curves'][source.relative_to(ROOT).as_posix()]
            if (digest(source) != point['sha256']
                    or digest(source.parent / 'manifest.json') != point['manifest_sha256']
                    or digest(source.parent / 'summary.json') != point['summary_sha256']):
                raise ValueError('Original curve differs from its bound export input.')
            with np.load(source, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['methods'], np.array(METHODS))
                np.testing.assert_array_equal(saved['views'], np.array(VIEWS))
                if coverage is None:
                    coverage = saved['coverage'].copy()
                else:
                    np.testing.assert_array_equal(saved['coverage'], coverage)
                curves.append(saved['risk'].copy())
        values = np.stack(curves)
        n = len(coverage)
        ranks = np.unique(np.r_[np.linspace(0, n - 1, 201).round().astype(int),
                                 int(np.ceil(.9 * n)) - 1]) + 1
        expected_keys = {(domain, method, view, int(rank)) for method in METHODS
                         for view in VIEWS for rank in ranks}
        actual_keys = set()
        for row in rows:
            if row['domain'] != domain:
                continue
            rank = int(row['accepted_per_seed'])
            key = (domain, row['method'], row['view'], rank)
            if key in seen or key not in expected_keys:
                raise ValueError('Curve table duplicates or invents a domain/method/view/rank.')
            seen.add(key)
            actual_keys.add(key)
            m, v = METHODS.index(row['method']), VIEWS.index(row['view'])
            point = values[:, m, v, rank - 1]
            np.testing.assert_allclose(
                [float(row['coverage']), float(row['risk_percent_mean']), float(row['risk_percent_sd'])],
                [rank / n, 100 * point.mean(), 100 * point.std(ddof=1)], rtol=0, atol=1e-12)
            if int(row['n_seeds']) != 5 or int(row['samples_per_seed']) != n:
                raise ValueError('Curve table seed count or sample denominator changed.')
            checked += 1
        if actual_keys != expected_keys:
            raise ValueError('Curve table omits a required method/view/rank.')
    if checked != len(rows) or checked != binding['csv_rows']:
        raise ValueError('Curve table has unknown domains or an incorrect row count.')
    return {'rows_recomputed': checked, 'source_curves_verified': 10,
            'plot_binding_sha256': digest(folder / 'plot-binding.json'),
            'new_inference': False, 'new_bootstrap': False}


def publish(continuation):
    completed = verify_completed(continuation)
    config = read_json(continuation / 'config.json')
    if (completed['kind'] != 'round14-complete-audited-pipelines-v1'
            or completed['complete_members'] != 15
            or completed['source_sha256'] != execution_sources()
            or config['source_sha256'] != execution_sources()
            or read_json(continuation / 'status.json')['status'] != 'complete'):
        raise ValueError('Public delivery requires the complete, unchanged round14 continuation.')
    delivery = ROOT / completed['stages']['delivery']['path']
    audited = verify_completed(delivery)
    if (audited.get('pass') is not True
            or digest(delivery / 'summary.json') != completed['delivery_summary_sha256']):
        raise ValueError('Continuation final delivery audit is not passing and bound.')
    evaluation = ROOT / completed['stages']['evaluation']['path']
    evaluation_audit = ROOT / config['paths']['audits'] / 'evaluation'
    curve_check = verify_curve_export(evaluation, evaluation_audit)
    suffix = continuation.name.removeprefix('continuation-')
    finalization = ROOT / 'outputs/experiments/round14/audits' / f'finalization-{suffix}'
    archived = verify_completed(finalization)
    if archived.get('pass') is not True:
        raise ValueError('Public delivery requires the verified archive finalization.')
    output = DOCS / 'delivery'
    if output.exists():
        raise FileExistsError('Existing public delivery evidence cannot be overwritten.')
    sources = [(continuation / 'summary.json', 'continuation-summary.json'),
               (continuation / 'config.json', 'continuation-config.json'),
               (delivery / 'summary.json', 'delivery-audit.json'),
               (finalization / 'summary.json', 'archive-audit.json')]
    support = ROOT / 'outputs/experiments/round14/audits' / f'continuation-{suffix}'
    numerical_path = support / 'final-main-thread-numbers.json'
    numerical = read_json(numerical_path)
    raw_methods = ['MSP', 'C25-A', 'R1-A', 'C25-B', 'R1-B']
    if (numerical.get('pass') is not True or numerical['methods_reconstructed'] != raw_methods
            or len(numerical['groups']) != 10
            or numerical['new_model_inference'] is not False or numerical['new_bootstrap'] is not False):
        raise ValueError('Public delivery requires the passing raw main-thread numerical crosscheck.')
    for name, stage, field in [('evaluation', 'evaluation', 'evaluation_summary_sha256'),
                              ('statistics', 'analysis', 'analysis_summary_sha256'),
                              ('cost', 'benchmark', 'cost_summary_sha256')]:
        if (numerical[field] != completed['stages'][stage]['summary_sha256']
                or numerical['passing_audit_summary_sha256'][name] !=
                   digest(ROOT / config['paths']['audits'] / name / 'summary.json')):
            raise ValueError('Raw numerical crosscheck differs from the complete audited experiment.')
    verifier = support / 'preflight-sources/final-numbers-verifier-expanded.py'
    if digest(verifier) != numerical['source_script_sha256']:
        raise ValueError('Raw numerical crosscheck source differs from its preserved source.')
    sources.extend([(numerical_path, 'raw-numerical-crosscheck.json'),
                    (verifier, 'raw-numerical-crosscheck-source.py')])
    boundaries_path = support / 'combined-retained-split-boundaries.json'
    boundaries = read_json(boundaries_path)
    source_summary = ROOT / config['sources'] / 'summary.json'
    if (boundaries.get('pass') is not True or boundaries['source_summary_sha256'] != digest(source_summary)
            or len(boundaries['pairwise_component_intersections']) != 21
            or any(boundaries['pairwise_component_intersections'].values())
            or boundaries['retained_cifar_partitions_old_external_intersections'] != 0
            or boundaries['retained_stl_old_candidate_intersections'] != 0):
        raise ValueError('Combined retained-boundary evidence does not pass the complete isolation check.')
    sources.append((boundaries_path, 'combined-retained-boundaries.json'))
    sources.extend((support / name, name) for name in
                   ('observed-recovery-344.json', 'observed-training-duration-544.json'))
    training_sleep_path = support / 'windows-training-sleep-evidence.json'
    training_sleep = read_json(training_sleep_path)
    training_observation_path = support / 'observed-training-duration-544.json'
    if (training_sleep['schema'] != 'round14-windows-training-sleep-evidence-v1'
            or training_sleep['wake']['selected_event_data']['SleepEntered'] != 'true'
            or training_sleep['original_observation_sha256'] != digest(training_observation_path)
            or digest(ROOT / training_sleep['original_trajectory']) != training_sleep['original_trajectory_sha256']
            or training_sleep['original_training_data_modified'] is not False):
        raise ValueError('Training sleep evidence differs from its original epoch or system event.')
    np.testing.assert_allclose(
        [training_sleep['sleep_seconds'], training_sleep['epoch_seconds'], training_sleep['epoch_minus_sleep_seconds']],
        [int(training_sleep['wake']['selected_event_data']['SleepDurationInUs']) / 1e6,
         read_json(training_observation_path)['epoch_seconds'],
         training_sleep['epoch_seconds'] - training_sleep['sleep_seconds']], rtol=0, atol=1e-9)
    sources.append((training_sleep_path, 'windows-training-sleep-evidence.json'))
    cost_duration_path = support / 'observed-cost-duration.json'
    cost_duration = read_json(cost_duration_path)
    if (cost_duration['original_request_retained'] is not True
            or cost_duration['formal_timing_data_modified'] is not False
            or digest(ROOT / cost_duration['raw_cost_csv']) != cost_duration['raw_cost_csv_sha256']):
        raise ValueError('Observed cost-duration evidence differs from the retained formal request.')
    sources.append((cost_duration_path, 'observed-cost-duration.json'))
    sleep_path = support / 'windows-sleep-evidence.json'
    sleep = read_json(sleep_path)
    if (sleep['schema'] != 'round14-windows-sleep-evidence-v1'
            or sleep['wake']['id'] != 507
            or sleep['wake']['selected_event_data']['SleepEntered'] != 'true'
            or sleep['original_raw_csv_sha256'] != cost_duration['raw_cost_csv_sha256']
            or sleep['original_raw_csv'] != cost_duration['raw_cost_csv']
            or sleep['original_observation_sha256'] != digest(cost_duration_path)
            or sleep['formal_timing_data_modified'] is not False
            or sleep['power_settings_modified'] is not False):
        raise ValueError('Windows sleep evidence differs from its original timing and system event.')
    np.testing.assert_allclose(
        [sleep['sleep_seconds'], sleep['observed_request_seconds'], sleep['difference_seconds']],
        [int(sleep['wake']['selected_event_data']['SleepDurationInUs']) / 1e6,
         cost_duration['long_request_seconds'], sleep['sleep_seconds'] - sleep['observed_request_seconds']],
        rtol=0, atol=1e-9)
    sources.append((sleep_path, 'windows-sleep-evidence.json'))
    command_checks = {}
    for name, filename in [('final-tests', 'test-output.txt'), ('final-dependencies', 'pip-check-output.txt'),
                           ('final-source-snapshot', 'execution-source-sha256.json')]:
        receipts = sorted((continuation / 'commands').glob(name + '-attempt-*.json'),
                          key=lambda p: int(p.stem.rsplit('-', 1)[1]))
        receipt = read_json(receipts[-1])
        log = receipts[-1].with_suffix('.log')
        if receipt['exit_code'] != 0 or digest(log) != receipt['log_sha256']:
            raise ValueError('A final reproducibility command is not passing and bound.')
        sources.extend([(receipts[-1], name + '-command.json'), (log, filename)])
        command_checks[name] = {'receipt_sha256': digest(receipts[-1]), 'log_sha256': digest(log)}
    tests = next(source for source, name in sources if name == 'test-output.txt').read_text(encoding='utf-8')
    match = re.search(r'^Ran (\d+) tests in ', tests, re.M)
    if match is None or not re.search(r'^OK\s*$', tests, re.M) or int(match[1]) != audited['full_tests']:
        raise ValueError('Final public test evidence differs from the delivery audit.')
    for index, movement in enumerate(archived['movement_receipts']):
        path = ROOT / movement['receipt']
        if digest(path) != movement['receipt_sha256']:
            raise ValueError('A movement receipt changed after the final archive audit.')
        sources.append((path, f'movement-receipt-{index + 1:02d}.json'))
    if any(source.stat().st_size > 5 * 1024 * 1024 for source, _ in sources):
        raise ValueError('A requested public evidence copy exceeds the small-file boundary.')
    output.mkdir()
    copies = {}
    for source, name in sources:
        target = output / name
        shutil.copyfile(source, target)
        checksum = digest(source)
        if digest(target) != checksum:
            raise ValueError('A public delivery evidence copy differs from its source bytes.')
        copies[name] = {'source': source.relative_to(ROOT).as_posix(), 'sha256': checksum,
                        'bytes': source.stat().st_size}
    text = ('# 第十四轮交付核验\n\n'
            '本目录保存完整接续结束后的实际测试、依赖检查、源码摘要及归档凭证小型副本。'
            '每份副本逐字节绑定本地产物；完整权重、预测、抽样与计时请求留在本地。\n\n'
            '[交付审计](delivery-audit.json) · [接续摘要](continuation-summary.json) · '
            '[固定接续配置](continuation-config.json) · [归档审计](archive-audit.json)\n\n'
            f'实际完整测试为 {int(match[1])} 项通过，见[原测试输出](test-output.txt)与'
            '[命令凭证](final-tests-command.json)。[依赖输出](pip-check-output.txt)与'
            '[依赖命令](final-dependencies-command.json)保存实际运行记录。\n\n'
            '[正式源码摘要](execution-source-sha256.json)与[快照命令](final-source-snapshot-command.json)'
            '绑定用于正式运行的源码、测试、固定计划和依赖。曲线导出另由 '
            '[plot-binding.json](../curves/plot-binding.json) 绑定。\n\n'
            f'公开曲线摘要的 {curve_check["rows_recomputed"]:,} 行均从十份原始曲线独立复算均值、'
            '样本标准差与实际接受数量；未执行新推理或 bootstrap。\n\n'
            '[原始数值复核](raw-numerical-crosscheck.json)从 logits／标签和 JSON Scaler／LR 参数'
            '重建 MSP、C25-A/B、完整 R1-A/B 的分数、路由、整数错误数、接受集合、四组比较与区间，'
            '另核对两域 A/B 成本比例与门槛；[复算源码](raw-numerical-crosscheck-source.py)保留实际运行字节。\n\n'
            '[完整连通组边界](combined-retained-boundaries.json)核对七个保留集合的全部 21 对组交集，均为零。'
            '[seed344 同设置恢复](observed-recovery-344.json)与[seed544 原始长 epoch 记录](observed-training-duration-544.json)'
            '完整保留；[后续训练睡眠证据](windows-training-sleep-evidence.json)确认seed544第186 epoch'
            '跨越约4,580.26秒睡眠，原epoch用时约4,592.08秒。训练轨迹时间包含该暂停，不能作为纯计算时间。\n\n'
            '[成本异常记录](observed-cost-duration.json)保存 CINIC 首组完整 R1-A 一条约 22,303.5 秒单图请求。'
            '原始均值、节省比例与正式区间均包含该请求。'
            '[后续Windows睡眠证据](windows-sleep-evidence.json)确认同期睡眠22,303.757367秒，'
            '与该请求仅差约0.22秒。STL另有46.37秒请求，原因仍未知；'
            '数值审计通过仅确认计算一致，两域原始平均节省均须结合'
            '[共同去块点数](../cost-events/README.md)解释。\n\n'
            '[逐文件绑定](publication-binding.json) · [结果](../results.md) · '
            '[复核](../review.md) · [归档与恢复](../archives.md)\n')
    (output / 'README.md').write_text(text, encoding='utf-8')
    binding = {'schema': 'round14-final-public-delivery-v1', 'copies': copies,
               'source_script': Path(__file__).relative_to(ROOT).as_posix(),
               'source_script_sha256': digest(Path(__file__)),
               'continuation_summary_sha256': digest(continuation / 'summary.json'),
               'delivery_summary_sha256': digest(delivery / 'summary.json'),
               'report_binding_sha256': digest(DOCS / 'report-binding.json'),
               'commands': command_checks, 'curve_independent_check': curve_check,
               'raw_numerical_crosscheck_sha256': digest(numerical_path),
               'full_tests': int(match[1]), 'readme_sha256': digest(output / 'README.md'),
               'public_scope': 'code, Chinese documents and small evidence; full local artifacts excluded'}
    with (output / 'publication-binding.json').open('x', encoding='utf-8') as handle:
        json.dump(binding, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'public_delivery': 'complete', 'copies_verified': len(copies), **curve_check}, flush=True)
    return binding


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuation', type=Path, required=True)
    args = parser.parse_args()
    publish(args.continuation.resolve())
