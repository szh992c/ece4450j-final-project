"""Describe every original request above one second with shared-block point sensitivity."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.inspect_round14_cost_evidence import METHODS, DOMAINS, ratios
from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, verify_completed


def inspect(benchmark, audit, output):
    complete, checked = verify_completed(benchmark), verify_completed(audit)
    if (checked.get('pass') is not True or checked['cost_summary_sha256'] != digest(benchmark / 'summary.json')
            or complete['blocks'] != 100 or complete['processes'] != 20
            or complete['single_requests'] != 2048000 or complete['batch128_requests'] != 40000):
        raise ValueError('Slow request evidence requires the complete original cost workload and passing audit.')
    expected = ROOT / 'docs/experiments/round14/cost-events'
    if output != expected or output.exists():
        raise ValueError('Create a new slow request evidence directory without replacing existing files.')
    bindings, domains = {}, {}
    for domain in DOMAINS:
        sums = np.zeros((5, 10, len(METHODS), 2), np.float64)
        counts = np.zeros_like(sums, dtype=np.int64)
        events = []
        for group in range(1, 6):
            for block in range(10):
                process = block // 5
                folder = benchmark / domain / f'group-{group}/process-{process}/block-{block}'
                source = folder / 'raw.csv'
                receipt = read_json(folder / 'receipt.json')
                checksum = digest(source)
                if checksum != receipt['files_sha256']['raw.csv']:
                    raise ValueError('Slow requests are detached from their original timing receipt.')
                bindings[source.relative_to(ROOT).as_posix()] = checksum
                requests = 0
                with source.open(encoding='utf-8', newline='') as handle:
                    for row in csv.DictReader(handle):
                        requests += 1
                        if (int(row['group']) != group or int(row['block']) != block
                                or int(row['process']) != process):
                            raise ValueError('Slow request identity differs from its frozen block.')
                        duration = float(row['milliseconds'])
                        batch = int(row['batch'])
                        if not np.isfinite(duration) or duration <= 0 or batch not in (1, 128):
                            raise ValueError('Slow request inspection requires finite positive recorded durations.')
                        m, b = METHODS.index(row['method']), int(batch == 128)
                        sums[group - 1, block, m, b] += duration
                        counts[group - 1, block, m, b] += 1
                        if duration > 1000:
                            events.append({'group': group, 'block': block, 'process': process,
                                           'source': source.relative_to(ROOT).as_posix(), 'row': row})
                if requests != receipt['rows'] or requests != 20880:
                    raise ValueError('Slow request inspection changed the formal block request count.')
        omitted = sorted({event['block'] for event in events})
        kept = [block for block in range(10) if block not in omitted]
        if not kept:
            raise ValueError('No shared blocks remain for the descriptive point sensitivity.')
        batches = {}
        for b, batch in enumerate((1, 128)):
            formal = sums[..., b].sum((0, 1)) / counts[..., b].sum((0, 1))
            sensitivity = sums[:, kept, :, b].sum((0, 1)) / counts[:, kept, :, b].sum((0, 1))
            np.testing.assert_allclose(formal,
                [complete['domains'][domain]['aggregate'][method][str(batch)]['mean_ms'] for method in METHODS],
                rtol=1e-12, atol=1e-10)
            formal_dict, sensitivity_dict = [dict(zip(METHODS, values.tolist())) for values in (formal, sensitivity)]
            batches[str(batch)] = {'formal_mean_ms': formal_dict,
                'shared_block_sensitivity_mean_ms': sensitivity_dict, 'formal_ratios': ratios(formal_dict),
                'shared_block_sensitivity_ratios': ratios(sensitivity_dict),
                'formal_requests_per_method': dict(zip(METHODS, counts[..., b].sum((0, 1)).tolist())),
                'sensitivity_requests_per_method': dict(zip(METHODS, counts[:, kept, :, b].sum((0, 1)).tolist()))}
        domains[domain] = {'events': events, 'events_count': len(events),
                          'omitted_block_indices_for_all_five_seeds_methods_and_views': omitted,
                          'retained_block_indices': kept, 'batches': batches}
    result = {'schema': 'round14-original-slow-request-descriptive-evidence-v1',
              'cost_summary_sha256': digest(benchmark / 'summary.json'),
              'cost_audit_summary_sha256': digest(audit / 'summary.json'),
              'raw_block_csv_sha256': bindings, 'domains': domains, 'observation_threshold_ms': 1000,
              'post_hoc_point_sensitivity': True, 'formal_data_changed': False,
              'new_timing': False, 'new_bootstrap': False, 'confirmatory_gate_changed': False,
              'cause_of_slow_requests': {'cinic-valid': 'The long R1-A request matches Windows-confirmed sleep; see delivery/windows-sleep-evidence.json.',
                                         'stl': 'unknown'},
              'reason_for_additional_description': 'The observed STL R1-A 46.37-second request is below the earlier 60-second description limit and still changes its mean.',
              'sensitivity_policy': 'After observing the STL slow request, catalog every recorded duration above one second; '
                                    'omit its block index jointly from all five seeds, all methods and both views in the same domain; '
                                    'report points only, with no new interval or pass decision.',
              'source_script': Path(__file__).relative_to(ROOT).as_posix(),
              'source_script_sha256': digest(Path(__file__))}
    output.mkdir()
    with (output / 'events.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    lines = ['# 第十四轮慢请求与成本解释补充', '',
             '正式成本保留全部请求及预定区间。先前超过60秒的共同去块描述覆盖CINIC的22,303.5秒记录；'
             '随后发现STL第三组完整R1-A另有46.37秒请求，它低于该界限，也会影响原始均值。'
             '本页补列全部超过1秒的记录。CINIC长请求与Windows确认的睡眠时长仅差约0.22秒；'
             'STL慢请求原因仍未知。事后描述界限不改变任何正式数据、区间或判据。', '',
             '| 域 | 组／块 | 方法 | batch | 原图ID | 秒数 |', '| --- | --- | --- | ---: | ---: | ---: |']
    for domain, point in domains.items():
        for event in point['events']:
            row = event['row']
            lines.append(f'| {domain} | {event["group"]}／{event["block"]} | {row["method"]} | '
                         f'{row["batch"]} | {row["original_id"]} | {float(row["milliseconds"])/1000:.6f} |')
    lines += ['', '额外事后敏感性将含超过1秒请求的块编号，从同域全部五组、所有方法及两视图共同移除。'
              '下表仅复算点均值／比例，无新计时、bootstrap区间或确认判定；此前60秒描述与正式门槛分别保留。', '',
              '| 域／版本 | batch | 原始全量节省 % | 共同去块后节省 % | 去块后相对 MSP |',
              '| --- | ---: | ---: | ---: | ---: |']
    for domain, point in domains.items():
        for batch, values in point['batches'].items():
            for method in ('C25-A', 'C25-B'):
                formal, sensitivity = values['formal_ratios'][method], values['shared_block_sensitivity_ratios'][method]
                lines.append(f'| {domain}／{method} | {batch} | {100*formal["saving_vs_R1"]:.4f} | '
                             f'{100*sensitivity["saving_vs_R1"]:.4f} | {sensitivity["relative_MSP"]:.4f} |')
    lines += ['', '共同移除块编号：' + '；'.join(f'{domain}：{point["omitted_block_indices_for_all_five_seeds_methods_and_views"]}'
                                           for domain, point in domains.items()) + '。', '',
              '两域原始均值均含异常长请求，不能仅凭算术通过就视为稳定计算性能。'
              '共同去块点数支持解释异常影响，其证据范围限于这批已测请求。', '',
              '[全部事件／点数及100块来源摘要](events.json) · [Windows睡眠证据](../delivery/windows-sleep-evidence.json) · '
              '[先前60秒描述](../cost-observations/README.md) · '
              '[正式结果](../results.md) · [交付](../delivery/README.md)']
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    binding = {'schema': 'round14-slow-request-publication-v1',
               'source_script': result['source_script'], 'source_script_sha256': result['source_script_sha256'],
               'files': {name: {'sha256': digest(output / name), 'bytes': (output / name).stat().st_size}
                         for name in ('README.md', 'events.json')}}
    with (output / 'publication-binding.json').open('x', encoding='utf-8') as handle:
        json.dump(binding, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'slow_request_evidence': 'complete', 'blocks': len(bindings),
           'events': sum(point['events_count'] for point in domains.values()), 'new_timing': False}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('benchmark', 'audit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    inspect(args.benchmark.resolve(), args.audit.resolve(), args.output.resolve())
