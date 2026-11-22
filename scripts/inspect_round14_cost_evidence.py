"""Explain retained timing anomalies with a shared-block point sensitivity check."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.cinic_confirmation import digest
from src.round14_data import read_json
from src.round14_execution import ROOT, verify_completed


METHODS = ('MSP', 'Margin', 'DOCTOR', 'Deep Ensemble', 'RM-Clean', 'R0',
           'R1-A', 'R1-B', 'C25-A', 'C25-B')
DOMAINS = ('cinic-valid', 'stl')


def ratios(means):
    return {name: {'relative_MSP': means[name] / means['MSP'],
                   'saving_vs_R1': 1 - means[name] / means['R1-' + name[-1]]}
            for name in ('C25-A', 'C25-B')}


def inspect(benchmark, audit, output):
    complete, checked = verify_completed(benchmark), verify_completed(audit)
    if (checked.get('pass') is not True
            or checked['cost_summary_sha256'] != digest(benchmark / 'summary.json')
            or complete['blocks'] != 100 or complete['processes'] != 20
            or complete['methods'] != list(METHODS)):
        raise ValueError('Cost observations require the passing complete fixed-workload audit.')
    if output.resolve() != (ROOT / 'docs/experiments/round14/cost-observations').resolve() or output.exists():
        raise ValueError('Create new cost-observation evidence without replacing existing bytes.')
    bindings, domains = {}, {}
    for domain in DOMAINS:
        sums = np.zeros((5, 10, len(METHODS), 2), np.float64)
        counts = np.zeros_like(sums, dtype=np.int64)
        long, longest_ms = [], 0.
        for group in range(1, 6):
            for block in range(10):
                process = block // 5
                folder = benchmark / domain / f'group-{group}/process-{process}/block-{block}'
                source = folder / 'raw.csv'
                receipt = read_json(folder / 'receipt.json')
                checksum = digest(source)
                if receipt['files_sha256']['raw.csv'] != checksum:
                    raise ValueError('Timing observations differ from their original block receipt.')
                bindings[source.relative_to(ROOT).as_posix()] = checksum
                row_count = 0
                with source.open(encoding='utf-8', newline='') as handle:
                    for row in csv.DictReader(handle):
                        row_count += 1
                        if (int(row['group']) != group or int(row['block']) != block
                                or int(row['process']) != process):
                            raise ValueError('Timing observation is detached from its fixed block.')
                        duration = float(row['milliseconds'])
                        if not np.isfinite(duration) or duration <= 0:
                            raise ValueError('Timing observation must be finite and positive.')
                        method, batch = METHODS.index(row['method']), int(row['batch'])
                        if batch not in (1, 128):
                            raise ValueError('Unexpected cost batch size.')
                        batch_index = int(batch == 128)
                        sums[group - 1, block, method, batch_index] += duration
                        counts[group - 1, block, method, batch_index] += 1
                        longest_ms = max(longest_ms, duration)
                        if duration > 60000:
                            long.append({'group': group, 'block': block, 'process': process,
                                         'source': source.relative_to(ROOT).as_posix(), 'row': row})
                if row_count != receipt['rows']:
                    raise ValueError('Observed block cardinality differs from its retained receipt.')
        omitted = sorted({item['block'] for item in long})
        retained = [block for block in range(10) if block not in omitted]
        if not retained:
            raise ValueError('No complete timing blocks remain for the descriptive sensitivity check.')
        batches = {}
        for index, batch in enumerate((1, 128)):
            original_means = sums[..., index].sum((0, 1)) / counts[..., index].sum((0, 1))
            observed = complete['domains'][domain]['aggregate']
            np.testing.assert_allclose(original_means,
                [observed[method][str(batch)]['mean_ms'] for method in METHODS], rtol=1e-12, atol=1e-10)
            shared_counts = counts[:, retained, :, index]
            if np.any(shared_counts.sum((0, 1)) == 0):
                raise ValueError('Every method must retain the identical shared block set.')
            means = sums[:, retained, :, index].sum((0, 1)) / shared_counts.sum((0, 1))
            original_dict, kept_dict = [dict(zip(METHODS, values.tolist()))
                                        for values in (original_means, means)]
            batches[str(batch)] = {
                'formal_mean_ms': original_dict, 'shared_block_sensitivity_mean_ms': kept_dict,
                'formal_ratios': ratios(original_dict), 'shared_block_sensitivity_ratios': ratios(kept_dict),
                'formal_requests_per_method': dict(zip(METHODS, counts[..., index].sum((0, 1)).tolist())),
                'sensitivity_requests_per_method': dict(zip(METHODS, shared_counts.sum((0, 1)).tolist())),
            }
        domains[domain] = {
            'long_requests': long, 'long_request_count': len(long), 'maximum_request_seconds': longest_ms / 1000,
            'omitted_block_indices_for_all_five_seeds_methods_and_views': omitted,
            'retained_block_indices': retained, 'batches': batches,
            'formal_comparisons': complete['comparisons'][domain],
        }
    result = {
        'schema': 'round14-retained-cost-observation-sensitivity-v1',
        'cost_summary_sha256': digest(benchmark / 'summary.json'),
        'cost_audit_summary_sha256': digest(audit / 'summary.json'),
        'source_script': Path(__file__).relative_to(ROOT).as_posix(),
        'source_script_sha256': digest(Path(__file__)), 'raw_block_csv_sha256': bindings,
        'domains': domains, 'long_duration_observation_threshold_ms': 60000,
        'formal_data_changed': False, 'post_hoc_point_sensitivity': True,
        'new_timing': False, 'new_bootstrap': False,
        'sensitivity_policy': 'Omit every block index containing a duration above 60 seconds '
                              'from all five seeds, all methods and both views within that domain; '
                              'point means and ratios only; no new confirmatory interval or gate.',
        'cause_of_long_durations': 'The CINIC R1-A long request matches the confirmed Windows sleep duration; see the separately bound delivery/windows-sleep-evidence.json. Other causes require separate evidence.',
    }
    output.mkdir(parents=True)
    with (output / 'observations.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    lines = ['# 第十四轮成本异常与解释', '',
             '正式成本保留全部原始请求、20进程／100块及预定区间。'
             '本页从完成且独立审计通过的原始CSV复核异常耗时的影响；不改变正式产物或判据。', '',
             'CINIC首组完整R1-A曾记录约22,303.5秒的单图请求。补查Windows新型待机事件后，'
             '确认同期睡眠22,303.757367秒，与该请求仅差约0.22秒；此前只查传统休眠事件时未找到记录。'
             '这种记录会影响原始均值和节省比例。数值审计确认原值、统计与决定一致，'
             '不能据此证明原始均值代表稳定计算性能。全部超过60秒的记录如下。', '',
             '| 域 | 组／块 | 方法 | batch | 请求秒数 |', '| --- | --- | --- | ---: | ---: |']
    for domain, point in domains.items():
        for item in point['long_requests']:
            row = item['row']
            lines.append(f'| {domain} | {item["group"]}／{item["block"]} | {row["method"]} | '
                         f'{row["batch"]} | {float(row["milliseconds"])/1000:.4f} |')
    lines += ['', '为区分该异常与常规计算开销，补做事后整块敏感性分析：'
              '某域有超过60秒请求的块编号，从该域全部五组seed、所有方法和两视图共同移除。'
              '只复算点均值和比例，未重测或重抽区间；这些点数不替代正式判据。', '',
              '| 域／版本 | batch | 正式均值节省 % | 共同去块后节省 % | 去块后相对MSP |',
              '| --- | ---: | ---: | ---: | ---: |']
    for domain, point in domains.items():
        for batch, entry in point['batches'].items():
            for method in ('C25-A', 'C25-B'):
                raw, sensitivity = entry['formal_ratios'][method], entry['shared_block_sensitivity_ratios'][method]
                lines.append(f'| {domain}／{method} | {batch} | {100*raw["saving_vs_R1"]:.4f} | '
                             f'{100*sensitivity["saving_vs_R1"]:.4f} | {sensitivity["relative_MSP"]:.4f} |')
    lines += ['', '移除的共同块编号：' + '；'.join(
        f'{domain}：{point["omitted_block_indices_for_all_five_seeds_methods_and_views"]}'
        for domain, point in domains.items()) + '。未发现长请求的域保留所有块。', '',
        '[完整观察、点数与来源SHA-256](observations.json) · [正式结果](../results.md) · '
        '[原始异常凭证](../delivery/observed-cost-duration.json) · '
        '[后续Windows睡眠证据](../delivery/windows-sleep-evidence.json) · [交付](../delivery/README.md)']
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (output / 'publication-binding.json').open('x', encoding='utf-8') as handle:
        json.dump({'schema': 'round14-cost-observation-publication-v1',
                   'source_script': result['source_script'], 'source_script_sha256': result['source_script_sha256'],
                   'files': {name: {'sha256': digest(output / name), 'bytes': (output / name).stat().st_size}
                             for name in ('README.md', 'observations.json')}},
                  handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'cost_observations': 'complete', 'raw_blocks': len(bindings),
           'long_requests': sum(point['long_request_count'] for point in domains.values()),
           'formal_data_changed': False}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('benchmark', 'audit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    inspect(args.benchmark.resolve(), args.audit.resolve(), args.output.resolve())
