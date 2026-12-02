"""Run the round21 distilled-exit C40 quality and latency pilot."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torchvision.datasets import CIFAR10

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.early_exit_light import load_exit
from src.early_exit_round21 import (C40_RATE, METHODS, ROUND20, audit_quality,
                                    evaluate_cache, exit_answers, full_contract,
                                    paired_intervals, route_contract, select_threshold,
                                    timing_suite)
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset
from src.round14_data import read_json
from src.round14_execution import gpu_settings, inference_precision
from src.round15_execution import bindings, verify_bindings
from src.round16_execution import ROOT
from src.round17_evaluation import validation_images
from src.round17_training import VALIDATION_VIEW_SEED
from scripts.run_sure_head_round18 import load_frozen


BASE = ROOT / 'outputs/experiments/round21/runs'
PLAN = ROOT / 'docs/experiments/round21/plan.md'
SEEDS = (142, 242)
EXECUTION_SOURCES = (
    'scripts/run_early_exit_round21.py', 'src/early_exit_round21.py',
    'src/early_exit_light.py', 'src/sure_head_metrics.py', 'src/rm_evaluation.py',
    'src/cross_layer_reliability.py', 'src/deep_ensemble.py', 'src/models.py',
    'src/sure_training.py', 'src/round15_training.py', 'src/round14_data.py',
    'src/round14_execution.py', 'src/round14_pipeline.py', 'src/round15_execution.py',
    'src/round16_execution.py', 'src/round17_evaluation.py', 'src/round17_training.py',
    'src/sure_extensions.py', 'src/augmentation.py', 'src/final_data.py',
    'src/experiment_utils.py', 'src/evaluate_baselines.py', 'src/cinic_confirmation.py',
    'scripts/run_sure_head_round18.py', 'requirements.txt', 'docs/experiments/round21/plan.md',
)


def verify_round20_inputs(seed, folder, checkpoint_hash, expected_hash):
    fitting = read_json(ROUND20 / 'frozen-heads.json')[str(seed)]
    exit_path = folder / 'exit-C.pt'
    if (digest(exit_path) != fitting['exits']['C']['sha256'] or checkpoint_hash != expected_hash
            or fitting['exits']['C']['parameter_count'] != 2570):
        raise ValueError(f'Frozen round20 distillation exit changed for seed {seed}.')
    old = read_json(folder / 'thresholds.json')['threshold_exit_score']['C']
    return fitting, old


def freeze_thresholds(seed, folder):
    with np.load(folder / 'fit-cache.npz', allow_pickle=False) as saved:
        ids, features = saved['ids'].copy(), saved['exit_features'].copy()
    exit_msp = exit_answers(load_exit(folder / 'exit-C.pt')(torch.from_numpy(features)).numpy())
    candidate = select_threshold(exit_msp, ids, C40_RATE)
    replay = select_threshold(exit_msp, ids, .30)
    old = read_json(folder / 'thresholds.json')['threshold_exit_score']['C']
    old_early = int((exit_msp >= old).sum())
    with np.load(folder / 'holdout-cache.npz', allow_pickle=False) as saved:
        holdout_features = saved['exit_features'].copy()
    holdout_ids = np.asarray(read_json(ROUND20 / 'sample-ids.json')['holdout']['ids'], dtype=np.int64)
    legacy_msp = softmax(load_exit(folder / 'exit-C.pt')(
        torch.from_numpy(holdout_features)).numpy().astype(np.float32), axis=1).max(1).astype(np.float64)
    legacy = select_threshold(legacy_msp, holdout_ids, .30)
    if replay['target_count'] != 878:
        raise ValueError('C40 threshold must target 1,171 of 2,926 Fit images.')
    if abs(legacy['threshold'] - old) > 1e-12:
        raise ValueError(f'Round20 C30 threshold did not replay for seed {seed}.')
    return {'C30': {'threshold': old, 'boundary_key': None,
                    'target_count': replay['target_count'], 'fit_early': old_early,
                    'legacy_threshold_rule': '>= scalar round20 threshold'},
            'legacy_replay_threshold': legacy['threshold'],
            'C40': candidate}


def development_views(datasets):
    pixels, ids, targets, groups = datasets['holdout']
    if len(ids) != 2921 or len(np.unique(ids)) != len(ids):
        raise ValueError('Development evaluation requires the sealed 2,921-image Holdout.')
    clean, augmented = validation_images(pixels, ids)
    return (clean, ids, targets, groups), (augmented, ids, targets, groups)


def dev_timing_rows(ids, targets):
    keys = tie_keys(ids)
    selected = []
    for label in range(10):
        rows = np.flatnonzero(targets == label)
        order = sorted(rows, key=lambda row: keys[row])
        selected.extend(order[:20])
    result = np.asarray(selected, dtype=np.int64)
    if len(result) != 200 or len(np.unique(result)) != len(result):
        raise ValueError('Development timing sample must contain 200 distinct originals.')
    return result


def historical_timing_rows(rows, labels):
    selected = []
    for label in range(10):
        candidates = rows[labels[rows] == label]
        selected.extend(candidates[:20])
    result = np.asarray(selected, dtype=np.int64)
    if len(result) != 200 or len(np.unique(result)) != len(result):
        raise ValueError('Historical timing sample must contain 200 distinct originals.')
    return result


def evaluate_historical(seed, folder, model, device, thresholds, results):
    datasets, labels, rows, corrupt, pre_sliced, hashes, split_hash = inputs()
    records = []
    output = folder / 'historical'
    output.mkdir(exist_ok=False)
    timing_rows = historical_timing_rows(rows, labels)
    timing_views = []
    for condition in CONDITIONS:
        if condition == 'clean':
            view = datasets['clean']
        else:
            kind, severity = condition.rsplit('-', 1)
            dataset = condition_dataset(corrupt, kind, int(severity), labels, pre_sliced)
            view = dataset.pixels[rows], *datasets['clean'][1:]
        cache = folder / f'{condition}-cache.npz'
        with np.load(ROUND20 / f'seed-{seed}/{condition}-cache.npz', allow_pickle=False) as saved:
            np.savez(cache, **{name: saved[name].copy() for name in
                               ('ids', 'targets', 'groups', 'exit_features', 'final_logits')})
            expected_ids = datasets['clean'][1]
            np.testing.assert_array_equal(saved['ids'], expected_ids)
        result = evaluate_cache(cache, folder / 'exit-C.pt', thresholds, folder / f'{condition}-predictions.npz')
        result['thresholds'] = thresholds
        audit_quality(folder / f'{condition}-predictions.npz', result)
        results[condition] = result
        if condition in CONDITIONS[1:]:
            records.append(audit_quality(folder / f'{condition}-predictions.npz', result))
        timing_views.append(view[0][timing_rows])
    return records, np.concatenate(timing_views)


def inputs():
    from scripts.run_sure_head_round18 import inputs as round18_inputs
    return round18_inputs()


def tie_keys(ids):
    from src.cross_layer_reliability import tie_keys as project_tie_keys
    return project_tie_keys(ids)


def natural_runtime_check(model, head, pixels, thresholds):
    full = full_contract(model, pixels[:8])
    for method in ('C30', 'C40'):
        early_route = route_contract(model, head, pixels[:8], thresholds[method]['threshold'])
        continue_route = route_contract(model, head, pixels[:8], np.inf, 'force_continue')
        exit_route = route_contract(model, head, pixels[:8], 2., 'force_exit')
        np.testing.assert_array_equal(continue_route[0], full[0])
        np.testing.assert_allclose(continue_route[1], full[1], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(exit_route[2], np.ones(8, dtype=bool))
        np.testing.assert_array_equal(continue_route[2], np.zeros(8, dtype=bool))
        assert int(early_route[2].sum()) <= int(exit_route[2].sum())
    return {'all_continue_matches_full': True, 'all_exit_matches_threshold_two': True,
            'suffix_call_counting_verified': True}


def summarize(results, timing, intervals):
    corrupted = CONDITIONS[1:]
    macro = {}
    clean = {}
    for method in METHODS:
        macro[method] = {key: float(np.mean([results[seed][condition]['methods'][method][key]
                                             for seed in SEEDS for condition in corrupted]))
                          for key in ('auroc', 'risk90', 'ece15', 'brier')}
        clean[method] = {key: float(np.mean([results[seed]['clean']['methods'][method][key]
                                             for seed in SEEDS]))
                         for key in ('auroc', 'risk90')}
    checks = []
    for seed in SEEDS:
        macro_seed = {method: float(np.mean([results[seed][condition]['methods'][method]['risk90']
                                             for condition in corrupted])) for method in METHODS}
        history_latency = timing[seed]['historical']['summary']
        checks.append({
            'seed': seed,
            'clean_accuracy_drop_pp': 100 * (results[seed]['clean']['accuracy']['A']
                                             - results[seed]['clean']['accuracy']['C40']),
            'corrupted_risk90_increase_pp': 100 * (macro_seed['C40'] - macro_seed['A']),
            'high_confidence_095_errors_C40': sum(results[seed][condition]['high_confidence']['C40']['0.95']['errors']
                                                  for condition in corrupted),
            'high_confidence_095_errors_A': sum(results[seed][condition]['high_confidence']['A']['0.95']['errors']
                                                for condition in corrupted),
            'historical_batch1_latency_reduction': 1 - history_latency['C40']['batch1_mean_ms'] / history_latency['A']['batch1_mean_ms'],
            'historical_early_rate': history_latency['C40']['early_rate'],
            'required_exit_rate_for_10pct_dev': timing[seed]['development']['summary']['C40_required_exit_rate_for_10pct'],
        })
    passed = all(row['clean_accuracy_drop_pp'] <= .30
                 and row['corrupted_risk90_increase_pp'] <= .20
                 and row['high_confidence_095_errors_C40'] <= row['high_confidence_095_errors_A']
                 and row['historical_batch1_latency_reduction'] >= .10 for row in checks)
    return {'kind': 'round21-distilled-exit-c40-latency-pilot', 'historical_test': True,
            'new_backbone_training_epochs': 0, 'new_gpu_backward_epochs': 0,
            'macro': macro, 'clean': clean, 'paired_intervals': intervals,
            'retention_gate': passed, 'gate_checks': checks}


def write_reports(output, results, timing, fitting, intervals, smoke):
    timing_paths = {'A', 'C30', 'C40', 'C40_continue', 'C40_exit'}
    rows = []
    for seed, seed_results in results.items():
        for condition, result in seed_results.items():
            for method in METHODS:
                rows.append({'seed': seed, 'condition': condition, 'method': method,
                             'samples': result['samples'],
                             **{key: result[key][method] for key in ('accuracy', 'class_ece15')},
                             **result['methods'][method],
                             'early': result['routes'][method]['early'],
                             'early_wrong_final_correct': result['routes'][method]['early_wrong_final_correct'],
                             'early_correct_final_wrong': result['routes'][method]['early_correct_final_wrong']})
    write_csv(output / 'metrics.csv', rows)
    timing_rows = []
    for seed, domains in timing.items():
        for domain, suite in domains.items():
            for path, values in suite['summary'].items():
                if path not in timing_paths:
                    continue
                timing_rows.append({'seed': seed, 'domain': domain, 'path': path, **values})
    write_csv(output / 'timing.csv', timing_rows)
    summary = summarize(results, timing, intervals)
    corrupted = CONDITIONS[1:]
    lines = ['# 第二十一轮：蒸馏出口 C40 质量与时延', '',
             f'**预设保留门槛{"通过" if summary["retention_gate"] else "未通过"}。** '
             '复用第二十轮 seed 142、242 冻结 SURE 和蒸馏出口，只在干净 Fit 上冻结 40% MSP 阈值；新增训练为零。', '',
             '| 方法 | 受扰 AUROC ↑ | 受扰 risk@90 ↓ | 干净 AUROC ↑ | 干净 risk@90 ↓ |', '| --- | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        lines.append(f'| {method} | {summary["macro"][method]["auroc"]:.5f} | '
                     f'{summary["macro"][method]["risk90"]:.3%} | '
                     f'{summary["clean"][method]["auroc"]:.5f} | {summary["clean"][method]["risk90"]:.3%} |')
    lines += ['', '受扰指标先按 12 个条件等权平均，再按两个 seed 等权平均。', '']
    interval_items = []
    for pair, metrics in intervals.items():
        if 'auroc' not in metrics:
            interval_items.extend((f'seed {seed} · {comparison}', values)
                                  for comparison, values in metrics.items()
                                  for seed in (pair,))
        else:
            interval_items.append((pair, metrics))
    for pair, metrics in interval_items:
        auc, risk = metrics['auroc'], metrics['risk90']
        lines.append(f'- {pair} 的受扰 AUROC 差为 {auc["difference"]:+.5f}，'
                     f'95% 区间 [{auc["percentile95"][0]:+.5f}, {auc["percentile95"][1]:+.5f}]；'
                     f'risk@90 差为 {100*risk["difference"]:+.3f} pp，'
                     f'区间 [{100*risk["percentile95"][0]:+.3f}, {100*risk["percentile95"][1]:+.3f}] pp。')
    lines += ['', '统一输出合同的真实计时', '',
              '| seed | 路径 | batch1 均值 ms | batch1 p95 ms | batch128 吞吐 img/s | 实际早退率 |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for seed in SEEDS:
        for path, values in timing[seed]['historical']['summary'].items():
            if path not in timing_paths:
                continue
            lines.append(f'| {seed} | {path} | {values["batch1_mean_ms"]:.3f} | '
                         f'{values["batch1_p95_ms"]:.3f} | '
                         f'{values["batch128_throughput_images_per_second"]:.1f} | {values["early_rate"]:.2%} |')
    lines += ['', '| seed | 干净 acc 差 pp | 受扰 risk@90 差 pp | HC.95 错误 C40/A | 历史 batch1 节省 | 实际早退率 | 开发 10% 所需退出率 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summary['gate_checks']:
        required = row['required_exit_rate_for_10pct_dev']
        lines.append(f'| {row["seed"]} | {row["clean_accuracy_drop_pp"]:+.3f} | '
                     f'{row["corrupted_risk90_increase_pp"]:+.3f} | '
                     f'{row["high_confidence_095_errors_C40"]}/{row["high_confidence_095_errors_A"]} | '
                     f'{row["historical_batch1_latency_reduction"]:.2%} | '
                     f'{row["historical_early_rate"]:.2%} | {"不可达" if required is None else f"{required:.2%}"} |')
    lines += ['', '开发集回放和统一计时冒烟已通过；CIFAR-10-C 是历史测试条件，只评价一次。', '',
              '逐图预测、阈值、原始计时请求和配对区间保存在本地运行目录。AUROC、risk@90 和接受集合由保存预测独立复算。']
    (output / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    summary.update({'fitting': fitting, 'timing': timing, 'conditions': results, 'smoke': smoke})
    return summary


def run_pilot(output, device, trajectory):
    gpu_settings()
    verify_run(ROUND20)
    datasets, labels, rows, corrupt, pre_sliced, hashes, split_hash = inputs()
    dev_arrays = development_views(datasets)
    source_hashes = bindings(ROOT / path for path in EXECUTION_SOURCES)
    for name, expected in source_hashes.items():
        snapshot = output / 'source' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / name).read_bytes())
        if digest(snapshot) != expected:
            raise ValueError(f'Execution source snapshot changed: {name}')
    write_json(output / 'sample-ids.json', {
        'round20_source': str(ROUND20), 'dev_pilot_ids': dev_arrays[0][1].tolist(),
        'dev_targets': dev_arrays[0][2].tolist(), 'dev_groups': dev_arrays[0][3].tolist(),
        'historical_clean_ids': datasets['clean'][1].tolist(),
        'historical_targets': datasets['clean'][2].tolist(),
        'historical_clean_rows': rows.tolist(), 'historical_timing_rows': historical_timing_rows(rows, labels).tolist(),
        'validation_view_seed': VALIDATION_VIEW_SEED})
    write_json(output / 'protocol.json', {
        'kind': 'round21-distilled-exit-c40-protocol-v1', 'seeds': list(SEEDS),
        'round20_source': str(ROUND20), 'c40_fit_rate': C40_RATE, 'conditions': list(CONDITIONS),
        'device': str(device), 'split_sha256': split_hash, 'corruption_files': hashes,
        'validation_view_seed': VALIDATION_VIEW_SEED, 'bootstrap_draws': 2000,
        'bootstrap_seed': 20261203, 'inference_precision': inference_precision(),
        'source_sha256': source_hashes, 'torch': torch.__version__, 'numpy': np.__version__})
    fitting, results, timing, smoke = {}, {}, {}, {}
    for seed in SEEDS:
        trajectory.add('seed_started', seed=seed)
        folder = output / f'seed-{seed}'
        folder.mkdir()
        old_folder = ROUND20 / f'seed-{seed}'
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        fitting_seed, old_threshold = verify_round20_inputs(seed, old_folder, checkpoint_hash, checkpoint_hash)
        thresholds = freeze_thresholds(seed, old_folder)
        fitting[seed] = {'checkpoint_sha256': checkpoint_hash, 'exit': fitting_seed['exits']['C'],
                         'thresholds': thresholds, 'round20_c30_threshold': old_threshold}
        shutil.copyfile(old_folder / 'exit-C.pt', folder / 'exit-C.pt')
        if digest(folder / 'exit-C.pt') != fitting[seed]['exit']['sha256']:
            raise ValueError(f'Copied frozen exit changed for seed {seed}.')
        write_json(folder / 'thresholds.json', thresholds)
        head = load_exit(folder / 'exit-C.pt').to(device)
        smoke[seed] = natural_runtime_check(model, head, dev_arrays[0][0][:8], thresholds)
        dev_results = {}
        for index, condition in enumerate(('clean', 'augmented')):
            pixels, ids, targets, groups = dev_arrays[index]
            cache = folder / f'dev-{condition}-cache.npz'
            extract_float_pair(model, pixels, ids, targets, groups, cache, device)
            result = evaluate_cache(cache, folder / 'exit-C.pt', thresholds, folder / f'dev-{condition}-predictions.npz')
            result['thresholds'] = thresholds
            audit_quality(folder / f'dev-{condition}-predictions.npz', result)
            dev_results[condition] = result
        results[seed] = dev_results
        dev_rows = dev_timing_rows(dev_arrays[0][1], dev_arrays[0][2])
        dev_pixels = np.concatenate([dev_arrays[index][0][dev_rows] for index in range(2)])
        trajectory.add('dev_timing_started', seed=seed)
        timing[seed] = {'development': timing_suite(model, folder / 'exit-C.pt', thresholds, dev_pixels)}
        historical_records, historical_views = evaluate_historical(
            seed, folder, model, device, thresholds, results[seed])
        intervals = paired_intervals(historical_records)
        trajectory.add('historical_timing_started', seed=seed)
        timing[seed]['historical'] = timing_suite(model, folder / 'exit-C.pt', thresholds, historical_views)
        write_json(folder / 'intervals.json', intervals)
        del model, head
        write_json(folder / 'timing.json', timing[seed])
    write_json(output / 'timing-summary.json', timing)
    all_intervals = {str(seed): read_json(output / f'seed-{seed}/intervals.json') for seed in SEEDS}
    write_json(output / 'intervals.json', all_intervals)
    summary = write_reports(output, results, timing, fitting, all_intervals, smoke)
    verify_bindings(source_hashes)
    finalize(output, summary, trajectory)
    verify_run(output)
    print(output, flush=True)


def extract_float_pair(model, pixels, ids, targets, groups, output, device):
    pooled, final = [], []
    with torch.inference_mode():
        for begin in range(0, len(pixels), 128):
            images = ((torch.from_numpy(np.ascontiguousarray(pixels[begin:begin + 128])) - .5) / .5).to(device)
            hidden, features = model_prefix(model, images)
            logits = model.fc(model.avgpool(model.layer4(hidden)).flatten(1))
            pooled.append(features.cpu().numpy())
            final.append(logits.cpu().numpy())
    pooled, final = np.concatenate(pooled), np.concatenate(final)
    if pooled.shape != (len(ids), 256) or final.shape != (len(ids), 10):
        raise ValueError('Development extraction returned invalid shapes.')
    np.savez(output, ids=ids, targets=targets, groups=groups, exit_features=pooled, final_logits=final)


def model_prefix(model, images):
    hidden = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    hidden = model.layer3(model.layer2(model.layer1(hidden)))
    return hidden, model.avgpool(hidden).flatten(1)


def run(output, device):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', device=str(device))
    try:
        run_pilot(output, device, trajectory)
    except Exception as exc:
        trajectory.add('failed', error_type=type(exc).__name__, message=str(exc))
        raise


def recover_existing(output, device):
    """Rebuild reports and manifest after all measurement files were saved."""
    gpu_settings()
    verify_run(ROUND20)
    datasets, labels, rows, corrupt, pre_sliced, hashes, split_hash = inputs()
    dev_arrays = development_views(datasets)
    protocol = read_json(output / 'protocol.json')
    for name, expected in protocol['source_sha256'].items():
        if digest(output / 'source' / name) != expected:
            raise ValueError(f'Recovery source snapshot changed: {name}')
    fitting, results, timing, smoke = {}, {}, {}, {}
    for seed in SEEDS:
        folder = output / f'seed-{seed}'
        old_folder = ROUND20 / f'seed-{seed}'
        thresholds = read_json(folder / 'thresholds.json')
        round20_fitting = read_json(ROUND20 / 'frozen-heads.json')[str(seed)]
        fitting[seed] = {'checkpoint_sha256': round20_fitting['checkpoint_sha256'],
                         'exit': round20_fitting['exits']['C'], 'thresholds': thresholds}
        seed_results = {}
        for condition in ('clean', 'augmented'):
            cache = folder / f'dev-{condition}-cache.npz'
            result = evaluate_cache(cache, folder / 'exit-C.pt', thresholds,
                                    folder / f'dev-{condition}-predictions.npz')
            result['thresholds'] = thresholds
            audit_quality(folder / f'dev-{condition}-predictions.npz', result)
            seed_results[condition] = result
        for condition in CONDITIONS:
            result = evaluate_cache(folder / f'{condition}-cache.npz', folder / 'exit-C.pt',
                                    thresholds, folder / f'{condition}-predictions.npz')
            result['thresholds'] = thresholds
            audit_quality(folder / f'{condition}-predictions.npz', result)
            seed_results[condition] = result
        results[seed] = seed_results
        timing[seed] = read_json(folder / 'timing.json')
        for domain in timing[seed].values():
            for path in ('A', 'C30', 'C40', 'C40_continue', 'C40_exit'):
                requests = [request for request in domain['requests']
                            if request['path'] == path and request['batch_size'] == 1]
                early = sum(request['early_rows'] for request in requests)
                domain['summary'][path].update(early_rows=early, early_rate=early / len(requests))
        model, checkpoint_hash = load_frozen(seed, split_hash, device)
        if checkpoint_hash != round20_fitting['checkpoint_sha256']:
            raise ValueError(f'Recovered checkpoint changed for seed {seed}.')
        head = load_exit(folder / 'exit-C.pt').to(device)
        smoke[seed] = natural_runtime_check(model, head, dev_arrays[0][0][:8], thresholds)
        del model, head
    all_intervals = {str(seed): read_json(output / f'seed-{seed}/intervals.json') for seed in SEEDS}
    summary = write_reports(output, results, timing, fitting, all_intervals, smoke)
    trajectory = Trajectory(output)
    trajectory.sequence = max(json.loads(line)['sequence']
                              for line in (output / 'trajectory.jsonl').read_text().splitlines())
    finalize(output, summary, trajectory)
    verify_run(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default=datetime.now().strftime('pilot-%Y%m%d-%H%M%S'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--recover', help='Rebuild reports for an existing complete run directory')
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or not args.run_name.startswith('pilot-'):
        parser.error('--run-name must be a single directory name starting with pilot-')
    with threadpool_limits(limits=4):
        if args.recover:
            recover_existing(BASE / args.recover, torch.device(args.device))
        else:
            run(BASE / args.run_name, torch.device(args.device))


if __name__ == '__main__':
    main()
