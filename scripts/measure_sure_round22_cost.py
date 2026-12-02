"""Measure sealed round22 training and frozen full-model inference cost."""

import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.cinic_confirmation import digest
from src.cross_layer_reliability import tie_keys
from src.evaluate_baselines import write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS
from src.round14_data import read_json
from src.round14_execution import gpu_settings, inference_precision
from src.round15_execution import ROOT, WakeGuard, bindings, verify_bindings
from src.round19_evaluation import evaluation_inputs
from src.sure_training import build_sure

RUN = ROOT / "outputs/experiments/round22/runs/pilot-20261202-v2"
SEEDS = (142, 242)
METHODS = ("sure", "pair", "pair_asymmetric")
HISTORY_CONDITIONS = ("test-clean", *CONDITIONS[1:])
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261202
EXECUTION_SOURCES = (
    "scripts/measure_sure_round22_cost.py",
    "src/round19_evaluation.py",
    "src/sure_training.py",
    "src/round14_execution.py",
    "src/round15_execution.py",
    "src/final_data.py",
    "src/experiment_utils.py",
    "src/evaluate_baselines.py",
    "src/cross_layer_reliability.py",
    "src/cinic_confirmation.py",
)


def training_cost():
    """Read sealed per-epoch wall time and CUDA peaks without rerunning training."""
    result = {}
    for seed in SEEDS:
        for method in METHODS:
            folder = RUN / "training" / method / f"seed-{seed}"
            summary = verify_run(folder)
            history = read_json(folder / "history.json")
            epochs = tuple(history)
            if (summary["seed"] != seed or summary["variant"] != method
                    or summary["epochs"] != 60 or len(epochs) != 60
                    or [row["epoch"] for row in epochs] != list(range(1, 61))):
                raise ValueError(f"Incomplete or nonsequential history: {method}/{seed}")
            seconds = np.asarray([row["seconds"] for row in epochs], dtype=np.float64)
            if not np.isfinite(seconds).all() or (seconds <= 0).any():
                raise ValueError(f"Invalid sealed epoch timing: {method}/{seed}")
            online = seconds[:36]
            swa = seconds[36:]
            result[f"{method}/{seed}"] = {
                "training_seconds": float(summary["training_seconds"]),
                "epoch_seconds_sum": float(seconds.sum()),
                "epoch_seconds_mean": float(seconds.mean()),
                "online_median_seconds": float(np.median(online)),
                "swa_median_seconds": float(np.median(swa)),
                "peak_cuda_allocated_gib": summary["peak_cuda_allocated_bytes"] / 2**30,
                "peak_cuda_reserved_gib": summary["peak_cuda_reserved_bytes"] / 2**30,
                "parameter_count": summary["parameter_count"],
            }
    reference = result["sure/142"]
    if any(row["parameter_count"] != reference["parameter_count"] for row in result.values()):
        raise ValueError("Parameter count changed across variants")
    return result


def balanced_rows(ids, targets):
    if len(ids) != 2000 or len(np.unique(ids)) != len(ids):
        raise ValueError("Timing must draw from the sealed 2,000 distinct test originals")
    keys = np.asarray(tie_keys(ids))
    selected = []
    for label in range(10):
        candidates = np.flatnonzero(targets == label)
        selected.extend(sorted(candidates, key=lambda row: keys[row])[:20])
    result = np.asarray(selected, dtype=np.int64)
    if len(result) != 200 or len(np.unique(result)) != len(result):
        raise ValueError("Expected 200 distinct class-balanced timing originals")
    return result


def timing_views(inputs):
    pixels_list = []
    original_ids = None
    targets = None
    groups = None
    rows = None
    for index, name in enumerate(HISTORY_CONDITIONS):
        pixels, ids, labels, image_groups = inputs[name]
        if original_ids is None:
            original_ids, targets, groups = ids, labels, image_groups
            rows = balanced_rows(ids, labels)
        else:
            np.testing.assert_array_equal(ids, original_ids)
            np.testing.assert_array_equal(labels, targets)
            np.testing.assert_array_equal(image_groups, groups)
        values = np.asarray(pixels)
        if values.dtype == np.uint8 and values.shape[1:] == (32, 32, 3):
            values = np.ascontiguousarray(values.transpose(0, 3, 1, 2))
        elif values.dtype == np.uint8 and values.shape[1:] == (3, 32, 32):
            pass
        elif values.dtype == np.float32 and values.shape[1:] == (3, 32, 32):
            pass
        else:
            raise ValueError(f"Unsupported {name} timing pixel layout: {values.dtype} {values.shape}")
        if values.dtype == np.uint8:
            values = values.astype(np.float32) / 255.0
        pixels_list.append(np.ascontiguousarray(values[rows]))
    views = np.concatenate(pixels_list).astype(np.float32, copy=False)
    if views.shape != (13 * len(rows), 3, 32, 32) or not np.isfinite(views).all():
        raise ValueError("Invalid timing workload")
    return views, original_ids[rows], targets[rows], rows


def contract(model, pixels, device):
    values = np.asarray(pixels)
    if values.dtype != np.float32 or values.shape[1:] != (3, 32, 32):
        raise ValueError("Contract requires CHW float32 pixels")
    images = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    images = (images - 0.5) / 0.5
    logits = model(images)
    return logits.float().cpu().numpy()


def verify_contract(models, views, device):
    probe = views[:8]
    outputs = {}
    for name, model in models.items():
        logits = contract(model, probe, device)
        if logits.shape != (len(probe), 10) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid full-model output: {name}")
        outputs[name] = logits
    return outputs


def timing_suite(model, views, device, warmup_batches, repeats, smoke=False):
    throughput_size = 8 if smoke else 128
    batches = {
        1: [(index, min(index + 1, len(views))) for index in range(0, len(views), 1)],
        throughput_size: [(begin, min(len(views), begin + throughput_size))
                          for begin in range(0, len(views), throughput_size)],
    }
    for size in (1, throughput_size):
        for index in range(warmup_batches):
            begin, end = batches[size][index % len(batches[size])]
            contract(model, views[begin:end], device)
    records = []
    for repeat in range(repeats):
        for size in (1, throughput_size):
            for begin, end in batches[size]:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = perf_counter()
                contract(model, views[begin:end], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                records.append({"batch_size": size, "repeat": repeat, "begin": begin,
                                "end": end, "rows": int(end - begin),
                                "seconds": perf_counter() - started})
    summary = timing_summary(records, smoke)
    summary["requests"] = records
    return summary


def timing_summary(records, smoke=False):
    rows = np.asarray([row["rows"] for row in records], dtype=np.int64)
    sizes = np.asarray([row["batch_size"] for row in records], dtype=np.int64)
    seconds = np.asarray([row["seconds"] for row in records], dtype=np.float64)
    if (seconds <= 0).any() or (rows <= 0).any():
        raise ValueError("Invalid timing request")
    if smoke:
        required = ((sizes == 1) | (sizes == 8))
    else:
        required = ((sizes == 1) | (sizes == 128))
    if not required.all():
        raise ValueError("Unexpected timing batch sizes")
    batch1 = seconds[sizes == 1]
    throughput_mask = sizes == (8 if smoke else 128)
    throughput_rows = int(rows[throughput_mask].sum())
    if throughput_rows == 0:
        raise ValueError("Missing throughput requests")
    throughput_seconds = float(seconds[throughput_mask].sum())
    return {
        "batch1_mean_ms": float(batch1.mean() * 1000.0),
        "batch1_p95_ms": float(np.percentile(batch1, 95) * 1000.0),
        "batch1_requests": int(len(batch1)),
        "throughput_images_per_second": float(throughput_rows / throughput_seconds),
        "throughput_requests": int(throughput_mask.sum()),
        "throughput_rows": throughput_rows,
    }


def paired_timing_intervals(reference_records, candidate_records, targets):
    """Stratified bootstrap over the 200 timing originals and their 13 views."""
    if any(row["batch_size"] != 1 for row in candidate_records) or any(
            row["batch_size"] != 1 for row in reference_records):
        raise ValueError("Paired batch1 intervals require batch1 requests only")
    group_targets = targets
    unique = np.unique(group_targets)
    labels = np.empty(len(candidate_records), dtype=np.int64)
    for index, row in enumerate(candidate_records):
        image_index = row["begin"] // 13
        labels[index] = targets[image_index]
    if not np.isin(unique, labels).all() or len(labels) != len(candidate_records):
        raise ValueError("Timing labels do not align with requests")
    candidate_rows = np.asarray([row["seconds"] for row in candidate_records], dtype=np.float64)
    reference_rows = np.asarray([row["seconds"] for row in reference_records], dtype=np.float64)
    if candidate_rows.size != reference_rows.size:
        raise ValueError("Paired timing requires identical request sequences")
    alignment = [(row["repeat"], row["begin"], row["end"]) for row in candidate_records]
    if alignment != [(row["repeat"], row["begin"], row["end"]) for row in reference_records]:
        raise ValueError("Paired timing request sequences differ")
    delta = candidate_rows - reference_rows
    original_index = np.asarray([row["begin"] // 13 for row in candidate_records], dtype=np.int64)
    sums = np.bincount(original_index, weights=delta, minlength=len(targets))
    if len(sums) != len(targets) or (np.bincount(original_index, minlength=len(targets)) == 0).any():
        raise ValueError("Batch1 requests do not cover exactly the declared originals")
    requests_per_original = len(candidate_records) / len(targets)
    if not requests_per_original.is_integer() or requests_per_original < 1:
        raise ValueError("Batch1 requests must repeat each original equally")
    sums = sums / requests_per_original
    group_labels = group_targets
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((BOOTSTRAP_DRAWS + 1, len(sums)), dtype=np.float64)
    for label in unique:
        columns = np.flatnonzero(group_labels == label)
        weights[1:, columns] = rng.multinomial(
            len(columns), np.full(len(columns), 1.0 / len(columns)), BOOTSTRAP_DRAWS)
    samples = weights @ sums / np.maximum(weights.sum(1), 1.0)
    return {
        "mean_difference_seconds": float(delta.mean()),
        "percentile95_seconds": np.quantile(samples[1:], [0.025, 0.975]).tolist(),
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
    }


def recover(source, output):
    """Recompute paired intervals from sealed raw requests without GPU timing."""
    import csv
    import shutil

    if output.exists():
        raise FileExistsError("Recovery output must be fresh")
    output.mkdir(parents=True)
    trajectory = Trajectory(output)
    trajectory.add("recovery_started", source=str(source))
    try:
        with (source / "timing-requests.csv").open(encoding="utf-8", newline="") as handle:
            parsed = [{"seed": int(row["seed"]), "method": row["method"],
                       "batch_size": int(row["batch_size"]), "repeat": int(row["repeat"]),
                       "begin": int(row["begin"]), "end": int(row["end"]),
                       "rows": int(row["rows"]), "seconds": float(row["seconds"])}
                      for row in csv.DictReader(handle)]
        workload = read_json(source / "sample-ids.json")
        targets = np.asarray(workload["targets"], dtype=np.int64)
        if len(targets) != 200 or len(np.unique(targets)) != 10:
            raise ValueError("Recovery requires the sealed 200-original timing workload")
        training = read_json(source / "training-cost.json")
        timing = read_json(source / "timing-summary.json")
        protocol = read_json(source / "protocol.json")
        intervals = {}
        for seed in SEEDS:
            reference = sorted((row for row in parsed if row["seed"] == seed and row["method"] == "sure"
                                and row["batch_size"] == 1),
                               key=lambda row: (row["repeat"], row["begin"]))
            if len(reference) != workload["views"] * protocol["repeats"]:
                raise ValueError(f"Sealed batch1 requests are incomplete for sure/{seed}")
            for method in METHODS[1:]:
                candidate = sorted((row for row in parsed if row["seed"] == seed and row["method"] == method
                                    and row["batch_size"] == 1),
                                   key=lambda row: (row["repeat"], row["begin"]))
                intervals[f"{seed}/{method}"] = paired_timing_intervals(reference, candidate, targets)
        for name in ("protocol.json", "sample-ids.json", "training-cost.json",
                     "timing-summary.json", "timing-requests.csv"):
            shutil.copyfile(source / name, output / name)
        write_json(output / "timing-intervals.json", intervals)
        write_report(output, training, timing, intervals, workload, protocol)
        source_hashes = bindings(ROOT / name for name in EXECUTION_SOURCES)
        source_dir = output / "source"
        source_dir.mkdir()
        for name, expected in source_hashes.items():
            snapshot = source_dir / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
            if digest(snapshot) != expected:
                raise ValueError(f"Recovery source snapshot changed: {name}")
        trajectory.add("intervals_recomputed", comparisons=len(intervals))
        summary = {"kind": "round22-frozen-cost-recovery", "source": str(source),
                   "training": training, "timing": timing, "intervals": intervals,
                   "workload": {"views": workload["views"], "originals": workload["originals"],
                                "conditions": workload["conditions"]}}
        finalize(output, summary, trajectory)
        verify_run(output)
        print(output, flush=True)
    except Exception as exc:
        trajectory.add("failed", error_type=type(exc).__name__, message=str(exc))
        raise


def write_report(output, training, timing, intervals, workload, protocol):
    lines = ["# Round 22 实际开销测量", "",
             "训练开销来自六份封存 history 的逐轮总和；推理开销在同一 GPU、精度和 CPU 输入到 CPU 输出合同下实测。", "",
             "## 训练开销", "",
             "| 方法 / seed | 逐轮总计 s | 平均每轮 s | 干净开发期中位 s | SWA 期中位 s | 训练峰值分配 GiB |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, row in training.items():
        lines.append(f"| {key} | {row['training_seconds']:.2f} | {row['epoch_seconds_mean']:.2f} | "
                     f"{row['online_median_seconds']:.2f} | {row['swa_median_seconds']:.2f} | "
                     f"{row['peak_cuda_allocated_gib']:.3f} |")
    lines += ["", "## 推理开销", "",
              "| seed / 方法 | batch1 均值 ms | batch1 p95 ms | batch128 吞吐 img/s | 峰值分配 GiB |", "| --- | ---: | ---: | ---: | ---: |"]
    for key, row in timing.items():
        lines.append(f"| {key} | {row['batch1_mean_ms']:.3f} | {row['batch1_p95_ms']:.3f} | "
                     f"{row['throughput_images_per_second']:.1f} | {row['peak_cuda_allocated_gib']:.3f} |")
    lines += ["", "相对同 seed SURE 的 batch1 开销（正值更慢）", "",
              "| seed / 方法 | 平均差 ms | 开销 | 95% 配对区间 ms |", "| --- | ---: | ---: | ---: |"]
    for seed in SEEDS:
        base_key = f"{seed}/sure"
        base = timing[base_key]["batch1_mean_ms"]
        for method in METHODS[1:]:
            key = f"{seed}/{method}"
            delta_ms = timing[key]["batch1_mean_ms"] - base
            item = intervals[key]
            lines.append(f"| {key} | {delta_ms:+.3f} | {delta_ms/base:+.2%} | "
                         f"[{item['percentile95_seconds'][0]*1000:+.3f}, "
                         f"{item['percentile95_seconds'][1]*1000:+.3f}] |")
    lines += ["", f"计时输入 {workload['views']} 个视图：200 张原图按类均衡，覆盖干净和 "
              f"{len(HISTORY_CONDITIONS)-1} 个历史 CIFAR-10-C 条件；batch1 每视图 "
              f"{protocol['repeats']} 遍，batch128 按完整批计时，各先预热 {protocol['warmup_batches']} 批。"]
    lines += ["", "批 1 差值区间按 200 张原图做 10,000 次类别分层配对重抽；同一次抽样共享全部方法和 seed。CIFAR-10-C 是历史测试条件，本轮只用于成本负载，不重新解释质量。"]
    lines += ["", "训练计时包含中断后续跑轮次；总量来自封存逐轮 `training_seconds`，不含相邻进程排队或系统睡眠差异。"]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output, smoke, warmup_batches, repeats):
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add("started", smoke=smoke)
    try:
        gpu_settings()
        training = training_cost()
        inputs, corruption_hashes = evaluation_inputs()
        views, ids, targets, rows = timing_views(inputs)
        if smoke:
            views = np.ascontiguousarray(views[:24])
        workload = {"views": len(views), "originals": len(rows),
                    "conditions": list(HISTORY_CONDITIONS), "original_rows": rows.tolist(),
                    "ids": ids.tolist(), "targets": targets.tolist()}
        write_json(output / "sample-ids.json", workload)
        source_hashes = bindings(ROOT / name for name in EXECUTION_SOURCES)
        source_dir = output / "source"
        source_dir.mkdir()
        for name, expected in source_hashes.items():
            snapshot = source_dir / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / name).read_bytes())
            if digest(snapshot) != expected:
                raise ValueError(f"Execution source snapshot changed: {name}")
        protocol = {
            "kind": "round22-frozen-cost-v1", "smoke": smoke, "seeds": list(SEEDS),
            "methods": list(METHODS), "run": str(RUN), "device": str(torch.cuda.current_device()),
            "device_name": torch.cuda.get_device_name(0), "conditions": list(HISTORY_CONDITIONS),
            "views": len(views), "originals": len(rows), "warmup_batches": warmup_batches,
            "repeats": repeats, "inference_precision": inference_precision(),
            "corruption_files": corruption_hashes,
            "round22_run_summary_sha256": {f"{method}/{seed}": digest(RUN / "training" / method / f"seed-{seed}" / "summary.json")
                                           for seed in SEEDS for method in METHODS},
            "source_sha256": source_hashes, "torch": torch.__version__, "numpy": np.__version__,
        }
        write_json(output / "protocol.json", protocol)
        trajectory.add("workload_ready", views=len(views))
        timing = {}
        intervals = {}
        raw_requests = []
        for seed in SEEDS:
            models = {}
            for method in METHODS:
                checkpoint = torch.load(RUN / "training" / method / f"seed-{seed}" / "best.pt",
                                        map_location="cpu", weights_only=True)
                model = build_sure().to("cuda").eval().requires_grad_(False)
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                models[f"{method}/{seed}"] = model
            for name, model in models.items():
                with torch.inference_mode():
                    first = contract(model, views[:8], "cuda")
                if first.shape != (8, 10) or not np.isfinite(first).all():
                    raise ValueError(f"Smoke output failed: {name}")
                trajectory.add("timing_started", method=name)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                suite = timing_suite(models[name], views, torch.device("cuda"),
                                     warmup_batches=max(warmup_batches, 3 if smoke else warmup_batches),
                                     repeats=1 if smoke else repeats, smoke=smoke)
                suite["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                suite["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
                method, seed_text = name.split("/")
                timing[f"{int(seed_text)}/{method}"] = suite
                for row in suite["requests"]:
                    raw_requests.append({"seed": seed, "method": method, **row})
            for method in METHODS[1:]:
                key = f"{seed}/{method}"
                reference_records = timing[f"{seed}/sure"]["requests"]
                candidate_records = timing[f"{seed}/{method}"]["requests"]
                intervals[key] = paired_timing_intervals(
                    reference_records, candidate_records, targets)
            del models
        write_csv(output / "timing-requests.csv", raw_requests)
        for suite in timing.values():
            suite.pop("requests")
        write_json(output / "training-cost.json", training)
        write_json(output / "timing-summary.json", timing)
        write_json(output / "timing-intervals.json", intervals)
        write_report(output, training, timing, intervals, workload, protocol)
        trajectory.add("measured", training_runs=len(training), timing_models=len(timing))
        summary = {"kind": "round22-frozen-cost", "smoke": smoke, "training": training,
                   "timing": timing, "intervals": intervals, "workload": {
                       "views": len(views), "originals": len(rows), "conditions": workload["conditions"]}}
        finalize(output, summary, trajectory)
        verify_bindings(source_hashes)
        verify_run(output)
        print(output, flush=True)
    except Exception as exc:
        trajectory.add("failed", error_type=type(exc).__name__, message=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--warmup-batches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--recover", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup_batches < 1:
        raise ValueError("Warmup and repeats must be positive")
    if args.recover is not None:
        recover(args.recover.resolve(), args.output.resolve())
    else:
        with WakeGuard():
            run(args.output.resolve(), args.smoke, args.warmup_batches, args.repeats)


if __name__ == "__main__":
    main()
