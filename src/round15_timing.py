"""Fixed isolated pools, actual CPU-to-CPU requests and paired seed/block cost draws."""

import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .early_exit_timing import weighted_quantile
from .round15_execution import now, ROOT


COST_METHODS = ('MSP', 'Current', 'Original-always', 'Selected', 'Selected-always')
POOL_SEED = 20261184
COST_SEED = 20261185


def choose_pool(ids, targets, groups, size=1024):
    rng, chosen = np.random.default_rng(POOL_SEED), []
    labels = sorted(np.unique(targets))
    for j, label in enumerate(labels):
        budget = size // len(labels) + (j < size % len(labels))
        components = {}
        for row in np.flatnonzero(targets == label):
            components.setdefault(int(groups[row]), []).append(int(row))
        keys = sorted(components)
        if len(keys) < budget:
            raise ValueError('Fixed cost pool has insufficient independent groups in a class.')
        for index in rng.choice(len(keys), budget, replace=False):
            chosen.append(components[keys[int(index)]][0])
    chosen = np.sort(chosen)
    if len(chosen) != size or len(np.unique(groups[chosen])) != size:
        raise ValueError('Timing original pool must have the prescribed number of independent groups.')
    return chosen


def measure(call, images):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall_start = time.time_ns()
    begin = time.perf_counter_ns()
    answer = call(images)
    torch.cuda.synchronize()
    duration = (time.perf_counter_ns() - begin) / 1e6
    wall_end = time.time_ns()
    return answer, duration, torch.cuda.max_memory_allocated() / 2**20, wall_start, wall_end


def events(start_time, destination):
    command = [os.environ.get('SystemRoot', 'C:/Windows') + '/System32/WindowsPowerShell/v1.0/powershell.exe',
               '-NoProfile', '-Command',
               "$ErrorActionPreference='Stop'; try {$rows=Get-WinEvent -FilterHashtable @{LogName='System'; "
               f"StartTime=[datetime]::Parse('{start_time}')}} -ErrorAction Stop; "
               "$rows | Where-Object {$_.Id -in 1,42,107,506,507,4101} | ForEach-Object {"
               "[pscustomobject]@{Timestamp=$_.TimeCreated.ToUniversalTime().ToString('o'); Id=$_.Id; "
               "Provider=$_.ProviderName; Message=$_.Message; Xml=$_.ToXml()}} | ConvertTo-Json -Depth 4} "
               "catch {if ($_.FullyQualifiedErrorId -like '*NoMatchingEventsFound*') {'[]'} else {throw}}"]
    row = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    values = json.loads(row.stdout) if row.returncode == 0 and row.stdout.strip() else []
    if isinstance(values, dict):
        values = [values]
    sleep = [v for v in values if int(v['Id']) in (42, 506)
             and v['Provider'] == 'Microsoft-Windows-Kernel-Power']
    result = {'started': start_time, 'queried_at': now(), 'command': command, 'returncode': row.returncode,
              'events': values, 'explicit_sleep_events': sleep, 'stdout': row.stdout, 'stderr': row.stderr,
              'complete': row.returncode == 0, 'unknown_slow_requests_retained': True}
    from .evaluate_baselines import write_json
    write_json(destination, result)
    return result


def cost_draws(single, batched, targets, batch_membership, output, draws=10000, seed=COST_SEED):
    """Shared seed/block/class-isolated-ID draws; batches resampled as whole requests."""
    single, batched = np.asarray(single), np.asarray(batched)
    if single.shape[:3] != (5, 5, 10) or single.shape[3:] != (2, len(targets)):
        raise ValueError('Formal single costs require five seeds, five methods, ten blocks and both views.')
    if batched.shape[:4] != (5, 5, 10, 2) or not np.isfinite(single).all() or not np.isfinite(batched).all():
        raise ValueError('Batch costs must be complete finite paired whole-request measurements.')
    if (single <= 0).any() or (batched <= 0).any():
        raise ValueError('Nonpositive timing values cannot enter cost intervals.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n, requests = len(targets), batched.shape[-1]
    strata = [np.flatnonzero(targets == label) for label in np.unique(targets)]
    seeds = np.lib.format.open_memmap(output / 'seed-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, 5))
    blocks = np.lib.format.open_memmap(output / 'block-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, 5, 10))
    images = np.lib.format.open_memmap(output / 'id-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, n))
    batches = np.lib.format.open_memmap(output / 'batch-counts.npy', mode='w+', dtype=np.uint8, shape=(draws, requests))
    result_mean, result_tail = np.zeros((2, draws, 5)), np.zeros((2, draws, 5))
    all_orders, all_sorted = {}, {}
    for batch, values in enumerate((single, batched)):
        for s in range(5):
            flat = values[s].reshape(5, -1)
            order = np.argsort(flat, axis=1, kind='stable')
            all_orders[batch, s], all_sorted[batch, s] = order, np.take_along_axis(flat, order, 1)
    for draw in range(draws):
        seeds[draw] = rng.multinomial(5, np.full(5, .2))
        images[draw] = 0
        for rows in strata:
            images[draw, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        batches[draw] = rng.multinomial(requests, np.full(requests, 1 / requests))
        for s in range(5):
            blocks[draw, s] = rng.multinomial(10, np.full(10, .1))
            if not seeds[draw, s]:
                continue
            for batch, values, unit_counts in ((0, single, images[draw]), (1, batched, batches[draw])):
                weights = np.broadcast_to(blocks[draw, s, :, None, None].astype(np.int64)
                           * unit_counts[None, None, :].astype(np.int64), (10, 2, len(unit_counts))).reshape(-1)
                flat = values[s].reshape(5, -1)
                means = (flat @ weights) / weights.sum()
                result_mean[batch, draw] += means * int(seeds[draw, s]) / 5
                for method in range(5):
                    order = all_orders[batch, s][method]
                    tail = weighted_quantile(all_sorted[batch, s][method], weights[order], .95)
                    result_tail[batch, draw, method] += tail * int(seeds[draw, s]) / 5
        if (draw + 1) % 1000 == 0:
            print({'cost_bootstrap_draws': draw + 1}, flush=True)
    for value in (seeds, blocks, images, batches):
        value.flush()
    np.savez_compressed(output / 'cost-draws.npz', mean=result_mean, p95=result_tail, methods=np.array(COST_METHODS),
                        seed=seed, batch_membership=batch_membership,
                        mean_estimand=np.array('mean of five-seed mean CPU-to-CPU duration'),
                        p95_estimand=np.array('mean of five within-seed P95s'),
                        batch_unit=np.array('whole 128-image request; not divided into independent image observations'))
    return result_mean, result_tail


def comparisons(means, tails, summary):
    selected, current, original, msp = (COST_METHODS.index(name) for name in ('Selected', 'Current', 'Original-always', 'MSP'))
    result = {}
    for batch, key in enumerate(('1', '128')):
        mean_current = means[batch, :, selected] / means[batch, :, current] - 1
        tail_current = tails[batch, :, selected] / tails[batch, :, current] - 1
        saved = 1 - means[batch, :, selected] / means[batch, :, original]
        tail_original = tails[batch, :, selected] / tails[batch, :, original] - 1
        ci = lambda x: np.quantile(x, [.025, .975]).tolist()
        point_saved = 1 - summary['Selected'][key]['mean_ms'] / summary['Original-always'][key]['mean_ms']
        row = {'relative_current_mean_increase': summary['Selected'][key]['mean_ms'] / summary['Current'][key]['mean_ms'] - 1,
               'relative_current_p95_increase': summary['Selected'][key]['mean_seed_p95_ms'] / summary['Current'][key]['mean_seed_p95_ms'] - 1,
               'relative_current_mean_increase95': ci(mean_current), 'relative_current_p95_increase95': ci(tail_current),
               'relative_original_mean_saving': point_saved, 'relative_original_mean_saving95': ci(saved),
               'relative_original_p95_increase': summary['Selected'][key]['mean_seed_p95_ms'] / summary['Original-always'][key]['mean_seed_p95_ms'] - 1,
               'relative_original_p95_increase95': ci(tail_original),
               'relative_MSP_mean': summary['Selected'][key]['mean_ms'] / summary['MSP'][key]['mean_ms'],
               'relative_MSP_mean95': ci(means[batch, :, selected] / means[batch, :, msp])}
        row['cost_pass'] = bool(row['relative_current_mean_increase95'][1] <= .05
                                and row['relative_current_p95_increase95'][1] <= .05
                                and point_saved >= .25 and row['relative_original_mean_saving95'][0] > 0
                                and row['relative_original_p95_increase95'][1] <= .05)
        result[key] = row
    return result
