"""Compare retained timing draw means against compensated positive sums."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


root = Path.cwd()
base = root / 'outputs/experiments/round14/runs/cost-20261121/cinic-valid'
blocks, sources = [], {}
for block in range(10):
    source = base / f'group-1/process-{block // 5}/block-{block}/paired.npz'
    with source.open('rb') as handle:
        sources[source.relative_to(root).as_posix()] = hashlib.file_digest(handle, 'sha256').hexdigest()
    with np.load(source, allow_pickle=False) as raw:
        blocks.append(raw['values'].copy())
        targets = raw['targets'].copy()
flat = np.stack(blocks, axis=1).reshape(10, -1)
saved_path = base / 'group-1-bootstrap.npz'
with saved_path.open('rb') as handle:
    sources[saved_path.relative_to(root).as_posix()] = hashlib.file_digest(handle, 'sha256').hexdigest()
with np.load(saved_path, allow_pickle=False) as raw:
    saved = raw['means'].copy()
rng = np.random.default_rng(20261173)
strata = [np.flatnonzero(targets == c) for c in np.unique(targets)]
maximum, max_ulps, affected, samples = 0., 0., 0, []
max_saved_compensated, max_independent_compensated = 0., 0.
for draw in range(10000):
    block_counts = rng.multinomial(10, np.full(10, .1))
    image_counts = np.zeros(1024, np.int64)
    for indices in strata:
        image_counts[indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)))
    weights = np.broadcast_to(block_counts[:, None, None] * image_counts[None, None, :], (10, 2, 1024)).reshape(-1)
    independent = (flat * weights).sum(1) / weights.sum()
    with threadpool_limits(limits=4):
        original = (flat @ weights) / weights.sum()
    np.testing.assert_array_equal(original, saved[draw])
    delta = np.abs(independent - saved[draw])
    maximum = max(maximum, float(delta.max()))
    for method in np.flatnonzero(delta > 2e-12):
        compensated = math.fsum((flat[method] * weights).tolist()) / int(weights.sum())
        ulp = math.ulp(compensated)
        saved_error = abs(float(saved[draw, method]) - compensated)
        independent_error = abs(float(independent[method]) - compensated)
        max_ulps = max(max_ulps, float(delta[method]) / ulp)
        max_saved_compensated = max(max_saved_compensated, saved_error / ulp)
        max_independent_compensated = max(max_independent_compensated, independent_error / ulp)
        affected += 1
        if len(samples) < 8:
            samples.append({'draw': draw, 'method_index': int(method), 'saved_mean_ms': float(saved[draw, method]),
                            'independent_mean_ms': float(independent[method]), 'compensated_mean_ms': compensated,
                            'difference_ms': float(delta[method]), 'difference_ulps': float(delta[method]) / ulp})
    if draw in (0, 2499, 4999, 7499, 9999):
        print({'diagnostic': 'cost-mean-roundoff', 'draws_checked': draw + 1}, flush=True)
script = Path(__file__)
with script.open('rb') as handle:
    source_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
result = {'schema': 'round14-retained-cost-mean-roundoff-diagnostic-v1', 'draws_checked': 10000,
          'scope': 'cinic-valid group-1, ten complete original timing blocks, all ten methods',
          'original_matmul_draws_exactly_reproduced': True, 'affected_mean_fields_above_2e_12_ms': affected,
          'maximum_independent_difference_ms': maximum, 'maximum_independent_difference_ulps': max_ulps,
          'maximum_saved_error_vs_compensated_ulps': max_saved_compensated,
          'maximum_independent_error_vs_compensated_ulps': max_independent_compensated,
          'compensated_sum': 'math.fsum of the same positive float64 weighted products, divided by exact integer weight sum',
          'samples': samples, 'input_sha256': sources, 'source_script_sha256': source_digest,
          'new_timing': False, 'formal_data_changed': False, 'complete_cost_audit': False}
output = root / 'outputs/experiments/round14/audits/continuation-20261121/cost-mean-roundoff-diagnostic.json'
with output.open('x', encoding='utf-8') as handle:
    json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write('\n')
print({key: result[key] for key in ('draws_checked', 'affected_mean_fields_above_2e_12_ms',
       'maximum_independent_difference_ms', 'maximum_independent_difference_ulps',
       'maximum_saved_error_vs_compensated_ulps', 'maximum_independent_error_vs_compensated_ulps')}, flush=True)
