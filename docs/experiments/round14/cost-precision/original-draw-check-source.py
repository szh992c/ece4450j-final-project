"""Validate the supplemental compensated seam against every retained first-seed draw."""

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.audit_pipeline_cost_round14 import bootstrap_cost
from scripts.audit_round14_cost_precision import verify_seed_roundoff


root = Path.cwd()
base = root / 'outputs/experiments/round14/runs/cost-20261121/cinic-valid'
blocks = []
for block in range(10):
    with np.load(base / f'group-1/process-{block // 5}/block-{block}/paired.npz', allow_pickle=False) as raw:
        blocks.append(raw['values'].copy())
        labels = raw['targets'].copy()
values = np.stack(blocks, axis=1)
means, tails = bootstrap_cost(values, labels)
with np.load(base / 'group-1-bootstrap.npz', allow_pickle=False) as saved:
    evidence = verify_seed_roundoff(values, labels, means, saved['means'])
    np.testing.assert_allclose(tails, saved['p95'], rtol=0, atol=2e-12)
with Path(__file__).open('rb') as handle:
    source_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
record = {'schema': 'round14-supplemental-precision-original-draw-check-v1', 'pass': True,
          'domain': 'cinic-valid', 'group': 1, 'draws_checked': 10000, 'means_checked': 100000,
          'tails_checked': 100000, 'evidence': evidence, 'source_script_sha256': source_digest,
          'new_timing': False, 'complete_cost_audit': False}
output = root / 'outputs/experiments/round14/audits/continuation-20261121/cost-precision-original-draw-check.json'
with output.open('x', encoding='utf-8') as handle:
    json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write('\n')
print({'original_draws_precision_check': 'passed', **evidence}, flush=True)
