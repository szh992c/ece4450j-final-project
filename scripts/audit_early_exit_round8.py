"""Independent replay of measured timing, paired draws, quality counts and sources."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.audit_early_exit_round7 import independent_risk
from scripts.run_early_exit_round8 import DEVELOPMENT, ROOT, arrays, read_json
from src.evaluate_baselines import file_sha256, write_json


def audit_worker(folder):
    data = arrays(folder/'paired-timing.npz')
    summary = read_json(folder/'summary.json')
    for name, digest in read_json(folder/'manifest.json').items():
        assert file_sha256(folder/name) == digest, (folder, name)
    assert file_sha256(folder/'manifest.json') == summary['manifest_sha256']
    with (folder/'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    membership = read_json(folder/'batch-membership.json')
    ids = data['ids']
    assert len(set(ids)) == len(ids)
    assert len(membership) == len(data['blocks'])*40
    for batch in membership:
        assert len(batch['ids']) == 128
        assert set(batch['ids']).issubset(set(ids))
    for i, method in enumerate(data['methods']):
        for batch in ('1', '128'):
            selected = [r for r in rows if r['method'] == method and r['batch'] == batch]
            values = np.array([float(r['milliseconds']) for r in selected])
            expected = summary['methods'][method][batch]
            np.testing.assert_allclose([values.mean(), np.median(values), np.quantile(values, .95)],
                                      [expected[k] for k in ('mean_ms', 'p50_ms', 'p95_ms')], rtol=0, atol=1e-12)
            if batch == '1':
                assert len(selected) == len(data['blocks'])*2*len(ids)
                keyed = {(int(r['block']), int(r['view']), int(r['original_image_id'])): r for r in selected}
                assert len(keyed) == len(selected)
                for b, block in enumerate(data['blocks']):
                    for v in (0, 1):
                        for j, image_id in enumerate(ids):
                            row = keyed[(int(block), v, int(image_id))]
                            assert float(row['milliseconds']) == data['values'][i, b, v, j]
                            assert int(row['early_count']) == data['early'][i, b, v, j]
            else:
                assert len(selected) == len(data['blocks'])*40
    order_groups = {}
    for row in rows:
        if row['batch'] == '1':
            key = (int(row['block']), int(row['view']), int(row['original_image_id']))
            order_groups.setdefault(key, []).append(int(row['method_order']))
    assert len(order_groups) == len(data['blocks'])*2*len(ids)
    assert all(sorted(orders) == list(range(len(data['methods']))) for orders in order_groups.values())
    return len(rows)


def audit_latency_draws(folder):
    raw, saved = arrays(folder/'paired-timing.npz'), arrays(folder/'bootstrap.npz')
    prefix = folder.name.removesuffix('-aggregate')
    workers = [arrays(folder.parent/f'{prefix}-blocks{start}-{start+4}'/'paired-timing.npz') for start in (0, 5)]
    np.testing.assert_array_equal(np.concatenate([w['blocks'] for w in workers]), np.arange(10))
    for worker in workers:
        for key in ('methods', 'ids', 'targets'):
            np.testing.assert_array_equal(worker[key], raw[key])
    for key in ('values', 'early'):
        np.testing.assert_array_equal(np.concatenate([w[key] for w in workers], axis=1), raw[key])
    values, targets = raw['values'], raw['targets']
    blocks, n = values.shape[1], len(targets)
    rng = np.random.default_rng(20261131)
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    for draw in range(10000):
        block_counts = rng.multinomial(blocks, np.full(blocks, 1/blocks))
        id_counts = np.zeros(n, dtype=int)
        for group in groups:
            id_counts[group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)))
        block_copies = np.repeat(np.arange(blocks), block_counts)
        id_copies = np.repeat(np.arange(n), id_counts)
        expanded = values[:, block_copies, :, :][:, :, :, id_copies].reshape(len(raw['methods']), -1)
        np.testing.assert_allclose(expanded.mean(axis=1), saved['means'][draw], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.quantile(expanded, .95, axis=1), saved['p95'][draw], rtol=0, atol=1e-12)
        if draw % 2000 == 0:
            print(f'latency independent replay: {folder.name}, {draw}/10000', flush=True)
    summary = read_json(folder/'summary.json')
    methods = list(raw['methods'])
    for name, expected in summary['comparisons'].items():
        i, j, k = methods.index(name), methods.index(expected['reference']), methods.index('F-MSP')
        metrics = {'mean_gain': 1-saved['means'][:, i]/saved['means'][:, j],
                   'p95_increase': saved['p95'][:, i]/saved['p95'][:, j]-1,
                   'msp_mean_gain': 1-saved['means'][:, i]/saved['means'][:, k]}
        for key, samples in metrics.items():
            np.testing.assert_allclose(np.quantile(samples, [.025, .975]), expected['intervals'][key], rtol=0, atol=1e-14)
        point_gain = 1-values[i].mean()/values[j].mean()
        point_tail = np.quantile(values[i], .95)/np.quantile(values[j], .95)-1
        saved_ms = values[j].mean()-values[i].mean()
        np.testing.assert_allclose([point_gain, point_tail, saved_ms],
                                  [expected['mean_gain'], expected['p95_increase'], expected['saved_ms']], rtol=0, atol=1e-14)
        passed = (point_gain >= .15 and expected['intervals']['mean_gain'][0] >= .10
                  and point_tail <= .05 and expected['intervals']['p95_increase'][1] <= .05
                  and expected['intervals']['msp_mean_gain'][0] > 0)
        assert passed == expected['cost_pass']
    return {'all_draws_recomputed': 10000, 'explicit_block_and_original_copies': True}


def point_mask(record):
    n = len(record['ids'])
    protected = np.flatnonzero(record['early']).tolist()
    if len(protected) > .9*n:
        return None
    rest = sorted(np.flatnonzero(~record['early']), key=lambda i: (record['final_score'][i], record['ids'][i]))
    selected = protected+rest[:int(np.ceil(.9*n))-len(protected)]
    mask = np.zeros(n, bool)
    mask[selected] = True
    return mask


def audit_quality(folder):
    summary = read_json(folder/'comparisons.json')
    pairs = {}
    records_checked = 0
    for model in folder.iterdir():
        if not model.is_dir():
            continue
        if not (model/'clean.npz').exists():
            continue
        pair = [arrays(model/f'{view}.npz') for view in ('clean', 'augmented')]
        expected = read_json(model/'metrics.json')
        for view, record in zip(('clean', 'augmented'), pair):
            assert np.all(np.diff(record['ids']) > 0)
            np.testing.assert_array_equal(record['prediction'], record['logits'].argmax(1))
            assert not (record['early'] & ~record['accepted']).any()
            risk = independent_risk(record['prediction'], record['targets'], record['early'], record['final_score'])
            assert risk == expected[view]['risk_at_90']
            errors = record['prediction'] != record['targets']
            assert int((errors & record['accepted']).sum()) == expected[view]['accepted_errors']
            mask = point_mask(record)
            if mask is None:
                assert expected[view]['accepted90_count'] is None and expected[view]['accepted90_errors'] is None
            else:
                assert int(mask.sum()) == expected[view]['accepted90_count']
                assert int((errors & mask).sum()) == expected[view]['accepted90_errors']
            records_checked += len(errors)
        risks = [expected[v]['risk_at_90'] for v in ('clean', 'augmented')]
        assert expected['M'] == (np.mean(risks) if all(r is not None for r in risks) else None)
        pairs[model.name] = pair
    baseline = pairs['F-A']
    targets = baseline[0]['targets']
    for pair in pairs.values():
        for record in pair:
            np.testing.assert_array_equal(record['ids'], baseline[0]['ids'])
            np.testing.assert_array_equal(record['targets'], targets)
    saved_draws = {name: arrays(folder/name/'bootstrap.npz')['deltas'] for name in summary}
    rng = np.random.default_rng(20261127)
    groups = [np.flatnonzero(targets == c) for c in np.unique(targets)]
    for draw in range(2000):
        counts = np.zeros(len(targets), dtype=int)
        for group in groups:
            counts[group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)))
        base = [independent_risk(r['prediction'], targets, r['early'], r['final_score'], counts) for r in baseline]
        for name, expected in summary.items():
            candidate = pairs[name]
            differences = []
            for view in (0, 1):
                r = candidate[view]
                value = independent_risk(r['prediction'], targets, r['early'], r['final_score'], counts)
                differences.append(np.nan if value is None or base[view] is None else value-base[view])
            np.testing.assert_allclose([*differences, np.mean(differences)], saved_draws[name][draw],
                                       rtol=0, atol=1e-14, equal_nan=True)
    for name, expected in summary.items():
        assert expected['supports_independent_noninferiority'] is False
        assert expected['independent_confirmation'] is False
        valid = np.isfinite(saved_draws[name]).all(axis=1)
        for j, key in enumerate(('clean', 'augmented', 'M')):
            actual = np.quantile(saved_draws[name][valid, j], [.025, .975]) if valid.any() else None
            if actual is None:
                assert expected['intervals'][key] is None
            else:
                np.testing.assert_allclose(actual, expected['intervals'][key], rtol=0, atol=1e-14)
        deltas = []
        for view in (0, 1):
            a, b = pairs[name][view], baseline[view]
            x = independent_risk(a['prediction'], targets, a['early'], a['final_score'])
            y = independent_risk(b['prediction'], targets, b['early'], b['final_score'])
            deltas.append(x-y if x is not None and y is not None else None)
        derived = {'clean': deltas[0], 'augmented': deltas[1],
                   'M': float(np.mean(deltas)) if all(x is not None for x in deltas) else None}
        for key, value in derived.items():
            if value is None:
                assert expected['deltas'][key] is None
            else:
                np.testing.assert_allclose(value, expected['deltas'][key], rtol=0, atol=1e-14)
        assert expected['point_pass'] == all(derived[k] is not None and derived[k] <= .001+1e-14 for k in ('clean', 'M'))
    decomposition = read_json(folder/'fixed-route-decomposition.json')
    for seed, views in decomposition.items():
        for v, expected in enumerate(views):
            base, route, margin = baseline[v], pairs[f'E-A-seed{seed}'][v], pairs[f'E-Margin-seed{seed}'][v]
            def count(prediction, mask):
                return int(((prediction != targets) & mask).sum()) if mask is not None else None
            actual = [count(base['prediction'], point_mask(base)), count(base['prediction'], point_mask(route)),
                      count(route['prediction'], point_mask(route)), count(margin['prediction'], point_mask(margin))]
            assert actual == [expected[k] for k in ('full_A_errors', 'protected_route_final_labels_A_errors',
                                                   'protected_route_actual_labels_A_errors', 'protected_route_actual_labels_Margin_errors')]
    print(f'quality independent replay: {folder.name}, all 2000 draws', flush=True)
    return {'records': records_checked, 'bootstrap_draws_per_comparison': 2000, 'comparisons': len(summary)}


def audit_calibration(output):
    expected = read_json(output/'quality'/'head-calibration.json')
    partitions = arrays(DEVELOPMENT/'split-ids.npz')
    inputs = {
        'train-clean': (output/'quality'/'train-clean-head-logits.npz', None),
        **{f'historical-{v}': (output/'quality'/f'historical-{v}-diagnostic.npz', None) for v in ('clean', 'augmented')},
        **{f'{part}-{v}': (output/'quality'/f'reliability-{v}-diagnostic.npz', ids)
           for part, ids in partitions.items() for v in ('clean', 'augmented')}}
    checked = 0
    for condition, (path, ids) in inputs.items():
        saved = arrays(path)
        rows = np.arange(len(saved['ids'])) if ids is None else np.flatnonzero(np.isin(saved['ids'], ids))
        targets = saved['targets'][rows]
        for key, stats in expected[condition].items():
            z = saved[key][rows].astype(np.float64)
            shifted = z-z.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            confidence = probabilities.max(axis=1)
            correct = z.argmax(axis=1) == targets
            ce = np.log(np.exp(shifted).sum(axis=1))-shifted[np.arange(len(rows)), targets]
            np.testing.assert_allclose([correct.mean(), ce.mean()],
                                      [stats['accuracy'], stats['cross_entropy']], rtol=0, atol=1e-12)
            early = confidence >= .975
            assert int(early.sum()) == stats['early_samples']
            assert int((early & ~correct).sum()) == stats['early_errors']
            if early.any():
                np.testing.assert_allclose([confidence[early].mean(), correct[early].mean()],
                                          [stats['early_mean_confidence'], stats['early_accuracy']], rtol=0, atol=1e-12)
            for bucket in stats['buckets']:
                mask = (confidence >= bucket['lower']) & ((confidence < bucket['upper']) if bucket['upper'] < 1 else confidence <= 1)
                assert int(mask.sum()) == bucket['samples']
                assert int((mask & ~correct).sum()) == bucket['errors']
            checked += 1
    evidence = read_json(output/'quality'/'evidence-audit.json')
    train = arrays(output/'quality'/'train-clean-head-logits.npz')['ids']
    all_reliability = np.concatenate(list(partitions.values()))
    assert len(set(train) & set(all_reliability)) == evidence['classifier_train_reliability_overlap'] == 0
    for pair, count in evidence['partition_overlaps'].items():
        a, b = pair.split('/')
        assert len(set(partitions[a]) & set(partitions[b])) == count == 0
    return {'calibration_tables_independently_recomputed': checked, 'split_overlap_counts_recomputed': True}


def run(output):
    sources_checked = 0
    for original, expected in read_json(output/'input-sources.json').items():
        original = Path(original)
        candidates = [original]
        if original.is_relative_to(ROOT):
            relative = original.relative_to(ROOT)
            candidates = [output/'source'/relative, output/'frozen'/'source'/relative, original]
        assert any(p.exists() and file_sha256(p) == expected for p in candidates), original
        sources_checked += 1
    frozen = read_json(output/'frozen-implementation.json')
    for path, expected in frozen['frozen_input_sha256'].items():
        original = Path(path)
        candidates = [original]
        if original.is_relative_to(ROOT):
            candidates += [output/'frozen'/'source'/original.relative_to(ROOT)]
        assert any(p.exists() and file_sha256(p) == expected for p in candidates), path
    timing = {}
    for folder in sorted((output/'timing').iterdir()):
        if folder.name.endswith('aggregate'):
            timing[folder.name] = audit_latency_draws(folder)
        else:
            timing[folder.name] = {'raw_measurements': audit_worker(folder)}
    quality = {folder.name: audit_quality(folder) for folder in sorted((output/'quality').iterdir())
               if folder.is_dir() and (folder/'comparisons.json').exists()}
    equivalence = read_json(output/'equivalence.json')
    for version, valid in equivalence['valid_versions'].items():
        assert valid == all(r['passed'] for key, r in equivalence['checks'].items() if key.endswith('/'+version))
    overall = read_json(output/'cost-overall.json')
    for seed, decision in overall['per_seed'].items():
        datasets = [read_json(output/'timing'/f'{dataset}-seed{seed}-aggregate'/'summary.json')
                    for dataset in ('dev', 'historical')]
        derived = {name: all(data['comparisons'][name]['cost_pass'] for data in datasets)
                   for name in ('E-Margin', 'E-A')}
        assert derived == decision == read_json(output/f'cost-decision-seed{seed}.json')
    candidates = {name: bool(overall['per_seed']['42'][name] and sum(d[name] for d in overall['per_seed'].values()) >= 2)
                  for name in ('E-Margin', 'E-A')}
    assert candidates == overall['candidate_pass']
    assert any(candidates.values()) == overall['cost_pass']
    measured = set(overall['per_seed'])
    assert measured == ({'42', '20261122', '20261123'} if any(overall['per_seed']['42'].values()) else {'42'})
    assert set(map(str, overall['unmeasured_seeds'])) == {'42', '20261122', '20261123'}-measured
    result = {'source_inputs_checked': sources_checked, 'timing': timing, 'quality': quality,
              'calibration': audit_calibration(output),
              'equivalence_metadata_rechecked': True, 'frozen_dependencies_checked': True,
              'new_independent_confirmation': False}
    write_json(output/'audit.json', result)
    print('independent audit complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.source.resolve())
