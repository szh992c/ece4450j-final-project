"""Train-only grouped folds, CINIC calibration split and OOF difficulty weights."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .cinic_confirmation import digest
from .cross_layer_reliability import tie_keys
from .evaluate_baselines import write_json
from .round14_data import array_digest, read_json, verify_split
from .round14_pipeline import check_source_files
from .round15_execution import ROOT, SOURCES, bindings, start, complete, completed


FOLD_SEED = 20261181
DEVELOPMENT_SEED = 20261182
COUNTS = {'train': 38992, 'validation': 3901, 'fit': 2926, 'holdout': 2921}


def split_groups(ids, targets, groups, names, ratios, seed):
    ids, targets, groups = map(np.asarray, (ids, targets, groups))
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or targets.shape != ids.shape or groups.shape != ids.shape:
        raise ValueError('Grouped splits require unique aligned original IDs, classes and components.')
    owners = defaultdict(set)
    for g, y in zip(groups, targets):
        owners[int(g)].add(int(y))
    if any(len(labels) != 1 for labels in owners.values()):
        raise ValueError('Cross-class components cannot be allocated to a development or teacher fold.')
    rng = np.random.default_rng(seed)
    result = {name: [] for name in names}
    for label in sorted(np.unique(targets)):
        rows = np.flatnonzero(targets == label)
        members = defaultdict(list)
        for row in rows:
            members[int(groups[row])].append(int(ids[row]))
        wanted = np.asarray(ratios) * len(rows)
        assigned = np.zeros(len(names))
        for group in rng.permutation(sorted(members)):
            values = members[int(group)]
            owner = int(np.argmax(wanted - assigned))
            result[names[owner]].extend(values)
            assigned[owner] += len(values)
    return {name: sorted(values) for name, values in result.items()}


def verify_partition(ids, groups, partition):
    group_by_id = dict(zip(map(int, ids), map(int, groups)))
    all_ids = [i for values in partition.values() for i in values]
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(map(int, ids)):
        raise ValueError('Partition does not cover each original exactly once.')
    owner = {}
    for name, values in partition.items():
        for original in values:
            group = group_by_id[int(original)]
            if owner.setdefault(group, name) != name:
                raise ValueError('A near-duplicate group crosses a teacher or calibration boundary.')


def difficulty_weights(ids, targets, logits):
    ids, targets, logits = np.asarray(ids), np.asarray(targets), np.asarray(logits, np.float64)
    if logits.shape != (2, len(ids), 10) or targets.shape != ids.shape or not np.isfinite(logits).all():
        raise ValueError('OOF weights require two aligned, finite ten-class predictions per original.')
    from scipy.special import softmax
    p = softmax(logits, axis=-1)
    difficulty = (1 - p[:, np.arange(len(ids)), targets]).mean(0)
    raw, normalized, hard = np.ones(len(ids)), np.ones(len(ids)), np.zeros(len(ids), bool)
    keys = tie_keys(ids)
    for label in sorted(np.unique(targets)):
        rows = np.flatnonzero(targets == label)
        order = np.lexsort((keys[rows], -difficulty[rows]))
        hard[rows[order[:int(np.ceil(.2 * len(rows)))]]] = True
        raw[rows[order[:int(np.ceil(.2 * len(rows)))]]] = 3
        normalized[rows] = raw[rows] / raw[rows].mean()
        np.testing.assert_allclose(normalized[rows].mean(), 1, rtol=0, atol=1e-14)
    return {'ids': ids, 'targets': targets, 'difficulty': difficulty, 'raw_weights': raw,
            'weights': normalized.astype(np.float32), 'hard': hard}


def prepare(output):
    check_source_files(SOURCES, ['split-manifest.json', 'cifar-origins.npz', 'cinic-train-included.json'])
    split = read_json(SOURCES / 'split-manifest.json')
    partitions = verify_split(split)
    if {name: len(values) for name, values in partitions.items()} != COUNTS:
        raise ValueError('Round15 must reuse the approved round14 split and its actual counts.')
    sources = [ROOT / 'src/round15_data.py', ROOT / 'src/round15_execution.py',
               ROOT / 'src/round14_data.py', ROOT / 'docs/experiments/round15/plan.md']
    config = {'kind': 'round15-group-preparation-v1', 'source_sha256': bindings(sources),
              'split_sha256': digest(SOURCES / 'split-manifest.json'),
              'origins_sha256': digest(SOURCES / 'cifar-origins.npz'),
              'cinic_development_sha256': digest(SOURCES / 'cinic-train-included.json'),
              'fold_seed': FOLD_SEED, 'development_seed': DEVELOPMENT_SEED}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    train = np.asarray(partitions['train'], np.int64)
    with np.load(SOURCES / 'cifar-origins.npz', allow_pickle=False) as saved:
        targets, groups = saved['targets'][train], saved['groups'][train]
    folds = split_groups(train, targets, groups, ('1', '2', '3'), [1 / 3] * 3, FOLD_SEED)
    verify_partition(train, groups, folds)
    fold_by_id = {i: int(fold) for fold, values in folds.items() for i in values}
    fold_ids = np.asarray([fold_by_id[int(i)] for i in train], np.int8)
    np.savez_compressed(output / 'train-folds.npz', ids=train, targets=targets, groups=groups, folds=fold_ids)
    rows = read_json(SOURCES / 'cinic-train-included.json')
    ids = np.asarray([r['original_id'] for r in rows], np.int64)
    dev_targets = np.asarray([r['label'] for r in rows], np.int64)
    dev_groups = np.asarray([r['group_id'] for r in rows], np.int64)
    if len(ids) != 67424:
        raise ValueError('CINIC development candidates differ from the fixed 67,424 originals.')
    development = split_groups(ids, dev_targets, dev_groups, ('calibration', 'selection'), [.5, .5], DEVELOPMENT_SEED)
    verify_partition(ids, dev_groups, development)
    by_id = {int(i): j for j, i in enumerate(ids)}
    index = {name: np.asarray([by_id[i] for i in values], np.int64) for name, values in development.items()}
    np.savez_compressed(output / 'development-indices.npz', **index)
    manifest = {'schema': 'round15-partitions-v1', 'split_sha256': config['split_sha256'],
                'fold_seed': FOLD_SEED, 'development_seed': DEVELOPMENT_SEED, 'folds': folds,
                'development': development, 'train_ids_sha256': array_digest(train),
                'group_isolation_verified': True,
                'teacher_fold_numbering': '1,2,3; seed=10000*group+100*fold+42'}
    write_json(output / 'partition-manifest.json', manifest)
    summary = {'kind': config['kind'], 'split_counts': COUNTS,
               'fold_counts': {name: len(values) for name, values in folds.items()},
               'development_counts': {name: len(values) for name, values in development.items()},
               'folds_group_isolated': True, 'development_group_isolated': True,
               'split_sha256': config['split_sha256'], 'official_results_seen': False}
    return complete(output, summary, trajectory)


def training_sources():
    return [ROOT / 'src/round15_training.py', ROOT / 'scripts/train_member_round15.py',
            ROOT / 'src/round15_data.py', ROOT / 'src/round15_execution.py',
            ROOT / 'scripts/train_ensemble_member.py', ROOT / 'scripts/train_pipeline_member_round14.py',
            ROOT / 'src/deep_ensemble.py', ROOT / 'src/models.py', ROOT / 'src/auxiliary_classifier.py',
            ROOT / 'src/round14_data.py', ROOT / 'docs/experiments/round15/plan.md']
