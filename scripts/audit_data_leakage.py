"""Read-only leakage checks on original pixels, split IDs and frozen LR assets.

Run with a new --output directory. --verify-cinic also rereads the complete
official archive and all exclusion images; it does not fit or infer a model.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path
import pickle

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn

from src.asset_paths import AssetResolver
from src.data import make_splits


ROOT = Path(__file__).absolute().parents[1]
ROUND11 = ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119'
ROUND13 = ROOT / 'outputs/experiments/round13/runs/conditional-auxiliary-20261120'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def verify_frozen_inputs():
    manifest = read(ROUND11 / 'manifest.json')
    relative_paths = ['split-ids.npz', 'fit/input.npz']
    relative_paths += [f'fit/fold-{fold}/split.json' for fold in range(5)]
    relative_paths += [f'policy/models/{name}.joblib' for name in ('R0', 'R1-43', 'R1-44')]
    for relative in relative_paths:
        if sha(ROUND11 / relative) != manifest[relative]:
            raise ValueError(f'Frozen round11 input changed: {relative}')
    return {relative: manifest[relative] for relative in relative_paths}


class ThreeBandIndex:
    """An independent exact search for pHash Hamming distance <= 4.

    In three disjoint bands, distance <= 4 implies at least one band has
    distance <= 1. Probe that radius, then check the complete 64-bit distance.
    """

    spans = ((0, 21), (21, 21), (42, 22))

    def __init__(self):
        self.values = []
        self.maps = [defaultdict(list) for _ in self.spans]

    def add(self, value):
        value = int(value)
        index = len(self.values)
        self.values.append(value)
        for mapping, (shift, width) in zip(self.maps, self.spans):
            mapping[(value >> shift) & ((1 << width) - 1)].append(index)

    def neighbors(self, value):
        value = int(value)
        candidates = set()
        for mapping, (shift, width) in zip(self.maps, self.spans):
            key = (value >> shift) & ((1 << width) - 1)
            candidates.update(mapping.get(key, ()))
            for bit in range(width):
                candidates.update(mapping.get(key ^ (1 << bit), ()))
        return sorted(i for i in candidates if (value ^ self.values[i]).bit_count() <= 4)


def perceptual_hash(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert('L'), np.float64)
    values = dctn(gray, type=2, norm='ortho')[:8, :8].copy()
    values[0, 0] = 0
    result = 0
    for bit in (values > np.median(values.reshape(-1)[1:])).flat:
        result = result * 2 + int(bit)
    return result


def original_data():
    images, labels, names, sources = [], [], [], []
    for filename in [f'data_batch_{i}' for i in range(1, 6)] + ['test_batch']:
        with (ROOT / 'data/cifar-10-batches-py' / filename).open('rb') as handle:
            batch = pickle.load(handle, encoding='bytes')
        rgb = batch[b'data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
        images.append(rgb)
        labels.extend(batch[b'labels'])
        names.extend(n.decode() if isinstance(n, bytes) else n for n in batch[b'filenames'])
    sources.extend(('CIFAR10/train', i) for i in range(50000))
    sources.extend(('CIFAR10/test', i) for i in range(10000))
    split = read(ROOT / 'data/splits/cifar10-seed42.json')
    if split['indices'] != make_splits(labels[:50000], 42):
        raise ValueError('Saved CIFAR split differs from deterministic reconstruction.')
    if split['targets_sha256'] != hashlib.sha256(bytes(labels[:50000])).hexdigest():
        raise ValueError('Original CIFAR labels differ from the split binding.')
    roles = [None] * 50000 + ['official_test'] * 10000
    for role, ids in split['indices'].items():
        for i in ids:
            roles[i] = role
    images.append(np.load(ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy', allow_pickle=False))
    labels.extend(np.load(ROOT / 'data/cifar10.1-v6/cifar10.1_v6_labels.npy', allow_pickle=False).tolist())
    sources.extend(('CIFAR10.1', i) for i in range(2000))
    roles.extend(['CIFAR10.1'] * 2000)
    names.extend([None] * 2000)
    for part, size in (('train', 10000), ('test', 2000)):
        with np.load(ROOT / f'data/cifar10.2/cifar102_{part}.npz', allow_pickle=False) as data:
            images.append(data['images'].copy())
            labels.extend(data['labels'].tolist())
        sources.extend((f'CIFAR10.2/{part}', i) for i in range(size))
        roles.extend([f'CIFAR10.2/{part}'] * size)
        names.extend([None] * size)
    rgb = np.concatenate(images)
    if rgb.shape != (74000, 32, 32, 3) or rgb.dtype != np.uint8 or any(r is None for r in roles):
        raise ValueError('Unexpected original image count, representation or split coverage.')
    return rgb, np.asarray(labels), sources, roles, names, split


def audit_originals(output):
    rgb, labels, sources, roles, names, split = original_data()
    exact = [hashlib.sha256(image.tobytes()).hexdigest() for image in rgb]
    perceptual = [perceptual_hash(image) for image in rgb]
    exact_groups, role_hashes = defaultdict(list), defaultdict(set)
    for i, key in enumerate(exact):
        exact_groups[key].append(i)
        role_hashes[roles[i]].add(key)
    exact_cross = {' vs '.join((a, b)): len(role_hashes[a] & role_hashes[b])
                   for a, b in combinations(sorted(role_hashes), 2)}
    with np.load(ROUND11 / 'split-ids.npz', allow_pickle=False) as data:
        current = {int(i): role for role in data.files for i in data[role]}
    folds = {}
    for fold in range(5):
        for i in read(ROUND11 / 'fit' / f'fold-{fold}' / 'split.json')['held_ids']:
            folds[int(i)] = fold

    def row(i):
        dataset, original_id = sources[i]
        result = {'dataset': dataset, 'id': original_id, 'role': roles[i],
                  'class': int(labels[i]), 'phash64': f'{perceptual[i]:016x}'}
        if names[i] is not None:
            result['source_filename'] = names[i]
        if i in current:
            result['current_partition'] = current[i]
            result['outer_fold'] = folds.get(i)
        return result

    index, pairs, cross_counts, affected = ThreeBandIndex(), [], Counter(), defaultdict(set)
    for i, value in enumerate(perceptual):
        for j in index.neighbors(value):
            difference = rgb[j].astype(np.float64) - rgb[i].astype(np.float64)
            pair = {'left': row(j), 'right': row(i), 'distance': (value ^ perceptual[j]).bit_count(),
                    'RGB_RMSE': float(np.sqrt(np.square(difference).mean()))}
            pairs.append(pair)
            if roles[j] != roles[i]:
                key = ' vs '.join(sorted((roles[j], roles[i])))
                cross_counts[key] += 1
                affected[key + '|' + roles[j]].add(j)
                affected[key + '|' + roles[i]].add(i)
        index.add(value)
    cross_folds = [p for p in pairs if p['left'].get('current_partition') == 'fit'
                   and p['right'].get('current_partition') == 'fit'
                   and p['left']['outer_fold'] != p['right']['outer_fold']]
    result = {'originals_checked': len(rgb), 'split_reconstruction_exact': True,
              'split_counts': {k: len(v) for k, v in split['indices'].items()},
              'split_index_intersections': {' vs '.join((a, b)): len(set(split['indices'][a]) & set(split['indices'][b]))
                                           for a, b in combinations(split['indices'], 2)},
              'exact_duplicate_groups': [rows for rows in exact_groups.values() if len(rows) > 1],
              'exact_cross_role_hash_counts': exact_cross,
              'pHash_distance_threshold': 4, 'pHash_pairs_are_candidates_not_all_verified_source_duplicates': True,
              'pHash_neighbor_pairs': len(pairs), 'pHash_cross_role_pair_counts': dict(cross_counts),
              'pHash_cross_role_affected_rows': {k: len(v) for k, v in affected.items()},
              'current_fit_cross_fold_pairs': cross_folds}
    write(output / 'originals.json', result)
    write(output / 'near-neighbor-pairs.json', pairs)
    return result, exact, perceptual


def audit_training(output):
    from scripts.audit_independent_model_round11 import independent_features, audit_lr

    with np.load(ROUND11 / 'split-ids.npz', allow_pickle=False) as data:
        partitions = {key: data[key].copy() for key in data.files}
    with np.load(ROUND11 / 'fit/input.npz', allow_pickle=False) as data:
        fit = {key: data[key].copy() for key in data.files}
    features = independent_features(fit)
    counter = Counter(LR_models_checked=0, maximum_LR_gradient_residual=0.)
    result = {}
    for name in ('R0', 'R1-43', 'R1-44'):
        model_path = ROUND13 / 'models' / (name + '.joblib')
        bundle = joblib.load(model_path)
        audit_lr(bundle, features[name], fit['errors'], fit['ids'], counter)
        if sha(model_path) != sha(ROUND11 / 'policy/models' / (name + '.joblib')):
            raise ValueError('Current scoring model differs from its original Fit refit.')
        result[name] = {'train_samples': len(bundle['train_ids']),
                        'train_id_intersections': {k: len(np.intersect1d(bundle['train_ids'], v)) for k, v in partitions.items()},
                        'training_only_scaler_and_LR_objective_recomputed': True}
    protocol = read(ROOT / 'outputs/experiments/main/runs/final-protocol-v1.json')
    resolver = AssetResolver(ROOT)
    cache = resolver.resolve(protocol['train_cache'], protocol['input_sha256'][protocol['train_cache']])
    logical_model = str(Path(protocol['model_run']) / 'models.joblib')
    model = resolver.resolve(logical_model, protocol['input_sha256'][logical_model])
    bundle = joblib.load(model)
    with np.load(cache, allow_pickle=False) as data:
        ids, x = data['original_image_id'], data['features']
    np.testing.assert_array_equal(ids, read(ROOT / 'data/splits/cifar10-seed42.json')['indices']['reliability_train'])
    np.testing.assert_allclose(bundle['scaler'].mean_, x.mean(0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(bundle['scaler'].var_, x.var(0), rtol=0, atol=1e-10)
    result['formal_RM'] = {'train_samples': len(ids), 'training_only_scaler_recomputed': True,
                           'train_id_intersections': {k: len(np.intersect1d(ids, v)) for k, v in partitions.items()},
                           'old_Policy_Check_are_independent_holdout_for_this_model': False}
    result['LR_checks'] = dict(counter)
    write(output / 'training.json', result)
    return result


def audit_cinic_neighbors(output, exact, perceptual):
    old_test = ROOT / 'outputs/experiments/round12/runs/independent-confirmation-20261119/select'
    records = read(old_test / 'included.json') + read(old_test / 'excluded.json')
    if len(records) != 70000:
        raise ValueError('Old CINIC test source scope is incomplete.')
    index, old_exact = ThreeBandIndex(), set(exact)
    for value in perceptual:
        index.add(value)
    for record in records:
        index.add(int(record['phash64'], 16))
        old_exact.add(record['pixel_sha256'])
    result = {}
    for stage in ('develop', 'confirm'):
        included = read(ROUND13 / stage / 'selection/included.json')
        hits = sum(bool(index.neighbors(int(r['phash64'], 16))) for r in included)
        exact_hits = sum(r['pixel_sha256'] in old_exact for r in included)
        if hits or exact_hits:
            raise ValueError(f'Retained {stage} image overlaps the declared old-source scope.')
        result[stage] = {'retained_originals': len(included), 'old_originals': len(index.values),
                         'exact_pixel_neighbors': exact_hits, 'pHash_neighbors': hits,
                         'manifest_neighbors_recomputed': True,
                         'official_image_bytes_require_the_separate_full_source_audit': True}
        if stage == 'develop':
            all_development = read(ROUND13 / stage / 'selection/all-origins.json')
            if len(all_development) != 70000:
                raise ValueError('Full development source scope is incomplete.')
            for record in all_development:
                index.add(int(record['phash64'], 16))
                old_exact.add(record['pixel_sha256'])
    write(output / 'cinic-neighbors.json', result)
    return result


def summarize_findings(originals, training):
    overlap = training['formal_RM']['train_id_intersections']
    findings = {
        'exact_duplicate_groups': len(originals['exact_duplicate_groups']),
        'cross_role_pHash_candidate_pairs': sum(originals['pHash_cross_role_pair_counts'].values()),
        'current_fit_cross_fold_near_pairs': len(originals['current_fit_cross_fold_pairs']),
        'formal_RM_old_Policy_Check_training_samples': overlap['policy'] + overlap['check'],
    }
    return {'findings_detected': any(findings.values()), 'finding_counts': findings,
            'blanket_no_leakage_claim_supported': False,
            'scope_limit': 'Exact pixels and pHash<=4 do not cover all semantic near duplicates or adaptive test reuse.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory under outputs/experiments/shared/audits.')
    parser.add_argument('--verify-cinic', action='store_true', help='Also reconstruct full official CINIC sources and exclusions.')
    args = parser.parse_args(argv)
    output = args.output.absolute()
    audit_root = (ROOT / 'outputs/experiments/shared/audits').resolve()
    if output.parent.resolve() != audit_root:
        raise ValueError('The audit output must be a direct child of the shared audit directory.')
    output.mkdir(parents=True, exist_ok=False)
    try:
        write(output / 'verified-inputs.json', verify_frozen_inputs())
        originals, exact, perceptual = audit_originals(output)
        print({'originals_checked': originals['originals_checked'], 'near_neighbor_pairs': originals['pHash_neighbor_pairs']}, flush=True)
        training = audit_training(output)
        cinic = audit_cinic_neighbors(output, exact, perceptual)
        if args.verify_cinic:
            from scripts.audit_conditional_auxiliary_round13 import audit_sources
            verified = {}
            for stage in ('develop', 'confirm'):
                _, summary = audit_sources(ROUND13, stage)
                verified[stage] = {'summary_recomputed': summary, 'official_archive_and_saved_image_pixels_checked': True,
                                   'old_source_pixels_checked': True, 'exclusions_and_near_duplicate_groups_recomputed': True}
                write(output / 'cinic-full-sources.json', verified)
        summary = {'completed_at': datetime.now().astimezone().isoformat(), 'read_only_inputs': True,
                   'new_training': False, 'new_image_model_inference': False,
                   **summarize_findings(originals, training),
                   'originals_checked': originals['originals_checked'],
                   'current_fit_cross_fold_near_pairs': len(originals['current_fit_cross_fold_pairs']),
                   'formal_RM_old_evaluation_overlap': training['formal_RM']['train_id_intersections'],
                   'CINIC_manifest_neighbors': cinic, 'full_CINIC_source_audit_run_in_this_command': args.verify_cinic,
                   'script_sha256': sha(Path(__file__).absolute())}
        write(output / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except Exception as error:
        write(output / 'failure.json', {'error_type': type(error).__name__, 'message': str(error)})
        raise


if __name__ == '__main__':
    main()
