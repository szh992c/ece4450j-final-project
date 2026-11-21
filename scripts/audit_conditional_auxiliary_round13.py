"""Independent reconstruction of round13 sources, routing, quality and timing."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
import tarfile

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.audit_cross_layer_round10 import (audit_pair, compare_fields, independent_acceptance,
                                              probability_fields, independent_counts)
from scripts.audit_independent_model_round11 import independent_features, model_score, audit_lr
from scripts.audit_independent_confirmation_round12 import independent_aurc
from scripts.confirm_cross_layer_round10 import old_images
from src.asset_paths import logical_path
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import CLASSES, IMAGENET_NAME, HammingIndex
from src.conditional_auxiliary_evidence import (ROOT, bounded, read, read_events, check_sources,
    verify_stage, create_audit_directory, publish_audit, verify_audit)
from src.evaluate_baselines import file_sha256


VIEWS = ('clean', 'augmented')
OLD_TEST = ROOT / 'outputs/experiments/round12/runs/independent-confirmation-20261119/select'


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def pixel_digest(rgb):
    return hashlib.sha256(np.asarray(rgb, np.uint8).tobytes()).hexdigest()


def perceptual_hash(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert('L'), np.float64)
    values = dctn(gray, type=2, norm='ortho')[:8, :8].copy()
    values[0, 0] = 0
    result = 0
    for bit in (values > np.median(values.reshape(-1)[1:])).flat:
        result = result * 2 + int(bit)
    return result


def canonical(path):
    with Image.open(path) as image:
        if image.mode != 'RGB' or image.size != (32, 32):
            raise ValueError('Saved canonical source mode or dimensions changed.')
        return np.asarray(image, np.uint8)


def audit_sources(run, stage):
    folder = run / stage / 'selection'
    partition = 'train' if stage == 'develop' else 'valid'
    included, excluded = read(folder / 'included.json'), read(folder / 'excluded.json')
    records = read(folder / 'all-origins.json')
    recorded = {r['source_id']: r for r in records}
    if (len(records) != 70000 or len(recorded) != 70000
            or len(included) + len(excluded) != 70000
            or len({r['source_id'] for r in included + excluded}) != 70000):
        raise ValueError('Source/exclusion manifest cardinality is incomplete.')
    if [r['source_id'] for r in records] != sorted(recorded):
        raise ValueError('Source IDs do not follow the fixed filename ordering.')
    for record in included + excluded:
        if any(record.get(key) != value for key, value in recorded[record['source_id']].items()):
            raise ValueError('Retained/excluded source record differs from its official-origin record.')
    if [r['source_id'] for r in included] != sorted(r['source_id'] for r in included):
        raise ValueError('Included originals do not follow the fixed source-filename order.')
    archive, count, modes = ROOT / 'data/cinic10/CINIC-10.tar.gz', Counter(), Counter()
    with tarfile.open(archive, 'r:gz') as stream:
        for member in stream:
            parts = Path(member.name).as_posix().split('/')
            if member.issym() or member.islnk() or member.name.startswith(('/', '\\')) or '..' in parts:
                raise ValueError('Unsafe archive source.')
            if not member.isfile() or len(parts) < 3 or parts[-3] != partition or parts[-2] not in CLASSES:
                continue
            if parts[-1].startswith('cifar'):
                count['CIFAR'] += 1
                continue
            if not IMAGENET_NAME.fullmatch(parts[-1]):
                raise ValueError('Unknown source ID.')
            source_id = parts[-1][:-4]
            record = recorded[source_id]
            with stream.extractfile(member) as image_stream, Image.open(image_stream) as image:
                if image.mode not in ('RGB', 'L') or image.size != (32, 32):
                    raise ValueError('Official source dimensions or native mode changed.')
                raw = np.asarray(image, np.uint8)
                rgb = np.repeat(raw[:, :, None], 3, axis=2) if image.mode == 'L' else raw
                modes[image.mode] += 1
                if record['native_mode'] != image.mode:
                    raise ValueError('Native image mode differs from source receipt.')
            if (record['label'] != CLASSES.index(parts[-2]) or record['relative'] != '/'.join(parts[-2:])
                    or record['pixel_sha256'] != pixel_digest(rgb)
                    or record['phash64'] != f'{perceptual_hash(rgb):016x}'):
                raise ValueError('Saved source identifier, label, pixel or perceptual digest differs from official bytes.')
            path = Path(record['path'])
            if not path.resolve().is_relative_to((folder / 'images').resolve()) or pixel_digest(canonical(path)) != pixel_digest(rgb):
                raise ValueError('Source entity escaped its directory or changed pixels.')
            count['ImageNet'] += 1
    if dict(count) != {'ImageNet': 70000, 'CIFAR': 20000} or len(records) != 70000 or len(recorded) != 70000:
        raise ValueError('Official partition origin cardinality changed.')
    print({'audit_stage': stage, 'official_pixels_checked': 70000}, flush=True)
    old_exact, old = set(), HammingIndex()
    for rgb in old_images(ROOT):
        old_exact.add(pixel_digest(rgb))
        old.add(perceptual_hash(rgb))
    old_records = read(OLD_TEST / 'included.json') + read(OLD_TEST / 'excluded.json')
    if stage == 'confirm':
        old_records += read(run / 'develop/selection/all-origins.json')
    for record in old_records:
        rgb = canonical(record['path'])
        if pixel_digest(rgb) != record['pixel_sha256']:
            raise ValueError('Previously used exclusion image changed pixels.')
        old_exact.add(pixel_digest(rgb))
        old.add(perceptual_hash(rgb))
    parents, internal, candidates, expected_excluded = [], HammingIndex(), [], {}

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for record in records:
        exact, perceptual = record['pixel_sha256'], int(record['phash64'], 16)
        reason = 'exact_old_pixels' if exact in old_exact else 'phash_old_neighbor' if old.neighbors(perceptual) else None
        if reason:
            expected_excluded[record['source_id']] = reason
            continue
        neighbors = internal.neighbors(perceptual)
        current = internal.add(perceptual)
        parents.append(current)
        candidates.append(record)
        for neighbor in neighbors:
            a, b = find(current), find(neighbor)
            parents[max(a, b)] = min(a, b)
    labels = {}
    for index, record in enumerate(candidates):
        labels.setdefault(find(index), set()).add(record['label'])
    conflicts = {g for g, classes in labels.items() if len(classes) > 1}
    expected_included = {}
    for index, record in enumerate(candidates):
        group = find(index)
        if group in conflicts:
            expected_excluded[record['source_id']] = 'near_duplicate_group_crosses_classes'
        else:
            expected_included[record['source_id']] = group
    if ({r['source_id']: r['group_id'] for r in included} != expected_included
            or {r['source_id']: r['reason'] for r in excluded} != expected_excluded):
        raise ValueError('Exclusion reasons or internal near-duplicate groups differ from independent reconstruction.')
    summary = read(folder / 'summary.json')
    expected_summary = {'initial_ImageNet_candidates': 70000, 'old_originals_checked': len(old.hashes),
        'old_unique_pixel_hashes': len(old_exact), 'included': len(included), 'excluded': len(excluded),
        'groups': len(set(expected_included.values())), 'cross_class_groups_removed': len(conflicts),
        'exclusion_reasons': dict(Counter(expected_excluded.values())),
        'per_class': {str(c): sum(r['label'] == c for r in included) for c in range(10)},
        'model_scores_used_for_selection': False, 'phash_distance': 4,
        'ImageNet': 70000, 'CIFAR': 20000, 'native_modes': dict(modes), 'partition': partition,
        'all_old_test_candidates': 70000, 'all_old_train_candidates': 70000 if stage == 'confirm' else 0}
    if summary != expected_summary:
        raise ValueError('Source scope summary differs from independent counts.')
    return included, expected_summary


def independent_bootstrap(data, scores):
    groups, first, inverse = np.unique(data['groups'], return_index=True, return_inverse=True)
    labels = data['targets'][first]
    np.testing.assert_array_equal(labels[inverse], data['targets'])
    strata = [np.flatnonzero(labels == c) for c in range(10)]
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in data['ids']])
    orders = {name: [np.lexsort((keys, row)) for row in values] for name, values in scores.items()}
    rng, result = np.random.default_rng(20261163), {name: np.empty((2000, 3)) for name in scores}
    for draw in range(2000):
        group_counts = np.zeros(len(groups), np.int64)
        for rows in strata:
            group_counts[rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)))
        counts = group_counts[inverse]
        budget = int(np.ceil(.9 * counts.sum()))
        for name, view_orders in orders.items():
            accepted_errors = []
            for j, order in enumerate(view_orders):
                accepted = np.minimum(counts[order], np.maximum(budget - np.cumsum(counts[order]) + counts[order], 0))
                accepted_errors.append(int(accepted @ data['errors'][j, order]))
            result[name][draw] = (accepted_errors[0] / budget, accepted_errors[1] / budget,
                                  sum(accepted_errors) / (2 * budget))
    return result


def independent_point(candidate, full, msp):
    risk = lambda row, view: Fraction(row[view]['at_90']['accepted_errors'], row[view]['at_90']['accepted'])
    mean = lambda row: (risk(row, 'clean') + risk(row, 'augmented')) / 2
    m, c = mean(candidate) - mean(full), risk(candidate, 'clean') - risk(full, 'clean')
    return {'pass': bool(m <= Fraction(1, 500) and c <= Fraction(1, 1000) and mean(candidate) < mean(msp)),
            'M_minus_full': float(m), 'clean_minus_full': float(c), 'M_minus_MSP': float(mean(candidate) - mean(msp))}


def audit_quality(run, stage, output):
    create_audit_directory(run, output)
    config = check_sources(run)
    summary = verify_stage(run, stage)
    audited_receipt = file_sha256(run / stage / 'stage-receipt.json')
    if stage == 'confirm':
        verify_audit(run, 'develop')
    records, source_summary = audit_sources(run, stage)
    data = arrays(run / stage / 'input.npz')
    predictions = arrays(run / stage / 'predictions.npz')
    called, conditional_logits = arrays(run / stage / 'called.npz'), arrays(run / stage / 'conditional-logits.npz')
    forward_receipts = read(run / stage / 'conditional-forward-receipts.json')
    frozen = read(run / 'develop/frozen-routing.json')
    ids = np.arange(2_000_000 if stage == 'develop' else 3_000_000,
                   (2_000_000 if stage == 'develop' else 3_000_000) + len(records))
    np.testing.assert_array_equal(data['ids'], ids)
    np.testing.assert_array_equal(data['targets'], [r['label'] for r in records])
    np.testing.assert_array_equal(data['groups'], [r['group_id'] for r in records])
    np.testing.assert_array_equal(data['errors'], data['final_logits'].argmax(2) != data['targets'][None, :])
    np.testing.assert_array_equal(predictions['prediction'], data['final_logits'].argmax(2))
    input_digests = read(run / stage / 'paired-input-digests.json')
    if set(input_digests) != set(VIEWS):
        raise ValueError('Paired input digest views are incomplete.')
    for j, view in enumerate(VIEWS):
        expected_starts = list(range(0, len(ids), 128))
        if ([r['start'] for r in input_digests[view]] != expected_starts
                or any(r['rows'] != min(128, len(ids) - r['start']) for r in input_digests[view])):
            raise ValueError('Input digest coverage is not complete and gap-free.')
        for receipt in input_digests[view]:
            start, n = receipt['start'], receipt['rows']
            pixels = np.stack([canonical(r['path']) for r in records[start:start + n]])
            images = pixels.transpose(0, 3, 1, 2).copy() if j == 0 else np.stack([
                apply_augmentation(rgb, make_augmentation_plan(int(i), 20261155)).numpy()
                for rgb, i in zip(pixels, ids[start:start + n])])
            if receipt['dtype'] != str(images.dtype) or hashlib.sha256(images.tobytes()).hexdigest() != receipt['sha256']:
                raise ValueError('Paired model input bytes changed.')
    features = independent_features(data)
    models = {name: joblib.load(run / 'models' / (name + '.joblib')) for name in ('R0', 'R1-43', 'R1-44')}
    counter = {'fields': 0, 'maximum_difference': 0., 'LR_models_checked': 0, 'maximum_LR_gradient_residual': 0.}
    original_fit = arrays(ROOT / 'outputs/experiments/round11/history/independent-model-round11-20261119/fit/input.npz')
    original_x = independent_features(original_fit)
    for name, bundle in models.items():
        source = ROOT / config['source_run'] / 'models' / (name + '.joblib')
        if file_sha256(source) != file_sha256(run / 'models' / (name + '.joblib')):
            raise ValueError('A frozen scorer was modified or refitted.')
        audit_lr(bundle, original_x[name], original_fit['errors'], original_fit['ids'], counter)
    scores = {name: model_score(bundle, features[name]) for name, bundle in models.items()}
    scores['MSP'] = 1 - features['R0'][:, :, 0]
    # Reconstruct arithmetic independently, then use validated production values for exact ties.
    for name, value in scores.items():
        np.testing.assert_allclose(predictions[name], value, rtol=0, atol=1e-11)
    decision_scores = {name: predictions[name] for name in scores}
    if stage == 'develop':
        thresholds = {}
        for budget in (.10, .25, .40):
            k = int(np.ceil((1 - budget) * len(ids))) - 1
            thresholds[str(budget)] = float(max(np.sort(row)[k] for row in decision_scores['R0']))
        if frozen['all_thresholds'] != thresholds:
            raise ValueError('Frozen call thresholds differ from exact development order statistics.')
        expected_routes = {f'C{int(q * 100):02d}-{seed}': {'seed': seed, 'threshold': thresholds[str(q)], 'budget': q}
                           for q in (.10, .25, .40) for seed in (43, 44)}
        if frozen['routes'] != expected_routes:
            raise ValueError('Frozen route dictionary differs from the prescribed seeds, budgets or thresholds.')
        candidates = tuple(f'C{int(q * 100):02d}-{seed}' for q in (.10, .25, .40) for seed in (43, 44))
    else:
        candidates = (frozen['selection']['primary'], frozen['selection']['replication'])
    if set(called) != set(candidates) or set(conditional_logits) != set(candidates):
        raise ValueError('Conditional main/replication candidates are incomplete.')
    for name in candidates:
        route = frozen['routes'][name]
        mask = decision_scores['R0'] > route['threshold']
        np.testing.assert_array_equal(called[name], mask)
        raw = dict(data)
        raw[f'aux{route["seed"]}_logits'] = conditional_logits[name]
        reconstructed = independent_features(raw)[f'R1-{route["seed"]}']
        value = model_score(models[f'R1-{route["seed"]}'], reconstructed)
        scores[name] = np.where(mask, value, scores['R0'])
        np.testing.assert_allclose(predictions[name], scores[name], rtol=0, atol=1e-11)
        np.testing.assert_array_equal(predictions[name][~mask], predictions['R0'][~mask])
        decision_scores[name] = predictions[name]
        if conditional_logits[name][~mask].any():
            raise ValueError('Uncalled rows contain consumed auxiliary evidence.')
        expected_receipts = []
        for j, view in enumerate(VIEWS):
            for start in range(0, len(ids), 128):
                sl = slice(start, start + 128)
                chosen = mask[j, sl]
                expected_receipts.append({'view': view, 'start': start, 'rows': len(ids[sl]),
                    'called_ids': ids[sl][chosen].tolist(),
                    'observed_forward_rows': [int(chosen.sum())] if chosen.any() else [],
                    'called_logits_sha256': hashlib.sha256(conditional_logits[name][j, sl][chosen].tobytes()).hexdigest()})
        if forward_receipts[name] != expected_receipts:
            raise ValueError('Observed conditional-forward receipts differ from routed IDs and actual logits.')
    points = read(run / stage / 'metrics.json')
    if set(points) != set(scores):
        raise ValueError('Not all fixed comparators remain present.')
    exact_points = {}
    for name, values in decision_scores.items():
        stats = [independent_counts(data['errors'][j], independent_acceptance(ids, values[j]).astype(bool)) for j in range(2)]
        exact_points[name] = {'clean': {'at_90': stats[0]}, 'augmented': {'at_90': stats[1]},
                              'M': float(sum(Fraction(s['accepted_errors'], s['accepted']) for s in stats) / 2)}
    cutoffs = frozen['cutoffs']
    for name, values in decision_scores.items():
        np.testing.assert_allclose(predictions[name], values, rtol=0, atol=1e-11)
        if stage == 'develop':
            expected_cutoff = float(np.sort(values[0])[int(np.ceil(.9 * len(ids))) - 1])
            np.testing.assert_equal(cutoffs[name], expected_cutoff)
        audit_pair(points[name], ids, data['errors'], values, counter, cutoff=cutoffs[name], probability=name != 'MSP')
        for j, view in enumerate(VIEWS):
            accepted = independent_acceptance(ids, values[j]).astype(bool)
            np.testing.assert_array_equal(predictions[name + '_accepted'][j], accepted)
            np.testing.assert_array_equal(predictions[name + '_fixed'][j], values[j] <= cutoffs[name])
            compare_fields(points[name][view], {'aurc': independent_aurc(data['errors'][j], values[j]),
                'accuracy': float(1 - data['errors'][j].mean()), 'total_errors': int(data['errors'][j].sum())}, counter)
            if name == 'MSP':
                compare_fields(points[name][view]['probability'], probability_fields(data['errors'][j], values[j]), counter)
    calls_summary = read(run / stage / 'calls.json')
    for name, mask in called.items():
        for j, view in enumerate(VIEWS):
            compare_fields(calls_summary[name][view], {'called': int(mask[j].sum()), 'originals': len(ids),
                'rate': float(mask[j].mean())}, counter)
    decomposition = read(run / stage / 'decomposition.json')
    if set(decomposition) != {name + ' minus ' + ref for name in candidates for ref in (f'R1-{int(name[-2:])}', 'MSP')}:
        raise ValueError('Rejection decomposition comparators are incomplete.')
    for key, views in decomposition.items():
        candidate, reference = key.split(' minus ')
        for j, view in enumerate(VIEWS):
            a = independent_acceptance(ids, decision_scores[reference][j]).astype(bool)
            b = independent_acceptance(ids, decision_scores[candidate][j]).astype(bool)
            e = data['errors'][j].astype(bool)
            sets = {'new_rejected_errors': a & ~b & e, 'new_rejected_correct': a & ~b & ~e,
                    'refilled_errors': ~a & b & e, 'refilled_correct': ~a & b & ~e}
            for label, mask in sets.items():
                if views[view][label] != {'count': int(mask.sum()), 'ids': ids[mask].tolist()}:
                    raise ValueError('New rejection/refill decomposition differs from accepted sets.')
            if views[view]['net_errors_removed'] != int(sets['new_rejected_errors'].sum() - sets['refilled_errors'].sum()):
                raise ValueError('Net error reduction differs from integer decomposition.')
    if stage == 'develop':
        screens, chosen = {}, None
        for q in (.10, .25, .40):
            rows = {str(seed): independent_point(exact_points[f'C{int(q * 100):02d}-{seed}'], exact_points[f'R1-{seed}'], exact_points['MSP'])
                    for seed in (43, 44)}
            rows['pass'] = all(rows[str(seed)]['pass'] for seed in (43, 44))
            screens[str(q)] = rows
            if chosen is None and rows['pass']:
                chosen = q
        expected_selection = {'pass': chosen is not None, 'selected_budget': chosen,
            'primary': None if chosen is None else f'C{int(chosen * 100):02d}-43',
            'replication': None if chosen is None else f'C{int(chosen * 100):02d}-44',
            'call_threshold': None if chosen is None else frozen['all_thresholds'][str(chosen)], 'screens': screens}
        if frozen['selection'] != expected_selection:
            raise ValueError('Fixed lowest-budget selection differs from independent gate.')
        compare_fields(summary, expected_selection, counter)
        bootstrap_draws = 0
    else:
        expected_bootstrap = independent_bootstrap(data, decision_scores)
        saved_bootstrap = arrays(run / stage / 'bootstrap.npz')
        if set(saved_bootstrap) != set(expected_bootstrap):
            raise ValueError('Paired bootstrap comparators differ.')
        for name, values in expected_bootstrap.items():
            np.testing.assert_array_equal(saved_bootstrap[name], values)
        differences = read(run / stage / 'comparisons.json')
        if set(differences) != {name + ' minus ' + ref for name in candidates for ref in (f'R1-{int(name[-2:])}', 'R0', 'MSP')}:
            raise ValueError('Paired comparison entries are incomplete.')
        for key, values in differences.items():
            name, reference = key.split(' minus ')
            delta = expected_bootstrap[name] - expected_bootstrap[reference]
            for j, field in enumerate(('clean', 'augmented', 'M')):
                np.testing.assert_allclose(values['intervals'][field], np.quantile(delta[:, j], [.025, .975]), rtol=0, atol=1e-12)
                point = points[name]['M'] - points[reference]['M'] if field == 'M' else points[name][field]['at_90']['risk'] - points[reference][field]['at_90']['risk']
                np.testing.assert_allclose(values['point'][field], point, rtol=0, atol=1e-12)
        gates = {name: independent_point(exact_points[name], exact_points[f'R1-{int(name[-2:])}'], exact_points['MSP']) for name in candidates}
        primary = frozen['selection']['primary']
        full = {field: np.quantile(expected_bootstrap[primary][:, j] - expected_bootstrap['R1-43'][:, j], [.025, .975])
                for j, field in enumerate(('clean', 'augmented', 'M'))}
        msp = {field: np.quantile(expected_bootstrap[primary][:, j] - expected_bootstrap['MSP'][:, j], [.025, .975])
               for j, field in enumerate(('clean', 'augmented', 'M'))}
        interval = full['M'][1] <= .002 + 1e-14 and full['clean'][1] <= .001 + 1e-14 and msp['M'][1] < 0
        compare_fields(summary, {'pass': bool(all(g['pass'] for g in gates.values()) and interval),
            'point_gates': gates, 'primary_interval_pass': bool(interval),
            'primary': primary, 'replication': frozen['selection']['replication']}, counter)
        bootstrap_draws = 2000
    events = read_events(run)
    source_events = [e for e in events if e['event'] == 'source_selection_frozen' and e['stage'] == stage]
    scoring_events = [e for e in events if e['event'] == 'candidate_scoring_started' and e['stage'] == stage]
    if (len(source_events) != 1 or len(scoring_events) != 1
            or source_events[0]['sequence'] >= scoring_events[0]['sequence']
            or source_events[0]['included_sha256'] != file_sha256(run / stage / 'selection/included.json')):
        raise ValueError('Model scoring preceded or became detached from source selection.')
    result = {'status': 'passed', 'LR_refits': 0, 'LR_models_checked': 3, 'quality_pass': summary['pass'],
        'source_pixels_and_exclusions_recomputed': True, 'selection': source_summary,
        'paired_input_bytes_recomputed': True, 'bootstrap_draws_recomputed': bootstrap_draws,
        'features_scores_acceptance_cutoffs_gates_recomputed': True,
        'net_rejection_decomposition_recomputed': True, **counter}
    publish_audit(run, output, stage, result, audited_receipt)
    print({'audit': stage, 'status': 'passed', 'quality_pass': summary['pass']}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('develop', 'confirm', 'benchmark'))
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        run, output = bounded(args.run), bounded(args.output)
        if args.stage == 'benchmark':
            from scripts.benchmark_conditional_auxiliary_round13 import audit_cost
            audit_cost(run, output)
        else:
            audit_quality(run, args.stage, output)


if __name__ == '__main__':
    main()
