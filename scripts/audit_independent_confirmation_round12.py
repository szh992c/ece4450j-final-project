"""Independently verify source pixels, grouping, carried models, metrics and gates."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile
import sys

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_cross_layer_round10 import (audit_pair, compare_fields, independent_acceptance,
                                             independent_counts, probability_fields)
from scripts.audit_independent_model_round11 import independent_features, model_score, audit_lr, independent_bootstrap
from scripts.confirm_cross_layer_round10 import old_images
from scripts.organize_experiments import read, write, sha
from src.asset_paths import AssetResolver
from src.augmentation import apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import (ARCHIVE_BYTES, ARCHIVE_MD5, CLASSES, HammingIndex, IMAGENET_NAME)
from src.experiment_utils import Trajectory, finalize, verify_run
from src.confirmation_evidence import (source_bindings, trajectory_events,
                                       verify_independent_audit, publish_audit_pointer, create_audit_directory)


ROOT = Path(__file__).absolute().parents[1]
MODEL_METHODS = ('R0', 'R1-43', 'R1-44')
METHODS = (*MODEL_METHODS, 'formal_rm', 'MSP', 'Margin', 'Entropy')
VIEWS = ('clean', 'augmented')


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def hash_pixels(rgb):
    if rgb.shape != (32, 32, 3) or rgb.dtype != np.uint8:
        raise ValueError('Unexpected canonical source pixels in audit.')
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def perceptual_hash(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert('L'), np.float64)
    transform = dctn(gray, type=2, norm='ortho')[:8, :8].copy()
    transform[0, 0] = 0
    threshold = np.median(transform.flat[1:])
    value = 0
    for bit in (transform > threshold).flat:
        value = 2 * value + int(bit)
    return value


def verify_bindings(run):
    config, _ = source_bindings(run)
    frozen = read(run / 'frozen-protocol.json')
    selection = {'selected': 'R1', 'primary': 'R1-43', 'replication': 'R1-44', 'continue_check': True}
    if (config['selection'] != selection or frozen['selection'] != selection or config['new_LR_fits'] != 0
            or config['bootstrap_seed'] != 20261153 or config['augmentation_seed'] != 20261155):
        raise ValueError('The carried candidate or confirmation statistical settings changed.')
    source = ROOT / config['source_run']
    original = verify_run(source)
    if sha(source / 'manifest.json') != config['source_run_manifest_sha256'] or original['stop_stage'] != 'confirmation_input_contract_failed':
        raise ValueError('Original input-only failure or frozen model source changed.')
    original_cutoffs = read(source / 'policy/cutoffs.json')
    copied_cutoffs = read(run / 'cutoffs.json')
    for method in METHODS:
        if copied_cutoffs[method] != original_cutoffs[method]:
            raise ValueError('Clean Policy thresholds were changed for the independent confirmation.')
    for name in MODEL_METHODS:
        if sha(source / 'policy/models' / (name + '.joblib')) != sha(run / 'models' / (name + '.joblib')):
            raise ValueError('A carried fitted LR was altered or refitted.')
    return config


def verify_receipt(run, phase):
    folder = run / phase
    receipt = folder / 'stage-receipt.json'
    saved = read(receipt)
    if saved.get('schema') != 'round12-stage-receipt-v1' or saved.get('stage') != phase:
        raise ValueError('Stage receipt schema or phase changed.')
    events = trajectory_events(run)
    anchors = [e for e in events if e['event'] == 'stage_completed_and_bound' and e['stage'] == phase]
    if len(anchors) != 1 or anchors[0]['receipt_sha256'] != sha(receipt) or saved['config_sha256'] != sha(run / 'config.json'):
        raise ValueError('Stage receipt checksum anchor changed.')
    files = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p != receipt}
    if files != set(saved['files_sha256']):
        raise ValueError('Stage checksum receipt is incomplete.')
    for name, checksum in saved['files_sha256'].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path) != checksum:
            raise ValueError('Stage evidence changed.')
    if phase == 'select':
        scoring = [e for e in events if e['event'] == 'confirmation_candidate_scoring_started']
        if scoring and scoring[0]['sequence'] <= anchors[0]['sequence']:
            raise ValueError('Candidate scoring started before image selection was frozen.')
    return saved


def audit_selection(run, output):
    create_audit_directory(run, output)
    config = verify_bindings(run)
    verify_receipt(run, 'select')
    folder = run / 'select'
    included, excluded = read(folder / 'included.json'), read(folder / 'excluded.json')
    selection = read(folder / 'selection.json')
    records = sorted(included + excluded, key=lambda r: r['relative'])
    if len(records) != 70000 or len({r['source_id'] for r in records}) != 70000:
        raise ValueError('Official ImageNet origin cardinality changed.')
    archive = ROOT / 'data/cinic10/CINIC-10.tar.gz'
    with archive.open('rb') as handle:
        md5 = hashlib.file_digest(handle, 'md5').hexdigest()
    if archive.stat().st_size != ARCHIVE_BYTES or md5 != ARCHIVE_MD5 or sha(archive) != config['archive_sha256']:
        raise ValueError('Official archive bytes changed.')
    archive_records, discarded, modes = {}, 0, Counter()
    with tarfile.open(archive, 'r:gz') as contents:
        for member in contents:
            if not member.isfile():
                if member.issym() or member.islnk():
                    raise ValueError('Unsafe archive link.')
                continue
            parts = Path(member.name).as_posix().split('/')
            if member.name.startswith(('/', '\\')) or '..' in parts:
                raise ValueError('Unsafe official archive path.')
            if len(parts) < 3 or parts[-3] != 'test' or parts[-2] not in CLASSES:
                continue
            label, filename = CLASSES.index(parts[-2]), parts[-1]
            if filename.startswith('cifar'):
                discarded += 1
                continue
            if not IMAGENET_NAME.fullmatch(filename):
                raise ValueError('Unexpected ImageNet source identifier.')
            with contents.extractfile(member) as stream, Image.open(stream) as image:
                if image.size != (32, 32) or image.mode not in ('RGB', 'L'):
                    raise ValueError('Official source mode/size changed.')
                modes[image.mode] += 1
                raw = np.asarray(image, np.uint8)
                rgb = np.repeat(raw[:, :, None], 3, axis=2) if image.mode == 'L' else raw
            archive_records[filename[:-4]] = {'label': label, 'relative': CLASSES[label] + '/' + filename,
                                              'pixel_sha256': hash_pixels(rgb)}
    if len(archive_records) != 70000 or discarded != 20000 or dict(modes) != {'RGB': 69890, 'L': 110}:
        raise ValueError('Official origin/mode counts differ from verified source.')
    for record in records:
        archived = archive_records[record['source_id']]
        if any(archived[key] != record[key] for key in archived):
            raise ValueError('Image/label/source pixels differ from the official member.')
    old_exact, old = set(), HammingIndex()
    for count, rgb in enumerate(old_images(ROOT)):
        old_exact.add(hash_pixels(rgb))
        old.add(perceptual_hash(rgb))
        if count % 10000 == 0:
            print(json.dumps({'audit_old_images': count}), flush=True)
    parents, internal, initial, expected_excluded = [], HammingIndex(), [], {}
    for count, record in enumerate(records):
        path = Path(record['path']).resolve()
        if not path.is_relative_to((folder / 'images').resolve()):
            raise ValueError('Selected image escaped the extraction directory.')
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError('Canonical extracted image differs from the fixed contract.')
            rgb = np.asarray(image, np.uint8)
        exact, phash = hash_pixels(rgb), perceptual_hash(rgb)
        if record['pixel_sha256'] != exact or record['phash64'] != f'{phash:016x}':
            raise ValueError('Saved pixel/pHash evidence changed.')
        reason = 'exact_old_pixels' if exact in old_exact else 'phash_old_neighbor' if old.neighbors(phash) else None
        if reason:
            expected_excluded[record['source_id']] = reason
            continue
        neighbors = internal.neighbors(phash)
        current = internal.add(phash)
        parents.append(current)
        initial.append(record)
        def find(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index
        for neighbor in neighbors:
            a, b = find(current), find(neighbor)
            parents[max(a, b)] = min(a, b)
        if count % 10000 == 0:
            print(json.dumps({'audit_candidate_images': count}), flush=True)
    labels = {}
    for index, record in enumerate(initial):
        labels.setdefault(find(index), set()).add(record['label'])
    conflicts = {group for group, cls in labels.items() if len(cls) > 1}
    expected_included = {}
    for index, record in enumerate(initial):
        group = find(index)
        if group in conflicts:
            expected_excluded[record['source_id']] = 'near_duplicate_group_crosses_classes'
        else:
            expected_included[record['source_id']] = group
    if set(expected_included) != {r['source_id'] for r in included} or expected_excluded != {r['source_id']: r['reason'] for r in excluded}:
        raise ValueError('Old-image exclusion or internal grouping differs from independent reconstruction.')
    if any(r['group_id'] != expected_included[r['source_id']] for r in included):
        raise ValueError('Internal duplicate group IDs differ.')
    if selection['old_pixels_checked'] != len(old.hashes) or selection['model_scores_used_for_selection']:
        raise ValueError('Selection evidence does not match old-image scope/no-scoring rule.')
    result = {'status': 'passed', 'official_ImageNet_candidates': 70000, 'removed_CIFAR_origins': discarded,
        'native_modes': dict(modes), 'old_originals_checked': len(old.hashes), 'included': len(included),
        'excluded': len(excluded), 'retained_groups': len(set(expected_included.values())),
        'source_archive_sha256': sha(archive), 'selection_receipt_sha256': sha(folder / 'stage-receipt.json'),
        'all_origin_pixels_and_labels_verified': True, 'old_overlap_and_internal_groups_independently_recomputed': True,
        'candidate_inference_performed': False, 'new_model_fits': 0, 'auditor_sha256': sha(Path(__file__))}
    write(output / 'audit.json', result)
    publish_audit_pointer(run, output / 'audit.json', result, 'selection-audit.json')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def independent_aurc(errors, score):
    order = np.argsort(score, kind='stable')
    values, e = score[order], errors[order]
    boundaries = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(e)]
    cumulative = np.empty(len(e), np.float64)
    preceding = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        count = int(e[start:end].sum())
        cumulative[start:end] = preceding + np.arange(1, end - start + 1) * count / (end - start)
        preceding += count
    return float(np.mean(cumulative / np.arange(1, len(e) + 1)))


def audit_quality(run, output):
    create_audit_directory(run, output)
    config = verify_bindings(run)
    verify_receipt(run, 'select')
    verify_receipt(run, 'confirm')
    verify_independent_audit(run, 'selection')
    stage = run / 'confirm'
    data = arrays(stage / 'input.npz')
    included = read(run / 'select/included.json')
    np.testing.assert_array_equal(data['ids'], np.arange(1_000_000, 1_000_000 + len(included)))
    np.testing.assert_array_equal(data['targets'], [r['label'] for r in included])
    np.testing.assert_array_equal(data['groups'], [r['group_id'] for r in included])
    np.testing.assert_array_equal(data['errors'], data['final_logits'].argmax(2) != data['targets'][None, :])
    for value in data.values():
        if value.dtype.kind in 'fc' and not np.isfinite(value).all():
            raise ValueError('Nonfinite saved evaluation values.')
    reconstructed = independent_features(data)
    max_feature = 0
    for name in MODEL_METHODS:
        max_feature = max(max_feature, float(np.abs(reconstructed[name] - data['x_' + name]).max()))
        np.testing.assert_allclose(data['x_' + name], reconstructed[name], rtol=0, atol=1e-12)
    original_input = arrays(ROOT / config['source_run'] / 'fit/input.npz')
    counter = {'fields': 0, 'maximum_difference': 0., 'LR_models_checked': 0, 'maximum_LR_gradient_residual': 0.}
    models = {name: joblib.load(run / 'models' / (name + '.joblib')) for name in MODEL_METHODS}
    scores = {}
    for name, model in models.items():
        audit_lr(model, original_input['x_' + name], original_input['errors'], original_input['ids'], counter)
        scores[name] = model_score(model, data['x_' + name])
    formal = read(ROOT / 'outputs/final-protocol-v1.json')
    rm = joblib.load(Path(formal['model_run']) / 'models.joblib')
    lr = rm['models']['RM-Clean']
    standardized = (data['x_R0'] - rm['scaler'].mean_) / rm['scaler'].scale_
    scores['formal_rm'] = 1 - expit(standardized @ lr.coef_[0] + lr.intercept_[0])
    scores['MSP'], scores['Margin'], scores['Entropy'] = 1 - data['x_R0'][:, :, 0], -data['x_R0'][:, :, 2], data['x_R0'][:, :, 1]
    for name in ('formal_rm', 'MSP', 'Margin', 'Entropy'):
        np.testing.assert_allclose(data[name], scores[name], rtol=0, atol=1e-12)
    pred, metrics = arrays(stage / 'predictions.npz'), read(stage / 'metrics.json')
    if set(metrics) != set(METHODS):
        raise ValueError('Missing frozen comparator metrics.')
    cutoffs = read(run / 'cutoffs.json')
    for name, score in scores.items():
        np.testing.assert_allclose(pred[name], score, rtol=0, atol=1e-12)
        audit_pair(metrics[name], data['ids'], data['errors'], score, counter, cutoff=cutoffs[name], probability=name in MODEL_METHODS)
        for j, view in enumerate(VIEWS):
            mask = independent_acceptance(data['ids'], score[j]).astype(bool)
            np.testing.assert_array_equal(pred[name + '_accepted'][j], mask)
            np.testing.assert_array_equal(pred[name + '_fixed'][j], score[j] <= cutoffs[name])
            compare_fields(metrics[name][view], {'aurc': independent_aurc(data['errors'][j], score[j]),
                'accuracy': float(1 - data['errors'][j].mean()), 'total_errors': int(data['errors'][j].sum())}, counter)
            if name in ('formal_rm', 'MSP'):
                compare_fields(metrics[name][view]['probability'], probability_fields(data['errors'][j], score[j]), counter)
    expected_decomposition = {}
    for name in ('R1-43', 'R1-44'):
        for reference in ('R0', 'formal_rm'):
            record = {}
            for j, view in enumerate(VIEWS):
                error = data['errors'][j].astype(bool)
                baseline = independent_acceptance(data['ids'], scores[reference][j]).astype(bool)
                candidate = independent_acceptance(data['ids'], scores[name][j]).astype(bool)
                new_reject, refill = baseline & ~candidate, ~baseline & candidate
                masks = {'new_rejected_errors': new_reject & error, 'new_rejected_correct': new_reject & ~error,
                         'refilled_errors': refill & error, 'refilled_correct': refill & ~error}
                record[view] = {key: {'count': int(mask.sum()), 'ids': data['ids'][mask].tolist()} for key, mask in masks.items()}
                record[view]['net_errors_removed'] = int((new_reject & error).sum() - (refill & error).sum())
                if int(new_reject.sum()) != int(refill.sum()):
                    raise ValueError('The fixed acceptance-budget set decomposition changed.')
            expected_decomposition[name + ' minus ' + reference] = record
    if expected_decomposition != read(stage / 'decomposition.json'):
        raise ValueError('Newly rejected/refilled image sets differ from independent reconstruction.')
    # Paired augmented input bytes are reconstructed before using any bootstrap result.
    stored_inputs = read(stage / 'paired-input-digests.json')
    for view in VIEWS:
        reconstructed_digests = []
        for start in range(0, len(included), 128):
            pixels = []
            for record in included[start:start + 128]:
                with Image.open(record['path']) as image:
                    if image.mode != 'RGB' or image.size != (32, 32):
                        raise ValueError('Selected canonical source mode or dimensions changed.')
                    rgb = np.asarray(image, np.uint8)
                    if hash_pixels(rgb) != record['pixel_sha256']:
                        raise ValueError('Selected source pixels changed after their independent audit.')
                    pixels.append(rgb)
            pixels = np.stack(pixels)
            batch = pixels.transpose(0, 3, 1, 2).copy() if view == 'clean' else np.stack([
                apply_augmentation(rgb, make_augmentation_plan(int(i), 20261155)).numpy()
                for rgb, i in zip(pixels, data['ids'][start:start + 128])])
            reconstructed_digests.append({'start': start, 'rows': len(batch), 'dtype': str(batch.dtype),
                                          'input_sha256': hashlib.sha256(batch.tobytes()).hexdigest()})
        if reconstructed_digests != stored_inputs[view]:
            raise ValueError('The fixed clean/augmented paired input bytes changed.')
    expected_boot = independent_bootstrap(data['ids'], data['targets'], data['errors'], scores, groups=data['groups'])
    saved_boot = arrays(stage / 'bootstrap.npz')
    if set(saved_boot) != set(METHODS) or any(v.shape != (2000, 3) for v in saved_boot.values()):
        raise ValueError('Incomplete paired bootstrap method/draw evidence.')
    for name in METHODS:
        np.testing.assert_allclose(saved_boot[name], expected_boot[name], rtol=0, atol=0)
    differences = read(stage / 'comparisons.json')
    expected_names = {name + ' minus ' + ref for name in ('R1-43', 'R1-44') for ref in ('R0', 'formal_rm')}
    if set(differences) != expected_names:
        raise ValueError('Missing primary/replication paired differences.')
    for key, record in differences.items():
        name, reference = key.split(' minus ')
        delta = expected_boot[name] - expected_boot[reference]
        for j, view in enumerate((*VIEWS, 'M')):
            expected_point = metrics[name]['M'] - metrics[reference]['M'] if view == 'M' else metrics[name][view]['at_90']['risk'] - metrics[reference][view]['at_90']['risk']
            np.testing.assert_allclose(record['point'][view], expected_point, rtol=0, atol=1e-12)
            np.testing.assert_allclose(record['intervals'][view], np.quantile(delta[:, j], [.025, .975]), rtol=0, atol=1e-12)
    eligible = {name: all(metrics[name]['M'] - metrics[ref]['M'] <= -.002 + 1e-14 and
                          metrics[name]['clean']['at_90']['risk'] - metrics[ref]['clean']['at_90']['risk'] <= .001 + 1e-14
                          for ref in ('R0', 'formal_rm')) for name in ('R1-43', 'R1-44')}
    main_interval = differences['R1-43 minus formal_rm']['intervals']
    passed = all(eligible.values()) and main_interval['M'][1] < 0 and main_interval['clean'][1] <= .001 + 1e-14
    summary = read(stage / 'summary.json')
    if (summary['point_pass'] != eligible or summary['pass'] != passed
            or summary['interval_pass'] != bool(main_interval['M'][1] < 0 and main_interval['clean'][1] <= .001 + 1e-14)
            or summary['primary'] != 'R1-43' or summary['replication'] != 'R1-44'
            or summary['classification_seed'] != 42 or summary['new_LR_fits'] != 0
            or summary['originals'] != len(included) or summary['groups'] != len(np.unique(data['groups']))
            or summary['bootstrap_draws'] != 2000 or summary['bootstrap_seed'] != 20261153):
        raise ValueError('Confirmation gate differs from independently reconstructed metrics/intervals.')
    result = {'status': 'passed', 'quality_pass': bool(passed), 'originals': len(included),
        'groups': len(np.unique(data['groups'])), 'LR_models_checked': counter['LR_models_checked'],
        'maximum_LR_gradient_residual': counter['maximum_LR_gradient_residual'],
        'maximum_feature_difference': max_feature, 'metric_fields': counter['fields'], 'maximum_metric_difference': counter['maximum_difference'],
        'bootstrap_draws_recomputed': 2000, 'paired_input_bytes_recomputed': True, 'LR_refits': 0,
        'decomposition_sets_recomputed': 8, 'trajectory_and_frozen_anchors_verified': True,
        'classifier_training': False, 'classifier_inference_repeated': False,
        'run_confirm_receipt_sha256': sha(stage / 'stage-receipt.json'), 'auditor_sha256': sha(Path(__file__))}
    write(output / 'audit.json', result)
    publish_audit_pointer(run, output / 'audit.json', result, 'quality-audit.json')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def audit_cost(run, output):
    create_audit_directory(run, output)
    verify_bindings(run)
    verify_receipt(run, 'confirm')
    verify_receipt(run, 'benchmark')
    verify_independent_audit(run, 'quality')
    summary = read(run / 'benchmark/summary.json')
    if (summary['paired_calls'] != 125280 or summary['processes_per_pool'] != 2
            or summary['blocks_per_process'] != 5 or summary['images_per_pool'] != 1024 or not summary['measured']):
        raise ValueError('The measured timing scope differs from the fixed contract.')
    methods = ('RM-Clean', 'R0', 'candidate')
    fields, maximum, total = 0, 0., 0
    _, versions = source_bindings(run)
    events = trajectory_events(run)
    benchmark_start = next(e for e in events if e['event'] == 'benchmark_started')
    benchmark_end = next(e for e in events if e['event'] == 'stage_completed_and_bound' and e['stage'] == 'benchmark')
    previous_end = datetime.fromisoformat(benchmark_start['timestamp'])
    final_end = datetime.fromisoformat(benchmark_end['timestamp'])
    process_ids = set()
    for pool in ('dev', 'historical'):
        all_rows = []
        source = ROOT / 'outputs/experiments/round08/runs/early-exit-round8-20261116-111742-084042' / (pool + '-inputs.npz')
        source_data = arrays(source)
        ids, targets = source_data['ids'][:1024], source_data['targets'][:1024]
        reference_predictions = {}
        for start in (0, 5):
            folder = run / 'benchmark' / f'{pool}-blocks{start}-{start + 4}'
            environment = read(folder / 'environment.json')
            if (environment['source_sha256'] != sha(source) or environment['primary'] != 'R1-43'
                    or environment['candidate_complete_forwards'] != 2 or environment['process_start_block'] != start
                    or environment['worker_sha256'] not in versions.get('scripts/benchmark_independent_confirmation_round12.py', set())):
                raise ValueError('Timing environment or frozen candidate changed.')
            log = run / 'benchmark' / f'{pool}-blocks{start}.log'
            command = read(log.with_suffix('.command.json'))
            if command['exit_code'] != 0 or command['log_sha256'] != sha(log):
                raise ValueError('Timing worker did not finish successfully with its recorded log.')
            expected_command = [sys.executable, '-X', 'utf8', '-m', 'scripts.benchmark_independent_confirmation_round12',
                                '--output', str(run), '--dataset', pool, '--start-block', str(start)]
            started, ended = datetime.fromisoformat(command['started_at']), datetime.fromisoformat(command['ended_at'])
            process_id = command['process_id']
            if (command['argv'] != expected_command or command['cwd'] != str(ROOT)
                    or started.utcoffset() is None or ended.utcoffset() is None
                    or started < previous_end or ended <= started or ended > final_end
                    or process_id != environment['process_id'] or process_id in process_ids or process_id <= 0):
                raise ValueError('Timing process command, source, identity, or start/end evidence changed.')
            previous_end = ended
            process_ids.add(process_id)
            with (folder / 'timing-raw.csv').open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            paired = arrays(folder / 'paired-timing.npz')
            np.testing.assert_array_equal(paired['ids'], ids)
            np.testing.assert_array_equal(paired['targets'], targets)
            np.testing.assert_array_equal(paired['methods'], methods)
            if paired['values'].shape != (3, 5, 2, 1024) or len(rows) != 31320:
                raise ValueError('Incomplete timing calls or paired single-image timing array.')
            cursor, expected_membership = 0, []
            for local in range(5):
                block = start + local
                rng = np.random.default_rng(20261132 + block)
                for case in rng.permutation(2048):
                    view, row_index = divmod(int(case), 1024)
                    for order, index in enumerate(rng.permutation(3)):
                        row = rows[cursor]
                        cursor += 1
                        if (row['method'] != methods[index] or int(row['batch']) != 1 or int(row['block']) != block
                                or int(row['view']) != view or int(row['order']) != order
                                or int(row['original_image_id']) != int(ids[row_index])):
                            raise ValueError('Single-image timing pairing or randomized method order changed.')
                        np.testing.assert_allclose(float(row['milliseconds']), paired['values'][index, local, view, row_index], rtol=0, atol=0)
                        key = (view, int(ids[row_index]))
                        prediction = int(row['prediction'])
                        if key in reference_predictions and reference_predictions[key] != prediction:
                            raise ValueError('The final classifier prediction changed across timing methods or processes.')
                        reference_predictions[key] = prediction
                        if row['accepted'] not in ('True', 'False'):
                            raise ValueError('Timing acceptance decision is invalid.')
                for view in range(2):
                    membership = rng.permutation(1024)
                    for iteration in range(20):
                        chosen = membership[np.arange(iteration * 128, (iteration + 1) * 128) % 1024]
                        expected_membership.append({'block': block, 'view': view, 'iteration': iteration, 'ids': ids[chosen].tolist()})
                        for order, index in enumerate(rng.permutation(3)):
                            row = rows[cursor]
                            cursor += 1
                            if (row['method'] != methods[index] or int(row['batch']) != 128 or int(row['block']) != block
                                    or int(row['view']) != view or int(row['order']) != order
                                    or row['original_image_id'] or row['prediction'] or not 0 <= int(row['accepted']) <= 128):
                                raise ValueError('Batch timing membership, method order or decision scope changed.')
            if cursor != len(rows) or read(folder / 'batch-membership.json') != expected_membership:
                raise ValueError('Timing membership differs from its deterministic paired schedule.')
            for row in rows:
                values = [float(row[field]) for field in ('milliseconds', 'peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')]
                if not np.isfinite(values).all() or values[0] <= 0 or min(values[1:]) < 0:
                    raise ValueError('Invalid timing or device memory value.')
                np.testing.assert_allclose(values[3], max(0, values[1] - values[2]), rtol=0, atol=1e-12)
            all_rows.extend(rows)
        total += len(all_rows)
        for method in methods:
            for batch in (1, 128):
                rows = [row for row in all_rows if row['method'] == method and int(row['batch']) == batch]
                times = np.array([float(row['milliseconds']) for row in rows])
                expected = {'calls': len(rows), 'mean_ms': float(np.mean(times)), 'p95_ms': float(np.quantile(times, .95)),
                    'throughput_images_per_second': float(1000 * batch / np.mean(times)),
                    **{field: max(float(row[field]) for row in rows) for field in ('peak_allocated_mib', 'shared_resident_mib', 'incremental_peak_mib')}}
                actual = summary['pools'][pool][method][str(batch)]
                for field, value in expected.items():
                    difference = abs(actual[field] - value)
                    maximum = max(maximum, difference)
                    np.testing.assert_allclose(actual[field], value, rtol=0, atol=1e-12)
                    fields += 1
    result = {'status': 'passed', 'measured_calls_recomputed': total, 'statistics_fields_recomputed': fields,
        'maximum_statistic_difference': maximum, 'timing_membership_and_order_verified': True,
        'fixed_final_predictions_agree': True, 'timing_repeated': False,
        'worker_commands_and_registered_sources_verified': True, 'independent_processes_verified': len(process_ids),
        'run_benchmark_receipt_sha256': sha(run / 'benchmark/stage-receipt.json'), 'auditor_sha256': sha(Path(__file__))}
    write(output / 'audit.json', result)
    publish_audit_pointer(run, output / 'audit.json', result, 'cost-audit.json')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('selection', 'quality', 'cost'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        torch.set_num_threads(1)
        {'selection': audit_selection, 'quality': audit_quality, 'cost': audit_cost}[args.phase](args.run.absolute(), args.output.absolute())


if __name__ == '__main__':
    main()
