"""Official CINIC test/ImageNet confirmation, only after the single Check passes."""

import json

import numpy as np
from PIL import Image

from src.augmentation import AUGMENTATION_SETTINGS, apply_augmentation, make_augmentation_plan
from src.cinic_confirmation import (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_URL, deduplicate,
                                    digest, download_archive, extract_test_images)
from src.evaluate_baselines import write_json
from src.independent_model_reliability import METHODS, features
from src.reliability_model import predict_reliability
from scripts.confirm_cross_layer_round10 import old_images


def confirm(output):
    from scripts.run_independent_model_round11 import (ROOT, RunTrajectory, context,
        ensure_next, evaluate_frozen, frozen_models, verify_frozen)
    ensure_next(output, 'confirmation')
    frozen_models(output)
    stage = output / 'confirmation'
    stage.mkdir(exist_ok=False)
    trajectory = RunTrajectory(output)
    archive = ROOT / 'data/cinic10/CINIC-10.tar.gz'
    download_archive(archive, lambda actual, total: trajectory.add('cinic_download_progress', bytes=actual, total=total))
    records, cifar_removed = extract_test_images(archive, stage / 'images')
    retained, exclusions, selection = deduplicate(records, old_images(ROOT), progress=lambda phase, i:
        print(json.dumps({'deduplication': phase, 'images': i}), flush=True))
    if not retained or len({r['label'] for r in retained}) != 10:
        raise ValueError('No complete source-verified independent class set remains.')
    write_json(stage / 'selection.json', {'archive_url': ARCHIVE_URL, 'archive_bytes': ARCHIVE_BYTES,
        'archive_md5': ARCHIVE_MD5, 'archive_sha256': digest(archive), 'cifar_origins_removed': cifar_removed,
        'augmentation_settings': AUGMENTATION_SETTINGS, 'augmentation_seed': 20261155,
        'per_class': {str(c): sum(r['label'] == c for r in retained) for c in range(10)}, **selection,
        'no_test_relabeling': True, 'labels_used_for_model_selection': False, 'distribution_shift': True})
    write_json(stage / 'included.json', retained)
    write_json(stage / 'excluded.json', exclusions)
    trajectory.add('independent_selection_frozen', originals=len(retained), groups=selection['retained_groups'],
                   included_sha256=digest(stage / 'included.json'), excluded_sha256=digest(stage / 'excluded.json'))
    runtime, states, _, _ = context()
    n = len(retained)
    ids = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    targets = np.array([r['label'] for r in retained], np.int64)
    pairs = []
    for view in ('clean', 'augmented'):
        raw = {key: [] for key in ('final_logits', 'pooled', 'aux43_logits', 'aux44_logits')}
        for start in range(0, n, 128):
            pixels = []
            for record in retained[start:start + 128]:
                with Image.open(record['path']) as image:
                    pixels.append(np.asarray(image, np.uint8))
            pixels = np.stack(pixels)
            batch = pixels.transpose(0, 3, 1, 2).copy() if view == 'clean' else np.stack([
                apply_augmentation(rgb, make_augmentation_plan(int(i), 20261155)).numpy()
                for rgb, i in zip(pixels, ids[start:start + 128])])
            values = runtime.collect(batch)
            for key, value in values.items():
                raw[key].append(value)
            if start % 8192 == 0:
                print(json.dumps({'external_view': view, 'completed': start, 'originals': n}), flush=True)
        pairs.append({key: np.concatenate(values) for key, values in raw.items()})
    data = {'ids': ids, 'targets': targets, **{key: np.stack([p[key] for p in pairs]) for key in pairs[0]}}
    x = [features(p['final_logits'], p['pooled'], p['aux43_logits'], p['aux44_logits']) for p in pairs]
    data.update({f'x_{m}': np.stack([p[m] for p in x]) for m in METHODS})
    data['errors'] = (data['final_logits'].argmax(2) != targets[None, :]).astype(np.uint8)
    data['formal_rm'] = np.stack([1 - predict_reliability(runtime.rm_bundle, p['R0'])['RM-Clean'] for p in x])
    data['MSP'], data['Margin'], data['Entropy'] = 1 - data['x_R0'][:, :, 0], -data['x_R0'][:, :, 2], data['x_R0'][:, :, 1]
    data['groups'] = np.array([r['group_id'] for r in retained], np.int64)
    verify_frozen(runtime, states)
    np.savez_compressed(stage / 'input.npz', **data)
    result = evaluate_frozen(output, data, stage, independent=True, groups=data['groups'])
    trajectory.add('independent_confirmation_completed', originals=n, pass_quality=result['pass'])
    return result
