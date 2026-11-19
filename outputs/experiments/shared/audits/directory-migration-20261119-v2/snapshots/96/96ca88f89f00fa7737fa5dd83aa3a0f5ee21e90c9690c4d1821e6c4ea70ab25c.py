"""Run a frozen candidate once on provenance-checked CINIC ImageNet test images."""

import json

import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10

from src.augmentation import apply_augmentation, make_augmentation_plan, AUGMENTATION_SETTINGS
from src.cinic_confirmation import (ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_URL, download_archive,
                                    extract_test_images, deduplicate, digest)
from src.cross_layer_reliability import cross_layer_features
from src.reliability_features import make_reliability_features
from src.reliability_model import predict_reliability
from src.evaluate_baselines import write_json


def old_images(root):
    """All old originals, including images used to train the frozen classifier."""
    for train in (True, False):
        data = CIFAR10(root/'data', train=train, download=False)
        yield from data.data
    old_101 = root/'data/cifar10.1-v6/cifar10.1_v6_data.npy'
    if not old_101.exists():
        raise ValueError('Previously used CIFAR-10.1 originals are missing.')
    yield from np.load(old_101, allow_pickle=False)
    for name in ('cifar102_train.npz', 'cifar102_test.npz'):
        path = root/'data/cifar10.2'/name
        if not path.exists():
            raise ValueError('Previously used CIFAR-10.2 originals are missing.')
        with np.load(path, allow_pickle=False) as data:
            yield from data['images']


def confirm(output):
    from scripts.run_cross_layer_round10 import (ROOT, RunTrajectory, context, evaluate_frozen,
                                                frozen_models, read_json, verify_frozen)
    if not read_json(output/'check/summary.json')['pass']:
        raise ValueError('External confirmation requires a passing single Check.')
    frozen_models(output)
    stage = output/'confirmation'
    stage.mkdir(exist_ok=False)
    trajectory = RunTrajectory(output)
    archive = ROOT/'data/cinic10/CINIC-10.tar.gz'
    download_archive(archive, lambda actual, total: trajectory.add('cinic_download_progress', bytes=actual, total=total))
    records, cifar_removed = extract_test_images(archive, stage/'images')
    retained, exclusions, selection = deduplicate(records, old_images(ROOT),
        progress=lambda phase, index: print(json.dumps({'deduplication': phase, 'images': index}), flush=True))
    if not retained or len({r['label'] for r in retained}) != 10:
        raise ValueError('Provenance/deduplication left an empty or incomplete class confirmation set.')
    write_json(stage/'selection.json', {'archive_url': ARCHIVE_URL, 'archive_bytes': ARCHIVE_BYTES,
        'archive_md5': ARCHIVE_MD5, 'archive_sha256': digest(archive), 'cifar_origins_removed': cifar_removed,
        'augmentation_settings': AUGMENTATION_SETTINGS, 'augmentation_seed': 20261145,
        'per_class': {str(c): sum(r['label']==c for r in retained) for c in range(10)}, **selection,
        'distribution_shift': True, 'no_test_relabeling': True, 'labels_used_for_model_selection': False})
    write_json(stage/'included.json', retained)
    write_json(stage/'excluded.json', exclusions)
    # Selection manifest is final before any model result is computed.
    trajectory.add('independent_selection_frozen', originals=len(retained), groups=selection['retained_groups'],
                   included_sha256=digest(stage/'included.json'), excluded_sha256=digest(stage/'excluded.json'))
    runtime, state, _ = context()
    heads = {name: {key: value.cpu().clone() for key,value in head.state_dict().items()}
             for name,head in runtime.heads.items()}
    n = len(retained)
    ids = np.arange(1_000_000, 1_000_000+n, dtype=np.int64)
    targets = np.array([r['label'] for r in retained], dtype=np.int64)
    raw = {key: [] for key in ('layer2_logits','layer3_logits','final_logits','pooled')}
    pairs = []
    for view in ('clean','augmented'):
        raw = {key: [] for key in raw}
        for start in range(0, n, 128):
            selected = retained[start:start+128]
            pixels = np.stack([np.asarray(Image.open(r['path']), dtype=np.uint8) for r in selected])
            if view=='clean':
                batch = pixels.transpose(0,3,1,2).copy()
            else:
                batch = np.stack([apply_augmentation(rgb, make_augmentation_plan(int(i), 20261145)).numpy()
                                  for rgb,i in zip(pixels,ids[start:start+128])])
            values = runtime.collect(batch)
            for key,value in values.items():
                raw[key].append(value)
            if start % 8192==0:
                print(json.dumps({'external_view':view,'completed':start,'originals':n}),flush=True)
        pairs.append({key:np.concatenate(values) for key,values in raw.items()})
    data = {'ids':ids,'targets':targets,
            **{key:np.stack([p[key] for p in pairs]) for key in pairs[0]}}
    data['x'] = np.stack([cross_layer_features(p['layer2_logits'],p['layer3_logits'],p['final_logits'],p['pooled']) for p in pairs])
    data['errors'] = (data['final_logits'].argmax(2)!=targets[None,:]).astype(np.uint8)
    data['formal_rm'] = np.stack([1-predict_reliability(runtime.rm_bundle,
        make_reliability_features(p['final_logits'],p['pooled']))['RM-Clean'] for p in pairs])
    data['MSP'],data['Margin'],data['Entropy'] = 1-data['x'][:,:,0],-data['x'][:,:,2],data['x'][:,:,1]
    verify_frozen(runtime,state,heads)
    data['groups'] = np.array([r['group_id'] for r in retained],dtype=np.int64)
    np.savez_compressed(stage/'input.npz',**data)
    result = evaluate_frozen(output,data,stage,external=True,groups=data['groups'])
    trajectory.add('independent_confirmation_completed',originals=n,pass_quality=result['pass'])
    return result
