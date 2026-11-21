"""Official ImageNet-origin CINIC train/valid extraction, without model outputs."""

from collections import Counter
from pathlib import Path
import shutil
import tarfile

import numpy as np
from PIL import Image

from .cinic_confirmation import (CLASSES, HammingIndex, IMAGENET_NAME,
                                  canonical_rgb_pixels, pixel_hash, phash)


def extract_partition(archive, destination, partition):
    if partition not in ('train', 'valid'):
        raise ValueError('Round13 uses only official train/valid ImageNet origins.')
    destination = Path(destination).absolute()
    destination.mkdir(parents=True, exist_ok=False)
    records, names, discarded, modes = [], set(), 0, Counter()
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            parts = Path(member.name).as_posix().split('/')
            if member.issym() or member.islnk() or member.name.startswith(('/', '\\')) or '..' in parts:
                raise ValueError('Unsafe official archive member.')
            if not member.isfile() or len(parts) < 3 or parts[-3] != partition or parts[-2] not in CLASSES:
                continue
            label, name = CLASSES.index(parts[-2]), parts[-1]
            if name.startswith('cifar'):
                discarded += 1
                continue
            if not IMAGENET_NAME.fullmatch(name) or name in names or member.size > 1024 * 1024:
                raise ValueError('Unexpected ImageNet member identity or size.')
            names.add(name)
            path = destination / CLASSES[label] / name
            path.parent.mkdir(exist_ok=True)
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Extraction target escaped its directory.')
            with source.extractfile(member) as stream, path.open('xb') as output:
                shutil.copyfileobj(stream, output)
            with Image.open(path) as image:
                native = image.mode
                rgb = canonical_rgb_pixels(image)
            if native == 'L':
                Image.fromarray(rgb).save(path)
            modes[native] += 1
            records.append({'path': str(path), 'relative': path.relative_to(destination).as_posix(),
                'source_id': name[:-4], 'label': label, 'native_mode': native,
                'pixel_sha256': pixel_hash(rgb), 'phash64': f'{phash(rgb):016x}'})
    if len(records) != 70000 or discarded != 20000:
        raise ValueError('Official partition origin cardinality differs from 70000/20000.')
    return sorted(records, key=lambda row: row['source_id']), {'ImageNet': len(records), 'CIFAR': discarded,
                                                            'native_modes': dict(modes)}


def record_pixels(records):
    for record in records:
        with Image.open(record['path']) as image:
            rgb = canonical_rgb_pixels(image)
        if pixel_hash(rgb) != record['pixel_sha256']:
            raise ValueError('Previously selected source pixels changed.')
        yield rgb


def filter_partition(records, old_pixels, progress=None):
    old_exact, old = set(), HammingIndex()
    for count, rgb in enumerate(old_pixels, 1):
        old_exact.add(pixel_hash(rgb))
        old.add(phash(rgb))
        if progress is not None and count % 10000 == 0:
            progress('old', count)
    internal, parents, candidates, excluded = HammingIndex(), [], [], []

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for count, record in enumerate(records, 1):
        exact, perceptual = record['pixel_sha256'], int(record['phash64'], 16)
        reason = ('exact_old_pixels' if exact in old_exact else
                  'phash_old_neighbor' if old.neighbors(perceptual) else None)
        if reason:
            excluded.append({**record, 'reason': reason})
        else:
            neighbors = internal.neighbors(perceptual)
            current = internal.add(perceptual)
            parents.append(current)
            for neighbor in neighbors:
                a, b = find(current), find(neighbor)
                parents[max(a, b)] = min(a, b)
            candidates.append(dict(record))
        if progress is not None and count % 10000 == 0:
            progress('candidate', count)
    labels = {}
    for index, record in enumerate(candidates):
        record['group_id'] = find(index)
        labels.setdefault(record['group_id'], set()).add(record['label'])
    conflicts = {group for group, classes in labels.items() if len(classes) > 1}
    retained = []
    for record in candidates:
        if record['group_id'] in conflicts:
            excluded.append({**record, 'reason': 'near_duplicate_group_crosses_classes'})
        else:
            retained.append(record)
    if not retained or {row['label'] for row in retained} != set(range(10)):
        raise ValueError('Source filtering removed all rows or a complete class.')
    return retained, excluded, {'initial_ImageNet_candidates': len(records),
        'old_originals_checked': len(old.hashes), 'old_unique_pixel_hashes': len(old_exact),
        'included': len(retained), 'excluded': len(excluded),
        'groups': len({r['group_id'] for r in retained}), 'cross_class_groups_removed': len(conflicts),
        'exclusion_reasons': dict(Counter(row['reason'] for row in excluded)),
        'per_class': {str(c): sum(r['label'] == c for r in retained) for c in range(10)},
        'model_scores_used_for_selection': False, 'phash_distance': 4}
