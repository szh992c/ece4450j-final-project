"""CINIC ImageNet-only confirmation inputs, selected without model predictions."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import urllib.request

import numpy as np
from PIL import Image
from scipy.fft import dctn


CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
ARCHIVE_URL = 'https://datashare.ed.ac.uk/server/api/core/bitstreams/e8e186cc-2688-48f1-aa5a-3fda1a43f8b6/content'
ARCHIVE_BYTES = 687544992
ARCHIVE_MD5 = '6ee4d0c996905fe93221de577967a372'
PHASH_DISTANCE = 4
IMAGENET_TEST_IMAGES = 70000
CIFAR_TEST_IMAGES = 20000
IMAGENET_NAME = re.compile(r'^n\d{8}_\d+\.png$')


def canonical_rgb_pixels(image):
    """Official grayscale images repeat the same channel, without resampling."""
    if image.size != (32, 32) or image.mode not in ('RGB', 'L'):
        raise ValueError('Unexpected CINIC test image size/mode.')
    return np.asarray(image.convert('RGB'), dtype=np.uint8)


def digest(path, algorithm='sha256'):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def pixel_hash(rgb):
    rgb = np.asarray(rgb)
    if rgb.shape != (32, 32, 3) or rgb.dtype != np.uint8:
        raise ValueError('Confirmation images must be uint8 32x32 RGB pixels.')
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def phash(rgb):
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert('L')
    transform = dctn(np.asarray(image, dtype=np.float64), type=2, norm='ortho')[:8, :8].copy()
    transform[0, 0] = 0.
    bits = transform > np.median(transform.reshape(-1)[1:])
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    return value


class HammingIndex:
    """Five exact bands find every 64-bit neighbor within four changed bits."""

    BANDS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))

    def __init__(self):
        self.hashes = []
        self.bands = [{} for _ in self.BANDS]

    def add(self, value):
        index = len(self.hashes)
        value = int(value)
        self.hashes.append(value)
        for mapping, (shift, width) in zip(self.bands, self.BANDS):
            key = (value >> shift) & ((1 << width)-1)
            mapping.setdefault(key, []).append(index)
        return index

    def neighbors(self, value):
        value = int(value)
        candidates = set()
        for mapping, (shift, width) in zip(self.bands, self.BANDS):
            candidates.update(mapping.get((value >> shift) & ((1 << width)-1), ()))
        return sorted(index for index in candidates if (value ^ self.hashes[index]).bit_count() <= PHASH_DISTANCE)


def download_archive(path, progress=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size != ARCHIVE_BYTES or digest(path, 'md5') != ARCHIVE_MD5:
            raise ValueError('Existing CINIC archive does not match the official size/MD5.')
        return path
    partial = path.with_suffix(path.suffix+'.partial')
    attempts = []
    for attempt in range(3):
        try:
            request = urllib.request.Request(ARCHIVE_URL, headers={'User-Agent': 'ECE4450J-round10/1.0'})
            count = 0
            with urllib.request.urlopen(request, timeout=30) as response, partial.open('wb') as handle:
                while block := response.read(4*1024*1024):
                    handle.write(block)
                    count += len(block)
                    if progress is not None:
                        progress(count, ARCHIVE_BYTES)
            if partial.stat().st_size != ARCHIVE_BYTES or digest(partial, 'md5') != ARCHIVE_MD5:
                raise ValueError('Downloaded CINIC archive failed the official size/MD5 check.')
            partial.replace(path)
            return path
        except (OSError, ValueError) as error:
            attempts.append({'attempt': attempt+1, 'error': str(error)})
    path.with_suffix('.download-failures.json').write_text(json.dumps(attempts, indent=2)+'\n', encoding='utf-8')
    raise RuntimeError('All three official CINIC download attempts failed; partial download and errors preserved.')


def test_member(member):
    parts = Path(member.name).as_posix().split('/')
    if member.issym() or member.islnk() or member.name.startswith(('/', '\\')) or '..' in parts:
        raise ValueError('Unsafe CINIC archive member.')
    # The official archive can include an outer directory or ./ prefix.
    if len(parts) < 3 or parts[-3] != 'test' or parts[-2] not in CLASSES:
        return None
    if parts[-1].startswith('cifar'):
        return {'source': 'cifar', 'label': CLASSES.index(parts[-2]), 'name': parts[-1]}
    if not IMAGENET_NAME.fullmatch(parts[-1]):
        raise ValueError(f'Unrecognized test image provenance: {member.name}')
    return {'source': 'imagenet', 'label': CLASSES.index(parts[-2]), 'name': parts[-1]}


def extract_test_images(archive, destination):
    """Extract only named ImageNet-origin RGB test images, never tar filesystem paths."""
    archive, destination = Path(archive), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    records, discarded_cifar = [], 0
    seen_names = set()
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            if not member.isfile():
                if member.issym() or member.islnk():
                    raise ValueError('CINIC archive contains an unexpected link.')
                continue
            details = test_member(member)
            if details is None:
                continue
            if details['source']=='cifar':
                discarded_cifar += 1
                continue
            if details['name'] in seen_names:
                raise ValueError('Duplicate ImageNet source filename in the CINIC test archive.')
            seen_names.add(details['name'])
            if member.size > 1024*1024:
                raise ValueError('Unexpectedly large 32x32 image archive member.')
            target = destination/CLASSES[details['label']]/details['name']
            target.parent.mkdir(exist_ok=True)
            if not target.resolve().is_relative_to(destination):
                raise ValueError('CINIC extraction target escaped its task directory.')
            with source.extractfile(member) as handle, target.open('wb') as output:
                shutil.copyfileobj(handle, output)
            with Image.open(target) as image:
                native_mode = image.mode
                rgb = canonical_rgb_pixels(image)
            if native_mode == 'L':
                # This affects only newly extracted files, never the official
                # archive or historical partial/failed extraction directories.
                Image.fromarray(rgb).save(target)
            records.append({'path': str(target), 'relative': target.relative_to(destination).as_posix(),
                            'source_id': details['name'][:-4], 'label': details['label'],
                            'native_mode': native_mode, 'canonical_rgb': 'repeat_grayscale_channel' if native_mode == 'L' else 'original_RGB'})
    if len(records) != IMAGENET_TEST_IMAGES or discarded_cifar != CIFAR_TEST_IMAGES:
        raise ValueError(f'Official source count mismatch: ImageNet={len(records)}, CIFAR={discarded_cifar}')
    return sorted(records, key=lambda row: row['relative']), discarded_cifar


def deduplicate(records, old_images, *, progress=None):
    """Exclude old neighbors, then cluster all retained internal near duplicates."""
    old_exact, old_index = set(), HammingIndex()
    for index, rgb in enumerate(old_images):
        old_exact.add(pixel_hash(rgb))
        old_index.add(phash(rgb))
        if progress is not None and index % 5000==0:
            progress('old', index)
    accepted, excluded = [], []
    internal, parent = HammingIndex(), []

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, record in enumerate(records):
        with Image.open(record['path']) as image:
            rgb = np.asarray(image, dtype=np.uint8)
        exact, perceptual = pixel_hash(rgb), phash(rgb)
        reason = 'exact_old_pixels' if exact in old_exact else 'phash_old_neighbor' if old_index.neighbors(perceptual) else None
        item = {**record, 'pixel_sha256': exact, 'phash64': f'{perceptual:016x}'}
        if reason:
            excluded.append({**item, 'reason': reason})
            continue
        neighbors = internal.neighbors(perceptual)
        current = internal.add(perceptual)
        parent.append(current)
        for neighbor in neighbors:
            a, b = find(current), find(neighbor)
            parent[max(a,b)] = min(a,b)
        accepted.append(item)
        if progress is not None and index % 5000==0:
            progress('candidate', index)
    group_labels = {}
    for index, record in enumerate(accepted):
        group = find(index)
        record['group_id'] = group
        group_labels.setdefault(group, set()).add(record['label'])
    conflicts = {group for group, labels in group_labels.items() if len(labels)>1}
    final = []
    for record in accepted:
        if record['group_id'] in conflicts:
            excluded.append({**record, 'reason': 'near_duplicate_group_crosses_classes'})
        else:
            final.append(record)
    return final, excluded, {'initial_imagenet_candidates': len(records),
        'old_pixels_checked': len(old_index.hashes), 'old_unique_pixel_hashes': len(old_exact),
        'retained_originals': len(final), 'retained_groups': len({r['group_id'] for r in final}),
        'excluded': len(excluded), 'phash_distance': PHASH_DISTANCE,
        'cross_class_groups_removed': len(conflicts), 'model_scores_used_for_selection': False}
