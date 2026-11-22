"""Round14 source verification and whole-component data isolation, before scoring."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

import numpy as np
from PIL import Image

from .cinic_confirmation import (ARCHIVE_MD5, CLASSES, HammingIndex, IMAGENET_NAME,
                                 canonical_rgb_pixels, digest, phash, pixel_hash)
from .evaluate_baselines import write_json


SPLIT_SEED = 20261171
SPLIT_NAMES = ('train', 'validation', 'fit', 'holdout')
SPLIT_RATIOS = np.array([.80, .08, .06, .06])
STL_URL = 'https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz'
STL_MD5 = '91f7769df0f17e558f3565bffb0c7dfb'
STL_TEST_MD5 = {'test_X.bin': '7f263ba9f9e0b06b93213547f721ac82',
                'test_y.bin': '36f9794fa4beb8a2c72628de14fa638e'}
STL_MAPPING = np.array([0, 2, 1, 3, 4, 5, 7, -1, 8, 9], dtype=np.int64)
STL_CLASSES = ('airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def array_digest(values):
    array = np.ascontiguousarray(values)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(json.dumps(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def download_stl(directory, progress=print):
    """Download the official complete archive; preserve failures and partial bytes."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / 'stl10_binary.tar.gz'
    failures = []
    if not archive.exists():
        partial = directory / 'stl10_binary.tar.gz.partial'
        request = urllib.request.Request(STL_URL, headers={'User-Agent': 'ECE4450J-round14/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=45) as response, partial.open('wb') as output:
                expected = response.headers.get('Content-Length')
                count = 0
                while block := response.read(8 * 1024 * 1024):
                    output.write(block)
                    count += len(block)
                    if count % (128 * 1024 * 1024) == 0:
                        progress(json.dumps({'event': 'stl_download', 'bytes': count, 'expected': expected}))
                if expected is not None and count != int(expected):
                    raise ValueError('STL download was truncated.')
            if digest(partial, 'md5') != STL_MD5:
                raise ValueError('Official complete STL archive MD5 mismatch.')
            # Rename is a publication within this data directory, never a recursive move.
            partial.replace(archive)
        except Exception as error:
            failures.append({'url': STL_URL, 'type': type(error).__name__, 'message': str(error),
                             'partial_bytes': partial.stat().st_size if partial.exists() else 0})
            write_json(directory / 'download-failure.json', failures)
            raise
    if digest(archive, 'md5') != STL_MD5:
        raise ValueError('Existing STL archive fails the official MD5.')
    binary = directory / 'stl10_binary'
    binary.mkdir(exist_ok=True)
    needed = {name for name, expected in STL_TEST_MD5.items()
              if not (binary / name).exists() or digest(binary / name, 'md5') != expected}
    if needed:
        with tarfile.open(archive, 'r:gz') as source:
            for member in source:
                if member.name not in {f'stl10_binary/{name}' for name in needed}:
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError('Unexpected STL binary archive member.')
                target = binary / Path(member.name).name
                with source.extractfile(member) as stream, target.open('wb') as output:
                    shutil.copyfileobj(stream, output, 8 * 1024 * 1024)
                needed.remove(target.name)
                if not needed:
                    break
        if needed:
            raise ValueError('STL official test binaries missing from archive.')
    checks = {}
    for path, expected in [(archive, STL_MD5), *[(binary / n, m) for n, m in STL_TEST_MD5.items()]]:
        actual = digest(path, 'md5')
        if actual != expected:
            raise ValueError(f'Official STL MD5 mismatch: {path.name}')
        checks[path.name] = {'bytes': path.stat().st_size, 'md5': actual, 'sha256': digest(path)}
    result = {'url': STL_URL, 'official_page': 'https://cs.stanford.edu/~acoates/stl10/',
              'official_md5_verified': True, 'files': checks}
    write_json(directory / 'source.json', result)
    return result


def load_stl(directory):
    directory = Path(directory)
    metadata = read_json(directory / 'source.json')
    pixels_file, labels_file = [directory / 'stl10_binary' / name for name in STL_TEST_MD5]
    for path in (pixels_file, labels_file):
        if digest(path, 'md5') != STL_TEST_MD5[path.name] or digest(path) != metadata['files'][path.name]['sha256']:
            raise ValueError('STL binary changed after official verification.')
    labels = np.fromfile(labels_file, dtype=np.uint8).astype(np.int64) - 1
    native = np.fromfile(pixels_file, dtype=np.uint8).reshape(-1, 3, 96, 96).transpose(0, 3, 2, 1)
    if native.shape != (8000, 96, 96, 3) or not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 800)):
        raise ValueError('STL official test cardinality/classes differ from 8000 / 800 per class.')
    ids = np.flatnonzero(STL_MAPPING[labels] >= 0)
    pixels = np.stack([np.asarray(Image.fromarray(native[i], 'RGB').resize((32, 32), Image.Resampling.BILINEAR))
                       for i in ids])
    return pixels, STL_MAPPING[labels[ids]], ids, labels[ids]


def connected_groups(records, progress=None):
    """Union exact pixels and all pHash<=4 edges BEFORE removing any vertices."""
    parents = np.arange(len(records), dtype=np.int64)
    index, exact = HammingIndex(), {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = int(parents[i])
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)

    edges = 0
    for i, row in enumerate(records):
        value = int(row['phash64'], 16)
        for neighbor in index.neighbors(value):
            union(i, neighbor)
            edges += 1
        if row['pixel_sha256'] in exact:
            union(i, exact[row['pixel_sha256']])
        else:
            exact[row['pixel_sha256']] = i
        index.add(value)
        if progress is not None and (i + 1) % 10000 == 0:
            progress('grouping', i + 1)
    groups = np.array([find(i) for i in range(len(records))], dtype=np.int64)
    labels, datasets = defaultdict(set), defaultdict(set)
    for i, row in enumerate(records):
        labels[int(groups[i])].add(row['label'])
        datasets[int(groups[i])].add(row['dataset'])
    conflicts = {g for g, values in labels.items() if len(values) > 1}
    return groups, datasets, conflicts, {'originals': len(records), 'groups': len(labels),
                                        'phash_edges': edges, 'cross_class_groups': len(conflicts)}


def grouped_split(ids, targets, groups, seed=SPLIT_SEED):
    """Assign entire per-class groups with fixed randomized weighted deficits."""
    ids, targets, groups = map(np.asarray, (ids, targets, groups))
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or targets.shape != ids.shape or groups.shape != ids.shape:
        raise ValueError('Split requires unique aligned original IDs, targets and component IDs.')
    rng = np.random.default_rng(seed)
    result = {name: [] for name in SPLIT_NAMES}
    for label in range(10):
        rows = np.flatnonzero(targets == label)
        members = defaultdict(list)
        for i in rows:
            members[int(groups[i])].append(int(ids[i]))
        keys = rng.permutation(sorted(members))
        wanted, assigned = SPLIT_RATIOS * len(rows), np.zeros(4)
        for key in keys:
            values = members[int(key)]
            # Absolute outstanding sample budgets give the prescribed proportions.
            destination = int(np.argmax(wanted - assigned))
            result[SPLIT_NAMES[destination]].extend(values)
            assigned[destination] += len(values)
    return {name: sorted(values) for name, values in result.items()}


def historical_cinic_records(root):
    root = Path(root)
    round13 = root / 'outputs/experiments/round13/runs/conditional-auxiliary-20261120'
    round12 = root / 'outputs/experiments/round12/runs/independent-confirmation-20261119/select'
    records, bindings, kept = [], {}, {}
    for partition, directory in [('train', round13 / 'develop/selection'),
                                 ('valid', round13 / 'confirm/selection'), ('test', round12)]:
        files = ['included.json', 'excluded.json'] if partition == 'test' else ['all-origins.json', 'included.json']
        loaded = {}
        for filename in files:
            path = directory / filename
            bindings[str(path.relative_to(root))] = digest(path)
            loaded[filename] = read_json(path)
        all_rows = (loaded['included.json'] + loaded['excluded.json'] if partition == 'test'
                    else loaded['all-origins.json'])
        if len(all_rows) != 70000 or len({r['source_id'] for r in all_rows}) != 70000:
            raise ValueError('Historical CINIC candidate source scope is incomplete.')
        kept[partition] = {row['source_id']: i for i, row in enumerate(loaded['included.json'])}
        records.extend({**row, 'dataset': f'CINIC/{partition}'} for row in sorted(all_rows, key=lambda r: r['source_id']))
    return records, bindings, kept


def verify_cinic_archive(root, records, destination, progress=None):
    archive = Path(root) / 'data/cinic10/CINIC-10.tar.gz'
    if digest(archive, 'md5') != ARCHIVE_MD5:
        raise ValueError('CINIC official binary archive MD5 mismatch.')
    by_identity = {(row['dataset'].split('/')[1], row['source_id']): i for i, row in enumerate(records)}
    pixels = np.lib.format.open_memmap(destination, mode='w+', dtype=np.uint8, shape=(210000, 32, 32, 3))
    seen, discarded = set(), Counter()
    with tarfile.open(archive, 'r:gz') as source:
        for member in source:
            parts = Path(member.name).as_posix().split('/')
            if len(parts) < 3 or parts[-3] not in ('train', 'valid', 'test') or parts[-2] not in CLASSES or not member.isfile():
                continue
            partition, name = parts[-3], parts[-1]
            if name.startswith('cifar'):
                discarded[partition] += 1
                continue
            if not IMAGENET_NAME.fullmatch(name) or member.issym() or member.islnk():
                raise ValueError('Unexpected CINIC official member provenance.')
            key = (partition, name[:-4])
            if key not in by_identity or key in seen:
                raise ValueError('CINIC official source identities differ from full historical candidates.')
            i, row = by_identity[key], records[by_identity[key]]
            with source.extractfile(member) as stream, Image.open(stream) as image:
                rgb = canonical_rgb_pixels(image)
            if (row['label'] != CLASSES.index(parts[-2]) or pixel_hash(rgb) != row['pixel_sha256']
                    or f'{phash(rgb):016x}' != row['phash64']):
                raise ValueError(f'CINIC original pixel/class/hash binding changed: {key}')
            pixels[i] = rgb
            seen.add(key)
            if progress is not None and len(seen) % 10000 == 0:
                progress('cinic_source', len(seen))
    pixels.flush()
    if len(seen) != 210000 or discarded != Counter(train=20000, valid=20000, test=20000):
        raise ValueError('CINIC archive complete source cardinality mismatch.')
    return {'archive_md5': ARCHIVE_MD5, 'archive_sha256': digest(archive), 'verified_ImageNet_pixels': len(seen),
            'discarded_CIFAR_origins': dict(discarded), 'pixels_sha256': digest(destination)}


def verify_split(manifest):
    ids = manifest['indices']
    if (manifest['schema'] != 'round14-group-split-v1' or manifest['seed'] != SPLIT_SEED
            or set(ids) != set(SPLIT_NAMES)):
        raise ValueError('Split differs from the approved round14 manifest.')
    flat = [i for name in SPLIT_NAMES for i in ids[name]]
    if len(set(flat)) != len(flat) or set(flat) != set(manifest['retained_train_ids']):
        raise ValueError('Split indices overlap or do not cover retained original training data.')
    groups = manifest['train_group_ids']
    owner = {}
    for name in SPLIT_NAMES:
        if not ids[name]:
            raise ValueError('A required split is empty.')
        for i in ids[name]:
            group = int(groups[str(i)])
            if group in owner and owner[group] != name:
                raise ValueError('A near-duplicate component crosses training/fitting/validation boundaries.')
            owner[group] = name
    return ids
