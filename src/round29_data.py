"""Round 29 official noisy labels, original IDs and component-isolated manifests."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
import re
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from .cinic_confirmation import CLASSES, digest, phash
from .evaluate_baselines import write_json
from .round14_data import array_digest, connected_groups, read_json, verify_split


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/experiments/round29'
DATASETS = ('cifar10n', 'animal10n')
ANIMAL_CLASSES = ('cat', 'lynx', 'wolf', 'coyote', 'cheetah', 'jaguar',
                  'chimpanzee', 'orangutan', 'hamster', 'guinea pig')
ANIMAL_PAGE = 'https://dm.kaist.ac.kr/datasets/animal-10n/'
CIFAR_PAGE = 'https://github.com/UCSC-REAL/cifar-10-100n/blob/main/README.md'
LABEL_URL = 'https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt'
SPLIT = ROOT / 'outputs/experiments/round14/runs/sources-20261121/split-manifest.json'
SPLIT_SEED = 20261212
NORMALIZATION = {
    'cifar10n': {'mean': [.5] * 3, 'std': [.5] * 3},
    'animal10n': {'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
}


def load_noisy_labels(path, original):
    """Clean labels are audit-only and are never returned to the training pipeline."""
    source = torch.load(path, map_location='cpu', weights_only=False)
    clean, noisy = [np.asarray(source[key], dtype=np.int64) for key in ('clean_label', 'worse_label')]
    original = np.asarray(original, dtype=np.int64)
    if clean.shape != original.shape or not np.array_equal(clean, original):
        raise ValueError('CIFAR-10N clean_label does not match original image order elementwise.')
    if noisy.shape != original.shape or np.any((noisy < 0) | (noisy >= 10)):
        raise ValueError('CIFAR-10N worse_label has invalid shape or class IDs.')
    return noisy, {'samples': len(original), 'mislabeled': int(np.count_nonzero(noisy != clean)),
                   'noise_rate': float(np.mean(noisy != clean)),
                   'clean_label_alignment': 'elementwise exact', 'label_key': 'worse_label'}


def animal_records(directory, partition):
    """Accept original PNG/JPEG folders or the official little-endian binary format."""
    directory = Path(directory)
    files = sorted(p for p in directory.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    pixels, labels, ids, sources = [], [], [], []
    if files:
        for path in files:
            relative = path.relative_to(directory).as_posix()
            parts = Path(relative).parts
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in range(10):
                label = int(parts[0])
            elif len(parts) == 1 and re.match(r'^[0-9]_', path.name):
                label = int(path.name[0])
            else:
                raise ValueError(f'Animal needs official numeric classes or label-prefixed names: {relative}')
            with Image.open(path) as image:
                if image.size != (64, 64):
                    raise ValueError(f'Animal original resolution is not 64x64: {relative}')
                pixels.append(np.asarray(image.convert('RGB'), dtype=np.uint8))
            labels.append(label)
            ids.append(f'{partition}/{relative}')
            sources.append({'path': str(path.resolve()), 'sha256': digest(path)})
    else:
        files = sorted(directory.glob('data_batch_*.bin' if partition == 'train' else 'test_batch.bin'))
        for path in files:
            record_size = 8 + 3 * 64 * 64
            raw = np.fromfile(path, np.uint8)
            if raw.size % record_size:
                raise ValueError(f'Truncated official Animal binary: {path}')
            rows = raw.reshape(-1, record_size)
            for row in rows:
                sample_id = int(np.frombuffer(row[:4].tobytes(), dtype='<i4')[0])
                label = int(np.frombuffer(row[4:8].tobytes(), dtype='<i4')[0])
                pixels.append(row[8:].reshape(3, 64, 64).transpose(1, 2, 0))
                labels.append(label)
                ids.append(f'{partition}/{sample_id}')
            sources.append({'path': str(path.resolve()), 'sha256': digest(path)})
    if not pixels:
        raise FileNotFoundError(f'Official Animal-10N {partition} data missing: {directory}. Source: {ANIMAL_PAGE}')
    labels = np.asarray(labels, np.int64)
    if len(set(ids)) != len(ids) or np.any((labels < 0) | (labels >= 10)):
        raise ValueError('Animal has duplicate stable IDs or invalid official class IDs.')
    return np.stack(pixels), labels, np.asarray(ids), sources


def group_audit(train_pixels, train_labels, test_pixels, test_labels):
    records = []
    for dataset, pixels, labels in [('train', train_pixels, train_labels), ('test', test_pixels, test_labels)]:
        for image, label in zip(pixels, labels):
            records.append({'dataset': dataset, 'label': int(label),
                            'pixel_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
                            'phash64': f'{phash(image):016x}'})
    groups, datasets, _, audit = connected_groups(
        records, progress=lambda event, count: print(f'{event}: {count}', flush=True))
    forbidden = {group for group, origins in datasets.items() if 'test' in origins}
    return groups, forbidden, audit


def animal_split(groups, forbidden, seed=SPLIT_SEED):
    """Assign whole components, including conflicting-label components, about 90/10."""
    kept = np.flatnonzero(~np.isin(groups, sorted(forbidden)))
    keys = np.random.default_rng(seed).permutation(np.unique(groups[kept]))
    wanted = np.array([.9, .1]) * len(kept)
    assigned, result = np.zeros(2), [[], []]
    grouped = defaultdict(list)
    for index in kept:
        grouped[int(groups[index])].append(int(index))
    for key in keys:
        members = grouped[int(key)]
        destination = int(np.argmax(wanted - assigned))
        result[destination].extend(members)
        assigned[destination] += len(members)
    if not all(result):
        raise ValueError('Animal grouped Train/Val split is empty.')
    return {name: sorted(ids) for name, ids in zip(('train', 'validation'), result)}


def prepare(dataset, output=BASE, data_root=ROOT / 'data', label_file=None,
            animal_root=None, download=False):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    destination = Path(output) / 'prepared' / dataset
    if (destination / 'manifest.json').exists():
        return verify_prepared(destination)
    data_root = Path(data_root)
    if dataset == 'cifar10n':
        label_file = Path(label_file or data_root / 'cifar10n/CIFAR-10_human.pt')
        if not label_file.exists() and download:
            label_file.parent.mkdir(parents=True, exist_ok=True)
            partial = label_file.with_suffix('.pt.partial')
            with urllib.request.urlopen(LABEL_URL, timeout=45) as source, partial.open('wb') as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            partial.replace(label_file)
        if not label_file.exists():
            raise FileNotFoundError(f'Official CIFAR-10N labels missing: {label_file}; use prepare --download.')
        train = CIFAR10(data_root, train=True, download=download)
        test = CIFAR10(data_root, train=False, download=download)
        train_pixels, test_pixels = train.data, test.data
        original, test_labels = np.asarray(train.targets, np.int64), np.asarray(test.targets, np.int64)
        train_labels, label_audit = load_noisy_labels(label_file, original)
        frozen_split = read_json(SPLIT)
        partitions = verify_split(frozen_split)
        if (array_digest(train_pixels) != frozen_split['all_training_pixels_sha256']
                or array_digest(original) != frozen_split['all_training_targets_sha256']):
            raise ValueError('CIFAR original data differs from the existing grouped split.')
        partitions = {key: partitions[key] for key in ('train', 'validation')}
        if tuple(len(partitions[key]) for key in partitions) != (38992, 3901):
            raise ValueError('CIFAR requires existing 38,992 Train / 3,901 Val.')
        train_ids = np.asarray([f'train/{i}' for i in range(len(train_labels))])
        test_ids = np.asarray([f'test/{i}' for i in range(len(test_labels))])
        sources = [{'path': str(label_file.resolve()), 'sha256': digest(label_file)},
                   {'path': str(SPLIT.resolve()), 'sha256': digest(SPLIT)}]
        sources.extend({'path': str(path.resolve()), 'sha256': digest(path)} for path in
                       sorted((data_root / 'cifar-10-batches-py').iterdir()) if path.is_file())
        classes = CLASSES
    else:
        animal_root = Path(animal_root or data_root / 'animal10n')
        train_pixels, train_labels, train_ids, train_files = animal_records(animal_root / 'training', 'train')
        test_pixels, test_labels, test_ids, test_files = animal_records(animal_root / 'testing', 'test')
        if (len(train_labels), len(test_labels)) != (50000, 5000):
            raise ValueError('Animal requires official 50,000 training / 5,000 testing images.')
        sources, classes = train_files + test_files, ANIMAL_CLASSES
        label_audit = {'noise_rate_description': 'official approximately 8%; no per-image ground truth',
                       'label_key': 'official original labels'}
    groups, forbidden, duplicate_audit = group_audit(train_pixels, train_labels, test_pixels, test_labels)
    train_groups = groups[:len(train_labels)]
    if dataset == 'animal10n':
        partitions = animal_split(train_groups, forbidden)
    train_set, val_set = [set(train_groups[partitions[key]].tolist()) for key in ('train', 'validation')]
    if train_set & val_set or (train_set | val_set) & forbidden:
        raise ValueError('pHash<=4/exact-pixel components cross Train, Val or official Test.')
    if dataset == 'cifar10n':
        for key, ids in partitions.items():
            different = int(np.count_nonzero(train_labels[ids] != original[ids]))
            label_audit[key] = {'samples': len(ids), 'mislabeled': different, 'noise_rate': different / len(ids)}
    destination.mkdir(parents=True, exist_ok=True)
    arrays = {'train_pixels': train_pixels, 'train_labels': train_labels, 'train_ids': train_ids,
              'test_pixels': test_pixels, 'test_labels': test_labels, 'test_ids': test_ids,
              'train_groups': train_groups, 'test_groups': groups[len(train_labels):]}
    artifacts = {}
    for name, array in arrays.items():
        path = destination / f'{name}.npy'
        np.save(path, array, allow_pickle=False)
        artifacts[path.name] = digest(path)
    excluded = sorted(set(range(len(train_labels))) - set(partitions['train']) - set(partitions['validation']))
    manifest = {'schema': 'round29-noisy-data-v1', 'dataset': dataset, 'classes': list(classes),
                'normalization': NORMALIZATION[dataset], 'partitions': partitions,
                'original_train': len(train_labels), 'official_test': len(test_labels),
                'excluded_train_ids': excluded, 'split_seed': SPLIT_SEED if dataset == 'animal10n' else frozen_split['seed'],
                'label_audit': label_audit, 'duplicate_audit': duplicate_audit,
                'component_isolation_verified': True, 'phash_threshold': 4,
                'sources': sources, 'artifacts': artifacts,
                'train_label_use': 'loss, CRL history, validation selection; clean labels audit only',
                'official_page': ANIMAL_PAGE if dataset == 'animal10n' else CIFAR_PAGE}
    write_json(destination / 'manifest.json', manifest)
    return verify_prepared(destination)


def verify_prepared(directory):
    directory = Path(directory)
    manifest = read_json(directory / 'manifest.json')
    if manifest['schema'] != 'round29-noisy-data-v1':
        raise ValueError('Unknown prepared dataset schema.')
    for source in manifest['sources']:
        if digest(source['path']) != source['sha256']:
            raise ValueError(f'Original source changed: {source["path"]}')
    for name, expected in manifest['artifacts'].items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError(f'Prepared artifact changed: {name}')
    groups = np.load(directory / 'train_groups.npy', allow_pickle=False)
    test_groups = set(np.load(directory / 'test_groups.npy', allow_pickle=False).tolist())
    train_ids, val_ids = [manifest['partitions'][key] for key in ('train', 'validation')]
    flat = train_ids + val_ids + manifest['excluded_train_ids']
    if len(set(flat)) != len(flat) or set(flat) != set(range(manifest['original_train'])):
        raise ValueError('Prepared IDs do not form a disjoint complete training partition.')
    train, val = set(groups[train_ids]), set(groups[val_ids])
    if train & val or (train | val) & test_groups:
        raise ValueError('Prepared components cross data boundaries.')
    return manifest


class NoisyDataset(Dataset):
    """Return raw uint8 CHW pixels, current labels and stable original sample IDs."""

    def __init__(self, directory, partition):
        self.directory = Path(directory)
        manifest = read_json(self.directory / 'manifest.json')
        source = 'test' if partition == 'test' else 'train'
        self.pixels = np.load(self.directory / f'{source}_pixels.npy', mmap_mode='r', allow_pickle=False)
        self.labels = np.load(self.directory / f'{source}_labels.npy', mmap_mode='r', allow_pickle=False)
        self.ids = np.load(self.directory / f'{source}_ids.npy', mmap_mode='r', allow_pickle=False)
        self.indices = np.arange(len(self.labels)) if partition == 'test' else np.asarray(manifest['partitions'][partition])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        return (torch.from_numpy(self.pixels[original].transpose(2, 0, 1).copy()),
                int(self.labels[original]), str(self.ids[original]))

    def batch(self, indices, device):
        if hasattr(self, 'device_pixels'):
            positions = torch.as_tensor(indices, dtype=torch.long, device=self.device_pixels.device)
            return self.device_pixels[positions], self.device_labels[positions]
        original = self.indices[np.asarray(indices)]
        pixels = torch.from_numpy(self.pixels[original].transpose(0, 3, 1, 2).copy()).to(device)
        labels = torch.from_numpy(self.labels[original].copy()).to(device)
        return pixels, labels

    def cache_device(self, device):
        """Cache retained raw pixels only; indexing and augmentation retain their original semantics."""
        pixels = np.ascontiguousarray(self.pixels[self.indices].transpose(0, 3, 1, 2))
        self.device_pixels = torch.from_numpy(pixels).to(device)
        self.device_labels = torch.from_numpy(self.labels[self.indices].copy()).to(device)
        return {'samples': len(self), 'pixels_bytes': self.device_pixels.numel(),
                'labels_bytes': self.device_labels.numel() * self.device_labels.element_size(),
                'device': str(self.device_pixels.device), 'dtype': 'uint8'}
