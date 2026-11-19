"""Resolve frozen assets by their original logical name and expected SHA-256.

Path.resolve() is used only for containment checks, never as a provenance key.
Original executable sources may be inspected in content-addressed snapshots;
fitted models, datasets, protocols and predictions always require their entity.
"""

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).absolute().parents[1]


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def logical_path(path, root=ROOT):
    root = Path(root).absolute()
    path = Path(path)
    if '..' in path.parts:
        raise ValueError(f'Logical assets cannot contain parent traversal: {path}')
    absolute = Path(os.path.abspath(path if path.is_absolute() else root / path))
    if not absolute.is_relative_to(root):
        raise ValueError(f'Logical asset lies outside its workspace: {path}')
    return absolute.relative_to(root).as_posix()


class AssetResolver:
    def __init__(self, root=ROOT, mapping=None):
        self.root = Path(root).absolute()
        self.map_path = Path(mapping) if mapping is not None else self.root / 'docs/experiments/path-map.json'
        self.files, self.snapshots = {}, {}
        if self.map_path.exists():
            data = json.loads(self.map_path.read_text(encoding='utf-8'))
            if data.get('schema') != 'logical-assets-v1':
                raise ValueError('Unsupported logical asset map.')
            plan = self._bounded(data['migration_plan'])
            if digest(plan) != data['migration_plan_sha256']:
                raise ValueError('Migration map is not bound to its original inventory.')
            frozen = json.loads(plan.read_text(encoding='utf-8'))
            # The map may add historical aliases, but cannot change inventory destinations/digests.
            expected = {}
            for move in frozen['moves']:
                for item in move['files']:
                    tail = '/' + item['relative'] if item['relative'] else ''
                    expected.setdefault((move['source'] + tail, item['sha256'].lower()), set()).add(move['destination'] + tail)
            before = json.loads((plan.parent / 'registry-before.json').read_text(encoding='utf-8'))
            if digest(plan.parent / 'registry-before.json') != frozen['registry_sha256']:
                raise ValueError('Original recovery map snapshot changed.')
            for relocation in before['relocations']:
                old = relocation['Source'].replace('\\', '/').rstrip('/')
                target = relocation['Destination'].replace('\\', '/').rstrip('/')
                for move in frozen['moves']:
                    if target == move['source'] or target.startswith(move['source'] + '/'):
                        target = move['destination'] + target[len(move['source']):]
                        break
                for item in relocation['Files']:
                    tail = '/' + item['Relative'].replace('\\', '/') if item['Relative'] else ''
                    expected.setdefault((old + tail, item['SHA256'].lower()), set()).add(target + tail)
            for item in data['files']:
                key = (logical_path(item['logical_path'], self.root), item['sha256'].lower())
                target = logical_path(item['current_path'], self.root)
                if target not in expected.get(key, set()):
                    raise ValueError('Logical asset map conflicts with its frozen migration evidence.')
                # Historical courses reused logical paths for identical copies.
                # Retain every mapping; prefer the latest recorded identical digest.
                self.files[key] = target
            if len(self.files) != len(expected):
                raise ValueError('Logical asset map omitted frozen evidence.')
            if data['snapshots'] != frozen['snapshots']:
                raise ValueError('Original source snapshot map changed.')
            self.snapshots = data['snapshots']

    def _bounded(self, path):
        candidate = self.root / logical_path(path, self.root)
        if not candidate.resolve().is_relative_to(self.root.resolve()):
            raise ValueError(f'Physical asset escapes the checked workspace: {path}')
        return candidate

    def expected(self, hashes, path):
        """Find a bound digest without using a symlink-resolved provenance key."""
        key = logical_path(path, self.root)
        matches = [(name, value) for name, value in hashes.items()
                   if logical_path(name, self.root).casefold() == key.casefold()]
        if not matches:
            originals = {old for (old, _), target in self.files.items() if target.casefold() == key.casefold()}
            matches = [(name, value) for name, value in hashes.items()
                       if logical_path(name, self.root) in originals]
        if len(matches) != 1:
            raise ValueError(f'Expected one original logical checksum binding: {path}')
        return matches[0][1]

    def resolve(self, path, expected, *, source_snapshot=False):
        expected = str(expected).lower()
        if len(expected) != 64 or any(ch not in '0123456789abcdef' for ch in expected):
            raise ValueError('An explicit SHA-256 is required to locate an asset.')
        logical = logical_path(path, self.root)
        known = {(sha, target) for (old, sha), target in self.files.items() if old == logical}
        target = self.files.get((logical, expected))
        if known and target is None and not source_snapshot:
            raise ValueError(f'Logical asset checksum is not in the frozen inventory: {logical}')
        candidate = self._bounded(target or logical)
        if candidate.is_file() and digest(candidate) == expected:
            return candidate
        if source_snapshot:
            record = self.snapshots.get(logical)
            if record is not None and record['sha256'] == expected and Path(logical).suffix in ('.py', '.md', '.mjs', '.ps1', '.txt'):
                snapshot = self._bounded(record['snapshot'])
                if snapshot.is_file() and digest(snapshot) == expected:
                    return snapshot
        raise ValueError(f'Frozen asset is absent or its bytes changed: {logical}')

    def verify_execution(self, source_hashes):
        """Historical snapshots verify evidence; current imports need explicit revisions."""
        manifest_path = self.root / 'docs/experiments/execution-sources.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else None
        entries = manifest.get('files', {}) if manifest else {}
        if manifest and manifest.get('schema') != 'reviewed-entrypoint-sources-v1':
            raise ValueError('Unsupported current execution source revision manifest.')
        for path, original_digest in source_hashes.items():
            logical = logical_path(path, self.root)
            current = self._bounded(logical)
            if current.is_file() and digest(current) == original_digest:
                continue
            record = entries.get(logical)
            if (record is None or original_digest not in record['historical_sha256']
                    or digest(current) != record['current_sha256']):
                raise ValueError(f'Current executable source has an unregistered revision: {logical}')
            snapshot = self._bounded(record['snapshot'])
            if digest(snapshot) != record['current_sha256']:
                raise ValueError('Current executable source revision snapshot changed.')
        if manifest:
            for logical in manifest.get('entrypoint_dependencies', []):
                record = entries[logical]
                if digest(self._bounded(logical)) != record['current_sha256']:
                    raise ValueError(f'Current entrypoint dependency changed: {logical}')
        return True


def resolve_asset(path, expected, *, source_snapshot=False, root=ROOT):
    return AssetResolver(root).resolve(path, expected, source_snapshot=source_snapshot)


def bound_digest(hashes, path, *, root=ROOT):
    return AssetResolver(root).expected(hashes, path)
