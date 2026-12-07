"""Download the official CIFAR-10-C archive, verify MD5, extract selected files."""

import argparse
import concurrent.futures
import hashlib
import http.client
import io
import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np


RECORD = 'https://zenodo.org/api/records/2535967'
FILES = ('gaussian_noise.npy', 'motion_blur.npy', 'fog.npy', 'jpeg_compression.npy', 'labels.npy')
CORRUPTIONS = ('gaussian_noise', 'motion_blur', 'fog', 'jpeg_compression')


def digest_file(path, algorithm):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def read_range(url, start, size):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{start + size - 1}'})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                    raise RuntimeError('Server did not return the requested archive range.')
                data = response.read()
            if len(data) != size:
                raise RuntimeError('Incomplete archive range.')
            return data
        except (OSError, RuntimeError, http.client.IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def read_record(record_url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(record_url, timeout=60) as response:
                return json.load(response)
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def selected_slices(data_dir, source, corruptions=CORRUPTIONS, output_name='cifar10-c'):
    """Read tar/NPY headers, then fetch only severities 1/3/5 without decoding images."""
    if not corruptions:
        raise ValueError('At least one corruption kind is required.')
    if 'labels' not in corruptions:
        corruptions = (*corruptions, 'labels')
    selected_files = tuple(f'{kind}.npy' for kind in corruptions)
    output = data_dir / output_name
    output.mkdir(exist_ok=True)
    ready = output / 'source.json'
    if ready.exists():
        metadata = json.loads(ready.read_text())
        if metadata.get('mode') == 'official_archive_ranges' and all(
                (output / name).is_file() and digest_file(output / name, 'sha256') == item['sha256']
                for name, item in metadata['extracted'].items()):
            print('Selected corruption slices already verified.', flush=True)
            return
    url = source['links']['self']
    members, position = {}, 0
    while position < source['size'] and len(members) < len(selected_files):
        header = read_range(url, position, 512)
        if not any(header):
            break
        member = tarfile.TarInfo.frombuf(header, encoding='utf-8', errors='strict')
        name = Path(member.name).name
        if name in selected_files and member.isfile():
            members[name] = {'offset': position + 512, 'bytes': member.size}
        position += 512 + ((member.size + 511) // 512) * 512
    if set(members) != set(selected_files):
        raise ValueError('Required archive members not found.')
    parts = output / '.download-parts'
    parts.mkdir(exist_ok=True)
    jobs, outputs = [], {}
    for name, member in members.items():
        if name == 'labels.npy':
            outputs[name] = {'header': b'', 'raw_bytes': member['bytes'], 'source_offset': member['offset']}
            continue
        header = read_range(url, member['offset'], 512)
        stream = io.BytesIO(header)
        version = np.lib.format.read_magic(stream)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(stream)
        if shape != (50000, 32, 32, 3) or fortran or dtype != np.dtype('uint8'):
            raise ValueError(f'Unexpected corruption NPY header: {name}')
        array_offset = stream.tell()
        for severity in [1, 3, 5]:
            new_header = io.BytesIO()
            np.lib.format.write_array_header_1_0(new_header, {'descr': '|u1', 'fortran_order': False,
                                                            'shape': (10000, 32, 32, 3)})
            destination = f'{Path(name).stem}-{severity}.npy'
            outputs[destination] = {'header': new_header.getvalue(), 'raw_bytes': 10000 * 32 * 32 * 3,
                                    'source_offset': member['offset'] + array_offset
                                                     + (severity - 1) * 10000 * 32 * 32 * 3}
    for name, item in outputs.items():
        for start in range(0, item['raw_bytes'], 2 * 1024 * 1024):
            size = min(2 * 1024 * 1024, item['raw_bytes'] - start)
            jobs.append((name, start, item['source_offset'] + start, size))

    def fetch(job):
        name, start, offset, size = job
        path = parts / f'{name}.{start}.bin'
        checksum = path.with_suffix('.sha256')
        if not (path.exists() and checksum.exists() and path.stat().st_size == size
                and digest_file(path, 'sha256') == checksum.read_text()):
            data = read_range(url, offset, size)
            path.write_bytes(data)
            checksum.write_text(hashlib.sha256(data).hexdigest())
        return size

    total = sum(job[3] for job in jobs)
    completed, printed = 0, time.monotonic()
    print(f'Fetching {len(outputs)} selected files, {total / 2**20:.1f} MiB, 8 connections.', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            completed += future.result()
            if time.monotonic() - printed >= 15 or completed == total:
                print(f'Selected data {completed / 2**20:.0f}/{total / 2**20:.0f} MiB', flush=True)
                printed = time.monotonic()
    extracted = {}
    for name, item in outputs.items():
        target = output / name
        partial = target.with_suffix('.npy.part')
        with partial.open('wb') as writer:
            writer.write(item['header'])
            for start in range(0, item['raw_bytes'], 2 * 1024 * 1024):
                with (parts / f'{name}.{start}.bin').open('rb') as reader:
                    shutil.copyfileobj(reader, writer)
        partial.replace(target)
        extracted[name] = {'bytes': target.stat().st_size, 'sha256': digest_file(target, 'sha256'),
                           'archive_data_offset': item['source_offset'], 'archive_data_bytes': item['raw_bytes']}
    metadata = {'mode': 'official_archive_ranges', 'record': RECORD, 'url': url,
                'archive_bytes': source['size'], 'published_archive_checksum': source['checksum'],
                'full_archive_checksum_verified': False, 'http_content_ranges_verified': True,
                'severity_slices': [1, 3, 5], 'corruptions': tuple(corruptions),
                'extracted': extracted, 'test_images_loaded_or_evaluated': False}
    ready.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output_dir': str(output), 'files': len(extracted), 'mode': metadata['mode']}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--corruptions', default=','.join(CORRUPTIONS),
                        help='Comma-separated archive corruption kinds for range downloads.')
    parser.add_argument('--output-name', default='cifar10-c',
                        help='Directory name below --data-dir for range downloads.')
    parser.add_argument('--source-file', type=Path,
                        help='Reuse a previously verified archive source summary instead of querying Zenodo.')
    parser.add_argument('--full-archive', action='store_true', help='Download all 2.9GB and verify archive MD5.')
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.source_file is not None:
        metadata = json.loads(args.source_file.read_text(encoding='utf-8'))
        source = {'links': {'self': metadata['url']}, 'size': metadata['archive_bytes'],
                  'checksum': metadata['published_archive_checksum']}
    else:
        record = read_record(RECORD)
        source = next(item for item in record['files'] if item['key'] == 'CIFAR-10-C.tar')
    if not args.full_archive:
        kinds = tuple(kind.strip() for kind in args.corruptions.split(',') if kind.strip())
        approved_kinds = {
            'impulse_noise', 'snow', 'contrast', 'pixelate',
            'shot_noise', 'defocus_blur', 'frost', 'elastic_transform',
        }
        if any(kind not in approved_kinds for kind in kinds):
            raise ValueError('Range downloads allow only explicitly approved corruption kinds.')
        selected_slices(args.data_dir, source, kinds, args.output_name)
        return
    archive = args.data_dir / source['key']
    expected = source['checksum'].removeprefix('md5:')
    if archive.exists():
        if archive.stat().st_size != source['size'] or digest_file(archive, 'md5') != expected:
            raise ValueError(f'Existing archive failed integrity checks: {archive}')
    else:
        partial = archive.with_suffix('.tar.part')
        position = partial.stat().st_size if partial.exists() else 0
        headers = {'Range': f'bytes={position}-'} if position else {}
        request = urllib.request.Request(source['links']['self'], headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            if position and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {position}-')):
                raise RuntimeError('Server did not honor resume range; partial download preserved.')
            md5 = hashlib.md5()
            if position:
                with partial.open('rb') as existing:
                    while block := existing.read(4 * 1024 * 1024):
                        md5.update(block)
            printed = time.monotonic()
            with partial.open('ab' if position else 'wb') as handle:
                while block := response.read(4 * 1024 * 1024):
                    handle.write(block)
                    md5.update(block)
                    position += len(block)
                    if time.monotonic() - printed >= 15:
                        print(f'Download {position / 2**20:.0f}/{source["size"] / 2**20:.0f} MiB', flush=True)
                        printed = time.monotonic()
        if position != source['size'] or md5.hexdigest() != expected:
            raise ValueError('Downloaded archive size/MD5 mismatch; partial preserved.')
        partial.replace(archive)
    output = args.data_dir / 'cifar10-c'
    output.mkdir(exist_ok=True)
    extracted = {}
    with tarfile.open(archive, 'r:') as tar:
        for name in FILES:
            member = tar.getmember(f'CIFAR-10-C/{name}')
            if not member.isfile():
                raise ValueError(f'Expected regular archive member: {name}')
            target = output / name
            # Copy only explicitly allowed filenames, never extract archive paths.
            with tar.extractfile(member) as reader, target.open('wb') as writer:
                shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
            extracted[name] = {'bytes': target.stat().st_size, 'sha256': digest_file(target, 'sha256')}
    metadata = {'record': RECORD, 'title': record['metadata']['title'], 'url': source['links']['self'],
                'archive_bytes': source['size'], 'archive_md5': expected, 'archive_md5_verified': True,
                'extracted': extracted, 'test_images_loaded_or_evaluated': False}
    (output / 'source.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output_dir': str(output), **metadata}, indent=2), flush=True)


if __name__ == '__main__':
    main()
