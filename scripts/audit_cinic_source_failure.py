"""Read-only official archive diagnostics after the failed confirmation; no scoring."""

import argparse
from collections import Counter
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from scripts.organize_experiments import read, write, sha
from src.cinic_confirmation import ARCHIVE_BYTES, ARCHIVE_MD5, ARCHIVE_URL, digest, test_member


ROOT = Path(__file__).absolute().parents[1]


def diagnose(run, output):
    output.mkdir(parents=True, exist_ok=False)
    archive = ROOT / 'data/cinic10/CINIC-10.tar.gz'
    failure = read(run / 'failure.json')
    assert failure['phase'] == 'confirm'
    assert archive.stat().st_size == ARCHIVE_BYTES and digest(archive, 'md5') == ARCHIVE_MD5
    origin_counts, image_modes, image_sizes = Counter(), Counter(), Counter()
    by_class, unsupported, first = Counter(), [], None
    with tarfile.open(archive, 'r:gz') as contents:
        for member in contents:
            if not member.isfile():
                if member.issym() or member.islnk():
                    raise ValueError('Official package contains an unsafe link.')
                continue
            origin = test_member(member)
            if origin is None:
                continue
            origin_counts[origin['source']] += 1
            if origin['source'] != 'imagenet':
                continue
            with contents.extractfile(member) as handle, Image.open(handle) as image:
                image_modes[image.mode] += 1
                image_sizes[str(image.size)] += 1
                by_class[str(origin['label'])] += 1
                if image.mode != 'RGB' or image.size != (32, 32):
                    record = {'member': member.name, 'source_id': origin['name'][:-4], 'label': origin['label'],
                              'mode': image.mode, 'size': list(image.size), 'archive_member_bytes': member.size}
                    unsupported.append(record)
                    if first is None:
                        first = record
    partial = sorted((run / 'confirmation/images').rglob('*.png'))
    partial_modes = Counter()
    for path in partial:
        with Image.open(path) as image:
            partial_modes[image.mode] += 1
    result = {'status': 'diagnosed_confirmation_input_failure', 'archive_url': ARCHIVE_URL,
        'archive_sha256': sha(archive), 'archive_md5_verified': ARCHIVE_MD5, 'archive_bytes': archive.stat().st_size,
        'source_counts': dict(origin_counts), 'imagenet_modes': dict(image_modes), 'imagenet_sizes': dict(image_sizes),
        'imagenet_per_class': dict(by_class), 'first_unsupported_in_archive_order': first,
        'unsupported_native_RGB_count': len(unsupported), 'unsupported': unsupported,
        'partial_extracted_images': len(partial), 'partial_extracted_modes': dict(partial_modes),
        'original_failure_sha256': sha(run / 'failure.json'), 'confirmation_predictions_computed': False,
        'deduplication_executed': False, 'confirmation_bootstrap_executed': False, 'benchmark_executed': False,
        'no_images_rewritten': True, 'no_candidate_reselection': True,
        'interpretation': 'Official origin and checksum passed; the frozen extractor rejects non-RGB native modes. This is an input-contract failure, not a measured statistical rejection of the candidate.',
        'original_failure_access_flag_note': 'Original runner wrote later_data_accessed=false unconditionally. Actual archive access occurred after passing Check; no scores or benchmark were computed. Original bytes retained, interpretation corrected here.'}
    write(output / 'source-failure-audit.json', result)
    print({k: v for k, v in result.items() if k != 'unsupported'})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    diagnose(args.run.absolute(), args.output.absolute())


if __name__ == '__main__':
    main()
