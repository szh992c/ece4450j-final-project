"""Verify unused STL train binaries and whole components against all 291,200 old candidates."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np
from PIL import Image
from torchvision.datasets import STL10

from scripts.audit_data_leakage import ThreeBandIndex, perceptual_hash
from src.cinic_confirmation import digest, pixel_hash, phash
from src.evaluate_baselines import write_json
from src.round14_data import read_json, STL_MD5, STL_MAPPING, connected_groups
from src.round14_pipeline import check_source_files
from src.round15_execution import ROOT, BASE, SOURCES, bindings, start, complete, completed, now


OFFICIAL_TRAIN = {'train_X.bin': '918c2871b30a85fa023e0c44e0bee87f',
                  'train_y.bin': '5a34089d4802c674881badbb80307741'}


def historical_usage(output, cutoff):
    """Read all historical text artifacts, snapshots and Git history before inclusion."""
    pattern = r'(train_X\.bin|train_y\.bin|STL10.{0,160}(train|unlabeled)|STL[-_]?10.{0,160}(train|训练)|stl.{0,80}split.{0,80}train)'
    # New round15 implementation/plan is not a pre-existing use. Everything else,
    # including hidden source snapshots and previously excluded candidates, is searched.
    command = ['rg', '--hidden', '--no-ignore', '-n', '-i',
               '--glob', '*.py', '--glob', '*.json', '--glob', '*.md', '--glob', '*.txt',
               '--glob', '*.yaml', '--glob', '*.yml', '--glob', '*.csv', '--glob', '*.ps1', '--glob', '*.jsonl',
               '--glob', '!**/.git/**', '--glob', '!**/__pycache__/**', '--glob', '!**/round15/**',
               '--glob', '!**/*round15*', '--glob', '!**/node_modules/**', '--glob', '!**/.venv/**',
               '--glob', '!**/.deja/**',
               pattern, str(ROOT)]
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode not in (0, 1):
        raise RuntimeError('Historical STL train usage scan failed; cannot claim the samples were unused.')
    text_path = output / 'historical-usage-matches.txt'
    text_path.write_text(result.stdout, encoding='utf-8')
    git_command=['git','log','--all','--oneline','--regexp-ignore-case','-G',pattern]
    git = subprocess.run(git_command,
                         cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if git.returncode:
        raise RuntimeError('Full Git history STL train use review failed.')
    (output / 'historical-git-matches.txt').write_text(git.stdout, encoding='utf-8')
    git_diff=subprocess.run(['git','log','--all','--format=commit %H %aI %s','--regexp-ignore-case',
                             '-G',pattern,'--patch','--no-ext-diff'],cwd=ROOT,capture_output=True,text=True,
                            encoding='utf-8',errors='replace')
    if git_diff.returncode:
        raise RuntimeError('Full matching Git diffs could not be inspected for historical STL train use.')
    (output/'historical-git-diffs.txt').write_text(git_diff.stdout,encoding='utf-8')
    # Binaries extracted before this round are a direct unresolved source-use signal.
    old_binaries = []
    for name in OFFICIAL_TRAIN:
        path = ROOT / 'data/stl10/stl10_binary' / name
        if path.exists():
            old_binaries.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest(path)})
    evidence = {'query': command, 'returncode': result.returncode, 'matches_sha256': digest(text_path),
                'git_query': git_command, 'git_matches': git.stdout,
                'git_matches_sha256':digest(output/'historical-git-matches.txt'),
                'git_diffs_sha256':digest(output/'historical-git-diffs.txt'),
                'existing_old_train_binaries': old_binaries, 'scanned_at': now(),
                'historical_scope': 'all repository experiment text, hidden snapshots, failure logs and all Git revisions',
                'new_round15_excluded': True, 'prior_extraction_signal': bool(old_binaries),
                'matches_require_review': bool(result.stdout.strip() or git.stdout.strip())}
    write_json(output / 'historical-usage.json', evidence)
    if evidence['matches_require_review'] or evidence['prior_extraction_signal']:
        review_path = output / 'historical-usage-review.json'
        if not review_path.exists():
            return False, 'Prior STL train references/extraction require evidence review before claiming unused samples.'
        review = read_json(review_path)
        if (review.get('matches_sha256') != evidence['matches_sha256']
                or review.get('git_matches_sha256')!=evidence['git_matches_sha256']
                or review.get('git_diffs_sha256')!=evidence['git_diffs_sha256']
                or review.get('existing_old_train_binaries')!=old_binaries or not review.get('no_prior_model_use_verified')
                or not review.get('reviewed_matches') or not review.get('reason')):
            return False, 'Historical use review is absent or detached from the actual full scan.'
    return True, None


def native_pixels(directory):
    labels = np.fromfile(directory / 'train_y.bin', np.uint8).astype(np.int64) - 1
    native = np.fromfile(directory / 'train_X.bin', np.uint8).reshape(5000, 3, 96, 96).transpose(0, 3, 2, 1)
    if not np.array_equal(np.bincount(labels, minlength=10), np.full(10, 500)):
        raise ValueError('Official STL train must have 5,000 samples, 500 per class.')
    ids = np.flatnonzero(STL_MAPPING[labels] >= 0)
    pixels = np.stack([np.asarray(Image.fromarray(native[i]).convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)) for i in ids])
    return pixels, STL_MAPPING[labels[ids]], ids, labels[ids]


def independent_components(records):
    """Independent three-band radius-one search, rather than production five-band search."""
    parents = np.arange(len(records), dtype=np.int64)
    index, exact = ThreeBandIndex(), {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = int(parents[i])
        return i

    def union(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)

    for i, row in enumerate(records):
        value = int(row['phash64'], 16)
        for neighbor in index.neighbors(value):
            union(i, neighbor)
        if row['pixel_sha256'] in exact:
            union(i, exact[row['pixel_sha256']])
        exact[row['pixel_sha256']] = i
        index.add(value)
    return np.asarray([find(i) for i in range(len(records))], np.int64)


def prepare(output, selection):
    chosen = read_json(selection)
    if not chosen['selected']:
        raise ValueError('No selected formula: new-source confirmation is prohibited by the screening stop rule.')
    check_source_files(SOURCES, ['all-origins.json', 'all-groups.npz'])
    config = {'kind': 'round15-new-STL-source-v1', 'selection_sha256': digest(selection),
              'old_candidates_sha256': digest(SOURCES / 'all-origins.json'),
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round14_data.py', ROOT / 'src/cinic_confirmation.py',
                                         ROOT / 'scripts/audit_data_leakage.py', ROOT / 'docs/experiments/round15/plan.md']),
              'official_train_md5': OFFICIAL_TRAIN, 'minimum_independent_groups_per_class': 400}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    ok, usage_reason = historical_usage(output, now())
    if not ok:
        write_json(output / 'historical-review-required.json', {'reason': usage_reason, 'scoring_performed': False})
        raise RuntimeError('Historical STL references need review before source qualification; preserved at ' + str(output))
    if dict(STL10.train_list[:2]) != OFFICIAL_TRAIN or STL10.tgz_md5 != STL_MD5:
        raise ValueError('Declared train MD5 values disagree with installed official torchvision source.')
    archive = ROOT / 'data/stl10/stl10_binary.tar.gz'
    if digest(archive, 'md5') != STL_MD5:
        raise ValueError('Official complete STL binary package MD5 mismatch.')
    binary = output / 'binary'
    binary.mkdir(exist_ok=True)
    needed = {name for name in OFFICIAL_TRAIN if not (binary / name).exists()}
    if needed:
        with tarfile.open(archive, 'r:gz') as package:
            for member in package:
                name = Path(member.name).name
                if member.name != f'stl10_binary/{name}' or name not in needed:
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError('Unsafe or unexpected official train archive member.')
                target = binary / name
                with package.extractfile(member) as stream, target.open('wb') as handle:
                    shutil.copyfileobj(stream, handle, 8 * 1024 * 1024)
                needed.remove(name)
                if not needed:
                    break
    if needed:
        raise ValueError('Official package did not provide both STL train binary files.')
    hashes = {'stl10_binary.tar.gz': {'bytes': archive.stat().st_size, 'md5': STL_MD5, 'sha256': digest(archive)}}
    for name, expected in OFFICIAL_TRAIN.items():
        file = binary / name
        if digest(file, 'md5') != expected:
            raise ValueError(f'Official STL train binary MD5 failed: {name}')
        hashes[name] = {'bytes': file.stat().st_size, 'md5': expected, 'sha256': digest(file)}
    write_json(output / 'official-binary-source.json', {'files': hashes, 'official_md5_verified': True,
               'official_page': 'https://cs.stanford.edu/~acoates/stl10/', 'decoder': 'RGB; Pillow bilinear to32; ten class probabilities',
               'package_previous_source_sha256': digest(ROOT / 'data/stl10/source.json')})
    pixels, targets, native_ids, native_targets = native_pixels(binary)
    candidates = [{'dataset': 'STL10/train-round15', 'original_id': 5_000_000 + int(i), 'stl_train_id': int(i),
                   'label': int(y), 'native_label': int(old_y), 'pixel_row': j,
                   'pixel_sha256': pixel_hash(image), 'phash64': f'{phash(image):016x}'}
                  for j, (image, i, y, old_y) in enumerate(zip(pixels, native_ids, targets, native_targets))]
    old = read_json(SOURCES / 'all-origins.json')
    if len(old) != 291200:
        raise ValueError('New-source exclusion must cover all 291,200 old candidates, including excluded samples.')
    groups, datasets, conflicts, grouping = connected_groups(old + candidates,
        lambda event, count: print({'event': event, 'count': count}, flush=True))
    independent = independent_components(old + candidates)
    np.testing.assert_array_equal(groups, independent)
    included, excluded = [], []
    for j, row in enumerate(candidates):
        group = int(groups[len(old) + j])
        reasons = []
        if datasets[group] != {'STL10/train-round15'}:
            reasons.append('component_touches_old_candidate')
        if group in conflicts:
            reasons.append('component_crosses_classes')
        item = {**row, 'group_id': group, **({'reasons': reasons} if reasons else {})}
        (excluded if reasons else included).append(item)
        if row['phash64'] != f'{perceptual_hash(pixels[j]):016x}':
            raise ValueError('Independent STL train perceptual hash differs from the canonical preprocessing.')
    counts = {str(c): len({r['group_id'] for r in included if r['label'] == c}) for c in range(10) if c != 6}
    ok = all(count >= 400 for count in counts.values())
    np.save(output / 'pixels.npy', pixels)
    np.savez_compressed(output / 'complete-components.npz', old_and_new=groups,
                        old_candidates=len(old), independent_components=independent)
    write_json(output / 'all-candidates.json', candidates)
    write_json(output / 'included.json', included)
    write_json(output / 'excluded.json', excluded)
    if not ok:
        write_json(output / 'source-failure.json', {'reason': 'fewer_than_400_independent_groups_in_a_common_class',
                   'counts': counts, 'scoring_performed': False})
    summary = {'kind': config['kind'], 'source_gate_pass': ok, 'historical_use_verified': True,
               'new_samples_scored': False, 'old_candidates': len(old), 'new_candidates': len(candidates),
               'included': len(included), 'excluded': len(excluded), 'independent_groups_per_class': counts,
               'whole_components_independently_verified': True, 'grouping': grouping,
               'source_scope': 'same STL10 source, new train samples; not a new domain', 'official_files': hashes,
               'reason': None if ok else 'Insufficient independent groups; threshold not lowered.'}
    return complete(output, summary, trajectory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.output.resolve(), args.selection.resolve()), flush=True)
