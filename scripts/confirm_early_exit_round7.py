"""Audit unused pinned CIFAR-10.2 train data, deduplicate, then confirm once."""

import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from scripts import benchmark_reliability_cost as cost
from scripts.early_exit_round7_evaluation import (collect, cost_pass, image_views, quality_pass,
    restore_runtime, save_results)
from scripts.run_early_exit_round7 import ROOT, benchmark, new_output, snapshot_sources
from scripts.run_reliability_round3 import assert_classifier_unchanged, augmented_pixels, hashes, verify_hashes
from src.confidnet_baseline import ConfidNetHead
from src.early_exit_reliability import paired_bootstrap
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import finalize, verify_run


COMMIT = '521467a52ad494b78ff9c70051099c0d9ba74d40'


def history_audit():
    """Search manifests/configurations, rather than infer nonuse from absence."""
    matches = []
    for folder in ('outputs', 'data'):
        for path in (ROOT / folder).rglob('*.json'):
            if path.name in ('runs.json',) or path.stat().st_size > 20_000_000:
                continue
            try:
                text = path.read_text(encoding='utf-8')
            except (OSError, UnicodeError):
                continue
            if 'cifar102_train' in text or 'cifar10.2/train' in text:
                matches.append({'path': str(path), 'sha256': file_sha256(path)})
    # Any historical data/model provenance mentioning the file blocks the claim.
    # The current confirmation run is not present until this audit has finished.
    return {'searched': ['outputs/**/*.json', 'data/**/*.json'], 'matches': matches,
            'unused_by_record': not matches, 'filename_only_is_not_proof': True}


def fetch_pinned():
    api = f'https://api.github.com/repos/modestyachts/cifar-10.2/git/trees/{COMMIT}'
    request = urllib.request.Request(api, headers={'User-Agent': 'ece4450j-round7/1.0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        tree = json.load(response)
    entry = next(item for item in tree['tree'] if item['path'] == 'cifar102_train.npz')
    destination = ROOT / 'data/cifar10.2/cifar102_train.npz'
    url = f'https://raw.githubusercontent.com/modestyachts/cifar-10.2/{COMMIT}/cifar102_train.npz'
    content = destination.read_bytes() if destination.exists() else urllib.request.urlopen(
        urllib.request.Request(url, headers={'User-Agent': 'ece4450j-round7/1.0'}), timeout=60).read()
    blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
    if blob != entry['sha']:
        raise ValueError('Confirmation data differs from the pinned Git object.')
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write(content)
    return destination, {'commit': COMMIT, 'git_blob_sha1': blob, 'sha256': hashlib.sha256(content).hexdigest(),
                         'url': url, 'bytes': len(content)}


def exact_dedup(images, existing):
    known = {hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
             for group in existing for image in group}
    accepted, excluded, seen = [], [], set()
    for i, image in enumerate(images):
        identity = hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
        reason = 'existing_exact_duplicate' if identity in known else 'within_file_duplicate' if identity in seen else None
        if reason:
            excluded.append({'row': i, 'reason': reason, 'pixel_sha256': identity.hex()})
        else:
            accepted.append(i)
        seen.add(identity)
    return np.asarray(accepted, dtype=np.int64), excluded


def run_confirmation(check_run):
    check_summary = verify_run(check_run)
    development = Path(check_summary['development'])
    for completed in (ROOT / 'outputs').glob('early-exit-round7-confirmation-*/summary.json'):
        if cost.read_json(completed).get('development') == str(development.resolve()):
            raise ValueError('This procedure already has its one new-sample confirmation.')
    audit = history_audit()
    output, trajectory = new_output('confirmation')
    write_json(output / 'history-audit.json', audit)
    if not audit['unused_by_record']:
        finalize(output, {'phase': 'confirmation', 'development': str(development.resolve()),
            'passed': False, 'missing_unused_confirmation_data': True,
            'reason': 'Historical data provenance mentions CIFAR-10.2 train; no old-test replacement.'}, trajectory)
        return output
    runtime, teacher, state, dataset, protocol, sources = restore_runtime(development)
    path, provenance = fetch_pinned()
    with np.load(path, allow_pickle=False) as saved:
        images, targets = saved['images'].copy(), saved['labels'].copy()
    if images.dtype != np.uint8 or images.shape[1:] != (32, 32, 3) or targets.shape != (len(images),):
        raise ValueError('Unexpected CIFAR-10.2 train schema.')
    original_test = CIFAR10(dataset.root, train=False, download=False).data
    external1 = np.load(ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy')
    with np.load(ROOT / 'data/cifar10.2/cifar102_test.npz') as saved:
        external2 = saved['images'].copy()
    accepted, excluded = exact_dedup(images, [dataset.data, original_test, external1, external2])
    write_json(output / 'source.json', provenance)
    write_csv(output / 'excluded.csv', excluded or [{'row': None, 'reason': 'none', 'pixel_sha256': None}])
    np.savez_compressed(output / 'inclusion.npz', included_rows=accepted, original_image_id=300000+accepted)
    if not len(accepted):
        finalize(output, {'phase': 'confirmation', 'development': str(development.resolve()),
            'passed': False, 'missing_unused_confirmation_data': True, 'reason': 'No samples remain after exact deduplication.'}, trajectory)
        return output
    images, targets, ids = images[accepted], targets[accepted], 300000 + accepted
    views = [torch.from_numpy(images.transpose(0, 3, 1, 2).copy()), augmented_pixels(images, ids, 20261125)]
    saved_head = torch.load(cost.checked_member(cost.TRAINING, 'head-best.pt'), map_location='cpu', weights_only=True)
    runtime.confidnet = ConfidNetHead().to('cuda').eval().requires_grad_(False)
    runtime.confidnet.load_state_dict(saved_head['head'])
    runtime.cutoffs['ConfidNet-Head'] = cost.read_json(cost.checked_member(cost.EVALUATION,
        'frozen-protocol.json'))['thresholds']['ConfidNet-Head']
    sources += [path, check_run / 'manifest.json', Path(__file__), cost.TRAINING / 'head-best.pt',
                ROOT / 'data/cifar10.1-v6/cifar10.1_v6_data.npy', ROOT / 'data/cifar10.2/cifar102_test.npz']
    source_hashes = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output / 'config.json', {'phase': 'confirmation', 'input_sha256': source_hashes,
        'development': str(development.resolve()), 'check': str(check_run.resolve()),
        'samples': len(ids), 'augmentation_seed': 20261125, 'no_training_or_calibration': True})
    names = ['MSP', 'Margin', 'A-LR-original', 'A-LR-fit', 'ConfidNet-Head', *runtime.routes]
    results = {name: [collect(runtime, name, images) for images in views] for name in names}
    stats, intervals = {}, {}
    for name, pair in results.items():
        stats[name] = save_results(output, name, ids, targets, pair)
        if name.startswith('seed'):
            draws, interval = paired_bootstrap(pair, results['A-LR-original'], targets)
            np.savez_compressed(output / name / 'bootstrap.npz', deltas=draws)
            intervals[name] = interval
    timing_folder = output / 'timing'
    timing_folder.mkdir()
    timing = benchmark(runtime, names, views, timing_folder, trajectory)
    good_seeds = [name for name in runtime.routes if quality_pass(stats[name]['risk90'], stats['A-LR-original']['risk90'])
                  and cost_pass(timing, name, 'A-LR-original')]
    point_passed = 'seed42' in good_seeds and len(good_seeds) >= 2
    supported = point_passed and intervals['seed42']['supports_noninferiority']
    assert_classifier_unchanged(teacher, state)
    verify_hashes(source_hashes)
    finalize(output, {'phase': 'confirmation', 'development': str(development.resolve()),
        'passed': bool(supported), 'point_passed': bool(point_passed), 'seeds_passed': good_seeds,
        'supports_noninferiority': bool(supported), 'samples': len(ids), 'excluded': len(excluded),
        'metrics': stats, 'comparisons': intervals, 'timing': timing, 'demo_changed': False,
        'conclusion': '支持非劣' if supported else '有潜力、证据不足' if point_passed else '未确认改善'}, trajectory)
    print(json.dumps({'confirmation_output': str(output), 'passed': bool(supported), 'samples': len(ids)}), flush=True)
    return output
