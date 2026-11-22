"""Verify round14 source bytes, freeze grouped splits and external inclusion lists."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.audit_data_leakage import original_data
from src.cinic_confirmation import digest, phash, pixel_hash
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize
from src.round14_data import (SPLIT_SEED, array_digest, connected_groups, grouped_split,
                              historical_cinic_records, load_stl, verify_cinic_archive, verify_split)


ROOT = Path(__file__).resolve().parents[1]


def prepare(output):
    output = output.resolve()
    allowed = ROOT / 'outputs/experiments/round14/runs'
    if output.parent != allowed or output.exists():
        raise ValueError('Source preparation needs a new direct round14/runs directory.')
    output.mkdir(parents=True)
    trajectory = Trajectory(output)

    def progress(event, count):
        trajectory.add(event, count=count)
        print({'event': event, 'count': count}, flush=True)

    try:
        trajectory.add('started', kind='round14-source-preparation-v1', model_inference=False)
        rgb, labels, sources, _, _, _ = original_data()
        records = []
        for i, (image, (dataset, original_id)) in enumerate(zip(rgb, sources)):
            records.append({'dataset': dataset, 'original_id': int(original_id), 'label': int(labels[i]),
                            'pixel_sha256': pixel_hash(image), 'phash64': f'{phash(image):016x}'})
            if (i + 1) % 10000 == 0:
                progress('cifar_source', i + 1)
        cinic, bindings, kept = historical_cinic_records(ROOT)
        cinic_source = verify_cinic_archive(ROOT, cinic, output / 'cinic-pixels.npy', progress)
        records.extend(cinic)
        # The original split depends only on old sources, never on new STL labels.
        old_groups, old_datasets, old_conflicts, old_summary = connected_groups(records, progress)
        retained, excluded = [], []
        for i in range(50000):
            group = int(old_groups[i])
            reasons = []
            if old_datasets[group] != {'CIFAR10/train'}:
                reasons.append('component_touches_old_external_source')
            if group in old_conflicts:
                reasons.append('component_crosses_classes')
            row = {**records[i], 'group_id': group}
            (excluded if reasons else retained).append({**row, **({'reasons': reasons} if reasons else {})})
        train_ids = np.array([r['original_id'] for r in retained], np.int64)
        train_groups = old_groups[train_ids]
        partitions = grouped_split(train_ids, labels[train_ids], train_groups)
        split = {'schema': 'round14-group-split-v1', 'seed': SPLIT_SEED, 'target_ratios': [.8, .08, .06, .06],
                 'indices': partitions, 'retained_train_ids': train_ids.tolist(),
                 'train_group_ids': {str(r['original_id']): r['group_id'] for r in retained},
                 'all_training_pixels_sha256': array_digest(rgb[:50000]),
                 'all_training_targets_sha256': array_digest(labels[:50000]),
                 'counts': {name: len(ids) for name, ids in partitions.items()},
                 'class_counts': {name: np.bincount(labels[ids], minlength=10).tolist() for name, ids in partitions.items()},
                 'excluded_train': len(excluded), 'model_scores_used': False,
                 'group_contract': 'exact RGB32 SHA256 or pHash64 distance<=4, transitive closure before exclusion'}
        verify_split(split)
        write_json(output / 'split-manifest.json', split)
        write_json(output / 'training-exclusions.json', excluded)
        np.save(output / 'cifar-pixels.npy', rgb)
        np.savez_compressed(output / 'cifar-origins.npz', targets=labels, groups=old_groups[:74000])

        # Keep historical confirmed rows in original-ID order; remove only whole-group
        # overlap missed by older neighbor-first filtering. No score enters this decision.
        selection = {}
        starts = {'train': 2_000_000, 'valid': 3_000_000}
        cinic_start = 74000
        for partition in ('train', 'valid'):
            candidates, removed = [], []
            forbidden = {'CIFAR10/train', 'CIFAR10/test', 'CIFAR10.1', 'CIFAR10.2/train',
                         'CIFAR10.2/test', 'CINIC/test'}
            if partition == 'valid':
                forbidden.add('CINIC/train')
            for j, row in enumerate(cinic):
                if row['dataset'] != f'CINIC/{partition}' or row['source_id'] not in kept[partition]:
                    continue
                group = int(old_groups[cinic_start + j])
                item = {**row, 'group_id': group, 'pixel_row': j,
                        'original_id': starts[partition] + kept[partition][row['source_id']]}
                reasons = []
                if old_datasets[group] & forbidden:
                    reasons.append('whole_component_touches_old_or_development_source')
                if group in old_conflicts:
                    reasons.append('component_crosses_classes')
                (removed if reasons else candidates).append({**item, **({'reasons': reasons} if reasons else {})})
            candidates.sort(key=lambda r: r['original_id'])
            selection[partition] = candidates
            write_json(output / f'cinic-{partition}-included.json', candidates)
            write_json(output / f'cinic-{partition}-additional-exclusions.json', removed)
            progress(f'cinic_{partition}_retained', len(candidates))

        stl_pixels, stl_targets, stl_ids, native_labels = load_stl(ROOT / 'data/stl10')
        stl_records = [{'dataset': 'STL10/test', 'original_id': 4_000_000 + int(i),
                        'stl_test_id': int(i), 'native_label': int(native), 'label': int(label),
                        'pixel_row': j, 'pixel_sha256': pixel_hash(image), 'phash64': f'{phash(image):016x}'}
                       for j, (image, label, i, native) in enumerate(zip(stl_pixels, stl_targets, stl_ids, native_labels))]
        # A complete union including candidates catches STL->STL->old-source bridges.
        groups, datasets, conflicts, combined_summary = connected_groups(records + stl_records, progress)
        stl_included, stl_excluded = [], []
        for j, row in enumerate(stl_records):
            group = int(groups[len(records) + j])
            reasons = []
            if datasets[group] != {'STL10/test'}:
                reasons.append('whole_component_touches_any_old_CIFAR_or_CINIC_candidate')
            if group in conflicts:
                reasons.append('component_crosses_classes')
            item = {**row, 'group_id': group}
            (stl_excluded if reasons else stl_included).append({**item, **({'reasons': reasons} if reasons else {})})
        counts = {str(c): len({r['group_id'] for r in stl_included if r['label'] == c}) for c in range(10) if c != 6}
        stl_pass = all(n >= 400 for n in counts.values())
        np.save(output / 'stl-pixels.npy', stl_pixels)
        write_json(output / 'stl-included.json', stl_included)
        write_json(output / 'stl-excluded.json', stl_excluded)
        write_json(output / 'all-origins.json', records + stl_records)
        np.savez_compressed(output / 'all-groups.npz', old_groups=old_groups, combined_groups=groups)
        summary = {'kind': 'round14-source-preparation-v1', 'split_counts': split['counts'],
                   'split_class_counts': split['class_counts'], 'training_excluded': len(excluded),
                   'old_groups': old_summary, 'combined_groups': combined_summary,
                   'cinic_source': cinic_source, 'historical_selection_bindings': bindings,
                   'cinic_develop': len(selection['train']), 'cinic_confirm': len(selection['valid']),
                   'stl_candidates': len(stl_records), 'stl_included': len(stl_included),
                   'stl_excluded': len(stl_excluded), 'stl_independent_groups_per_class': counts,
                   'stl_source_gate_pass': stl_pass, 'stl_scoring_allowed': stl_pass,
                   'stl_source': read_source_stl(), 'model_inference': False,
                   'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in
                                     [Path(__file__), ROOT / 'src/round14_data.py', ROOT / 'docs/experiments/round14/plan.md']}}
        if not stl_pass:
            write_json(output / 'stl-source-failure.json', {'reason': 'fewer_than_400_independent_groups_in_a_common_class',
                                                          'counts': counts, 'stl_model_scoring_performed': False})
        finalize(output, summary, trajectory)
        print(summary, flush=True)
        return summary
    except Exception as error:
        trajectory.add('failed', type=type(error).__name__, message=str(error))
        write_json(output / 'failure.json', {'type': type(error).__name__, 'message': str(error), 'model_inference': False})
        raise


def read_source_stl():
    from src.round14_data import read_json
    return read_json(ROOT / 'data/stl10/source.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
