"""Reconstruct round-14 acceptance changes for teaching, without new scoring.

The scientific experiment and its sealed sources are read-only. This entry
checks archived logits, scores, labels and ID-hash ordering, writes small
descriptive evidence, and extracts untouched RGB32 examples for the slides.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.special import expit
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / 'outputs/experiments/round14'
SOURCES = FORMAL / 'runs/sources-20261121'
EVALUATION = FORMAL / 'runs/evaluation-20261121'
FITTING = FORMAL / 'runs/fitting-20261121'
METHOD_NAME = {
    'zh': '风险引导的按需辅助错误检测',
    'en': 'Risk-Guided Conditional Auxiliary Error Detection',
    'archive_key_primary': 'C25-A',
    'archive_key_replication': 'C25-B',
}
VIEWS = ('clean', 'augmented')
CLASSES_EN = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
CLASSES_ZH = ('飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def bounded_new(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT or path.exists():
        raise ValueError('Use a new output directory strictly inside the workspace.')
    path.mkdir(parents=True)
    return path


def acceptance(ids, scores):
    # Deliberately independent of the formal ranking helper.
    keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
    keep = int(np.ceil(.9 * len(ids)))
    selected = np.zeros(len(ids), dtype=bool)
    selected[np.lexsort((keys, scores))[:keep]] = True
    return selected, keys


def arrays(path, keys):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = bounded_new(args.output)
    image_dir = output / 'images'
    image_dir.mkdir()
    analysis_path = ROOT / 'docs/experiments/round14/evidence/analysis-summary.json'
    analysis = read(analysis_path)
    source_bindings = {relative(analysis_path): sha(analysis_path)}
    sealed_path = ROOT / 'docs/experiments/round14/evidence/evaluation-summary.json'
    sealed = read(sealed_path)['source_sha256']
    for filename, expected in sealed.items():
        if sha(ROOT / filename) != expected:
            raise ValueError(f'Sealed execution file changed: {filename}')

    # Existing independent audit is reused for feature/LR reconstruction;
    # acceptance accounting and deterministic case extraction are new here.
    from scripts.audit_pipeline_round14 import independent_scores, independent_probabilities, independent_base, independent_lr

    row_fields = ['domain', 'group', 'primary_seed', 'view', 'samples', 'accepted',
                  'newly_blocked_errors', 'newly_admitted_errors', 'shared_accepted_errors',
                  'baseline_accepted_errors', 'method_accepted_errors', 'net_fewer_errors',
                  'risk_difference_pp', 'total_main_errors', 'both_rejected_errors',
                  'high_confidence_errors', 'high_confidence_method_accepted',
                  'high_confidence_called', 'high_confidence_aux_agree',
                  'called_samples', 'called_errors', 'newly_blocked_called', 'newly_admitted_called']
    rows, cases, domains = [], [], {}
    checked_scores = checked_acceptances = 0
    maximum_score_delta = 0.
    for domain in ('cinic-valid', 'stl'):
        inclusion_path = SOURCES / f'{domain}-included.json'
        manifest = read(SOURCES / 'manifest.json')
        if sha(inclusion_path) != manifest[inclusion_path.name]:
            raise ValueError('Source inclusion digest differs from the sealed manifest.')
        origins = read(inclusion_path)
        source_bindings[relative(inclusion_path)] = sha(inclusion_path)
        pixels_path = SOURCES / ('cinic-pixels.npy' if domain == 'cinic-valid' else 'stl-pixels.npy')
        if sha(pixels_path) != manifest[pixels_path.name]:
            raise ValueError('Source RGB pixels differ from the sealed manifest.')
        source_bindings[relative(pixels_path)] = manifest[pixels_path.name]
        pixel_array = np.load(pixels_path, mmap_mode='r', allow_pickle=False)
        domain_rows = []
        for group in range(1, 6):
            folder = EVALUATION / domain / f'group-{group}'
            saved_manifest = read(folder / 'manifest.json')
            for name in ('scores.npz', 'records.npz'):
                if sha(folder / name) != saved_manifest[name]:
                    raise ValueError(f'Formal prediction digest differs: {domain}/{group}/{name}')
                source_bindings[relative(folder / name)] = saved_manifest[name]
            saved = arrays(folder / 'scores.npz', ['scores', 'errors', 'predictions', 'ids', 'targets', 'groups',
                'methods', 'ranked_accepted', 'called', 'class_probabilities', 'error_probabilities'])
            raw = arrays(folder / 'records.npz', ['ids', 'targets', 'groups', 'logits', 'pooled',
                'conditional_logits', 'conditional_called'])
            for key, field in [('ids', 'original_id'), ('targets', 'label'), ('groups', 'group_id')]:
                expected = np.array([row[field] for row in origins], dtype=np.int64)
                np.testing.assert_array_equal(saved[key], expected)
                np.testing.assert_array_equal(raw[key], expected)
            methods = list(saved['methods'])
            base, proposed = methods.index('MSP'), methods.index('C25-A')
            fit_dir = FITTING / f'group-{group}'
            calibration_path = fit_dir / 'calibration.json'
            calibration = read(calibration_path)
            bundles = {}
            fit_manifest = read(fit_dir / 'manifest.json')
            for name in ('RM-Clean', 'R0', 'R1-A', 'R1-B'):
                path = fit_dir / f'{name}.joblib'
                if sha(path) != fit_manifest[path.name]:
                    raise ValueError('Fitted LR bundle differs from its manifest.')
                source_bindings[relative(path)] = fit_manifest[path.name]
                bundles[name] = joblib.load(path)
            source_bindings[relative(calibration_path)] = sha(calibration_path)
            with threadpool_limits(limits=1):
                rebuilt, errors, called = independent_scores(raw, bundles, calibration['call_threshold'], raw['conditional_called'])
            maximum_score_delta = max(maximum_score_delta, float(np.abs(rebuilt - saved['scores']).max()))
            np.testing.assert_allclose(rebuilt, saved['scores'], rtol=0, atol=1e-10)
            np.testing.assert_array_equal(errors, saved['errors'])
            np.testing.assert_array_equal(called, saved['called'])
            checked_scores += rebuilt.size
            main_prediction = raw['logits'][0].argmax(-1)
            aux_prediction = raw['logits'][1].argmax(-1)
            main_probability = independent_probabilities(raw['logits'][0])
            aux_probability = independent_probabilities(raw['logits'][1])
            np.testing.assert_allclose(main_probability, saved['class_probabilities'][0], rtol=0, atol=1e-12)
            for method in methods:
                if method != 'Deep Ensemble':
                    np.testing.assert_array_equal(saved['predictions'][methods.index(method)], main_prediction)
            summary = read(folder / 'summary.json')
            for view, view_name in enumerate(VIEWS):
                reconstructed = []
                for method in range(len(methods)):
                    mask, keys = acceptance(saved['ids'], saved['scores'][method, view])
                    np.testing.assert_array_equal(mask, saved['ranked_accepted'][method, view])
                    reconstructed.append(mask)
                    checked_acceptances += len(mask)
                baseline_mask, method_mask = reconstructed[base], reconstructed[proposed]
                error = main_prediction[view] != saved['targets']
                blocked = error & baseline_mask & ~method_mask
                admitted = error & ~baseline_mask & method_mask
                shared = error & baseline_mask & method_mask
                rejected = error & ~baseline_mask & ~method_mask
                confidence = main_probability[view].max(-1)
                high = error & (confidence >= .99)
                keep = int(method_mask.sum())
                row = dict(zip(row_fields, [domain, group, 100 * group + 42, view_name, len(error), keep,
                    int(blocked.sum()), int(admitted.sum()), int(shared.sum()),
                    int((error & baseline_mask).sum()), int((error & method_mask).sum()),
                    int(blocked.sum() - admitted.sum()), (int(admitted.sum()) - int(blocked.sum())) / keep * 100,
                    int(error.sum()), int(rejected.sum()), int(high.sum()), int((high & method_mask).sum()),
                    int((high & called[view]).sum()), int((high & (aux_prediction[view] == main_prediction[view])).sum()),
                    int(called[view].sum()), int((called[view] & error).sum()),
                    int((blocked & called[view]).sum()), int((admitted & called[view]).sum())]))
                assert row['shared_accepted_errors'] + row['newly_blocked_errors'] == row['baseline_accepted_errors']
                assert row['shared_accepted_errors'] + row['newly_admitted_errors'] == row['method_accepted_errors']
                assert row['total_main_errors'] == row['shared_accepted_errors'] + row['newly_blocked_errors'] + row['newly_admitted_errors'] + row['both_rejected_errors']
                for method, count in [('MSP', row['baseline_accepted_errors']), ('C25-A', row['method_accepted_errors'])]:
                    point = summary['metrics'][method][view_name]
                    assert point['accepted_errors'] == count and point['accepted'] == keep
                    np.testing.assert_allclose(point['risk_at_90'], count / keep, rtol=0, atol=1e-14)
                expected_delta = analysis['domains'][domain]['comparisons']['C25-A minus MSP'][view_name]['per_seed'][group - 1] * 100
                np.testing.assert_allclose(row['risk_difference_pp'], expected_delta, rtol=0, atol=1e-12)
                rows.append(row)
                domain_rows.append(row)

                # Fixed group/view and category-first rule makes examples
                # reproducible; they never enter the inferential comparison.
                if group == 1 and view == 0:
                    sample_masks = {
                        'newly-blocked': blocked & called[view] & (aux_prediction[view] != main_prediction[view]),
                        'newly-admitted': admitted,
                        'still-missed': shared & high & (aux_prediction[view] == main_prediction[view]),
                    }
                    for category, sample_mask in sample_masks.items():
                        available = np.flatnonzero(sample_mask)
                        if not len(available):
                            raise ValueError(f'No example under the documented rule: {domain}/{category}')
                        index = int(available[np.argmin(keys[available])])
                        origin = origins[index]
                        pixels = np.asarray(pixel_array[origin['pixel_row']]).copy()
                        pixel_sha = hashlib.sha256(pixels.tobytes()).hexdigest()
                        if pixel_sha != origin['pixel_sha256']:
                            raise ValueError('Case original pixels differ from the source inclusion record.')
                        filename = f'{domain}-{category}-{int(saved["ids"][index])}.png'
                        destination = image_dir / filename
                        Image.fromarray(pixels).save(destination)
                        np.testing.assert_array_equal(np.asarray(Image.open(destination).convert('RGB')), pixels)
                        true, main, aux = map(int, [saved['targets'][index], main_prediction[view, index], aux_prediction[view, index]])
                        cases.append({
                            'domain': domain, 'category': category, 'group': 1, 'view': 'clean',
                            'primary_seed': 142, 'auxiliary_seed': 143, 'original_id': int(saved['ids'][index]),
                            'near_duplicate_group': int(saved['groups'][index]), 'index_in_evaluation': index,
                            'selection_policy': 'group=1, view=clean, minimum round10-v1 ID SHA256 in category; newly-blocked additionally called and auxiliary disagrees; still-missed additionally MSP>=0.99 and auxiliary agrees',
                            'true_class_index': true, 'main_class_index': main, 'auxiliary_class_index': aux,
                            'true_class_zh': CLASSES_ZH[true], 'true_class_en': CLASSES_EN[true],
                            'main_class_zh': CLASSES_ZH[main], 'main_class_en': CLASSES_EN[main],
                            'auxiliary_class_zh': CLASSES_ZH[aux], 'auxiliary_class_en': CLASSES_EN[aux],
                            'main_msp': float(confidence[index]), 'auxiliary_msp': float(aux_probability[view, index].max()),
                            'aux_support_for_main': float(aux_probability[view, index, main]),
                            'primary_error_probability': float(expit(independent_lr(bundles['R0'], independent_base(raw['logits'][0, view, index:index+1], raw['pooled'][view, index:index+1]))[0])),
                            'method_error_probability': float(saved['error_probabilities'][proposed, view, index]),
                            'baseline_accepts': bool(baseline_mask[index]), 'method_accepts': bool(method_mask[index]),
                            'auxiliary_called': bool(called[view, index]),
                            'image_filename': filename, 'image_sha256': sha(destination), 'pixel_sha256': pixel_sha,
                            'pixel_row': int(origin['pixel_row']),
                            'source_identity': {key: origin[key] for key in ('dataset', 'source_id', 'relative', 'stl_test_id') if key in origin},
                            'records_sha256': saved_manifest['records.npz'], 'scores_sha256': saved_manifest['scores.npz'],
                            'display_policy': 'unaltered full RGB32 input, no crop, no generated pixels',
                        })
            del raw, saved
        numeric = row_fields[6:]
        means = {field: float(np.mean([row[field] for row in domain_rows])) for field in numeric}
        per_view = {v: {field: float(np.mean([row[field] for row in domain_rows if row['view'] == v])) for field in numeric} for v in VIEWS}
        np.testing.assert_allclose(means['risk_difference_pp'], analysis['domains'][domain]['comparisons']['C25-A minus MSP']['M']['mean'] * 100, rtol=0, atol=1e-12)
        domains[domain] = {
            'samples_per_seed_view': domain_rows[0]['samples'], 'accepted_per_seed_view': domain_rows[0]['accepted'],
            'averaging': 'equal mean across five complete pipeline seeds and the two paired views; counts are mean prediction events, not unique original images',
            'five_seeds_two_views_mean': means, 'five_seeds_mean_by_view': per_view,
            'relative_reduction_of_baseline_accepted_errors_percent': means['net_fewer_errors'] / means['baseline_accepted_errors'] * 100,
            'shared_fraction_of_baseline_accepted_errors_percent': means['shared_accepted_errors'] / means['baseline_accepted_errors'] * 100,
            'per_seed_M_difference_pp': [float(np.mean([r['risk_difference_pp'] for r in domain_rows if r['group'] == g])) for g in range(1, 6)],
            'high_confidence_totals_across_seed_views': {field: int(sum(row[field] for row in domain_rows)) for field in numeric if field.startswith('high_confidence')},
        }
        print(domain, json.dumps(means, ensure_ascii=False), flush=True)
    with (output / 'error-accounting.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(rows)
    write(output / 'error-analysis.json', {
        'schema': 'presentation-current-acceptance-error-analysis-v1', 'status': 'passed',
        'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'method_name': METHOD_NAME, 'scientific_result_version': 'round14', 'domains': domains,
        'counting_scope': '20 domain/seed/view slices; no repeated original is treated as a new independent image',
        'case_policy': cases[0]['selection_policy'], 'cases': cases,
        'independent_reconstruction': {'scores_checked': checked_scores, 'acceptance_booleans_checked': checked_acceptances,
            'maximum_score_delta': maximum_score_delta, 'sealed_execution_files_checked': len(sealed),
            'labels_from_raw_main_logits': True, 'ID_hash_order_reconstructed': True, 'summary_integer_counts_reconciled': True},
        'source_sha256': source_bindings, 'sealed_execution_source_sha256': sealed,
        'new_training': False, 'new_inference': False, 'new_timing': False, 'new_bootstrap': False,
        'descriptive_analysis_only': True,
    })
    print(json.dumps({'status': 'passed', 'slices': len(rows), 'cases': len(cases), 'output': relative(output)}), flush=True)


if __name__ == '__main__':
    main()
