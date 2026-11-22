"""Fit, seal all five pipelines, then evaluate every predeclared condition."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CORRUPTIONS, SEVERITIES, corruption_slice, validate_labels, verify_corruption_files
from src.round14_data import array_digest, read_json
from src.round14_pipeline import (ROOT, collect_records, frozen_runtime, load_members, paired_images, save_records,
                                  source_rows, verify_member_states, check_source_files, collect_conditional)
from src.round14_reliability import (METHODS, MEMBER_ROLES, PipelineRuntime, calibration, fit_bundles, score_records,
                                     LR_METHODS)
from src.round14_statistics import point_metrics
from src.cross_layer_reliability import cutoff_at_90
from src.round14_execution import (archive_incomplete, execution_sources, finish_stage, gpu_settings,
                                   inference_precision, start_stage, verify_completed, verify_sources)


def snapshot(output):
    return execution_sources()


def extractor(members):
    runtime = object.__new__(PipelineRuntime)
    runtime.members = members
    runtime.device = torch.device('cuda')
    return runtime


def fit(sources, training, output):
    training_summary = verify_run(training)
    verify_run(sources)
    split_sha = digest(sources / 'split-manifest.json')
    if (training_summary['complete_members'] != 15 or training_summary['split_sha256'] != split_sha
            or training_summary['sources_summary_sha256'] != digest(sources / 'summary.json')):
        raise ValueError('All fifteen backbones must complete before reliability fitting.')
    sources_sha = snapshot(output)
    config = {'kind': 'round14-fit-execution-v1', 'source_sha256': sources_sha,
              'inference_precision': inference_precision(),
              'training_manifest_sha256': digest(training / 'manifest.json'),
              'training_summary_sha256': digest(training / 'summary.json'),
              'sources_manifest_sha256': digest(sources / 'manifest.json'), 'split_sha256': split_sha}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    trajectory = start_stage(output, config)
    trajectory.add('fit_started', training_summary_sha256=digest(training / 'summary.json'))
    fit_pixels, fit_ids, fit_targets, fit_groups = source_rows(sources, 'fit')
    dev_pixels, dev_ids, dev_targets, dev_groups = source_rows(sources, 'cinic-train')
    fit_images, dev_images = paired_images(fit_pixels, fit_ids), paired_images(dev_pixels, dev_ids)
    results = []
    for group in range(1, 6):
        destination = output / f'group-{group}'
        if (destination / 'summary.json').exists():
            summary = verify_completed(destination)
            if (summary['group'] != group or summary['split_sha256'] != split_sha
                    or summary['source_sha256'] != sources_sha):
                raise ValueError('Completed fitted group differs from recovery inputs.')
            results.append(summary)
            continue
        if destination.exists():
            receipt = archive_incomplete(destination, '同配置恢复未完成的拟合组；已完成组保留')
            trajectory.add('incomplete_group_archived', **receipt)
        destination.mkdir(exist_ok=False)
        inner = Trajectory(destination)
        members, summaries, states = load_members(training, group)
        seeds = [100 * group + 42 + j for j in range(3)]
        checkpoint_bindings = {role: row['checkpoint_sha256'] for role, row in summaries.items()}
        if any(row['split_sha256'] != split_sha for row in summaries.values()):
            raise ValueError('A training member uses a different grouped split.')
        provenance = {'group': group, 'seeds': seeds, 'split_sha256': split_sha,
                      'checkpoint_sha256': checkpoint_bindings, 'source_manifest_sha256': digest(sources / 'manifest.json')}
        raw_runtime = extractor(members)
        records = collect_records(raw_runtime, fit_images, fit_ids, fit_targets, fit_groups,
                                  {**provenance, 'domain': 'fit'}, lambda view, n: inner.add('fit_inference', view=view, n=n))
        save_records(destination / 'fit-records.npz', records)
        bundles = fit_bundles(records, seeds, split_sha)
        for name, bundle in bundles.items():
            joblib.dump(bundle, destination / f'{name}.joblib')
            model, scaler = bundle['model'], bundle['scaler']
            write_json(destination / f'{name}-parameters.json', {
                **{k: v for k, v in bundle.items() if k not in ('train_ids', 'model', 'scaler')},
                'train_ids': bundle['train_ids'].tolist(), 'coef': model.coef_.tolist(),
                'intercept': model.intercept_.tolist(), 'classes': model.classes_.tolist(),
                'iterations': model.n_iter_.tolist(), 'scaler_mean': scaler.mean_.tolist(),
                'scaler_var': scaler.var_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                'scaler_samples': float(scaler.n_samples_seen_)})
        bundles = {name: joblib.load(destination / f'{name}.joblib') for name in LR_METHODS}
        inner.add('all_LRs_fitted', fit_originals=len(fit_ids), weights='.5 per paired view; clean only RM uses 1')
        dev = collect_records(raw_runtime, dev_images, dev_ids, dev_targets, dev_groups,
                              {**provenance, 'domain': 'cinic-train'},
                              lambda view, n: inner.add('calibration_inference', view=view, n=n))
        threshold, cutoffs, scored = calibration(dev, bundles)
        deployed = PipelineRuntime(members, bundles, threshold, cutoffs)
        dev = collect_conditional(deployed, dev_images, dev)
        scored = score_records(dev, bundles, threshold)
        cutoffs = {method: cutoff_at_90(scored['scores'][i, 0]) for i, method in enumerate(METHODS)}
        deployed.cutoffs = cutoffs
        save_records(destination / 'calibration-records.npz', dev)
        if any(scored['called'][v].mean() > .25 for v in range(2)):
            raise ValueError('C25 threshold does not cap each development view at the declared budget.')
        write_json(destination / 'calibration.json', {'group': group, 'seeds': seeds, 'call_threshold': threshold,
            'cutoffs': cutoffs, 'call_comparison': 'strictly greater than frozen R0 threshold',
            'call_order_statistic': 'max(two views ceil(.75*N)-th ascending R0 error logits)',
            'acceptance_source': 'CINIC train clean only ceil(.90*N)-th ascending method score',
            'development_samples': len(dev_ids), 'fit_samples': len(fit_ids),
            'development_ids_sha256': array_digest(dev_ids), 'fit_ids_sha256': array_digest(fit_ids),
            'development_call_fraction': scored['called'].mean(1).tolist(), 'checkpoint_sha256': checkpoint_bindings})
        # Reload bundles and replay actual auxiliary forwarding before sealing.
        replay = []
        for view in range(2):
            indices = np.unique(np.r_[np.flatnonzero(scored['called'][view])[:4],
                                      np.flatnonzero(~scored['called'][view])[:4]])
            for suffix in ('A', 'B'):
                method = f'C25-{suffix}'
                answer = deployed.infer(torch.from_numpy(dev_images[view, indices]), method)
                expected = scored['scores'][METHODS.index(method), view, indices]
                np.testing.assert_allclose(answer['final_score'], expected, rtol=2e-5, atol=2e-4)
                np.testing.assert_array_equal(answer['called'], scored['called'][view, indices])
                np.testing.assert_array_equal(answer['prediction'], dev['logits'][0, view, indices].argmax(1))
                replay.append({'method': method, 'view': view, 'ids': dev_ids[indices].tolist(),
                               'calls': int(answer['called'].sum()), 'max_score_delta': float(np.max(np.abs(answer['final_score'] - expected)))})
        verify_member_states(deployed, states)
        summary = {'kind': 'round14-fitted-calibrated-group-v1', 'group': group, 'seeds': seeds,
                   'fit_samples': len(fit_ids), 'development_samples': len(dev_ids), 'split_sha256': split_sha,
                   'call_threshold': threshold, 'call_fractions': scored['called'].mean(1).tolist(),
                   'actual_conditional_forward_replay': replay, 'model_states_unchanged': True,
                   'checkpoints_sha256': checkpoint_bindings, 'source_sha256': sources_sha,
                   'final_domain_scores_seen': False}
        finalize(destination, summary, inner)
        results.append(summary)
        trajectory.add('group_fitted_and_calibrated', group=group)
        print({'event': 'group_fitted_and_calibrated', 'group': group, 'call_fraction': summary['call_fractions']}, flush=True)
        del members, raw_runtime, deployed
        torch.cuda.empty_cache()
    seal = {'kind': 'round14-all-five-pre-scoring-seal-v1', 'groups': results, 'members': 15,
            'fit_originals': len(fit_ids), 'development_originals': len(dev_ids),
            'training_manifest_sha256': digest(training / 'manifest.json'),
            'training_summary_sha256': digest(training / 'summary.json'),
            'training_member_summaries': {p.relative_to(training).as_posix(): digest(p)
                                          for p in training.glob('group-*/*/summary.json')},
            'sources_manifest_sha256': digest(sources / 'manifest.json'), 'split_sha256': split_sha,
            'group_manifests': {f'group-{g}': digest(output / f'group-{g}/manifest.json') for g in range(1, 6)},
            'source_sha256': sources_sha, 'final_domain_scores_seen': False,
            'primary': 'C25-A minus MSP', 'replication': 'C25-B retained without selection'}
    finish_stage(output, seal, trajectory)
    return seal


def evaluate(sources, training, fitting, output):
    seal = verify_completed(fitting)
    if seal['kind'] != 'round14-all-five-pre-scoring-seal-v1' or seal['members'] != 15:
        raise ValueError('All five models/scalers/cutoffs must be sealed before final scoring.')
    if digest(sources / 'manifest.json') != seal['sources_manifest_sha256']:
        raise ValueError('Data inclusion manifest changed after all-five sealing.')
    if digest(training / 'manifest.json') != seal['training_manifest_sha256']:
        raise ValueError('Training members changed after all-five sealing.')
    bindings = snapshot(output)
    if bindings != seal['source_sha256']:
        raise ValueError('Evaluation source differs from the pre-scoring seal.')
    verify_sources(bindings)
    pre_sliced, c_source, c_bindings = verify_corruption_files(ROOT / 'data/cifar10-c')
    _, _, clean_targets, _ = source_rows(sources, 'cifar-clean')
    validate_labels(np.load(ROOT / 'data/cifar10-c/labels.npy', allow_pickle=False), clean_targets)
    domains = ('cifar-clean', *[f'{kind}-{level}' for kind in CORRUPTIONS for level in SEVERITIES], 'cinic-valid', 'stl')
    config = {'kind': 'round14-evaluation-execution-v1', 'source_sha256': bindings,
              'inference_precision': inference_precision(),
              'pre_scoring_seal_sha256': digest(fitting / 'summary.json'),
              'training_manifest_sha256': seal['training_manifest_sha256'],
              'sources_manifest_sha256': seal['sources_manifest_sha256'],
              'corruption_files_sha256': c_bindings, 'domains': list(domains)}
    if (output / 'summary.json').exists():
        return verify_completed(output, config)
    trajectory = start_stage(output, config)
    trajectory.add('unified_scoring_started', all_five_seal_sha256=config['pre_scoring_seal_sha256'])
    completed = {}
    for domain in domains:
        destination = output / domain
        existing = [destination / f'group-{g}' for g in range(1, 6)]
        if all((folder / 'summary.json').exists() for folder in existing):
            rows = [verify_completed(folder) for folder in existing]
            if any(row['domain'] != domain or row['group'] != g
                   or row['pre_scoring_seal_sha256'] != config['pre_scoring_seal_sha256']
                   for g, row in enumerate(rows, 1)):
                raise ValueError('Completed evaluation condition differs from the seal.')
            completed[domain] = rows
            continue
        if domain in ('cifar-clean', 'cinic-valid', 'stl'):
            pixels, ids, targets, groups = source_rows(sources, domain)
            images = paired_images(pixels, ids)
        else:
            kind, level = domain.rsplit('-', 1)
            filename = f'{domain}.npy' if pre_sliced else f'{kind}.npy'
            pixels = corruption_slice(np.load(ROOT / 'data/cifar10-c' / filename, mmap_mode='r', allow_pickle=False), int(level), pre_sliced)
            _, ids, targets, groups = source_rows(sources, 'cifar-clean')
            # Official corruption conditions have one view; duplicate for shared
            # export shape, and explicitly report only the first official view.
            clean = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32) / 255
            images = np.stack((clean, clean))
        destination.mkdir(exist_ok=True)
        domain_rows = []
        for group in range(1, 6):
            folder = destination / f'group-{group}'
            if (folder / 'summary.json').exists():
                row = verify_completed(folder)
                if (row['domain'] != domain or row['group'] != group
                        or row['pre_scoring_seal_sha256'] != config['pre_scoring_seal_sha256']):
                    raise ValueError('Completed evaluation group differs from the seal.')
                domain_rows.append(row)
                continue
            if folder.exists():
                receipt = archive_incomplete(folder, '同配置恢复未完成的评分条件；已完成条件保留')
                trajectory.add('incomplete_condition_archived', **receipt)
            folder.mkdir()
            inner = Trajectory(folder)
            runtime, summaries, states = frozen_runtime(training, fitting, group)
            provenance = {'domain': domain, 'group': group, 'seeds': [100 * group + 42 + i for i in range(3)],
                          'pre_scoring_seal_sha256': digest(fitting / 'summary.json'),
                          'checkpoint_sha256': {role: row['checkpoint_sha256'] for role, row in summaries.items()},
                          'source_manifest_sha256': digest(sources / 'manifest.json'),
                          'official_corruption_single_view': domain not in ('cifar-clean', 'cinic-valid', 'stl')}
            records = collect_records(runtime, images, ids, targets, groups, provenance,
                                       lambda view, n: inner.add('inference', view=view, n=n))
            save_records(folder / 'records.npz', records)
            scored = score_records(records, runtime.bundles, runtime.threshold)
            metrics, classification, curves, accepted = point_metrics(ids, targets, scored, runtime.cutoffs)
            np.savez_compressed(folder / 'scores.npz', **scored, ids=ids, targets=targets, groups=groups,
                                methods=np.array(METHODS), ranked_accepted=accepted,
                                frozen_accepted=scored['scores'] <= np.array([runtime.cutoffs[m] for m in METHODS])[:, None, None])
            np.savez_compressed(folder / 'risk-coverage.npz', coverage=np.arange(1, len(ids) + 1) / len(ids),
                                risk=curves, methods=np.array(METHODS), views=np.array(['clean', 'augmented']))
            verify_member_states(runtime, states)
            summary = {'kind': 'round14-unified-evaluation-group-v1', 'domain': domain, 'group': group,
                       'samples': len(ids), 'metrics': metrics, 'classification': classification,
                       'call_fractions': scored['called'].mean(1).tolist(),
                       'official_corruption_single_view': provenance['official_corruption_single_view'],
                       'model_states_unchanged': True, 'pre_scoring_seal_sha256': provenance['pre_scoring_seal_sha256']}
            finalize(folder, summary, inner)
            domain_rows.append(summary)
            trajectory.add('condition_scored', domain=domain, group=group, samples=len(ids))
            print({'event': 'condition_scored', 'domain': domain, 'group': group, 'samples': len(ids)}, flush=True)
            del runtime
            torch.cuda.empty_cache()
        completed[domain] = domain_rows
    summary = {'kind': 'round14-all-five-unified-evaluation-v1', 'domains': completed, 'complete_groups': 5,
               'methods': list(METHODS), 'pre_scoring_seal_sha256': digest(fitting / 'summary.json'),
               'corruption_source': c_source, 'corruption_files_sha256': c_bindings, 'source_sha256': bindings,
               'all_results_retained': True, 'primary_comparison': 'C25-A minus MSP'}
    finish_stage(output, summary, trajectory)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'evaluate'))
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--fitting', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    gpu_settings()
    if args.stage == 'fit':
        fit(args.sources.resolve(), args.training.resolve(), args.output.resolve())
    else:
        if args.fitting is None:
            parser.error('--fitting is required for unified evaluation.')
        evaluate(args.sources.resolve(), args.training.resolve(), args.fitting.resolve(), args.output.resolve())
