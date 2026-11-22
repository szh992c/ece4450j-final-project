"""Non-reportable real-input smoke on Fit/development only, after training."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_pipeline_round14 import audit_lr, independent_features, independent_scores
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.experiment_utils import Trajectory, finalize
from src.round14_execution import (bounded_round_directory, execution_sources, finish_stage, gpu_settings,
                                   start_audit, start_stage)
from src.round14_pipeline import (collect_conditional, collect_records, load_members, load_records,
                                  paired_images, save_records, source_rows, verify_member_states)
from src.round14_reliability import (LR_METHODS, METHODS, PipelineRuntime, calibration, fit_bundles,
                                     score_records)


def run(sources, training, output, early_preflight=False):
    output = bounded_round_directory(output)
    if early_preflight:
        config = {'kind': 'round14-completed-group-preflight-v1', 'source_sha256': execution_sources(),
                  'source_summary_sha256': digest(sources / 'summary.json'),
                  'completed_group_summary_sha256': {str(seed): digest(training / f'group-1/{role}-{seed}/summary.json')
                                                     for role, seed in [('main', 142), ('aux-A', 143), ('aux-B', 144)]}}
        trajectory = start_stage(output, config)
    else:
        trajectory = start_audit(output, 'round14-real-input-smoke-execution-v1', {'sources': sources, 'training': training})
    members, _, states = load_members(training, 1)
    extractor = object.__new__(PipelineRuntime)
    extractor.members, extractor.device = members, torch.device('cuda')
    pixels, ids, labels, groups = source_rows(sources, 'fit')
    selected = np.concatenate([np.flatnonzero(labels == label)[:16] for label in range(10)])
    fit_images = paired_images(pixels[selected], ids[selected])
    fit = collect_records(extractor, fit_images, ids[selected], labels[selected], groups[selected],
                          {'domain': 'fit-smoke', 'formal_result': False})
    bundles = fit_bundles(fit, [142, 143, 144], digest(sources / 'split-manifest.json'))
    features = independent_features(fit)
    errors = (fit['logits'][0].argmax(-1) != fit['targets']).astype(np.uint8)
    residuals = {}
    for name in LR_METHODS:
        joblib.dump(bundles[name], output / f'{name}.joblib')
        bundles[name] = joblib.load(output / f'{name}.joblib')
        residuals[name] = audit_lr(bundles[name], features[name], errors, fit['ids'])
    pixels, ids, labels, groups = source_rows(sources, 'cinic-train')
    selected = np.concatenate([np.flatnonzero(labels == label)[:16] for label in range(10)])
    images = paired_images(pixels[selected], ids[selected])
    records = collect_records(extractor, images, ids[selected], labels[selected], groups[selected],
                              {'domain': 'cinic-development-smoke', 'formal_result': False})
    threshold, cutoffs, _ = calibration(records, bundles)
    runtime = PipelineRuntime(members, bundles, threshold, cutoffs)
    records = collect_conditional(runtime, images, records)
    save_records(output / 'development-records.npz', records)
    records = load_records(output / 'development-records.npz')
    scored = score_records(records, bundles, threshold)
    independent, independent_errors, calls = independent_scores(records, bundles, threshold, scored['called'])
    np.testing.assert_allclose(scored['scores'], independent, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(scored['errors'], independent_errors)
    np.testing.assert_array_equal(scored['called'], calls)
    replays = []
    for view in range(2):
        chosen = np.unique(np.r_[np.flatnonzero(calls[view])[:3], np.flatnonzero(~calls[view])[:3]])
        for method in METHODS:
            answer = runtime.infer(torch.from_numpy(images[view, chosen]), method)
            expected = scored['scores'][METHODS.index(method), view, chosen]
            np.testing.assert_allclose(answer['final_score'], expected, rtol=2e-5, atol=3e-4)
            np.testing.assert_array_equal(answer['prediction'], scored['predictions'][METHODS.index(method), view, chosen])
            if method.startswith('C25'):
                np.testing.assert_array_equal(answer['called'], calls[view, chosen])
            replays.append({'method': method, 'view': view, 'samples': len(chosen),
                            'max_score_delta': float(np.max(np.abs(answer['final_score'] - expected)))})
    # Check the full preprocessing/cache path against the real deployed path;
    # repeat with 128 and 1 so the cost workers' actual requests are covered.
    batch_checks = []
    all_records = collect_records(runtime, images, records['ids'], records['targets'], records['groups'],
                                  {'domain': 'development-batch-smoke', 'formal_result': False})
    all_scores = score_records(all_records, bundles, threshold)
    for view in range(2):
        chosen = np.unique(np.r_[np.flatnonzero(calls[view])[:2], np.flatnonzero(~calls[view])[:2]])
        for method in METHODS:
            full = runtime.infer(torch.from_numpy(images[view, :128]), method)
            np.testing.assert_allclose(full['final_score'], all_scores['scores'][METHODS.index(method), view, :128],
                                       rtol=2e-5, atol=3e-4)
            np.testing.assert_array_equal(full['prediction'], all_scores['predictions'][METHODS.index(method), view, :128])
            if method.startswith('C25'):
                np.testing.assert_array_equal(full['called'], all_scores['called'][view, :128])
            for index in chosen:
                answer = runtime.infer(torch.from_numpy(images[view, index:index + 1]), method)
                expected = all_scores['scores'][METHODS.index(method), view, index:index + 1]
                np.testing.assert_allclose(answer['final_score'], expected, rtol=2e-5, atol=3e-4)
                np.testing.assert_array_equal(answer['prediction'], all_scores['predictions'][METHODS.index(method), view, index:index + 1])
                if method.startswith('C25'):
                    np.testing.assert_array_equal(answer['called'], all_scores['called'][view, index:index + 1])
                batch_checks.append({'method': method, 'view': view, 'batch': 1,
                                     'id': int(records['ids'][index]), 'max_score_delta': float(abs(answer['final_score'] - expected).max())})
    verify_member_states(runtime, states)
    summary = {'kind': 'round14-real-input-pipeline-smoke-v1', 'pass': True, 'formal_result': False,
               'fit_originals': len(fit['ids']), 'development_originals': len(records['ids']),
               'final_evaluation_data_used': False, 'all_methods_replayed': replays,
               'scaler_gradient_residuals': residuals, 'conditional_routes_recomputed': True,
               'source_summary_sha256': digest(sources / 'summary.json'),
               'training_summary_sha256': None if early_preflight else digest(training / 'summary.json'),
               'early_preflight_on_completed_group_only': early_preflight,
               'batch1_and_128_checks': batch_checks,
               'script_sha256': digest(Path(__file__))}
    finish_stage(output, summary, trajectory)
    print({'smoke': 'passed', 'formal_result': False, 'replays': len(replays)}, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'training', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--early-preflight', action='store_true')
    args = parser.parse_args()
    gpu_settings()
    with threadpool_limits(limits=4):
        run(args.sources.resolve(), args.training.resolve(), args.output.resolve(), args.early_preflight)
