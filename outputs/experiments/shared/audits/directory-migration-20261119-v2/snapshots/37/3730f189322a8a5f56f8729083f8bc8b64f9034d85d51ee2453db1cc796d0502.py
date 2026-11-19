"""Audit original-level CV, frozen scores, exact features and auxiliary inference."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax, xlogy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.audit_geometry_round1 import independent_metrics, replay_counts
from scripts.audit_reliability_round3 import check_new_features
from scripts.run_reliability_round3 import augmented_pixels, hashes, read_arrays, setup_model, verify_hashes
from scripts.run_reliability_round4 import comparisons_for, method_scores, verified_development
from src.auxiliary_classifier import build_auxiliary
from src.evaluate_baselines import file_sha256
from src.experiment_utils import Trajectory, finalize, verify_run
from src.reliability_model import FIT_SETTINGS
from src.round4_reliability import C_COLUMNS, SEED, cv_gate, evaluate_scores


def verify_cv(clean, augmented, directory, auxiliary=False):
    prefix = 'auxiliary-' if auxiliary else ''
    oof = read_arrays(directory/(prefix+'oof.npz'))
    selections = json.loads((directory/(prefix+'nested-selection.json')).read_text())
    columns = C_COLUMNS+[8, 9, 10] if auxiliary else C_COLUMNS
    lookup = {int(idx): row for row, idx in enumerate(clean['original_image_id'])}
    covered = []
    for item in selections:
        train = np.array([lookup[idx] for idx in item['train_ids']])
        held = np.array([lookup[idx] for idx in item['held_ids']])
        assert not set(item['train_ids'])&set(item['held_ids'])
        assert set(item['train_ids'])|set(item['held_ids']) == set(lookup)
        covered.extend(held.tolist())
        np.testing.assert_array_equal(oof['folds'][held], np.full(len(held), item['fold']))
        search = item['search']
        inner_held = []
        for inner in search['folds']:
            assert not set(inner['train_ids'])&set(inner['held_ids'])
            assert set(inner['train_ids'])|set(inner['held_ids']) == set(item['train_ids'])
            inner_held.extend(inner['held_ids'])
        assert sorted(inner_held) == sorted(item['train_ids'])
        candidates = search['candidates']
        for candidate in candidates:
            mean = np.array(candidate['fold_domain_metrics']).mean(axis=0)
            np.testing.assert_array_equal(mean, [candidate['mean_risk90'], candidate['mean_aurc'], candidate['mean_auroc']])
        best = min(range(len(candidates)), key=lambda i: (candidates[i]['mean_risk90'], candidates[i]['mean_aurc'],
            -candidates[i]['mean_auroc'], candidates[i]['parameters']['max_depth'], candidates[i]['parameters']['max_iter'],
            -candidates[i]['parameters']['min_samples_leaf']))
        assert best == search['selected_index']
        parameters = candidates[best]['parameters']
        scaler = StandardScaler().fit(clean['features'][train])
        for method, estimator in [('LR', LogisticRegression(**FIT_SETTINGS)),
            ('HGB', HistGradientBoostingClassifier(learning_rate=.05, l2_regularization=1, early_stopping=False,
                                                  random_state=SEED, **parameters))]:
            estimator.fit(scaler.transform(clean['features'][train])[:, columns], clean['correct'][train])
            for domain, records in [('clean', clean), ('augmented', augmented)]:
                score = 1-estimator.predict_proba(scaler.transform(records['features'][held])[:, columns])[:, 1]
                np.testing.assert_array_equal(score, oof[domain+'_'+method][held])
    np.testing.assert_array_equal(np.sort(covered), np.arange(len(clean['correct'])))
    stored_bootstrap = read_arrays(directory/(prefix+'cv-bootstrap.npz'))
    counts = replay_counts(clean['targets']+10*oof['folds'], len(stored_bootstrap['counts']), SEED)
    np.testing.assert_array_equal(counts, stored_bootstrap['counts'])
    predictions = {d: {m: oof[d+'_'+m] for m in ('LR', 'HGB')} for d in ('clean', 'augmented')}
    gate, repeated_counts, draws = cv_gate(clean, augmented, predictions, oof['folds'], len(counts))
    np.testing.assert_array_equal(repeated_counts, counts)
    np.testing.assert_array_equal(draws, stored_bootstrap['draws'])
    expected_gate = (json.loads((directory/'auxiliary-cv.json').read_text()) if auxiliary else
                     json.loads((directory/'summary.json').read_text())['gate'])
    # JSON turns tuples into lists.
    assert json.loads(json.dumps(gate)) == expected_gate
    methods = gate['methods']
    for d, (domain, records) in enumerate([('clean', clean), ('augmented', augmented)]):
        scores = {**predictions[domain], 'Margin': -records['features'][:, 2],
                  'MSP': 1-records['features'][:, 0], 'Prototype-only': -records['features'][:, 3]}
        for i in range(20):
            independent = np.zeros((len(methods), 3))
            for fold in range(5):
                rows = np.flatnonzero(oof['folds'] == fold)
                expanded = np.repeat(rows, counts[i, rows])
                for j, method in enumerate(methods):
                    independent[j] += independent_metrics(records['correct'][expanded], scores[method][expanded])[0]/5
            np.testing.assert_allclose(independent, draws[i, d], atol=1e-12, rtol=0)
    return {'outer_folds_refitted': 5, 'inner_partition_checks': 15, 'oof_scores_identical': True,
            'bootstrap_replayed': len(counts), 'independent_expanded_replicates': 20}


def verify_auxiliary_features(records):
    p, q = softmax(records['logits'].astype(float), axis=1), softmax(records['auxiliary_logits'].astype(float), axis=1)
    predicted = p.argmax(axis=1)
    midpoint = (p+q)/2
    js = -xlogy(midpoint, midpoint).sum(axis=1)+.5*(xlogy(p, p).sum(axis=1)+xlogy(q, q).sum(axis=1))
    features = np.column_stack([q[np.arange(len(p)), predicted], predicted != q.argmax(axis=1), js])
    np.testing.assert_allclose(features, records['features'][:, 8:], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(predicted, records['predicted_labels'])
    np.testing.assert_array_equal(records['correct'], predicted == records['targets'])


def verify_evaluation(run, name, result, bundle, thresholds, counts):
    folder = run/name
    records = read_arrays(folder/'records.npz')
    np.testing.assert_array_equal(replay_counts(records['targets'], len(counts), SEED), counts)
    scores, probabilities = method_scores(bundle, records['features'])
    metrics, comparisons, draws = evaluate_scores(records, scores, probabilities, thresholds, counts, comparisons_for(bundle))
    assert metrics == result['metrics'] == json.loads((folder/'metrics.json').read_text())
    assert comparisons == result['comparisons'] == json.loads((folder/'comparisons.json').read_text())
    np.testing.assert_array_equal(draws, read_arrays(folder/'bootstrap.npz')['draws'])
    np.testing.assert_array_equal(np.column_stack(list(scores.values())), read_arrays(folder/'scores.npz')['scores'])
    curves = np.genfromtxt(folder/'risk-coverage.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    with (folder/'predictions.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for j, (method, score) in enumerate(scores.items()):
        point, curve = independent_metrics(records['correct'], score)
        np.testing.assert_allclose(point, [metrics[method][key] for key in ('error_auroc', 'aurc', 'risk_at_90pct_coverage')], atol=1e-12, rtol=0)
        np.testing.assert_allclose(curves[curves['method'] == method]['risk'], curve, atol=1e-14, rtol=0)
        accepted = score <= thresholds[method]
        assert metrics[method]['frozen_accepted_errors'] == int((1-records['correct'][accepted]).sum())
        assert metrics[method]['frozen_coverage'] == accepted.mean()
        np.testing.assert_array_equal([float(row[method]) for row in rows], score)
        np.testing.assert_array_equal([row[method+'_accepted'] == 'True' for row in rows], accepted)
        for i in range(20):
            indices = np.repeat(np.arange(len(score)), counts[i])
            explicit = independent_metrics(records['correct'][indices], score[indices])[0]
            accept = accepted[indices]
            risk = (1-records['correct'][indices][accept]).mean() if accept.any() else np.nan
            np.testing.assert_allclose(draws[i, j], np.r_[explicit, accept.mean(), risk], atol=1e-12, rtol=0, equal_nan=True)
    return records, {'samples': len(records['correct']), 'methods': len(scores), 'bootstrap_replayed': len(counts),
                     'independent_expanded_replicates_per_method': 20}


def audit(args, output, trajectory):
    run = args.run.resolve()
    summary = verify_run(run)
    config = json.loads((run/'config.json').read_text())
    if config['kind'] not in ('round4-development-v1', 'round4-external-v1'):
        raise ValueError('Audit a completed finish or external run; nonlinear CV is checked through finish.')
    external = config['kind'] == 'round4-external-v1'
    development = Path(config['development_run']) if external else run
    verify_run(development)
    dev_config = json.loads((development/'config.json').read_text())
    for cfg in (config, dev_config):
        for group in ('source_sha256', 'input_sha256'):
            verify_hashes(cfg[group])
    prior, original_queries, _ = verified_development(Path(dev_config['round3']))
    nonlinear = Path(dev_config['nonlinear_run'])
    nl_summary = verify_run(nonlinear)
    nl_config = json.loads((nonlinear/'config.json').read_text())
    verify_hashes(nl_config['input_sha256'])
    verify_hashes(nl_config['source_sha256'])
    protocol = json.loads((development/'frozen-protocol.json').read_text())
    assert file_sha256(development/'frozen-protocol.json') == summary['protocol_sha256']
    assert file_sha256(development/'models.joblib') == protocol['model_sha256']
    thresholds = protocol['thresholds']
    bundle = joblib.load(development/'models.joblib')
    clean = read_arrays(development/'validation_clean/records.npz')
    for method, score in method_scores(bundle, clean['features'])[0].items():
        assert thresholds[method] == np.sort(score)[int(np.ceil(.9*len(score)))-1]
    checks = {}
    if not external:
        checks['nonlinear_cv'] = verify_cv(original_queries['reliability_train'], original_queries['reliability_augmented'], nonlinear)
    model, state, bank = setup_model(prior, args.device)
    auxiliary = None
    if dev_config['auxiliary_run']:
        aux_run = Path(dev_config['auxiliary_run'])
        aux_summary = verify_run(aux_run)
        aux_config = json.loads((aux_run/'config.json').read_text())
        for group in ('source_sha256', 'input_sha256'):
            verify_hashes(aux_config[group])
        aux_checkpoint = torch.load(aux_run/'last.pt', map_location='cpu', weights_only=True)
        auxiliary = build_auxiliary().to(args.device).eval().requires_grad_(False)
        auxiliary.load_state_dict(aux_checkpoint['model_state_dict'])
        assert aux_checkpoint['epoch'] == aux_summary['epochs'] == 120
        assert nl_summary['gate']['auxiliary_required']
        if not external:
            rm_clean, rm_aug = read_arrays(development/'reliability-train.npz'), read_arrays(development/'reliability-augmented.npz')
            for records in (rm_clean, rm_aug):
                verify_auxiliary_features(records)
                assert not np.intersect1d(records['original_image_id'], np.load(aux_run/'training-original-ids.npy')).size
            checks['auxiliary_cv'] = verify_cv(rm_clean, rm_aug, development, auxiliary=True)
    counts_data = read_arrays(run/'bootstrap-counts.npz')
    if external:
        data_dir = Path(prior['data_dir'])
        raw_path = data_dir/'cifar10.2/cifar102_test.npz'
        raw = raw_path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == '7a3829681be56af70ea80ec99cf3822e2f5edff3'
        with np.load(raw_path, allow_pickle=False) as saved:
            external_images, external_targets = saved['images'], saved['labels']
        prior_hashes = set()
        for train in (True, False):
            dataset = CIFAR10(data_dir, train=train, download=False)
            prior_hashes.update(hashlib.sha256(image.tobytes()).hexdigest() for image in dataset.data)
        old_path = data_dir/'cifar10.1-v6/cifar10.1_v6_data.npy'
        assert file_sha256(old_path) == '2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6'
        prior_hashes.update(hashlib.sha256(image.tobytes()).hexdigest() for image in np.load(old_path, allow_pickle=False))
        seen, kept, removed = set(), [], []
        for row, image in enumerate(external_images):
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in prior_hashes or digest in seen:
                removed.append({'row': row, 'reason': 'prior_dataset' if digest in prior_hashes else 'internal_duplicate', 'pixel_sha256': digest})
            else:
                kept.append(row)
            seen.add(digest)
        source = json.loads((run/'external-source.json').read_text())
        assert source == summary['external_source']
        assert source['kept_source_rows'] == kept and source['removed'] == removed
        assert source['novel_samples'] == len(kept)
        assert source['class_counts'] == np.bincount(external_targets[kept], minlength=10).tolist()
        np.testing.assert_array_equal(counts_data['original_image_id'], 200000+np.array(kept))
        checks['external_inclusion'] = {'complete_novel_id_sequence_verified': True, 'kept': len(kept), 'removed': len(removed)}
    for name, result in summary['results'].items():
        records, checks[name] = verify_evaluation(run, name, result, bundle, thresholds, counts_data['counts'])
        np.testing.assert_array_equal(records['original_image_id'], counts_data['original_image_id'])
        if external:
            with np.load(Path(prior['data_dir'])/'cifar10.2/cifar102_test.npz', allow_pickle=False) as saved:
                indices = records['original_image_id']-200000
                images = saved['images'][indices]
                np.testing.assert_array_equal(records['targets'], saved['labels'][indices])
            pixels = (torch.from_numpy(images[:128].transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean') else
                      augmented_pixels(images[:128], records['original_image_id'][:128], SEED))
            checks[name].update(check_new_features({**records, 'features': records['features'][:, :8]}, bank, model, pixels, args.device))
        else:
            dataset = CIFAR10(prior['data_dir'], train=True, download=False)
            ids = records['original_image_id'][:128]
            pixels = (torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean') else
                      augmented_pixels(dataset.data[ids], ids, 20261115))
            np.testing.assert_array_equal(records['features'][:, :8], original_queries[name]['features'])
            np.testing.assert_array_equal(records['logits'], original_queries[name]['logits'])
        if auxiliary is not None:
            verify_auxiliary_features(records)
            with torch.inference_mode():
                logits = auxiliary((pixels*2-1).to(args.device)).cpu().numpy()
            np.testing.assert_array_equal(logits, records['auxiliary_logits'][:128])
            checks[name]['auxiliary_reinference_images'] = 128
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value.cpu().numpy(), state['model_state_dict'][name].numpy())
    if auxiliary is not None:
        for name, value in auxiliary.state_dict().items():
            np.testing.assert_array_equal(value.cpu().numpy(), aux_checkpoint['model_state_dict'][name].numpy())
    finalize(output, {'run': str(run), 'run_manifest_sha256': summary['manifest_sha256'], 'checks': checks,
                      'frozen_thresholds_verified': True, 'classifier_states_unchanged': True,
                      'audit_sources_sha256': hashes([Path(__file__), Path(__file__).with_name('audit_geometry_round1.py'),
                         Path(__file__).with_name('audit_reliability_round2.py'),
                         Path(__file__).with_name('audit_reliability_round3.py')])}, trajectory)
    print(json.dumps({'audit_passed': str(output), 'checks': checks}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = Path('outputs')/f'reliability-round4-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', run=str(args.run))
    with threadpool_limits(limits=4):
        audit(args, output, trajectory)


if __name__ == '__main__':
    main()
