"""Run nonlinear development, optionally finish with auxiliary signals, then new data."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import urllib.request

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torchvision.datasets import CIFAR10

from scripts.run_reliability_round3 import (
    augmented_pixels, assert_classifier_unchanged, hashes, read_arrays, setup_model, verify_hashes,
)
from src.baselines import risk_coverage_curve
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.geometry_reliability import retention_at_coverage
from src.round2_reliability import predict_models as predict_round2
from src.round3_reliability import collect_features, freeze_cutoffs, stratified_counts
from src.round4_reliability import (
    C_COLUMNS, GRID, SEED, auxiliary_signals, cv_gate, evaluate_scores, fit_fusion,
    nested_cv, predict_fusion, select_tree,
)


ROOT = Path(__file__).resolve().parent.parent
ROUND3 = ROOT/'outputs/reliability-round3-development-20261115-144608-113741'
COMMIT102 = '521467a52ad494b78ff9c70051099c0d9ba74d40'
BLOB102 = '7a3829681be56af70ea80ec99cf3822e2f5edff3'
NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


def verified_development(round3):
    verify_run(round3)
    config = json.loads((round3/'config.json').read_text())
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(config[group])
    for key in ('round1', 'round2', 'augmented_run'):
        verify_run(Path(config[key]))
    round2 = Path(config['round2'])
    config2 = json.loads((round2/'config.json').read_text())
    queries = {name: read_arrays(round2/name/'features.npz')
               for name in ('reliability_train', 'validation_clean', 'validation_augmented')}
    for name, path in config2['query_caches'].items():
        queries[name]['logits'] = read_arrays(Path(path))['logits']
    queries['reliability_augmented'] = read_arrays(round3/'train-augmented.npz')
    return config, queries, joblib.load(round2/'models.joblib')


def new_config(stage, round3, prior, args):
    sources = [Path(__file__), ROOT/'requirements.txt', *sorted((ROOT/'src').glob('*.py')),
               ROOT/'scripts/run_reliability_round3.py']
    return {'kind': 'round4-'+stage+'-v1', 'created_at': datetime.now().astimezone().isoformat(),
            'round3': str(round3.resolve()), 'bootstrap_repeats': args.bootstrap, 'seed': SEED,
            'source_sha256': hashes(sources), 'input_sha256': {
                **prior['input_sha256'], **hashes([round3/'manifest.json', round3/'summary.json',
                                                 Path(prior['data_dir'])/'cifar10.1-v6/cifar10.1_v6_data.npy',
                                                 ROOT/'docs/reliability-round4-plan.md'])},
            'device': args.device, 'prior_config': prior}


def diagnostic(queries, prior, output):
    clean = queries['reliability_train']
    high_correct = (clean['correct'] == 1)&(clean['features'][:, 0] >= .99)
    cutoffs = {'prototype_low': float(np.quantile(clean['features'][high_correct, 3], .05)),
               'drop_high': float(np.quantile(clean['features'][high_correct, 6], .95)),
               'js_high': float(np.quantile(clean['features'][high_correct, 7], .95))}
    report, rows = {}, []
    for name, records in queries.items():
        x, y = records['features'], records['correct']
        c = 1-predict_round2(prior, x)['C']
        margin = -x[:, 2]
        c_keep, margin_keep = retention_at_coverage(c), retention_at_coverage(margin)
        high = x[:, 0] >= .99
        errors = y == 0
        abnormal = np.column_stack([x[:, 3] <= cutoffs['prototype_low'], x[:, 6] >= cutoffs['drop_high'],
                                    x[:, 7] >= cutoffs['js_high']])
        single_auc = {}
        for feature, score in {'MSP': 1-x[:, 0], 'Entropy': x[:, 1],
                               'prototype': -x[:, 3], 'probability_drop': x[:, 6], 'mean_js': x[:, 7],
                               'Margin': margin, 'C-LR': c}.items():
            single_auc[feature] = float(roc_auc_score(errors[high], score[high])) if len(np.unique(y[high])) == 2 else None
        report[name] = {'samples': len(y), 'high_confidence_errors': int((high&errors).sum()),
            'high_errors_with_any_anomaly': int((high&errors&abnormal.any(axis=1)).sum()),
            'high_correct_with_any_anomaly': int((high&~errors&abnormal.any(axis=1)).sum()),
            'high_correct': int((high&~errors).sum()), 'conditional_auroc': single_auc,
            'margin_reject_C_accept_errors_expected': float(((1-margin_keep)*c_keep)@errors),
            'C_reject_margin_accept_errors_expected': float(((1-c_keep)*margin_keep)@errors),
            'C_accepted_errors90': float(c_keep@errors), 'Margin_accepted_errors90': float(margin_keep@errors)}
        for i, idx in enumerate(records['original_image_id']):
            if high[i] and errors[i] or errors[i] and c_keep[i] != margin_keep[i]:
                rows.append({'domain': name, 'original_image_id': int(idx), 'target': int(records['targets'][i]),
                    'prediction': int(records['predicted_labels'][i]), 'high_confidence': bool(high[i]),
                    'C_error_score': float(c[i]), 'C_acceptance90': float(c_keep[i]), 'Margin_acceptance90': float(margin_keep[i]),
                    'prototype_low': bool(abnormal[i, 0]), 'drop_high': bool(abnormal[i, 1]), 'js_high': bool(abnormal[i, 2]),
                    **{key: float(x[i, col]) for key, col in [('msp', 0), ('entropy', 1), ('margin', 2), ('prototype', 3), ('drop', 6), ('js', 7)]}})
    write_json(output/'diagnostic.json', {'cutoffs_from_clean_training_high_confidence_correct': cutoffs,
                                        'domains': report, 'training_scores_in_sample': True})
    write_csv(output/'diagnostic-errors.csv', rows)
    return report


def nonlinear(args, output, trajectory):
    prior_config, queries, prior_bundle = verified_development(args.round3)
    config = new_config('nonlinear', args.round3, prior_config, args)
    config['grid'] = GRID
    write_json(output/'config.json', config)
    diagnosis = diagnostic(queries, prior_bundle, output)
    trajectory.add('diagnostic_completed')
    clean, aug = queries['reliability_train'], queries['reliability_augmented']
    predictions, folds, selections = nested_cv(clean, aug, progress=lambda n, params: (
        trajectory.add('outer_fold', completed=n, selected=params), print(json.dumps({'outer_fold': n, 'selected': params}), flush=True)))
    write_json(output/'nested-selection.json', selections)
    gate, counts, draws = cv_gate(clean, aug, predictions, folds, args.bootstrap)
    np.savez_compressed(output/'oof.npz', original_image_id=clean['original_image_id'], folds=folds,
                        **{domain+'_'+method: score for domain, methods in predictions.items() for method, score in methods.items()})
    np.savez_compressed(output/'cv-bootstrap.npz', counts=counts, draws=draws)
    selected, search = select_tree(clean, aug, C_COLUMNS)
    write_json(output/'final-selection.json', search)
    model = fit_fusion(clean['features'], clean['correct'], C_COLUMNS, selected)
    joblib.dump(model, output/'tree.joblib')
    verify_hashes(config['source_sha256'])
    verify_hashes(config['input_sha256'])
    finalize(output, {'gate': gate, 'diagnosis': diagnosis, 'final_tree_parameters': selected,
                      'external_data_loaded': False, 'classifier_retrained': False}, trajectory)
    print(json.dumps({'nonlinear_run': str(output), 'gate': gate, 'final_tree': selected}), flush=True)


def infer_auxiliary(model, pixels, device):
    with torch.inference_mode():
        return np.concatenate([model((pixels[i:i+128]*2-1).to(device)).float().cpu().numpy()
                               for i in range(0, len(pixels), 128)])


def method_scores(bundle, features):
    old = predict_round2(bundle['prior'], features[:, :8])
    probabilities = {'Constant': np.full(len(features), bundle['constant']), 'MSP': features[:, 0],
                      'C-LR': old['C'], 'D-LR': old['D']}
    probabilities.update({name: predict_fusion(model, features[:, :model['scaler'].n_features_in_])
                          for name, model in bundle['new_models'].items()})
    scores = {'Constant': 1-probabilities['Constant'], 'MSP': 1-probabilities['MSP'],
              'Margin': -features[:, 2], 'Prototype-only': -features[:, 3],
              'C-LR': 1-probabilities['C-LR'], 'D-LR': 1-probabilities['D-LR'],
              **{name: 1-probabilities[name] for name in bundle['new_models']}}
    return scores, probabilities


def comparisons_for(bundle):
    pairs = [('C-HGB', 'C-LR')]
    for method in bundle['new_models']:
        pairs += [(method, baseline) for baseline in ('MSP', 'Margin', 'Prototype-only')]
    if 'Aux-LR' in bundle['new_models']:
        pairs += [('Aux-LR', 'C-LR'), ('Aux-HGB', 'C-HGB')]
    return pairs


def export_evaluation(output, name, records, bundle, thresholds, counts):
    folder = output/name
    folder.mkdir()
    np.savez_compressed(folder/'records.npz', **records)
    scores, probabilities = method_scores(bundle, records['features'])
    metrics, comparisons, draws = evaluate_scores(records, scores, probabilities, thresholds, counts, comparisons_for(bundle))
    np.savez_compressed(folder/'scores.npz', scores=np.column_stack(list(scores.values())), methods=np.array(list(scores)),
                        original_image_id=records['original_image_id'])
    np.savez_compressed(folder/'bootstrap.npz', draws=draws)
    write_json(folder/'metrics.json', metrics)
    write_json(folder/'comparisons.json', comparisons)
    curves = []
    for method, score in scores.items():
        coverage, risk = risk_coverage_curve(records['correct'], score)
        curves += [{'method': method, 'coverage': float(c), 'risk': float(r)} for c, r in zip(coverage, risk)]
    write_csv(folder/'risk-coverage.csv', curves)
    write_csv(folder/'predictions.csv', [{'original_image_id': int(idx), 'target': int(records['targets'][i]),
        'prediction': int(records['predicted_labels'][i]), 'correct': int(records['correct'][i]),
        **{method: float(score[i]) for method, score in scores.items()},
        **{method+'_accepted': bool(score[i] <= thresholds[method]) for method, score in scores.items()}}
        for i, idx in enumerate(records['original_image_id'])])
    print(json.dumps({'domain': name, 'methods': {method: {key: m[key] for key in (
        'error_auroc', 'aurc', 'accepted_errors_at_90pct', 'frozen_coverage', 'frozen_risk')}
        for method, m in metrics.items()}}), flush=True)
    return {'samples': len(records['correct']), 'errors': int((1-records['correct']).sum()),
            'metrics': metrics, 'comparisons': comparisons}


def finish(args, output, trajectory):
    if args.nonlinear_run is None:
        raise ValueError('--nonlinear-run required')
    nl = verify_run(args.nonlinear_run)
    nl_config = json.loads((args.nonlinear_run/'config.json').read_text())
    verify_hashes(nl_config['source_sha256'])
    verify_hashes(nl_config['input_sha256'])
    prior_config, queries, prior_bundle = verified_development(Path(nl_config['round3']))
    config = new_config('development', Path(nl_config['round3']), prior_config, args)
    config['nonlinear_run'] = str(args.nonlinear_run.resolve())
    config['input_sha256'].update(hashes([args.nonlinear_run/'manifest.json', args.nonlinear_run/'summary.json']))
    auxiliary_required = nl['gate']['auxiliary_required']
    config['auxiliary_run'] = str(args.auxiliary_run.resolve()) if args.auxiliary_run else None
    if auxiliary_required != (args.auxiliary_run is not None):
        raise ValueError('Auxiliary run must match the prespecified nonlinear gate.')
    bundle = {'prior': prior_bundle, 'new_models': {'C-HGB': joblib.load(args.nonlinear_run/'tree.joblib')},
              'constant': float(queries['reliability_train']['correct'].mean())}
    if auxiliary_required:
        from src.auxiliary_classifier import build_auxiliary
        aux_summary = verify_run(args.auxiliary_run)
        checkpoint = torch.load(args.auxiliary_run/'last.pt', map_location='cpu', weights_only=True)
        aux_config = json.loads((args.auxiliary_run/'config.json').read_text())
        if aux_config['nonlinear_run'] != str(args.nonlinear_run.resolve()) or checkpoint['epoch'] != 120:
            raise ValueError('Auxiliary checkpoint does not match the gate/fixed training schedule.')
        config['input_sha256'].update(hashes([args.auxiliary_run/'manifest.json', args.auxiliary_run/'summary.json',
                                            args.auxiliary_run/'last.pt', args.auxiliary_run/'config.json']))
        auxiliary = build_auxiliary().to(args.device).eval().requires_grad_(False)
        auxiliary.load_state_dict(checkpoint['model_state_dict'])
        dataset = CIFAR10(prior_config['data_dir'], train=True, download=False)
        for name, records in queries.items():
            ids = records['original_image_id']
            is_aug = name.endswith('augmented')
            seed = 20261114 if name == 'reliability_augmented' else 20261115
            pixels = (augmented_pixels(dataset.data[ids], ids, seed) if is_aug else
                      torch.from_numpy(dataset.data[ids].transpose(0, 3, 1, 2).copy()).float()/255)
            logits = infer_auxiliary(auxiliary, pixels, args.device)
            records['features'] = np.column_stack([records['features'], auxiliary_signals(records['logits'], logits)])
            records['auxiliary_logits'] = logits
            trajectory.add('auxiliary_features', domain=name, images=len(ids))
        for name, value in auxiliary.state_dict().items():
            if not torch.equal(value.cpu(), checkpoint['model_state_dict'][name]):
                raise ValueError('Auxiliary state changed during feature inference.')
        clean, aug = queries['reliability_train'], queries['reliability_augmented']
        columns = C_COLUMNS+[8, 9, 10]
        predictions, folds, selections = nested_cv(clean, aug, columns, progress=lambda n, p: (
            trajectory.add('auxiliary_outer_fold', completed=n, selected=p), print(json.dumps({'auxiliary_outer_fold': n, 'selected': p}), flush=True)))
        write_json(output/'auxiliary-nested-selection.json', selections)
        cv, counts, draws = cv_gate(clean, aug, predictions, folds, args.bootstrap)
        write_json(output/'auxiliary-cv.json', cv)
        np.savez_compressed(output/'auxiliary-oof.npz', folds=folds, original_image_id=clean['original_image_id'],
                            **{d+'_'+m: score for d, methods in predictions.items() for m, score in methods.items()})
        np.savez_compressed(output/'auxiliary-cv-bootstrap.npz', counts=counts, draws=draws)
        selected, search = select_tree(clean, aug, columns)
        write_json(output/'auxiliary-final-selection.json', search)
        bundle['new_models'].update({'Aux-LR': fit_fusion(clean['features'], clean['correct'], columns),
                                    'Aux-HGB': fit_fusion(clean['features'], clean['correct'], columns, selected)})
        np.savez_compressed(output/'reliability-train.npz', **clean)
        np.savez_compressed(output/'reliability-augmented.npz', **aug)
    write_json(output/'config.json', config)
    joblib.dump(bundle, output/'models.joblib')
    thresholds = freeze_cutoffs(method_scores(bundle, queries['validation_clean']['features'])[0])
    protocol = {'kind': 'round4-external-frozen-v1', 'created_at': datetime.now().astimezone().isoformat(),
                'thresholds': thresholds, 'target_coverage': .9, 'rule': 'score<=cutoff; all ties accepted',
                'model_sha256': file_sha256(output/'models.joblib'), 'config_sha256': file_sha256(output/'config.json'),
                'sources': config['source_sha256'], 'auxiliary_required': auxiliary_required,
                'external_commit': COMMIT102, 'external_blob_sha1': BLOB102,
                'external_seed': SEED, 'external_data_loaded': False}
    write_json(output/'frozen-protocol.json', protocol)
    trajectory.add('frozen_before_external_data', protocol_sha256=file_sha256(output/'frozen-protocol.json'))
    counts = stratified_counts(queries['validation_clean']['targets'], args.bootstrap, SEED)
    np.savez_compressed(output/'bootstrap-counts.npz', counts=counts,
                        original_image_id=queries['validation_clean']['original_image_id'])
    results = {name: export_evaluation(output, name, queries[name], bundle, thresholds, counts)
               for name in ('validation_clean', 'validation_augmented')}
    verify_hashes(config['source_sha256'])
    verify_hashes(config['input_sha256'])
    finalize(output, {'results': results, 'auxiliary_required': auxiliary_required,
                      'external_data_loaded': False, 'protocol_sha256': file_sha256(output/'frozen-protocol.json')}, trajectory)
    print(json.dumps({'development_run': str(output)}), flush=True)


def load_new_external(data_dir):
    directory = data_dir/'cifar10.2'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'cifar102_test.npz'
    url = f'https://raw.githubusercontent.com/modestyachts/cifar-10.2/{COMMIT102}/cifar102_test.npz'
    if path.exists():
        content = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
    digest = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    if digest != BLOB102:
        raise ValueError('CIFAR-10.2 Git blob mismatch.')
    if not path.exists():
        path.write_bytes(content)
    with np.load(path, allow_pickle=False) as saved:
        images, labels = saved['images'], saved['labels']
        names = saved['label_names'].tolist()
    if (images.shape != (2000, 32, 32, 3) or images.dtype != np.uint8 or labels.shape != (2000,)
            or not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, np.arange(10)).all() or names != NAMES):
        raise ValueError('Unexpected CIFAR-10.2 image/label schema or label names.')
    known = set()
    for train in (True, False):
        dataset = CIFAR10(data_dir, train=train, download=False)
        known.update(hashlib.sha256(row.tobytes()).hexdigest() for row in dataset.data)
    old_external_path = data_dir/'cifar10.1-v6/cifar10.1_v6_data.npy'
    if file_sha256(old_external_path) != '2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6':
        raise ValueError('Previously evaluated CIFAR-10.1 images changed; novelty comparison is invalid.')
    old_external = np.load(old_external_path, allow_pickle=False)
    known.update(hashlib.sha256(row.tobytes()).hexdigest() for row in old_external)
    keep, removed = [], []
    seen = set()
    for i, row in enumerate(images):
        key = hashlib.sha256(row.tobytes()).hexdigest()
        if key in known or key in seen:
            removed.append({'row': i, 'reason': 'prior_dataset' if key in known else 'internal_duplicate', 'pixel_sha256': key})
        else:
            keep.append(i)
        seen.add(key)
    rows = np.array(keep, dtype=np.int64)
    if not len(rows):
        raise ValueError('No novel external originals remain.')
    return images[rows], labels[rows], 200000+rows, {'source_url': url, 'commit': COMMIT102,
        'blob_sha1': digest, 'sha256': file_sha256(path), 'original_samples': 2000, 'novel_samples': len(rows),
        'removed': removed, 'kept_source_rows': keep, 'class_counts': np.bincount(labels[rows], minlength=10).tolist()}


def external(args, output, trajectory):
    if args.development_run is None:
        raise ValueError('--development-run required')
    development = args.development_run
    summary = verify_run(development)
    config = json.loads((development/'config.json').read_text())
    protocol = json.loads((development/'frozen-protocol.json').read_text())
    if (protocol['kind'] != 'round4-external-frozen-v1' or protocol['external_data_loaded'] is not False
            or file_sha256(development/'frozen-protocol.json') != summary['protocol_sha256']
            or file_sha256(development/'models.joblib') != protocol['model_sha256']
            or file_sha256(development/'config.json') != protocol['config_sha256']
            or protocol['external_commit'] != COMMIT102 or protocol['external_blob_sha1'] != BLOB102):
        raise ValueError('External evaluation requires intact frozen decisions.')
    for group in ('source_sha256', 'input_sha256'):
        verify_hashes(config[group])
    if args.device != config['device']:
        raise ValueError('External inference must use the development device type.')
    prior, _, _ = verified_development(Path(config['round3']))
    trajectory.add('protocol_verified_before_download', protocol_sha256=summary['protocol_sha256'])
    images, targets, ids, provenance = load_new_external(Path(prior['data_dir']))
    write_json(output/'external-source.json', provenance)
    trajectory.add('external_data_loaded', originals=len(ids), excluded=len(provenance['removed']))
    external_config = {'kind': 'round4-external-v1', 'development_run': str(development.resolve()),
                       'source_sha256': config['source_sha256'], 'input_sha256': hashes([
                           development/'manifest.json', development/'summary.json',
                           Path(prior['data_dir'])/'cifar10.1-v6/cifar10.1_v6_data.npy',
                           Path(prior['data_dir'])/'cifar10.2/cifar102_test.npz']), 'device': args.device,
                       'bootstrap_repeats': config['bootstrap_repeats']}
    write_json(output/'config.json', external_config)
    model, state, bank = setup_model(prior, args.device)
    bundle = joblib.load(development/'models.joblib')
    auxiliary = None
    if config['auxiliary_run']:
        from src.auxiliary_classifier import build_auxiliary
        verify_run(Path(config['auxiliary_run']))
        checkpoint = torch.load(Path(config['auxiliary_run'])/'last.pt', map_location='cpu', weights_only=True)
        auxiliary = build_auxiliary().to(args.device).eval().requires_grad_(False)
        auxiliary.load_state_dict(checkpoint['model_state_dict'])
    counts = stratified_counts(targets, config['bootstrap_repeats'], SEED)
    np.savez_compressed(output/'bootstrap-counts.npz', counts=counts, original_image_id=ids)
    results = {}
    for name in ('cifar10_2_clean', 'cifar10_2_augmented'):
        pixels = (torch.from_numpy(images.transpose(0, 3, 1, 2).copy()).float()/255 if name.endswith('_clean') else
                  augmented_pixels(images, ids, SEED))
        records = collect_features(model, bank, pixels, ids, targets, args.device)
        if auxiliary is not None:
            aux_logits = infer_auxiliary(auxiliary, pixels, args.device)
            records['auxiliary_logits'] = aux_logits
            records['features'] = np.column_stack([records['features'], auxiliary_signals(records['logits'], aux_logits)])
        results[name] = export_evaluation(output, name, records, bundle, protocol['thresholds'], counts)
    assert_classifier_unchanged(model, state)
    if auxiliary is not None:
        for name, value in auxiliary.state_dict().items():
            if not torch.equal(value.cpu(), checkpoint['model_state_dict'][name]):
                raise ValueError('Auxiliary state changed.')
    verify_run(development)
    verify_hashes(external_config['source_sha256'])
    verify_hashes(external_config['input_sha256'])
    finalize(output, {'results': results, 'external_source': provenance, 'classifier_states_unchanged': True,
                      'protocol_sha256': summary['protocol_sha256'], 'no_external_fitting': True}, trajectory)
    print(json.dumps({'external_run': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('nonlinear', 'finish', 'external'), required=True)
    parser.add_argument('--round3', type=Path, default=ROUND3)
    parser.add_argument('--nonlinear-run', type=Path)
    parser.add_argument('--auxiliary-run', type=Path)
    parser.add_argument('--development-run', type=Path)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('bootstrap must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    output = ROOT/'outputs'/f'reliability-round4-{args.stage}-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', stage=args.stage)
    try:
        with threadpool_limits(limits=4):
            {'nonlinear': nonlinear, 'finish': finish, 'external': external}[args.stage](args, output, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise


if __name__ == '__main__':
    main()
