"""Policy-only selection, one held-out Check, and sealed new-sample confirmation."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import softmax

from scripts.run_early_exit_round7 import (ROOT, Runtime, benchmark, new_output, original_a_probability,
                                         setup, snapshot_sources)
from scripts.run_reliability_round3 import augmented_pixels, assert_classifier_unchanged, hashes, verify_hashes
from scripts.train_confidnet import cpu_state
from src.confidnet_baseline import ConfidNetHead
from src.early_exit import FrozenEarlyExit, SDNInternalClassifier, author_sdn_predictions
from src.early_exit_reliability import (SEEDS, THRESHOLDS, SPLIT_SEED, BOOTSTRAP_SEED, TOLERANCE,
    a_features, confusion, cutoff_at_90, fit_lr, metrics, output_features, paired_bootstrap,
    probability, risk90, simulate, split_reliability)
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import finalize, verify_run
from scripts import benchmark_reliability_cost as cost


def image_views(dataset, ids, seed=20261114):
    images = dataset.data[ids]
    return [torch.from_numpy(images.transpose(0, 3, 1, 2).copy()), augmented_pixels(images, ids, seed)]


def restore_heads(training, teacher):
    summary = verify_run(training)
    heads = {}
    for position in summary['positions']:
        for seed in SEEDS:
            saved = torch.load(training / f'{position}-seed{seed}.pt', map_location='cpu', weights_only=True)
            if saved['epoch'] != 25 or saved['seed'] != seed:
                raise ValueError('Only fixed epoch25 heads may be used.')
            head = SDNInternalClassifier(position).to('cuda').eval()
            head.load_state_dict(saved['head'])
            heads[f'{position}-seed{seed}'] = head
    return heads


@torch.inference_mode()
def diagnose(teacher, heads, images):
    values = {'final_logits': [], 'pooled': [], **{name: [] for name in heads}}
    for start in range(0, len(images), 128):
        pixels = images[start:start+128]
        x = pixels.float()/255 if pixels.dtype == torch.uint8 else pixels
        x = (x * 2 - 1).to('cuda')
        x = teacher.maxpool(teacher.relu(teacher.bn1(teacher.conv1(x))))
        layer2 = teacher.layer2(teacher.layer1(x))
        layer3 = teacher.layer3(layer2)
        pooled = teacher.avgpool(teacher.layer4(layer3)).flatten(1)
        values['final_logits'].append(teacher.fc(pooled).cpu().numpy())
        values['pooled'].append(pooled.cpu().numpy())
        for name, head in heads.items():
            values[name].append(head(layer2 if head.position == 'layer2' else layer3).cpu().numpy())
    return {name: np.concatenate(parts) for name, parts in values.items()}


def collect(runtime, method, images):
    pieces = [runtime.infer(method, images[start:start+128]) for start in range(0, len(images), 128)]
    return {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}


def quality_pair(results, targets):
    risks = [risk90(r['prediction'], targets, r['early'], r['final_score']) for r in results]
    return {'clean': risks[0], 'augmented': risks[1],
            'M': float(np.mean(risks)) if all(v is not None for v in risks) else None}


def quality_pass(quality, baseline):
    return all(quality[key] is not None and quality[key] - baseline[key] <= TOLERANCE + 1e-14
               for key in ('clean', 'M'))


def head_diagnostics(diagnostic, targets, head_name, threshold=.99):
    early, final = diagnostic[head_name], diagnostic['final_logits']
    a, b = early.argmax(1) == targets, final.argmax(1) == targets
    p = output_features(early)[:, 0]
    return {'both_correct': int((a & b).sum()), 'early_wrong_final_correct': int((~a & b).sum()),
            'early_correct_final_wrong': int((a & ~b).sum()), 'both_wrong': int((~a & ~b).sum()),
            'early_accuracy': float(a.mean()), 'final_accuracy': float(b.mean()),
            'early_msp99_errors': int(((p >= .99) & ~a).sum()),
            'author_rule_prediction_differences': int((author_sdn_predictions(early, final, threshold)
                                                      != final.argmax(1)).sum())}


def offline_comparison(diagnostic, head_name, actual, family, gate, threshold, scores):
    gate_p = output_features(diagnostic[head_name])[:, 0] if family == 'MSP' else (
        probability(gate, output_features(diagnostic[head_name])))
    predicted = simulate(diagnostic[head_name], diagnostic['final_logits'], gate_p, threshold, scores, np.inf)
    return {'early_mask_differences': int((actual['early'] != predicted['early']).sum()),
            'prediction_differences': int((actual['prediction'] != predicted['prediction']).sum()),
            'logits_max_difference': float(abs(actual['logits'] - predicted['logits']).max()),
            'near_exit_threshold_1e6': int((abs(gate_p - threshold) <= 1e-6).sum()) if threshold is not None else 0,
            'actual_execution_is_authoritative': True}


def cost_pass(timing, name, baseline='A-LR-fit'):
    candidate, reference = timing[name]['1'], timing[baseline]['1']
    return (candidate['mean_ms'] <= .85 * reference['mean_ms'] and
            candidate['mean_ms'] < timing['MSP']['1']['mean_ms'] and
            candidate['p95_ms'] <= 1.05 * reference['p95_ms'])


def save_results(output, name, ids, targets, results):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    for view, result in zip(('clean', 'augmented'), results):
        np.savez_compressed(folder / f'{view}.npz', original_image_id=ids, targets=targets, **result)
        rows = []
        for i, image_id in enumerate(ids):
            rows.append({'original_image_id': int(image_id), 'true_label': int(targets[i]),
                         'predicted_label': int(result['prediction'][i]),
                         'correct': bool(result['prediction'][i] == targets[i]),
                         'early': bool(result['early'][i]), 'accepted': bool(result['accepted'][i]),
                         'gate_probability': float(result['gate_probability'][i])
                            if np.isfinite(result['gate_probability'][i]) else None,
                         'final_error_score': float(result['final_score'][i])
                            if np.isfinite(result['final_score'][i]) else None})
        write_csv(folder / f'{view}-predictions.csv', rows)
    stats = {view: metrics(result, targets) for view, result in zip(('clean', 'augmented'), results)}
    stats['risk90'] = quality_pair(results, targets)
    write_json(folder / 'metrics.json', stats)
    return stats


def json_cutoff(value):
    return None if value == -np.inf else float(value)


def load_cutoff(value):
    return -np.inf if value is None else value


def develop(training):
    summary = verify_run(training)
    if summary['phase'] != 'training':
        raise ValueError('Completed training is required.')
    output, trajectory = new_output('development')
    teacher, state, dataset, original_splits, records, original_bundle, prototypes, sources = setup()
    heads = restore_heads(training, teacher)
    split, stratification = split_reliability(records['original_image_id'], records['targets'], records['correct'])
    ids_by_split = {key: records['original_image_id'][rows] for key, rows in split.items()}
    for ids in ids_by_split.values():
        if set(ids) & set(original_splits['classifier_train']):
            raise ValueError('Reliability partition overlaps classifier training.')
    np.savez_compressed(output / 'split-ids.npz', **ids_by_split)
    write_json(output / 'split.json', {'seed': SPLIT_SEED, 'stratification': stratification,
        'ids': {key: ids.tolist() for key, ids in ids_by_split.items()},
        'paired_views_follow_original': True, 'check_used_for_selection': False})
    sources += [training / 'manifest.json', training / 'summary.json', Path(__file__),
                *sorted(training.glob('*.pt')), ROOT / 'src/augmentation.py']
    provenance = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output / 'config.json', {'phase': 'development', 'training': str(training.resolve()),
        'input_sha256': provenance, 'fit_clean_only': True, 'exit_thresholds': THRESHOLDS,
        'head_epochs': 25, 'primary_seed': 42, 'check_scored': False})
    fit_ids, policy_ids = ids_by_split['fit'], ids_by_split['policy']
    fit_targets = np.asarray(dataset.targets)[fit_ids]
    policy_targets = np.asarray(dataset.targets)[policy_ids]
    fit_images = torch.from_numpy(dataset.data[fit_ids].transpose(0, 3, 1, 2).copy())
    policy_views = image_views(dataset, policy_ids)
    fit = diagnose(teacher, heads, fit_images)
    policy = [diagnose(teacher, heads, images) for images in policy_views]
    np.savez_compressed(output / 'fit-diagnostic.npz', original_image_id=fit_ids, targets=fit_targets, **fit)
    for view, diagnostic in zip(('clean', 'augmented'), policy):
        np.savez_compressed(output / f'policy-{view}-diagnostic.npz',
                            original_image_id=policy_ids, targets=policy_targets, **diagnostic)
    write_json(output / 'head-diagnostics.json', {
        split_name: {name: head_diagnostics(diagnostic, targets, name) for name in heads}
        for split_name, diagnostic, targets in [('fit-clean', fit, fit_targets),
            ('policy-clean', policy[0], policy_targets), ('policy-augmented', policy[1], policy_targets)]})
    fit_x = a_features(fit['final_logits'], fit['pooled'], prototypes)
    full_lr = fit_lr(fit_x, fit['final_logits'].argmax(1) == fit_targets)
    gates = {name: fit_lr(output_features(fit[name]), fit[name].argmax(1) == fit_targets) for name in heads}
    models = {'full_lr': full_lr, 'gates': gates, 'survivor_lr': {}}
    joblib.dump(models, output / 'models.joblib')
    runtime = Runtime(teacher, prototypes, original_bundle, full_lr)
    baseline_results = {}
    for method in ('MSP', 'Margin', 'A-LR-fit', 'A-LR-original'):
        pair = [collect(runtime, method, images) for images in policy_views]
        runtime.cutoffs[method] = cutoff_at_90(pair[0]['early'], pair[0]['final_score'])
        for result in pair:
            result['accepted'] = result['final_score'] <= runtime.cutoffs[method]
        baseline_results[method] = pair
        save_results(output, f'policy/{method}', policy_ids, policy_targets, pair)
    baseline_quality = quality_pair(baseline_results['A-LR-fit'], policy_targets)
    all_grid, shortlist, equivalence = [], [], {}
    for position in summary['positions']:
        head_name = f'{position}-seed42'
        for family in ('MSP', 'LR'):
            grid = []
            for threshold in THRESHOLDS:
                pair = []
                for diagnostic in policy:
                    gate_p = output_features(diagnostic[head_name])[:, 0] if family == 'MSP' else (
                        probability(gates[head_name], output_features(diagnostic[head_name])))
                    scores = -output_features(diagnostic['final_logits'])[:, 2]
                    pair.append(simulate(diagnostic[head_name], diagnostic['final_logits'],
                                         gate_p, threshold, scores, np.inf))
                quality = quality_pair(pair, policy_targets)
                row = {'position': position, 'family': family, 'threshold': threshold,
                       'mean_exit_rate': float(np.mean([r['early'].mean() for r in pair])),
                       'quality': quality, 'quality_pass': quality_pass(quality, baseline_quality)}
                grid.append(row); all_grid.append(row)
            qualified = [r for r in grid if r['quality_pass']]
            if qualified:
                selected = min(qualified, key=lambda r: (-r['mean_exit_rate'],
                              -(r['threshold'] if r['threshold'] is not None else 2)))
                name = f'{position}-{family}'
                runtime.routes[name] = {'model': FrozenEarlyExit(teacher, heads[head_name]).eval(),
                    'family': family, 'gate': gates[head_name], 'threshold': selected['threshold'], 'final': 'Margin'}
                pair = [collect(runtime, name, images) for images in policy_views]
                equivalence[name] = [offline_comparison(diagnostic, head_name, actual, family,
                    gates[head_name], selected['threshold'], -output_features(diagnostic['final_logits'])[:, 2])
                    for diagnostic, actual in zip(policy, pair)]
                cutoff = cutoff_at_90(pair[0]['early'], pair[0]['final_score'])
                runtime.cutoffs[name] = cutoff
                for result in pair:
                    result['accepted'] = result['early'] | (result['final_score'] <= cutoff)
                actual_quality = quality_pair(pair, policy_targets)
                selected = {**selected, 'name': name, 'actual_quality': actual_quality,
                            'actual_quality_pass': quality_pass(actual_quality, baseline_quality)}
                shortlist.append(selected)
                save_results(output, f'policy/{name}', policy_ids, policy_targets, pair)
    write_json(output / 'policy-grid.json', all_grid)
    write_json(output / 'shortlist.json', shortlist)
    write_json(output / 'conditional-vs-offline.json', equivalence)
    timing_folder = output / 'routing-timing'
    timing_folder.mkdir()
    names = ['MSP', 'Margin', 'A-LR-fit', 'A-LR-original', *[r['name'] for r in shortlist]]
    timing = benchmark(runtime, names, policy_views, timing_folder, trajectory)
    qualified = [r for r in shortlist if r['actual_quality_pass'] and cost_pass(timing, r['name'])]
    selected_route = min(qualified, key=lambda r: (timing[r['name']]['1']['mean_ms'],
                          r['family'] != 'MSP', r['position'] != 'layer2')) if qualified else None
    # A failed speed route can still supply a closed-exit confusion diagnostic.
    if selected_route is None:
        selected_route = {'name': 'closed-exit-diagnostic', 'position': summary['positions'][0],
                          'family': 'MSP', 'threshold': None, 'acceleration_qualified': False}
    else:
        selected_route['acceleration_qualified'] = True
    position, family, threshold = (selected_route[k] for k in ('position', 'family', 'threshold'))
    final_candidates = []
    final_results = {}
    # The routing settings are fixed across seeds. Only Fit-trained parameters and
    # Policy clean survivor cutoffs depend on the individual training instance.
    for seed in SEEDS:
        head_name = f'{position}-seed{seed}'
        gate = gates[head_name]
        fit_p = output_features(fit[head_name])[:, 0] if family == 'MSP' else probability(gate, output_features(fit[head_name]))
        survivors = np.ones(len(fit_ids), dtype=bool) if threshold is None else fit_p < threshold
        correctness = fit['final_logits'].argmax(1) == fit_targets
        errors = int((survivors & ~correctness).sum())
        sufficient = errors >= 20 and len(np.unique(correctness[survivors])) == 2
        fitted = {}
        if sufficient:
            fitted['A-LR'] = fit_lr(fit_x[survivors], correctness[survivors])
            fused = np.column_stack((fit_x, confusion(fit[head_name], fit['final_logits'])))
            fitted['A-LR+confusion'] = fit_lr(fused[survivors], correctness[survivors])
        models['survivor_lr'][str(seed)] = {'models': fitted, 'fit_ids': fit_ids[survivors],
            'errors': errors, 'skipped': not sufficient, 'reason': None if sufficient else 'fewer than20 errors or one class'}
        for final in ('Margin', *fitted):
            name = f'seed{seed}-{final}'
            runtime.routes[name] = {'model': FrozenEarlyExit(teacher, heads[head_name]).eval(),
                'family': family, 'gate': gate, 'threshold': threshold, 'final': final, 'lr': fitted.get(final)}
            pair = [collect(runtime, name, images) for images in policy_views]
            cutoff = cutoff_at_90(pair[0]['early'], pair[0]['final_score'])
            runtime.cutoffs[name] = cutoff
            for result in pair:
                result['accepted'] = result['early'] | (result['final_score'] <= cutoff)
            final_results[name] = pair
            stats = save_results(output, f'policy/{name}', policy_ids, policy_targets, pair)
            final_candidates.append({'seed': seed, 'final': final, 'name': name,
                                      'quality': stats['risk90'], 'cutoff': json_cutoff(cutoff)})
    joblib.dump(models, output / 'models.joblib')
    final_timing_folder = output / 'final-timing'
    final_timing_folder.mkdir()
    final_timing = benchmark(runtime, ['MSP', 'Margin', 'A-LR-fit', 'A-LR-original',
                            *[c['name'] for c in final_candidates]], policy_views, final_timing_folder, trajectory)
    qualified_final = [c for c in final_candidates if c['seed'] == 42 and
        quality_pass(c['quality'], baseline_quality) and cost_pass(final_timing, c['name'])]
    priority = {'Margin': 0, 'A-LR': 1, 'A-LR+confusion': 2}
    selected_final = min(qualified_final, key=lambda c: (final_timing[c['name']]['1']['mean_ms'],
                         priority[c['final']])) if qualified_final and selected_route['acceleration_qualified'] else None
    # No second search after failure. Preserve the bounded closed-exit results
    # and gate products, but do not declare a deployment candidate.
    chosen = selected_final['final'] if selected_final else 'Margin'
    protocol = {'version': 'approved-round7-v1', 'training': str(training.resolve()),
        'development': str(output.resolve()), 'primary_seed': 42, 'seeds': SEEDS,
        'route': selected_route, 'final': chosen,
        'eligible_for_check': selected_final is not None,
        'cutoffs': {str(c['seed']): c['cutoff'] for c in final_candidates if c['final'] == chosen},
        'baseline_cutoffs': {name: json_cutoff(value) for name, value in runtime.cutoffs.items()
                            if name in baseline_results},
        'models_sha256': file_sha256(output / 'models.joblib'),
        'split_sha256': file_sha256(output / 'split-ids.npz'),
        'confirmation_commit': '521467a52ad494b78ff9c70051099c0d9ba74d40',
        'confirmation_seed': 20261125, 'bootstrap_seed': BOOTSTRAP_SEED, 'bootstrap_draws': 2000,
        'demo_changed': False}
    write_json(output / 'frozen-protocol.json', protocol)
    write_json(output / 'final-candidates.json', final_candidates)
    assert_classifier_unchanged(teacher, state)
    verify_hashes(provenance)
    result = {'phase': 'development', 'selected_route': selected_route,
        'selected_final': selected_final, 'eligible_for_check': protocol['eligible_for_check'],
        'final_candidates': final_candidates, 'routing_timing': timing, 'final_timing': final_timing,
        'classifier_unchanged': True, 'check_scored': False,
        'stop_reason': None if selected_final else 'No Policy candidate passed the fixed quality and timing requirements.'}
    finalize(output, result, trajectory)
    print(json.dumps({'development_output': str(output), 'eligible_for_check': protocol['eligible_for_check'],
                      'selected_route': selected_route, 'selected_final': selected_final}), flush=True)
    return output


def restore_runtime(development):
    summary = verify_run(development)
    protocol = cost.read_json(development / 'frozen-protocol.json')
    models = joblib.load(development / 'models.joblib')
    teacher, state, dataset, splits, records, original_bundle, prototypes, sources = setup()
    heads = restore_heads(Path(protocol['training']), teacher)
    runtime = Runtime(teacher, prototypes, original_bundle, models['full_lr'])
    for method, cutoff in protocol['baseline_cutoffs'].items():
        runtime.cutoffs[method] = load_cutoff(cutoff)
    route = protocol['route']
    for seed in SEEDS:
        name, head_name = f'seed{seed}', f"{route['position']}-seed{seed}"
        final = protocol['final']
        fitted = models['survivor_lr'][str(seed)]['models']
        if final != 'Margin' and final not in fitted:
            continue
        runtime.routes[name] = {'model': FrozenEarlyExit(teacher, heads[head_name]).eval(),
            'family': route['family'], 'threshold': route['threshold'], 'gate': models['gates'][head_name],
            'final': final, 'lr': fitted.get(final)}
        runtime.cutoffs[name] = load_cutoff(protocol['cutoffs'][str(seed)])
    sources += [development / 'manifest.json', development / 'frozen-protocol.json',
                development / 'models.joblib', development / 'split-ids.npz', Path(__file__)]
    return runtime, teacher, state, dataset, protocol, sources


def check(development):
    summary = verify_run(development)
    for completed in (ROOT / 'outputs').glob('early-exit-round7-check-*/summary.json'):
        prior = cost.read_json(completed)
        if Path(prior.get('development', '')).resolve() == development.resolve():
            raise ValueError('This frozen procedure already has its one completed Check; no repeat or retuning.')
    # Check is read once after the bounded Policy procedure, even if that
    # procedure failed. The result is diagnostic and cannot restart selection.
    output, trajectory = new_output('check')
    runtime, teacher, state, dataset, protocol, sources = restore_runtime(development)
    with np.load(development / 'split-ids.npz') as saved:
        ids = saved['check'].copy()
    targets = np.asarray(dataset.targets)[ids]
    images = image_views(dataset, ids)
    provenance = hashes(sources)
    snapshot_sources(output, sources)
    write_json(output / 'config.json', {'phase': 'check', 'development': str(development.resolve()),
        'input_sha256': provenance, 'policy_failed': not protocol['eligible_for_check'], 'no_retuning': True})
    names = ['MSP', 'Margin', 'A-LR-fit', 'A-LR-original', *runtime.routes]
    results = {name: [collect(runtime, name, view) for view in images] for name in names}
    stats, comparisons = {}, {}
    for name, pair in results.items():
        stats[name] = save_results(output, name, ids, targets, pair)
        if name.startswith('seed'):
            draws, interval = paired_bootstrap(pair, results['A-LR-original'], targets)
            np.savez_compressed(output / name / 'bootstrap.npz', deltas=draws)
            comparisons[name] = interval
    timing_folder = output / 'timing'
    timing_folder.mkdir()
    timing = benchmark(runtime, names, images, timing_folder, trajectory)
    baseline = stats['A-LR-original']['risk90']
    seeds_passed = [name for name in runtime.routes if quality_pass(stats[name]['risk90'], baseline)
                    and cost_pass(timing, name, 'A-LR-original')]
    point_passed = 'seed42' in seeds_passed and len(seeds_passed) >= 2
    passed = protocol['eligible_for_check'] and point_passed
    supported = passed and comparisons['seed42']['supports_noninferiority']
    write_json(output / 'comparisons.json', comparisons)
    assert_classifier_unchanged(teacher, state)
    verify_hashes(provenance)
    finalize(output, {'phase': 'check', 'development': str(development.resolve()), 'passed': bool(passed),
        'seeds_passed': seeds_passed, 'supports_noninferiority': bool(supported), 'metrics': stats,
        'timing': timing, 'comparisons': comparisons, 'classifier_unchanged': True,
        'no_retuning': True, 'confirmation_opened': False,
        'conclusion': '支持非劣' if supported else '有潜力、证据不足' if passed else '本轮未通过，不继续调参'}, trajectory)
    print(json.dumps({'check_output': str(output), 'passed': bool(passed), 'seeds_passed': seeds_passed}), flush=True)
    return output


def confirm(check_run):
    summary = verify_run(check_run)
    if not summary.get('passed'):
        raise ValueError('New confirmation samples stay sealed after a failed Check.')
    from scripts.confirm_early_exit_round7 import run_confirmation
    return run_confirmation(check_run)
