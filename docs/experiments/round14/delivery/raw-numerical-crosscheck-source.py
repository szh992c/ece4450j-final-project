"""Main-thread numerical cross-check using raw logits, labels, ranks and saved draws."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import t


root = Path.cwd()
base = root / 'outputs/experiments/round14'
evaluation = base / 'runs/evaluation-20261121'
fitting = base / 'runs/fitting-20261121'
analysis = base / 'analysis/final-20261121'
cost = base / 'runs/cost-20261121'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def probabilities(logits):
    z = np.asarray(logits, np.float64)
    values = np.exp(z - z.max(-1, keepdims=True))
    return values / values.sum(-1, keepdims=True)


def base_features(logits, pooled):
    p = probabilities(logits)
    z = np.sort(np.asarray(logits, np.float64), axis=-1)
    return np.stack((p.max(-1), -(p * np.log(np.maximum(p, 1e-300))).sum(-1),
                     z[..., -1] - z[..., -2], np.sqrt(np.square(np.asarray(pooled, np.float64)).sum(-1))), axis=-1)


def lr(parameters, values):
    standardized = (values - parameters['scaler_mean']) / parameters['scaler_scale']
    return np.sum(standardized * np.asarray(parameters['coef'])[0], axis=-1) + parameters['intercept'][0]


def auxiliary_features(main, auxiliary):
    z, a = np.asarray(main, np.float64), np.asarray(auxiliary, np.float64)
    p, q = probabilities(z), probabilities(a)
    prediction = z.argmax(-1)
    support = np.take_along_axis(q, prediction[..., None], axis=-1)[..., 0]
    competitors = a.copy()
    np.put_along_axis(competitors, prediction[..., None], -np.inf, axis=-1)
    margin = np.take_along_axis(a, prediction[..., None], axis=-1)[..., 0] - competitors.max(-1)
    midpoint = (p + q) / 2
    js = .5 * ((p * np.log(np.maximum(p, 1e-300) / np.maximum(midpoint, 1e-300))).sum(-1)
                + (q * np.log(np.maximum(q, 1e-300) / np.maximum(midpoint, 1e-300))).sum(-1))
    return np.stack((support, margin, np.maximum(js, 0.), a.argmax(-1) == prediction), axis=-1)


stats = read(analysis / 'summary.json')
cost_summary = read(cost / 'summary.json')
audit_bindings = {}
for name, field, directory in (
        ('statistics', 'analysis_summary_sha256', analysis),
        ('evaluation', 'evaluation_summary_sha256', evaluation),
        ('cost', 'cost_summary_sha256', cost)):
    source = base / 'audits/formal-20261121' / name / 'summary.json'
    checked = read(source)
    assert checked['pass'] is True and checked[field] == digest(directory / 'summary.json')
    audit_bindings[name] = digest(source)
assert stats['bootstrap_draws'] == 10000
assert cost_summary['single_requests'] == 2048000 and cost_summary['batch128_requests'] == 40000
methods_to_check = ('MSP', 'C25-A', 'R1-A', 'C25-B', 'R1-B')
comparisons_to_check = ('C25-A minus MSP', 'C25-B minus MSP',
                        'C25-A minus R1-A', 'C25-B minus R1-B')
records, domain_results = [], {}
maximum = 0.
for domain in ('cinic-valid', 'stl'):
    differences = {name: [] for name in comparisons_to_check}
    for group in range(1, 6):
        folder = evaluation / domain / f'group-{group}'
        with np.load(folder / 'records.npz', allow_pickle=False) as raw:
            ids, targets = raw['ids'], raw['targets']
            main = raw['logits'][0]
            feature = base_features(main, raw['pooled'])
            r0 = lr(read(fitting / f'group-{group}/R0-parameters.json'), feature)
            calibration = read(fitting / f'group-{group}/calibration.json')
            calls = r0 > calibration['call_threshold']
            np.testing.assert_array_equal(calls, raw['conditional_called'])
            scores = {'MSP': 1 - probabilities(main).max(-1)}
            for member, suffix in enumerate(('A', 'B')):
                parameters = read(fitting / f'group-{group}/R1-{suffix}-parameters.json')
                c25, full = r0.copy(), np.empty_like(r0)
                for view in range(2):
                    chosen = calls[view]
                    signals = auxiliary_features(main[view, chosen], raw['conditional_logits'][member, view, chosen])
                    combined = np.column_stack((feature[view, chosen], signals))
                    c25[view, chosen] = lr(parameters, combined)
                    all_signals = auxiliary_features(main[view], raw['logits'][member + 1, view])
                    full[view] = lr(parameters, np.column_stack((feature[view], all_signals)))
                scores[f'C25-{suffix}'], scores[f'R1-{suffix}'] = c25, full
            errors = main.argmax(-1) != targets
        with np.load(folder / 'scores.npz', allow_pickle=False) as saved:
            methods = saved['methods'].tolist()
            indices = [methods.index(name) for name in methods_to_check]
            reconstructed = np.stack([scores[name] for name in methods_to_check])
            actual = saved['scores'][indices]
            np.testing.assert_allclose(reconstructed, actual, rtol=0, atol=1e-10)
            maximum = max(maximum, float(np.abs(reconstructed - actual).max()))
            np.testing.assert_array_equal(saved['errors'][indices],
                                          np.broadcast_to(errors, (len(indices), *errors.shape)))
            keys = np.array([hashlib.sha256(f'round10-v1:{int(i)}'.encode()).hexdigest() for i in ids])
            n, keep = len(ids), int(np.ceil(.9 * len(ids)))
            counts = np.empty((len(indices), 2), np.int64)
            for method in range(len(indices)):
                for view in range(2):
                    order = np.lexsort((keys, actual[method, view]))
                    mask = np.zeros(n, bool)
                    mask[order[:keep]] = True
                    np.testing.assert_array_equal(mask, saved['ranked_accepted'][indices[method], view])
                    counts[method, view] = errors[view, mask].sum()
            per_comparison = {}
            for comparison in comparisons_to_check:
                candidate, reference = comparison.split(' minus ')
                delta = (counts[methods_to_check.index(candidate)] - counts[methods_to_check.index(reference)]) / keep
                differences[comparison].append([*delta.tolist(), float(delta.mean())])
                per_comparison[comparison] = [*list(100 * delta), float(100 * delta.mean())]
            records.append({'domain': domain, 'main_seed': 100 * group + 42, 'samples': n, 'accepted': keep,
                            'accepted_errors_clean_augmented': {
                                name: counts[index].tolist() for index, name in enumerate(methods_to_check)},
                            'C25_call_fraction_clean_augmented': calls.mean(1).tolist(),
                            'comparisons_clean_augmented_M_pp': per_comparison,
                            'records_sha256': digest(folder / 'records.npz'),
                            'scores_sha256': digest(folder / 'scores.npz')})
    with np.load(analysis / domain / 'draws.npz', allow_pickle=False) as saved:
        names = saved['methods'].tolist()
        all_draws = saved['risks'].copy()
    domain_results[domain] = {}
    for comparison, differences_for_comparison in differences.items():
        values = np.asarray(differences_for_comparison)
        expected = stats['domains'][domain]['comparisons'][comparison]
        candidate, reference = comparison.split(' minus ')
        draws = all_draws[:, names.index(candidate)] - all_draws[:, names.index(reference)]
        metrics = {}
        for index, name in enumerate(('clean', 'augmented', 'M')):
            mean, sd = values[:, index].mean(), values[:, index].std(ddof=1)
            ci = mean + np.array([-1, 1]) * t.ppf(.975, 4) * sd / np.sqrt(5)
            bootstrap = np.quantile(draws[:, index], [.025, .975])
            point = expected[name]
            np.testing.assert_allclose([mean, sd, *ci, *bootstrap],
                [point['mean'], point['sd'], *point['t95'], *point['hierarchical95']], rtol=0, atol=1e-13)
            np.testing.assert_array_equal([point['df'], point['n_seeds']], [4, 5])
            np.testing.assert_allclose(values[:, index], point['per_seed'], rtol=0, atol=1e-14)
            metrics[name] = {'mean_delta_pp': 100 * mean, 'sd_delta_pp': 100 * sd,
                             't95_pp': list(100 * ci), 'hierarchical95_pp': list(100 * bootstrap)}
        if reference == 'MSP':
            passing = bool(expected['M']['mean'] < 0 and expected['M']['t95'][1] < 0
                           and expected['M']['hierarchical95'][1] < 0)
            assert passing == expected['average_gain_pass']
            verdict = 'average_gain_pass'
        else:
            passing = bool(max(expected['M']['t95'][1], expected['M']['hierarchical95'][1]) <= .002
                           and max(expected['clean']['t95'][1], expected['clean']['hierarchical95'][1]) <= .001)
            assert passing == expected['quality_preservation_pass']
            verdict = 'quality_preservation_pass'
        degraded = [100 * group + 42 for group in range(1, 6) if values[group - 1, 2] >= 0]
        assert degraded == expected['degraded_seeds']
        domain_results[domain][comparison] = {'metrics': metrics, verdict: passing, 'degraded_seeds': degraded}
cost_check = {}
for domain in ('cinic-valid', 'stl'):
    point = cost_summary['domains'][domain]['aggregate']
    cost_check[domain] = {}
    with np.load(cost / domain / 'hierarchical-cost-bootstrap.npz', allow_pickle=False) as saved:
        methods = saved['methods'].tolist()
        for suffix in ('A', 'B'):
            candidate, reference = f'C25-{suffix}', f'R1-{suffix}'
            gate = cost_summary['comparisons'][domain][candidate]
            saving = 1 - point[candidate]['1']['mean_ms'] / point[reference]['1']['mean_ms']
            ratio = point[candidate]['1']['mean_ms'] / point['MSP']['1']['mean_ms']
            a, b = methods.index(candidate), methods.index(reference)
            gain95 = np.quantile(1 - saved['means'][:, a] / saved['means'][:, b], [.025, .975])
            tail95 = np.quantile(saved['p95'][:, a] / saved['p95'][:, b] - 1, [.025, .975])
            np.testing.assert_allclose([saving, ratio, *gain95, *tail95],
                [gate['mean_saving'], gate['relative_MSP_mean'], *gate['saving95'], *gate['p95_increase95']],
                rtol=0, atol=1e-13)
            passed = bool(saving >= .25 and gain95[0] > 0 and tail95[1] <= .05)
            assert passed == gate['pass']
            cost_check[domain][candidate] = {'mean_saving_percent': 100 * saving, 'relative_MSP': ratio,
                                 'saving95_percent': list(100 * gain95), 'p95_increase95_percent': list(100 * tail95),
                                 'pass': passed}
result = {'schema': 'round14-main-thread-raw-numerical-crosscheck-v1', 'pass': True,
          'maximum_independent_score_difference': maximum, 'domains': domain_results, 'groups': records,
          'statistical_draws_reused_after_independent_audit': True, 'cost_crosscheck': cost_check,
          'analysis_summary_sha256': digest(analysis / 'summary.json'),
          'evaluation_summary_sha256': digest(evaluation / 'summary.json'),
          'cost_summary_sha256': digest(cost / 'summary.json'), 'passing_audit_summary_sha256': audit_bindings,
          'methods_reconstructed': list(methods_to_check),
          'source_script_sha256': digest(Path(__file__)), 'new_model_inference': False, 'new_bootstrap': False}
output = base / 'audits/continuation-20261121/final-main-thread-numbers.json'
with output.open('x', encoding='utf-8') as handle:
    json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write('\n')
print({'raw_numerical_crosscheck': 'passed', 'groups': len(records), 'maximum_score_delta': maximum,
       'domains': domain_results, 'cost': cost_check}, flush=True)
