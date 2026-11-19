"""Independently recalculate timing summaries and verify historical quality sources."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from src.evaluate_baselines import file_sha256, write_json
from src.experiment_utils import Trajectory, finalize, verify_run


ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    output = ROOT / 'outputs' / f'rm-cost-audit-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    summary = verify_run(run)
    config = read_json(run / 'config.json')
    samples = read_json(run / 'timing-samples.json')
    checks = read_json(run / 'validation.json')
    assert summary['mode'] == config['mode'] == 'full'
    assert config['rounds'] == 3 and config['iterations'] == {'1': 200, '128': 20}
    assert config['warmup'] == {'1': 30, '128': 5}
    assert config['new_quality_evaluation'] is False and config['training_executed'] is False
    assert checks['cached_C_score_max_abs_difference'] <= 1e-12
    assert max(checks['live_reference_score_max_abs_differences'].values()) <= 1e-10
    assert all(checks[key] is True for key in ('live_predictions_agree_between_methods',
        'threshold_decisions_match_reference', 'model_states_unchanged', 'inputs_and_sources_unchanged'))
    for path, expected in config['source_sha256'].items():
        assert file_sha256(Path(path)) == expected, path
    identities = [(x['repeat'], x['batch_size'], x['method']) for x in samples]
    expected = {(r, b, m) for r in range(3) for b in (1, 128) for m in config['methods']}
    assert len(identities) == len(set(identities)) == len(expected) and set(identities) == expected
    calls = 0
    for method in config['methods']:
        for batch in (1, 128):
            selected = [x for x in samples if x['method'] == method and x['batch_size'] == batch]
            assert all(len(x['milliseconds']) == config['iterations'][str(batch)] for x in selected)
            values = np.array([v for x in selected for v in x['milliseconds']])
            assert np.isfinite(values).all() and (values > 0).all()
            calls += len(values)
            actual = summary['methods'][method][str(batch)]
            calculated = {'calls': len(values), 'mean_ms': sum(values) / len(values),
                'p50_ms': np.percentile(values, 50), 'p95_ms': np.percentile(values, 95),
                'images_per_second': len(values) * batch * 1000 / sum(values),
                'peak_allocated_mib': max(x['peak_allocated_mib'] for x in selected),
                'peak_reserved_mib': max(x['peak_reserved_mib'] for x in selected)}
            for key, value in calculated.items():
                np.testing.assert_allclose(actual[key], value, rtol=1e-12, atol=1e-12)
            assert actual['peak_allocated_mib'] <= actual['peak_reserved_mib']
            for key, f in [('per_round_mean_ms', np.mean),
                           ('per_round_p95_ms', lambda x: np.percentile(x, 95))]:
                np.testing.assert_allclose(actual[key], [f(x['milliseconds']) for x in selected], rtol=0, atol=1e-12)
    history = read_json(run / 'historical-quality.json')
    quality_source = Path(summary['quality_source'])
    for condition, methods in history.items():
        original = read_json(quality_source / condition / 'metrics.json')
        for method, observed in methods.items():
            values = original[method]
            n = sum(values['confusion_error_positive'].values())
            assert observed['samples'] == n
            for key in ('accepted_errors_at_90pct', 'frozen_coverage', 'frozen_accepted_errors', 'frozen_risk'):
                assert observed[key] == values[key]
            assert observed['risk90'] == values['risk_at_90pct_coverage']
            np.testing.assert_allclose(observed['risk90'] * .9 * n, observed['accepted_errors_at_90pct'], atol=1e-12)
    split_path = next(Path(p) for p in config['source_sha256'] if p.endswith('cifar10-seed42.json'))
    ids = np.load(run / 'timing-original-ids.npy', allow_pickle=False)
    splits = read_json(split_path)['indices']
    np.testing.assert_array_equal(ids, splits['reliability_train'][:1024])
    assert not set(ids).intersection(splits['validation'])
    assert summary['parameter_counts']['ConfidNet-Head_extra'] == 686801
    report = {'status': 'passed', 'run': str(run), 'input_manifest_sha256': file_sha256(run / 'manifest.json'),
        'measurement_groups': len(samples), 'timed_calls_recomputed': calls, 'historical_conditions': len(history),
        'methods': len(config['methods']), 'source_files_checked': len(config['source_sha256']),
        'timing_originals': len(ids), 'independent_summary_recalculation': True,
        'historical_quality_unchanged': True, 'no_training_or_new_quality_evaluation': True,
        'audit_source_sha256': file_sha256(Path(__file__))}
    write_json(output / 'audit.json', report)
    finalize(output, report.copy(), trajectory)
    print(json.dumps(report, indent=2))
    print(output)


if __name__ == '__main__':
    main()
