"""Replay the submitted prediction caches without downloading dataset images."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from scripts.relocate_protocol import relocate
from src.analyze_final import core_figures, replay_records, select_cases, validate_corruption_macro
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS
from src.final_protocol import load_protocol, verify_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path,
                        default=Path('outputs/final-experiments-20261114-235920-226123'))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    summary = verify_run(args.run)
    if summary['conditions'] != list(CONDITIONS) or summary['test_records'] != 130000:
        raise ValueError('The submitted run must contain all 13 frozen conditions.')
    output = args.output_dir or Path('outputs') / f'submission-replay-{datetime.now():%Y%m%d-%H%M%S-%f}'
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    trajectory.add('started', scope='Replay submitted caches; no fitting or dataset image loading.')
    try:
        protocol_path = relocate(args.run / 'protocol.json', Path.cwd(), output / 'protocol.json')
        protocol = load_protocol(protocol_path)
        write_json(output / 'config.json', {
            'source_run': str(args.run.resolve()),
            'source_manifest_sha256': file_sha256(args.run / 'manifest.json'),
            'source_protocol_sha256': file_sha256(args.run / 'protocol.json'),
            'script_sha256': file_sha256(Path(__file__)),
        })
        conditions, metrics = replay_records(args.run, protocol, trajectory)
        macro = validate_corruption_macro(metrics, summary)
        write_csv(output / 'metrics.csv', [
            {'condition': name, 'samples': item['samples'], 'accuracy': item['accuracy'],
             'method': method, **values}
            for name, item in metrics.items() for method, values in item['methods'].items()
        ])
        if (output / 'metrics.csv').read_bytes() != (args.run / 'metrics.csv').read_bytes():
            raise ValueError('Replayed metric CSV differs from the submitted results.')
        write_json(output / 'corruption-macro.json', macro)
        cases = select_cases(conditions, protocol['thresholds'], protocol['policies'])
        write_csv(output / 'failure-cases.csv', cases)
        core_figures(output, metrics, conditions, protocol)
        verify_run(args.run)
        verify_assets(protocol)
        result = {
            'conditions': len(conditions), 'test_records': 130000, 'methods': len(metrics['clean']['methods']),
            'metric_replay_identical': True, 'cases_found': sum(case['found'] for case in cases),
            'core_figures': 3, 'dataset_images_loaded': False, 'models_refitted': False,
            'bootstrap_recomputed': False,
        }
        finalize(output, result, trajectory)
    except Exception as error:
        trajectory.add('failed', error_type=type(error).__name__, message=str(error))
        raise
    print(json.dumps({'output_dir': str(output), **result}, indent=2))


if __name__ == '__main__':
    main()
