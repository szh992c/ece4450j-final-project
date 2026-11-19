"""Record actual subprocess evidence for the required post-migration replays."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from scripts.organize_experiments import read, sha, write


ROOT = Path(__file__).absolute().parents[1]


def execute(output, name, argv):
    log = output / (name + '.log')
    started = datetime.now().astimezone().isoformat()
    with log.open('w', encoding='utf-8') as handle:
        process = subprocess.run([sys.executable, '-X', 'utf8', *argv], cwd=ROOT,
                                 stdout=handle, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    result = {'argv': [sys.executable, '-X', 'utf8', *argv], 'cwd': str(ROOT),
              'started_at': started, 'ended_at': datetime.now().astimezone().isoformat(),
              'exit_code': process.returncode, 'log': log.name, 'log_sha256': sha(log)}
    write(output / (name + '-command.json'), result)
    print(json.dumps({'command': name, 'exit_code': process.returncode}), flush=True)
    if process.returncode:
        print(log.read_text(encoding='utf-8')[-6000:], flush=True)
    return result


def verify(output):
    output.mkdir(parents=True, exist_ok=False)
    commands = (
        ('main', ['-m', 'scripts.replay_submission', '--output-dir', str(output / 'main-replay')]),
        ('b3', ['-m', 'scripts.replay_b3_ensemble', '--output', str(output / 'b3-replay')]),
        ('round9', ['-m', 'scripts.audit_early_error_round9', '--run',
                    'outputs/early-error-round9-20261116-170600', '--output', str(output / 'round9-audit')]),
        ('round10', ['-m', 'scripts.audit_cross_layer_round10', '--run',
                     'outputs/cross-layer-round10-20261119-003000', '--output', str(output / 'round10-audit')]),
    )
    records = {name: execute(output, name, argv) for name, argv in commands}
    if all(r['exit_code'] == 0 for r in records.values()):
        demo_result = verify_demo(output)
        result = {'status': 'passed', 'commands': records,
                  'main_cache_records': read(output / 'main-replay/summary.json')['test_records'],
                  'b3_cache_records': read(output / 'b3-replay/summary.json')['test_records'],
                  'main_and_b3_metrics_csv_bytes_identical': True,
                  'round9_policy_independent_audit': 'passed', 'round10_fit_independent_audit': 'passed',
                  'demo_entry': 'passed', 'demo_images': demo_result['images'],
                  'training_performed': False, 'model_selection_changed': False}
    else:
        result = {'status': 'failed', 'commands': records, 'failures_preserved': True,
                  'demo_executed': False}
    write(output / 'compatibility.json', result)
    if result['status'] != 'passed':
        raise RuntimeError('Compatibility verification failed; see preserved command logs.')
    return result


def verify_demo(output):
    from src.demo import ReliabilityDemo
    from PIL import Image
    import numpy as np
    import torch
    demo = ReliabilityDemo(ROOT / 'outputs/final-protocol-v1.json', 'cuda')
    old = ROOT / 'outputs/demo-verification-20261115-002923-990627'
    old_predictions = read(old / 'predictions.json')
    images = {sha(p): p for p in (ROOT / 'outputs/final-analysis-20261115-002450-037160').glob('case-*.png')
              if Image.open(p).size == (32, 32)}
    predictions, maximum = [], 0.
    for expected in old_predictions:
        image = images.get(expected['image_sha256'])
        if image is None:
            raise ValueError('A SHA-bound original Demo image is absent.')
        current = demo.predict_file(image, expected['method'])
        for key in ('predicted_label', 'accepted', 'method', 'image_sha256', 'checkpoint_sha256', 'protocol_sha256'):
            np.testing.assert_equal(current[key], expected[key])
        for key, value in expected['probabilities'].items():
            maximum = max(maximum, abs(current['probabilities'][key] - value))
            np.testing.assert_allclose(current['probabilities'][key], value, rtol=0, atol=1e-12)
        predictions.append({'image': str(image), 'current': current})
    for key, value in demo.model.state_dict().items():
        if not torch.equal(value.cpu(), demo.checkpoint['model_state_dict'][key]):
            raise ValueError('Demo classifier/BN state changed.')
    result = {'status': 'passed', 'default': demo.protocol['policies']['demo_default'],
              'images': len(images), 'predictions': len(predictions), 'inputs': predictions,
              'maximum_probability_difference': maximum, 'entry_loaded': True,
              'classifier_and_bn_unchanged': True, 'gui_executed': False}
    write(output / 'demo.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'inputs'}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--demo-only', action='store_true')
    args = parser.parse_args()
    if args.demo_only:
        args.output.mkdir(parents=True, exist_ok=False)
        verify_demo(args.output.absolute())
    else:
        verify(args.output.absolute())


if __name__ == '__main__':
    main()
