"""Fixed two-group point selection and measured batch1 tie breaking, without further search."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from scripts.fit_pipeline_round15 import load_new_aux
from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round14_execution import gpu_settings
from src.round14_pipeline import load_members, source_rows, paired_images
from src.round15_execution import ROOT, SOURCES, TRAINING, BASE, bindings, start, complete, completed, load_npz, WakeGuard
from src.round15_metrics import screen
from src.round15_runtime import Runtime
from src.round15_timing import choose_pool, measure


def small_timing(preparation, training, fitting, candidates, output):
    pixels, ids, targets, groups = source_rows(SOURCES, 'cinic-train')
    with np.load(preparation / 'development-indices.npz', allow_pickle=False) as saved:
        selection = saved['selection'].copy()
    pool = choose_pool(ids[selection], targets[selection], groups[selection], size=128)
    rows = selection[pool]
    images = [torch.from_numpy(view) for view in paired_images(pixels[rows], ids[rows])]
    timings = []
    gpu_settings()
    with WakeGuard():
        for group in (1, 2):
            members, _, _ = load_members(TRAINING, group)
            bank, _ = load_npz(fitting / f'group-{group}/train-reference.npz')
            cutoffs = read_json(fitting / f'group-{group}/cutoffs.json')
            models, runtimes = {'original': members['aux-A']}, {}
            for method in candidates:
                auxiliary, gate, output_rule = method.split('/')
                if auxiliary not in models:
                    models[auxiliary] = load_new_aux(training, group, auxiliary)[0]
                directory = fitting / f'group-{group}' / auxiliary
                bundles = {name: joblib.load(directory / f'{name}.joblib') for name in ('R0', 'main', 'average')}
                gates = read_json(directory / 'gates.json')
                runtimes[method] = Runtime(members['main'], models[auxiliary], bundles, bank['prototypes'],
                                           gates[gate], output_rule, cutoffs[method])
                for row in range(16):
                    runtimes[method].infer(images[row % 2][row:row+1])
            rng = np.random.default_rng(20261187 + group)
            for block in range(3):
                for case in rng.permutation(256):
                    view, row = divmod(int(case), 128)
                    for order, index in enumerate(rng.permutation(len(candidates))):
                        method = candidates[index]
                        answer, duration, peak, wall_start, wall_end = measure(runtimes[method].infer, images[view][row:row+1])
                        timings.append({'group': group, 'block': block, 'view': view, 'original_id': int(ids[rows[row]]),
                                        'method': method, 'order': order, 'milliseconds': duration,
                                        'called': int(answer['called'][0]), 'peak_mib': peak,
                                        'wall_start_ns': wall_start, 'wall_end_ns': wall_end})
            del runtimes, models, members
            torch.cuda.empty_cache()
    write_csv(output / 'screening-timing.csv', timings)
    write_json(output / 'screening-timing-pool.json', {'ids': ids[rows].tolist(), 'groups': groups[rows].tolist(),
               'class_counts': np.bincount(targets[rows], minlength=10).tolist(),
               'originals': 128, 'seeds': [142, 242], 'blocks_each': 3, 'selection_only': True,
               'purpose': 'fixed tie break; not formal cost evidence'})
    return {method: float(np.mean([r['milliseconds'] for r in timings if r['method'] == method])) for method in candidates}


def select(preparation, training, fitting, evaluation, output):
    points = [completed(evaluation / 'selection' / f'group-{g}')['metrics'] for g in (1, 2)]
    config = {'kind': 'round15-two-group-screening-v1', 'seeds': [142, 242],
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round15_metrics.py', ROOT / 'src/round15_reliability.py',
                                        ROOT / 'src/round15_runtime.py', ROOT / 'src/round15_timing.py']),
              'selection_evaluation_manifests': {str(g): digest(evaluation / 'selection' / f'group-{g}/manifest.json') for g in (1, 2)}}
    if (output / 'summary.json').exists():
        return completed(output, config)
    trajectory = start(output, config)
    result = screen(points)
    if result.get('needs_timing'):
        latencies = small_timing(preparation, training, fitting, result['needs_timing'], output)
        result = screen(points, latencies)
        result['tie_break_mean_ms'] = latencies
    result.update(kind=config['kind'], seeds=[142, 242], selection_samples=33710,
                  statistical_significance_claimed=False, final_evaluation_seen=False)
    write_json(output / 'selection.json', result)
    trajectory.add('recipe_selected' if result['selected'] else 'screening_stopped', selected=result['selected'])
    complete(output, result, trajectory)
    print({'event': 'screening_completed', 'selected': result['selected'], 'candidates': result['candidates']}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('preparation', 'training', 'fitting', 'evaluation', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    select(args.preparation.resolve(), args.training.resolve(), args.fitting.resolve(), args.evaluation.resolve(), args.output.resolve())
