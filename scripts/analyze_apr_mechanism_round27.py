"""Post-hoc APR mechanism diagnostic on clean validation with frozen checkpoints.

This script does not train, select checkpoints or access official test data.
It compares SURE and SURE + APR under controlled Fourier-view interventions.
"""

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from scripts.remeasure_round27 import SEEDS, independent_metrics
from src.cinic_confirmation import digest
from src.round14_data import array_digest
from src.round14_execution import gpu_settings, inference_precision
from src.round15_execution import ROOT
from src.round27_ablation import load_training_data
from src.round27_training import build_variant_model
from src.sure_training import build_sure


ROUND16_TRAINING = ROOT / 'outputs/experiments/round16/runs/training-20261125'
VIEW_NAMES = ('clean', 'amp_swap', 'amp_mix_0.5', 'phase_swap')


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def partner_indices(size, seed=20261215):
    """Return a deterministic permutation with no fixed points."""
    rng = np.random.default_rng(seed)
    partner = rng.permutation(size).astype(np.int64)
    for index in range(size):
        if partner[index] == index:
            other = (index + 1) % size
            partner[index], partner[other] = partner[other], partner[index]
    if np.any(partner == np.arange(size)):
        raise ValueError('Partner permutation must not contain fixed points.')
    return partner


def spectral_recombine(source, partner, mode, alpha=1.0):
    """Create controlled Fourier views in [0, 1] from paired images."""
    if source.shape != partner.shape or source.ndim != 4:
        raise ValueError('Source and partner must be aligned 4D NCHW tensors.')
    if mode not in VIEW_NAMES:
        raise ValueError(f'Unknown Fourier view: {mode}')
    if mode == 'clean':
        return source
    freq_source = torch.fft.rfft2(source, norm='ortho')
    freq_partner = torch.fft.rfft2(partner, norm='ortho')
    amp_source = torch.abs(freq_source)
    amp_partner = torch.abs(freq_partner)
    phase_source = freq_source / (amp_source + 1e-8)
    phase_partner = freq_partner / (amp_partner + 1e-8)
    if mode == 'amp_swap':
        amp = amp_partner
        phase = phase_source
    elif mode == 'amp_mix_0.5':
        amp = (1.0 - float(alpha)) * amp_source + float(alpha) * amp_partner
        phase = phase_source
    else:
        amp = amp_source
        phase = phase_partner
    reconstructed = torch.fft.irfft2(
        amp * phase, s=source.shape[-2:], norm='ortho')
    return reconstructed.clamp(0.0, 1.0)


def checkpoint_paths(seed):
    sure = ROUND16_TRAINING / f'seed-{seed}/best.pt'
    apr = next(path for path in (
        ROOT / f'outputs/experiments/round27/runs/phase1-20261205/sure_apr-seed-{seed}/best.pt',
        ROOT / f'outputs/experiments/round27/runs/phase2-20261206/sure_apr-seed-{seed}/best.pt',
    ) if path.is_file())
    return {'sure': sure, 'sure_apr': apr}


@torch.inference_mode()
def predict(model, view, batch_size=256):
    device = next(model.parameters()).device
    outputs = []
    for begin in range(0, len(view), batch_size):
        batch = (view[begin:begin + batch_size] - 0.5) / 0.5
        outputs.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'docs/experiments/round27/evidence/apr-mechanism-diagnostic')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('This diagnostic uses CUDA for the frozen checkpoints.')
    gpu_settings()

    data, labels, _, validation_ids = load_training_data()
    validation_ids = np.asarray(validation_ids, np.int64)
    if args.limit is not None:
        validation_ids = validation_ids[:args.limit]
    pixels = data[validation_ids].transpose(0, 3, 1, 2)
    targets = labels[validation_ids]
    source = (torch.as_tensor(np.ascontiguousarray(pixels), device='cuda', dtype=torch.float32)
              / 255.0)
    partner = partner_indices(len(validation_ids))
    partner_tensor = source[torch.as_tensor(partner, device='cuda')]
    views = {name: spectral_recombine(source, partner_tensor, name, alpha=0.5)
             for name in VIEW_NAMES}
    view_hashes = {name: array_digest(view.cpu().numpy()) for name, view in views.items()}
    partner_hash = array_digest(partner)

    rows = []
    checkpoint_hashes = {}
    for seed in args.seeds:
        paths = checkpoint_paths(seed)
        for method, path in paths.items():
            checkpoint_hashes[f'{method}-seed-{seed}'] = {
                'path': path.relative_to(ROOT).as_posix(),
                'sha256': digest(path),
            }
            model = (build_sure() if method == 'sure' else build_variant_model('sure_apr'))
            model = model.to('cuda').eval().requires_grad_(False)
            model.load_state_dict(torch.load(
                path, map_location='cpu', weights_only=True)['model_state_dict'], strict=True)
            clean_pred = None
            for view_name, view in views.items():
                logits = predict(model, view)
                probabilities = softmax(logits.astype(np.float64), axis=1)
                metrics, _ = independent_metrics(
                    validation_ids, targets, probabilities, 1.0 - probabilities.max(axis=1))
                prediction = probabilities.argmax(axis=1)
                if view_name == 'clean':
                    clean_pred = prediction
                    agreement = 1.0
                else:
                    agreement = float((prediction == clean_pred).mean())
                row = {
                    'seed': seed,
                    'method': method,
                    'view': view_name,
                    'samples': metrics['samples'],
                    'accuracy': metrics['accuracy'],
                    'risk_at_90': metrics['risk_at_90'],
                    'error_auroc': metrics['error_auroc'],
                    'ece_15_bins': metrics['ece_15_bins'],
                    'nll': metrics['nll'],
                    'mean_msp': float(probabilities.max(axis=1).mean()),
                    'agreement_with_clean': agreement,
                }
                rows.append(row)
            del model
            torch.cuda.empty_cache()

    by_key = {(row['seed'], row['method'], row['view']): row for row in rows}
    metric_names = ('accuracy', 'risk_at_90', 'error_auroc', 'ece_15_bins',
                    'nll', 'mean_msp', 'agreement_with_clean')
    summary = {'by_method_view': {}, 'paired_gaps': {}}
    for method in ('sure', 'sure_apr'):
        summary['by_method_view'][method] = {}
        for view in VIEW_NAMES:
            values = [by_key[(seed, method, view)] for seed in args.seeds]
            summary['by_method_view'][method][view] = {
                name: float(np.mean([row[name] for row in values]))
                for name in metric_names
            }
    gaps = {}
    for view in ('amp_swap', 'amp_mix_0.5', 'phase_swap'):
        gaps[view] = {}
        for method in ('sure', 'sure_apr'):
            gaps[view][method] = [
                by_key[(seed, method, 'clean')]['accuracy'] -
                by_key[(seed, method, view)]['accuracy']
                for seed in args.seeds
            ]
        paired_difference = [
            left - right for left, right in zip(gaps[view]['sure_apr'], gaps[view]['sure'])
        ]
        if view == 'phase_swap':
            consistent = sum(left > right for left, right in
                             zip(gaps[view]['sure_apr'], gaps[view]['sure']))
        else:
            consistent = sum(left < right for left, right in
                             zip(gaps[view]['sure_apr'], gaps[view]['sure']))
        summary['paired_gaps'][view] = {
            'sure_accuracy_gap_mean': float(np.mean(gaps[view]['sure'])),
            'sure_apr_accuracy_gap_mean': float(np.mean(gaps[view]['sure_apr'])),
            'paired_difference_apr_minus_sure': paired_difference,
            'paired_difference_mean': float(np.mean(paired_difference)),
            'seeds_consistent_with_mechanism': int(consistent),
        }
    summary['phase_transfer_accuracy'] = {
        method: summary['by_method_view'][method]['phase_swap']['accuracy']
        for method in ('sure', 'sure_apr')
    }

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix('.csv')
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        'kind': 'round27-apr-mechanism-diagnostic-v1',
        'created': now(),
        'scope': 'clean CIFAR-10 validation only; frozen checkpoints; no training or official test access',
        'seeds': args.seeds,
        'samples': int(len(validation_ids)),
        'partner_seed': 20261215,
        'partner_permutation_sha256': partner_hash,
        'view_sha256': view_hashes,
        'view_definitions': {
            'clean': 'source image',
            'amp_swap': 'source phase with partner amplitude',
            'amp_mix_0.5': 'source phase with equal source/partner amplitude',
            'phase_swap': 'source amplitude with partner phase',
        },
        'model_reload': 'strict state_dict reload from frozen best.pt; float32 inference',
        'inference_precision': inference_precision(),
        'checkpoint_sha256': checkpoint_hashes,
        'rows': rows,
        'summary': summary,
        'interpretation_limit': (
            'This is a post-hoc diagnostic on clean validation, not a causal proof or '
            'a new held-out test. Accuracy gaps are descriptive across the five paired seeds.'
        ),
    }
    json_path = output.with_suffix('.json')
    write_json(json_path, payload)
    print(json.dumps({
        'status': 'passed', 'samples': len(validation_ids), 'seeds': args.seeds,
        'json': json_path.as_posix(), 'csv': csv_path.as_posix(),
        'summary': summary,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
