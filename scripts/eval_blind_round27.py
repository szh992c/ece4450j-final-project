"""Single-shot confirmatory blind evaluation on 12 unseen CIFAR-10-C conditions using frozen 5-seed models."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torchvision.datasets import CIFAR10

from .eval_round27 import _resolve_run_dir
from src.b3_metrics import b3_answer_metrics
from src.cinic_confirmation import digest
from src.deep_ensemble import mean_member_probabilities
from src.evaluate_baselines import write_csv, write_json
from src.final_data import SEVERITIES, validate_labels
from src.models import build_classifier
from src.round14_data import read_json, verify_split
from src.round14_execution import gpu_settings
from src.round15_execution import ROOT, SOURCES, TRAINING, WakeGuard
from src.round15_training import predict
from src.round16_evaluation import domain_rows
from src.round27_mechanisms import (calibrate_sirc_gate, fit_clean_centroids,
                                    sirc_risk_scores, sirc_shift_scores)
from src.round27_sirc_eval import ROUND16_TRAINING, _paired_group_bootstrap_diff
from src.round27_training import ALLOWED_SEEDS, build_variant_model
from src.sure_training import build_sure


BLIND_CORRUPTIONS = ('shot_noise', 'defocus_blur', 'frost', 'elastic_transform')
BLIND_DOMAINS = tuple(f'{c}-{s}' for c in BLIND_CORRUPTIONS for s in SEVERITIES)
BLIND_METHODS = (
    'r16_msp',
    'r16_ensemble',
    'r16_sure',
    'r16_sure_sirc_norm',
    'sure_apr_msp',
    'sure_apr_sirc_norm',
)
DEFAULT_BLIND_DIR = ROOT / 'data/cifar10-c-blind'
DEFAULT_RUNS = (
    ROOT / 'outputs/experiments/round27/runs/phase1-20261205',
    ROOT / 'outputs/experiments/round27/runs/phase2-20261206',
)
DEFAULT_OUT = ROOT / 'outputs/experiments/round27/runs/phase2-blind-eval-20261207'
DEFAULT_FROZEN_SUMMARY = ROOT / 'docs/experiments/round27/evidence/phase2-summary.json'


def verify_and_load_blind_domains(data_dir: Path, clean_targets: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """Verify SHA-256 checksums, label alignment, and load 12 unseen CIFAR-10-C slices as uint8 NCHW."""
    data_dir = Path(data_dir)
    source_path = data_dir / 'source.json'
    metadata = json.loads(source_path.read_text(encoding='utf-8'))
    if metadata.get('mode') != 'official_archive_ranges':
        raise ValueError('Blind evaluation requires official_archive_ranges metadata.')
    if metadata.get('http_content_ranges_verified') is not True:
        raise ValueError('Blind evaluation requires verified HTTP content ranges.')
    if metadata.get('severity_slices') != list(SEVERITIES):
        raise ValueError(f'Expected severity slices {list(SEVERITIES)}, got {metadata.get("severity_slices")}.')

    required = {f'{dom}.npy' for dom in BLIND_DOMAINS} | {'labels.npy'}
    if set(metadata.get('extracted', {})) != required:
        raise ValueError('Blind dataset manifest does not match the frozen 12 blind conditions + labels.')

    file_hashes = {'source.json': digest(source_path)}
    for name in sorted(required):
        path = data_dir / name
        expected = metadata['extracted'][name]
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Missing or size-mismatched blind file: {path}')
        actual_sha = digest(path)
        if actual_sha != expected['sha256']:
            raise ValueError(f'SHA-256 mismatch for blind file: {name}')
        file_hashes[name] = actual_sha

    labels = np.load(data_dir / 'labels.npy', allow_pickle=False)
    validate_labels(labels, clean_targets)

    domains_nchw = {}
    for dom in BLIND_DOMAINS:
        px = np.load(data_dir / f'{dom}.npy', allow_pickle=False)
        if px.shape != (10000, 32, 32, 3) or px.dtype != np.uint8:
            raise ValueError(f'Unexpected blind slice array shape/dtype for {dom}: {px.shape}, {px.dtype}')
        domains_nchw[dom] = np.ascontiguousarray(px.transpose(0, 3, 1, 2))
    return domains_nchw, file_hashes


def _record_blind_rows(rows: list[dict], blind_arrays: dict, seed: int, dom_idx: int, dom_name: str,
                       clean_ids: np.ndarray, clean_targets: np.ndarray, probs: np.ndarray,
                       score_map: dict[str, np.ndarray]) -> None:
    probs2 = np.stack((probs, probs), axis=0)
    for name, sc in score_map.items():
        sc2 = np.stack((sc, sc), axis=0)
        metrics, decisions = b3_answer_metrics(clean_ids, clean_targets, probs2, sc2)
        v = metrics['clean']
        hc95 = (probs.max(axis=1) >= 0.95) & decisions['errors'][0]
        rows.append({
            'seed': seed,
            'domain': dom_name,
            'method': name,
            'accuracy': v['accuracy'],
            'ece_15_bins': v['ece_15_bins'],
            'error_auroc': v['error_auroc'],
            'aurc': v['aurc'],
            'risk_at_80': v['risk_at_80'],
            'risk_at_90': v['risk_at_90'],
            'risk_at_95': v['risk_at_95'],
            'total_errors': v['total_errors'],
            'hc99_errors': v['high_confidence']['errors'],
            'hc99_predictions': v['high_confidence']['predictions'],
            'hc95_errors': int(hc95.sum()),
            'hc95_predictions': int((probs.max(axis=1) >= 0.95).sum()),
        })
        blind_arrays[seed][name]['errors'][dom_idx] = decisions['errors'][0]
        blind_arrays[seed][name]['scores'][dom_idx] = sc


def _assert_frozen_weights(before_state: dict[str, torch.Tensor], model: torch.nn.Module, label: str) -> None:
    for key, val in model.state_dict().items():
        if not torch.equal(before_state[key], val.cpu()):
            raise RuntimeError(f'Frozen model weights/BN modified during blind inference: {label} ({key})')


def _verify_frozen_gate(frozen_calib: dict, calib_key: str, ckpt_sha: str, gates: dict) -> None:
    if calib_key not in frozen_calib:
        return
    expected = frozen_calib[calib_key]
    if expected['checkpoint_sha256'] != ckpt_sha:
        raise ValueError(f'Checkpoint SHA-256 mismatch for {calib_key}')
    exp_gate = expected['gates']['sirc_norm']
    act_gate = gates['sirc_norm']
    if abs(act_gate['a'] - exp_gate['a']) > 1e-12 or abs(act_gate['b'] - exp_gate['b']) > 1e-12:
        raise ValueError(f'SIRC-Norm gate drift for {calib_key}: {act_gate} vs {exp_gate}')


def evaluate_blind_round27(
    blind_dir: Path = DEFAULT_BLIND_DIR,
    runs_dir: Sequence[Path] = DEFAULT_RUNS,
    output_dir: Path = DEFAULT_OUT,
    frozen_summary_path: Path = DEFAULT_FROZEN_SUMMARY,
    seeds: Sequence[int] = ALLOWED_SEEDS,
    bootstrap_repeats: int = 2000,
    bootstrap_seed: int = 20261205,
) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and (output_dir / 'summary.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed single-shot blind evaluation: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    gpu_settings()
    split_path = SOURCES / 'split-manifest.json'
    partitions = verify_split(read_json(split_path))
    train_ids = np.asarray(partitions['train'], np.int64)
    val_ids = np.asarray(partitions['validation'], np.int64)

    cifar_train = CIFAR10(ROOT / 'data', train=True, download=False)
    train_targets_all = np.asarray(cifar_train.targets, np.int64)
    train_pixels = np.ascontiguousarray(cifar_train.data[train_ids].transpose(0, 3, 1, 2))
    val_pixels = np.ascontiguousarray(cifar_train.data[val_ids].transpose(0, 3, 1, 2))
    train_targets = train_targets_all[train_ids]

    _, clean_ids, clean_targets, clean_groups = domain_rows('cifar-clean')
    blind_nchw, blind_hashes = verify_and_load_blind_domains(blind_dir, clean_targets)

    frozen_calib = {}
    if Path(frozen_summary_path).is_file():
        frozen_calib = read_json(Path(frozen_summary_path)).get('calibration', {})

    rows: list[dict] = []
    blind_arrays = {
        s: {
            m: {
                'errors': np.zeros((len(BLIND_DOMAINS), len(clean_ids)), dtype=bool),
                'scores': np.zeros((len(BLIND_DOMAINS), len(clean_ids)), dtype=np.float64),
            }
            for m in BLIND_METHODS
        }
        for s in seeds
    }
    checkpoint_hashes: dict[str, str] = {}
    calibration: dict[str, dict] = {}

    with WakeGuard():
        for s in seeds:
            group = (s - 42) // 100

            # 1. Round 16 MSP + Deep Ensemble (main + aux-A + aux-B)
            member_specs = [
                ('main', TRAINING / f'group-{group}/main-{s}/best.pt'),
                ('aux_a', TRAINING / f'group-{group}/aux-A-{s + 1}/best.pt'),
                ('aux_b', TRAINING / f'group-{group}/aux-B-{s + 2}/best.pt'),
            ]
            member_models = []
            member_befores = []
            for role, ckpt_path in member_specs:
                checkpoint_hashes[f'r16_{role}_seed_{s}'] = digest(ckpt_path)
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
                model = build_classifier().to('cuda').eval().requires_grad_(False)
                model.load_state_dict(ckpt['model_state_dict'], strict=True)
                member_models.append(model)
                member_befores.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            for dom_idx, dom_name in enumerate(BLIND_DOMAINS):
                dom_x = blind_nchw[dom_name]
                member_logits = [predict(m, dom_x, batch_size=256, pooled=False)[0] for m in member_models]
                msp_probs = softmax(member_logits[0].astype(np.float64), axis=-1)
                ens_probs = mean_member_probabilities(np.stack(member_logits, axis=0))
                _record_blind_rows(rows, blind_arrays, s, dom_idx, dom_name, clean_ids, clean_targets,
                                   msp_probs, {'r16_msp': 1.0 - msp_probs.max(axis=1)})
                _record_blind_rows(rows, blind_arrays, s, dom_idx, dom_name, clean_ids, clean_targets,
                                   ens_probs, {'r16_ensemble': 1.0 - ens_probs.max(axis=1)})

            for (role, _), model, before in zip(member_specs, member_models, member_befores):
                _assert_frozen_weights(before, model, f'r16_{role}_seed_{s}')

            # 2. Round 16 Original SURE + SIRC-Norm
            sure_ckpt_path = ROUND16_TRAINING / f'seed-{s}/best.pt'
            sure_sha = digest(sure_ckpt_path)
            checkpoint_hashes[f'r16_sure_seed_{s}'] = sure_sha
            ckpt = torch.load(sure_ckpt_path, map_location='cpu', weights_only=True)
            sure_model = build_sure().to('cuda').eval().requires_grad_(False)
            sure_model.load_state_dict(ckpt['model_state_dict'], strict=True)
            sure_before = {k: v.detach().cpu().clone() for k, v in sure_model.state_dict().items()}

            _, train_feats = predict(sure_model, train_pixels, batch_size=256, pooled=True)
            centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)
            _, val_feats = predict(sure_model, val_pixels, batch_size=256, pooled=True)
            val_shifts = sirc_shift_scores(val_feats, centroids)
            gates = {k: calibrate_sirc_gate(v) for k, v in val_shifts.items()}
            _verify_frozen_gate(frozen_calib, f'r16_sure_seed_{s}', sure_sha, gates)
            calibration[f'r16_sure_seed_{s}'] = {'checkpoint_sha256': sure_sha, 'gates': gates}

            for dom_idx, dom_name in enumerate(BLIND_DOMAINS):
                logits, feats = predict(sure_model, blind_nchw[dom_name], batch_size=256, pooled=True)
                probs = softmax(logits.astype(np.float64), axis=-1)
                shifts = sirc_shift_scores(feats, centroids)
                _record_blind_rows(
                    rows, blind_arrays, s, dom_idx, dom_name, clean_ids, clean_targets, probs,
                    {
                        'r16_sure': 1.0 - probs.max(axis=1),
                        'r16_sure_sirc_norm': sirc_risk_scores(
                            probs, shifts['sirc_norm'], gates['sirc_norm']['a'], gates['sirc_norm']['b']
                        ),
                    },
                )
            _assert_frozen_weights(sure_before, sure_model, f'r16_sure_seed_{s}')

            # 3. Round 27 sure_apr (M1 Clean-APR + M2 SIRC-Norm)
            apr_dir = _resolve_run_dir(runs_dir, 'sure_apr', s)
            apr_ckpt_path = apr_dir / 'best.pt'
            apr_sha = digest(apr_ckpt_path)
            checkpoint_hashes[f'sure_apr_seed_{s}'] = apr_sha
            ckpt = torch.load(apr_ckpt_path, map_location='cpu', weights_only=True)
            apr_model = build_variant_model('sure_apr').to('cuda').eval().requires_grad_(False)
            apr_model.load_state_dict(ckpt['model_state_dict'], strict=True)
            apr_before = {k: v.detach().cpu().clone() for k, v in apr_model.state_dict().items()}

            _, train_feats = predict(apr_model, train_pixels, batch_size=256, pooled=True)
            centroids = fit_clean_centroids(train_feats, train_targets, num_classes=10)
            _, val_feats = predict(apr_model, val_pixels, batch_size=256, pooled=True)
            val_shifts = sirc_shift_scores(val_feats, centroids)
            gates = {k: calibrate_sirc_gate(v) for k, v in val_shifts.items()}
            _verify_frozen_gate(frozen_calib, f'sure_apr_seed_{s}', apr_sha, gates)
            calibration[f'sure_apr_seed_{s}'] = {'checkpoint_sha256': apr_sha, 'gates': gates}

            for dom_idx, dom_name in enumerate(BLIND_DOMAINS):
                logits, feats = predict(apr_model, blind_nchw[dom_name], batch_size=256, pooled=True)
                probs = softmax(logits.astype(np.float64), axis=-1)
                shifts = sirc_shift_scores(feats, centroids)
                _record_blind_rows(
                    rows, blind_arrays, s, dom_idx, dom_name, clean_ids, clean_targets, probs,
                    {
                        'sure_apr_msp': 1.0 - probs.max(axis=1),
                        'sure_apr_sirc_norm': sirc_risk_scores(
                            probs, shifts['sirc_norm'], gates['sirc_norm']['a'], gates['sirc_norm']['b']
                        ),
                    },
                )
            _assert_frozen_weights(apr_before, apr_model, f'sure_apr_seed_{s}')
            print(json.dumps({'event': 'round27_blind_seed_done', 'seed': s}), flush=True)

    summary_table = {'blind_12_macro': {}}
    high_confidence_totals = {'blind_12_macro': {}}
    for m in BLIND_METHODS:
        sub = [r for r in rows if r['method'] == m]
        summary_table['blind_12_macro'][m] = {
            k: float(np.mean([r[k] for r in sub]))
            for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'aurc', 'risk_at_80', 'risk_at_90', 'risk_at_95')
        }
        hc99_e = int(sum(r['hc99_errors'] for r in sub))
        hc99_p = int(sum(r['hc99_predictions'] for r in sub))
        hc95_e = int(sum(r['hc95_errors'] for r in sub))
        hc95_p = int(sum(r['hc95_predictions'] for r in sub))
        high_confidence_totals['blind_12_macro'][m] = {
            'events': int(len(sub) * len(clean_ids)),
            'hc99_errors': hc99_e,
            'hc99_predictions': hc99_p,
            'hc99_error_rate': (hc99_e / hc99_p) if hc99_p else None,
            'hc95_errors': hc95_e,
            'hc95_predictions': hc95_p,
            'hc95_error_rate': (hc95_e / hc95_p) if hc95_p else None,
        }

    per_corruption = {}
    for dom in BLIND_DOMAINS:
        per_corruption[dom] = {}
        for m in BLIND_METHODS:
            sub = [r for r in rows if r['method'] == m and r['domain'] == dom]
            per_corruption[dom][m] = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ('accuracy', 'ece_15_bins', 'error_auroc', 'risk_at_90')
            }

    paired_bootstrap = {}
    bases = ('r16_sure', 'r16_ensemble', 'r16_msp', 'r16_sure_sirc_norm')
    for cand in ('sure_apr_msp', 'sure_apr_sirc_norm'):
        for base in bases:
            paired_bootstrap[f'{cand}_minus_{base}'] = _paired_group_bootstrap_diff(
                clean_ids, clean_targets, clean_groups, blind_arrays,
                candidate=cand, baseline=base,
                repeats=bootstrap_repeats, seed=bootstrap_seed,
            )
    paired_bootstrap['sure_apr_sirc_norm_minus_sure_apr_msp'] = _paired_group_bootstrap_diff(
        clean_ids, clean_targets, clean_groups, blind_arrays,
        candidate='sure_apr_sirc_norm', baseline='sure_apr_msp',
        repeats=bootstrap_repeats, seed=bootstrap_seed,
    )

    write_csv(output_dir / 'metrics.csv', rows)
    summary = {
        'kind': 'round27-phase2-confirmatory-blind-eval-v1',
        'evaluation_protocol': 'single_shot_zero_retraining',
        'seeds': list(seeds),
        'methods': list(BLIND_METHODS),
        'corruptions': list(BLIND_CORRUPTIONS),
        'domains': list(BLIND_DOMAINS),
        'blind_data_dir': str(Path(blind_dir).resolve().relative_to(ROOT.resolve()).as_posix()),
        'blind_file_sha256': blind_hashes,
        'checkpoint_sha256': checkpoint_hashes,
        'calibration': calibration,
        'summary_table': summary_table,
        'high_confidence_totals': high_confidence_totals,
        'per_corruption': per_corruption,
        'paired_bootstrap_blind_12': paired_bootstrap,
        'bootstrap_repeats': bootstrap_repeats,
        'bootstrap_seed': bootstrap_seed,
    }
    write_json(output_dir / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blind-dir', type=Path, default=DEFAULT_BLIND_DIR)
    parser.add_argument('--runs', type=Path, nargs='+', default=list(DEFAULT_RUNS))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--frozen-summary', type=Path, default=DEFAULT_FROZEN_SUMMARY)
    parser.add_argument('--seeds', type=int, nargs='+', choices=ALLOWED_SEEDS, default=list(ALLOWED_SEEDS))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    summary = evaluate_blind_round27(
        blind_dir=args.blind_dir,
        runs_dir=args.runs,
        output_dir=args.output,
        frozen_summary_path=args.frozen_summary,
        seeds=tuple(args.seeds),
        bootstrap_repeats=args.bootstrap_repeats,
    )
    print(json.dumps({
        'blind_12_macro': summary['summary_table']['blind_12_macro'],
        'sure_apr_sirc_norm_minus_r16_sure': summary['paired_bootstrap_blind_12']['sure_apr_sirc_norm_minus_r16_sure'],
        'sure_apr_sirc_norm_minus_r16_ensemble': summary['paired_bootstrap_blind_12']['sure_apr_sirc_norm_minus_r16_ensemble'],
    }, indent=2))


if __name__ == '__main__':
    main()
