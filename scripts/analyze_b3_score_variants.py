"""Fixed-answer ensemble scoring experiment; all inputs are frozen predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analyze_b3_fixed_answer import COVERAGES, answer_metrics, softmax, tie_keys
from scripts.analyze_b3_member_scaling import bootstrap_counts
from scripts.report_b3_ensemble import verify_audited_run
from src.evaluate_baselines import write_csv, write_json
from src.experiment_utils import Trajectory, finalize

SEEDS = (42, 43, 44)
GROUPS = ('single', 'A', 'B', 'C', 'D')


def bootstrap_risk(errors, scores, keys, counts):
    order = np.lexsort((keys, scores))
    weights = counts[:, order]
    cumulative = np.cumsum(weights, axis=1)
    mistakes = np.cumsum(weights * errors[order], axis=1)
    cutoff = np.ceil(counts.sum(axis=1) * .9).astype(int)
    boundary = (cumulative >= cutoff[:, None]).argmax(axis=1)
    row = np.arange(len(counts))
    excess = cumulative[row, boundary] - cutoff
    return (mistakes[row, boundary] - excess * errors[order[boundary]]) / cutoff


def scores_for(probabilities, principal):
    n = probabilities.shape[1]
    answer = probabilities[principal].argmax(axis=1)
    index = np.arange(n)
    full = probabilities.mean(axis=0)
    external = np.delete(probabilities, principal, axis=0).mean(axis=0)
    def margin(q):
        competitors = q.copy()
        competitors[index, answer] = -np.inf
        return competitors.max(axis=1) - q[index, answer]
    return answer, {'single': 1 - probabilities[principal, index, answer],
                    'A': 1 - full[index, answer], 'B': 1 - external[index, answer],
                    'C': margin(full), 'D': margin(external)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/evaluation-v3'))
    parser.add_argument('--audit', type=Path, default=Path('outputs/experiments/b3-ensemble/runs/b3-ensemble-20261117-161741/audit-verified-v2'))
    parser.add_argument('--output', type=Path, default=Path('outputs/experiments/b3-ensemble/analysis/b3-score-variants-20261202-v1'))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261202)
    args = parser.parse_args()
    if args.bootstrap_repeats < 1:
        raise ValueError('bootstrap repeats must be positive')
    audit, _ = verify_audited_run(args.run, args.audit)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    trajectory = Trajectory(args.output)
    trajectory.add('started', source=str(args.run), bootstrap_seed=args.bootstrap_seed)
    conditions = audit['conditions']
    items, rows, diagnostics = {}, [], []
    reference_ids = reference_targets = None
    for condition in conditions:
        with np.load(args.run / condition / 'records.npz', allow_pickle=False) as data:
            ids, targets = data['original_image_id'].copy(), data['targets'].copy()
            probs = softmax(data['member_logits'])
            np.testing.assert_allclose(probs.mean(axis=0), data['mean_probabilities'], atol=5e-16, rtol=0)
        if reference_ids is None:
            reference_ids, reference_targets = ids, targets
        else:
            np.testing.assert_array_equal(ids, reference_ids)
            np.testing.assert_array_equal(targets, reference_targets)
        keys = tie_keys(ids)
        items[condition] = {}
        all_scores, all_predictions, all_masks = [], [], []
        for principal, seed in enumerate(SEEDS):
            answer, scores = scores_for(probs, principal)
            errors = answer != targets
            confidence = probs[principal, np.arange(len(ids)), answer]
            consensus = np.all(probs.argmax(axis=2) == answer[None, :], axis=0)
            metrics, masks = {}, {}
            for group in GROUPS:
                metric_confidence = confidence if group in ('C', 'D') else 1 - scores[group]
                m, accepted = answer_metrics(ids, targets, answer, metric_confidence, scores[group], keys, COVERAGES)
                if group in ('C', 'D'):
                    m['ece_15_bins'] = None
                metrics[group], masks[group] = m, accepted[1]
                assert masks[group].sum() == 9000
                rows.append({'condition': condition, 'seed': seed, 'group': group, **m})
                all_scores.append(scores[group]); all_masks.append(masks[group])
            all_predictions.append(answer)
            for group in GROUPS:
                for threshold in (0., .95, .99):
                    for subset, select in (('all', np.ones(len(ids), dtype=bool)), ('consensus', consensus), ('disagreement', ~consensus)):
                        selected = errors & (confidence >= threshold) & select
                        base, current = masks['A'], masks[group]
                        new = int((selected & base & ~current).sum())
                        released = int((selected & ~base & current).sum())
                        rejected = int((selected & ~current).sum())
                        assert rejected - int((selected & ~base).sum()) == new - released
                        diagnostics.append({'condition': condition, 'seed': seed, 'group': group,
                            'threshold': threshold, 'subset': subset, 'errors': int(selected.sum()),
                            'rejected': rejected, 'new_intercepted': new, 'new_released': released})
            items[condition][seed] = {'scores': scores, 'errors': errors, 'metrics': metrics}
        np.savez_compressed(args.output / f'{condition}-decisions.npz', ids=ids, targets=targets,
                            predictions=np.stack(all_predictions), scores=np.stack(all_scores),
                            accepted=np.stack(all_masks), group_names=np.array(GROUPS))
        print(f'completed {condition}', flush=True)
    write_csv(args.output / 'metrics.csv', rows)
    write_csv(args.output / 'diagnostics.csv', diagnostics)
    comparisons = {'B-A': ('B', 'A'), 'C-A': ('C', 'A'), 'D-B': ('D', 'B'), 'D-A': ('D', 'A')}
    draws = np.empty((args.bootstrap_repeats, len(conditions), len(SEEDS), len(comparisons)))
    reference_keys = tie_keys(reference_ids)
    for start, size, counts in bootstrap_counts(reference_targets, args.bootstrap_repeats, args.bootstrap_seed):
        for ci, condition in enumerate(conditions):
            for si, seed in enumerate(SEEDS):
                item = items[condition][seed]
                risks = {}
                for g in ('A', 'B', 'C', 'D'):
                    risks[g] = bootstrap_risk(item['errors'], item['scores'][g], reference_keys, counts)
                for di, (higher, lower) in enumerate(comparisons.values()):
                    draws[start:start + size, ci, si, di] = risks[higher] - risks[lower]
    np.savez_compressed(args.output / 'bootstrap.npz', draws=draws, conditions=np.array(conditions), comparisons=np.array(list(comparisons)), seeds=np.array(SEEDS))
    write_json(args.output / 'intervals.json', {name: {'clean': np.quantile(draws[:, conditions.index('clean'), :, di].mean(axis=1), [.025, .975]).tolist(),
        'corruption': np.quantile(draws[:, [i for i,c in enumerate(conditions) if c != 'clean'], :, di].mean(axis=(1,2)), [.025, .975]).tolist()}
        for di, name in enumerate(comparisons)})
    from scripts.report_b3_score_variants import build_report
    report_summary = build_report(args.output, args.run, args.audit)
    finalize(args.output, {'kind': 'b3-fixed-answer-score-variants', 'pass': report_summary['pass'],
             'source_run': str(args.run), 'source_audit': str(args.audit),
             'bootstrap_repeats': args.bootstrap_repeats, 'bootstrap_seed': args.bootstrap_seed,
             'historical_test_extension': True, 'new_training_or_gpu_inference': False,
             'audit': report_summary}, trajectory)
    print('bootstrap complete', flush=True)


if __name__ == '__main__':
    main()
