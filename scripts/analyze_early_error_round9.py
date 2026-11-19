"""Read frozen round-nine predictions and produce auditable tables and charts."""

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.early_error import budget_acceptance
from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.asset_paths import bound_digest, resolve_asset
from src.experiment_utils import Trajectory, finalize, verify_run
from scripts.run_early_error_round9 import VIEWS, arrays, final_cutoff, pair_metrics, policy_point
from src.final_protocol import load_protocol


def original_protocol(run, protocol_path=None):
    path = (Path(__file__).resolve().parents[1]/'outputs/final-protocol-v1.json'
            if protocol_path is None else Path(protocol_path).resolve())
    workspace = Path(__file__).absolute().parents[1]
    if protocol_path is not None and not path.is_relative_to(workspace):
        workspace = Path(run).absolute().parent
    try:
        expected = bound_digest(json.loads((run/'config.json').read_text())['input_sha256'], path, root=workspace)
        path = resolve_asset(path, expected, root=workspace)
    except ValueError as error:
        raise ValueError('Original-threshold protocol changed since the frozen run.') from error
    return path, load_protocol(path)


def analyze(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    summary = verify_run(run)
    output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(output)
    data, predicted = arrays(run/'stage-b/input.npz'), arrays(run/'stage-b/predictions.npz')
    candidates = json.loads((run/'stage-b/candidates.json').read_text())
    baselines = {}
    for method, key in [('RM-Clean', 'full_scores'), ('F-A', 'baseline_A'),
                        ('F-MSP', 'baseline_MSP'), ('F-Margin', 'baseline_Margin')]:
        record = {**data, 'full_scores': data[key]}
        point = policy_point(record, np.zeros_like(data[key]), None, final_cutoff(data[key][0]))
        baselines[method] = {'cutoff': final_cutoff(data[key][0]), **point}
    families = sorted({candidate['family'] for candidate in candidates})
    for family in families:
        if family not in predicted:
            raise ValueError(f'Policy predictions are missing candidate family {family}.')
        baselines[family+'-ranking-only'] = pair_metrics(data['ids'], data['targets'], data['y_error'],
                                                       predicted[family], data['head_logits'])
    protocol_path, protocol = original_protocol(run)
    cutoff = protocol['thresholds']['RM-Clean']['error_score_max']
    baselines['RM-Clean-original-threshold'] = policy_point(data, np.zeros_like(data['full_scores']), None, cutoff)
    baselines['RM-Clean-original-threshold']['cutoff'] = cutoff
    write_json(output/'baseline-comparisons.json', baselines)
    decomposition = []
    rows = []
    for candidate in candidates:
        family = candidate['family']
        for index, view in enumerate(VIEWS):
            n = len(data['ids'])
            early = (np.zeros(n, bool) if candidate['early_cutoff'] is None else
                     predicted[family][index]>=candidate['early_cutoff'])
            baseline = budget_acceptance(data['ids'], data['full_scores'][index], np.zeros(n, bool))
            accepted90 = budget_acceptance(data['ids'], data['full_scores'][index], early)
            accepted = ~early & (data['full_scores'][index]<=candidate['final_cutoff'])
            y = data['y_error'][index]
            decomposition.append({'family': family, 'rho': candidate['rho'], 'view': view,
                'early_already_rejected_by_complete_RM': int((early&~baseline).sum()),
                'new_early_wrong_rejected': int((early&baseline&y).sum()),
                'new_early_correct_rejected': int((early&baseline&~y).sum()),
                'new_wrong_rejected_at90': int((~accepted90&baseline&y).sum()),
                'replacement_wrong_accepted_at90': int((accepted90&~baseline&y).sum()),
                'net_accepted_error_change_at90': int((accepted90&y).sum())-int((baseline&y).sum())})
            for index_id, original_id in enumerate(data['ids']):
                rows.append({'family': family, 'rho': candidate['rho'], 'view': view, 'original_image_id': int(original_id),
                    'true_label': int(data['targets'][index_id]), 'diagnostic_final_prediction': int(data['final_logits'][index].argmax(1)[index_id]),
                    'diagnostic_final_error': bool(y[index_id]), 'early_rejected': bool(early[index_id]),
                    'decision': 'accept' if accepted[index_id] else 'reject',
                    'decision_stage': 'layer3' if early[index_id] else 'final',
                    'deployment_prediction': None if early[index_id] else int(data['final_logits'][index].argmax(1)[index_id]),
                    'early_error_score': float(predicted[family][index,index_id]),
                    'final_error_score': None if early[index_id] else float(data['full_scores'][index,index_id]),
                    'accepted90_offline': bool(accepted90[index_id]), 'simulated_from_diagnostic_forward': True})
    write_json(output/'rejection-decomposition.json', decomposition)
    write_csv(output/'policy-decisions.csv', rows)
    stage_a = json.loads((run/'stage-a/summary.json').read_text())['aggregate']
    names = {'MSP': 'Layer3 MSP', 'D1': 'D1 summary LR', 'D2': 'D2 pooled LR',
             'RM-Clean': 'Final RM-Clean'}
    methods = [key for key in names if key in stage_a]
    labels = [names[key] for key in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axis = axes[0]
    locations = np.arange(len(methods))
    for view_index, view in enumerate(VIEWS):
        axis.bar(locations+(view_index-.5)*.34, [stage_a[m][view]['risk_at_90']*100 for m in methods],
                 width=.34, label=view.title())
    axis.set_xticks(locations, labels, rotation=18, ha='right')
    axis.set_ylabel('Risk at 90% acceptance (%)')
    axis.set_title('Fit grouped folds: mean held-out risks')
    axis.legend()
    axis = axes[1]
    for family in families:
        members = sorted([c for c in candidates if c['family']==family], key=lambda c: c['rho'])
        rhos = [c['rho']*100 for c in members]
        changes = [c['M_delta']*100 if c['M_delta'] is not None else np.nan for c in members]
        axis.plot(rhos, changes, 'o-', label=family+' minus complete RM')
    axis.axhline(-.20, color='tab:green', linestyle='--', label='Required gain: -0.20 pp')
    axis.axhline(0, color='.5', linewidth=.8)
    axis.set_xlabel('Maximum Policy early rejection quota (%)')
    axis.set_ylabel('Mean risk change (percentage points)')
    axis.set_title('Policy selection: all nonzero quotas fail')
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'quality-and-policy.png', dpi=170)
    fig.savefig(output/'quality-and-policy.pdf')
    plt.close(fig)
    trajectory.add('analysis_completed', policy_decision_records=len(rows),
                   source_stop_stage=summary['stop_stage'], new_training=False, new_inference=False)
    sources = {str(p): file_sha256(p) for p in [run/'manifest.json', run/'stage-b/input.npz',
              run/'stage-b/predictions.npz', run/'stage-b/candidates.json', protocol_path, Path(__file__)]}
    write_json(output/'config.json', {'source_sha256': sources, 'analysis_only': True,
        'policy_decisions_are_simulated': True, 'actual_conditional_runtime_quality_not_evaluated': True})
    finalize(output, {'status': 'complete', 'phase': 'round9-analysis', 'policy_decision_records': len(rows),
              'new_independent_confirmation': False, 'new_training': False, 'new_inference': False}, trajectory)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(analyze(args.run, args.output), flush=True)


if __name__=='__main__':
    main()
