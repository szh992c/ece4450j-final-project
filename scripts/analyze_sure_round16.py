"""Report the two-seed expansion gate or fixed five-seed paired statistics."""

import argparse
from fractions import Fraction
from pathlib import Path

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_csv, write_json
from src.round14_data import read_json
from src.round16_evaluation import METHODS, VIEWS, development_gate
from src.round16_execution import ROOT, DOCS, bindings, start, complete, completed, load_npz
from src.round16_statistics import analyze


def screening(evaluation, output, audits):
    dirs = [Path(evaluation).resolve() / 'selection' / f'group-{g}' for g in (1, 2)]
    audit_dirs = [Path(audits).resolve() / 'selection' / f'group-{g}' for g in (1, 2)]
    summaries = [completed(d) for d in dirs]
    audit_summaries = [completed(d) for d in audit_dirs]
    if any((s['domain'], s['group'], s['seed']) != ('selection', g, 100 * g + 42)
           for g, s in enumerate(summaries, 1)):
        raise ValueError('Screening requires the two seed-matched selection evaluations.')
    for directory, audit_directory, summary, audit in zip(dirs, audit_dirs, summaries, audit_summaries):
        if (not audit['pass'] or audit['seed'] != summary['seed'] or audit['domain'] != 'selection'
                or read_json(audit_directory / 'config.json')['evaluation_summary_sha256'] != digest(directory / 'summary.json')):
            raise ValueError('Each development result needs its matching independent audit.')
    config = {'kind': 'round16-two-seed-screening-v1',
              'evaluation_summaries': {d.relative_to(ROOT).as_posix(): digest(d / 'summary.json') for d in dirs},
              'independent_audits': {d.relative_to(ROOT).as_posix(): digest(d / 'summary.json') for d in audit_dirs},
              'source_sha256': bindings([Path(__file__), ROOT / 'src/round16_evaluation.py', DOCS / 'plan.md'])}
    if (Path(output) / 'summary.json').exists():
        return completed(output, config)
    t = start(output, config)
    gate = development_gate([s['metrics'] for s in summaries])
    # Derive the decision from exact counts so equality at the cutoff passes.
    risks, accuracies = [], []
    for directory in dirs:
        points = {}
        for name in ('MSP', 'SURE'):
            rows, _ = load_npz(directory / f'{name}-decisions.npz')
            errors, accepted = rows['errors'], rows['ranked_accepted'][:, 1]
            risk = sum(Fraction(int(e[a].sum()), int(a.sum())) for e, a in zip(errors, accepted)) / 2
            accuracy = Fraction(int((~errors[0]).sum()), len(errors[0]))
            points[name] = risk, accuracy
        risks.append(points['SURE'][0] - points['MSP'][0])
        accuracies.append(points['SURE'][1] - points['MSP'][1])
    mean_m, mean_accuracy = sum(risks) / 2, sum(accuracies) / 2
    risk_pass, accuracy_pass = mean_m <= Fraction(-2, 1000), mean_accuracy >= Fraction(-1, 1000)
    gate.update(M_delta_per_seed=list(map(float, risks)), clean_accuracy_delta_per_seed=list(map(float, accuracies)),
                mean_M_delta=float(mean_m), mean_clean_accuracy_delta=float(mean_accuracy),
                risk_pass=risk_pass, accuracy_pass=accuracy_pass, expand=risk_pass and accuracy_pass,
                exact_mean_deltas={'M': str(mean_m), 'clean_accuracy': str(mean_accuracy)})
    write_json(Path(output) / 'gate.json', gate)
    rows = []
    for summary, audit in zip(summaries, audit_summaries):
        for method in METHODS:
            for view in VIEWS:
                point = summary['metrics'][method][view]
                rows.append({'seed': summary['seed'], 'method': method, 'view': view, 'samples': summary['samples'],
                             'M': summary['metrics'][method]['M'],
                             **{metric: point[metric] for metric in ('accuracy', 'risk_at_80', 'risk_at_90', 'risk_at_95', 'aurc')},
                             'high_confidence_predictions': point['high_confidence']['predictions'],
                             'high_confidence_errors': point['high_confidence']['errors'],
                             'high_confidence_accepted_errors_at_90': point['high_confidence']['accepted_errors_at_90'],
                             **audit['prediction_changes_vs_msp'][method][view]})
    write_csv(Path(output) / 'development-metrics.csv', rows)
    result = {'kind': config['kind'], 'gate': gate, 'expand': gate['expand'],
              'points': [s['metrics'] for s in summaries], 'historical_data_only': True}
    return complete(Path(output), result, t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screening', action='store_true')
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--audits', type=Path)
    p.add_argument('--domain', default='cinic-valid')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.screening and args.audits is None:
        p.error('--screening requires --audits')
    print(screening(args.evaluation, args.output, args.audits) if args.screening
          else analyze(args.domain, args.evaluation, args.output), flush=True)


if __name__ == '__main__':
    main()
