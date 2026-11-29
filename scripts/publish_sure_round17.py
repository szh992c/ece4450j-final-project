"""Copy compact, verified round17 evidence into the existing experiment docs."""

import argparse
import os
from pathlib import Path

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round14_data import read_json
from src.round17_execution import ROOT, DOCS, bounded, completed


def publish(run_root):
    run_root = bounded(run_root)
    status = read_json(run_root / 'status.json')
    delivery = run_root / 'delivery'
    result = completed(delivery)
    if status['state'] != 'complete' or status['delivery_summary_sha256'] != digest(delivery / 'summary.json'):
        raise ValueError('Publication requires the completed, matching round17 delivery.')
    output = DOCS / 'evidence'
    output.mkdir(parents=True, exist_ok=True)
    copies = {}
    paths = [(delivery / name, name) for name in ('metrics.csv', 'training.csv', 'paired-intervals.csv', 'cost.csv',
                                                 'pilot-gate.json', 'pilot-ablation.png', 'pilot-training-curves.png',
                                                 'summary.json')]
    if (delivery / 'full-gate.json').exists():
        paths.append((delivery / 'full-gate.json', 'full-gate.json'))
    paths += [(run_root / 'budget/budget.json', 'budget.json'),
              (run_root / 'verification/summary.json', 'verification.json'),
              (run_root / 'verification/bn-controls.json', 'bn-controls.json'),
              (run_root / 'pilot/statistics/validation/summary.json', 'pilot-statistics.json'),
              (run_root / 'pilot/audits/statistics/validation/summary.json', 'bootstrap-audit.json'),
              (run_root / 'smoke/recovery-audit/summary.json', 'recovery-audit.json')]
    paths.extend((run_root / phase / 'audits/cost' / f'seed-{seed}/summary.json', f'{phase}-cost-audit-{seed}.json')
                 for phase in (('pilot', 'full') if result['full_training_runs'] else ('pilot',)) for seed in (142, 242))
    for source, name in paths:
        destination = output / name
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise FileExistsError(f'Existing published evidence has different bytes: {destination}')
        destination.write_bytes(source.read_bytes())
        if digest(destination) != digest(source):
            raise ValueError('Published compact evidence does not match its sealed source.')
        copies[name] = {'source': source.relative_to(ROOT).as_posix(), 'sha256': digest(source), 'bytes': source.stat().st_size}
    report_source = delivery / 'results.md'
    text = report_source.read_text(encoding='utf-8')
    original_plan_link = Path(os.path.relpath(DOCS / 'plan.md', delivery)).as_posix()
    original_research_link = Path(os.path.relpath(ROOT / 'docs/research/sure-extensions-and-prior-art.md', delivery)).as_posix()
    text = text.replace(f'({original_plan_link})', '(plan.md)').replace(f'({original_research_link})', '(../../research/sure-extensions-and-prior-art.md)')
    for _, name in paths:
        text = text.replace(f'({name})', f'(evidence/{name})')
    report_path = DOCS / 'results.md'
    if report_path.exists() and report_path.read_text(encoding='utf-8') != text:
        raise FileExistsError('Existing round17 public report differs from the verified delivery.')
    report_path.write_text(text, encoding='utf-8')
    binding = {'schema': 'round17-public-report-binding-v1', 'delivery_summary_sha256': digest(delivery / 'summary.json'),
               'source_report_sha256': digest(report_source), 'public_report_sha256': digest(report_path),
               'only_relative_links_rebound': True, 'copies': copies,
               'training_runs': result['pilot_training_runs'] + result['full_training_runs'],
               'complete': True}
    write_json(DOCS / 'report-binding.json', binding)
    print({'published_evidence_files': len(copies), 'report': report_path.relative_to(ROOT).as_posix()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    publish(args.run)
