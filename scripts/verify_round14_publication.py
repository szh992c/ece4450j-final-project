"""Verify staged publication bytes, repository maintenance and fixed round14 sources."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


root = Path.cwd().resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()


def run(*arguments):
    return subprocess.check_output(['git', *arguments], cwd=root)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


entries = {}
for record in run('ls-files', '--stage', '-z').split(b'\0'):
    if not record:
        continue
    metadata, name = record.split(b'\t', 1)
    mode, object_id, stage = metadata.decode('ascii').split()
    if stage != '0':
        raise ValueError('Publication index has an unresolved merge.')
    entries[name.decode('utf-8')] = {'mode': mode, 'object': object_id}

staged = run('diff', '--cached', '--name-only', '-z').decode('utf-8').split('\0')
staged = [name for name in staged if name]
for name in staged:
    path = Path(name)
    if (path.suffix.lower() in {'.pt', '.pth', '.ckpt', '.joblib', '.npy', '.npz', '.zip', '.log'}
            or path.parts[0] in {'data', 'tmp', '.venv', '.deja'}
            or (path.parts[0] == 'outputs' and name not in {'outputs/README.md', 'outputs/.gitkeep'}
                and not name.startswith('outputs/experiments/shared/audits/'))):
        raise ValueError('Publication stages an excluded large/private artifact: ' + name)

source_config = read(root / 'outputs/experiments/round14/runs/continuation-20261121/config.json')
objects, source_count, fixed_files = {}, 0, 0


def index_bytes(name):
    if name not in entries:
        raise ValueError('A public evidence or source file is absent from the Git index: ' + name)
    object_id = entries[name]['object']
    if object_id not in objects:
        objects[object_id] = run('cat-file', 'blob', object_id)
    return objects[object_id]


for name, expected in source_config['source_sha256'].items():
    if sha(index_bytes(name)) != expected:
        raise ValueError('Staged executable source differs from the formal freeze: ' + name)
    source_count += 1

for name in entries:
    if name.startswith('docs/experiments/round14/') or name in {
            'scripts/plot_round14_evidence.py', 'scripts/publish_round14_evidence.py',
            'scripts/inspect_round14_cost_evidence.py', 'scripts/archive_round14_support.py',
            'scripts/audit_round14_cost_precision.py', 'scripts/publish_round14_precision_evidence.py',
            'tests/round14_supplemental/test_cost_precision.py', 'scripts/inspect_round14_slow_requests.py',
            'scripts/verify_round14_repository.py', 'scripts/verify_round14_publication.py',
            'scripts/archive_repository_materials.ps1'}:
        if sha(index_bytes(name)) != sha((root / name).read_bytes()):
            raise ValueError('Staged public evidence differs from verified working bytes: ' + name)
        fixed_files += 1

binding = read(root / 'docs/experiments/round14/report-binding.json')
docs = root / 'docs/experiments/round14'
copied = 0
for name, point in binding['copies'].items():
    for path in (root / point['source'], docs / name):
        if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Report evidence copy differs from its source: ' + name)
    copied += 1
for name, expected in binding['figures'].items():
    if sha((docs / name).read_bytes()) != expected:
        raise ValueError('A bound report figure changed: ' + name)
for name, field in [('results.md', 'results_sha256'), ('review.md', 'review_sha256')]:
    if sha((docs / name).read_bytes()) != binding[field]:
        raise ValueError('Final report text changed: ' + name)

publication = read(docs / 'delivery/publication-binding.json')
support_map = read(docs / 'recovery-map-support.json')


def retained_source(name):
    direct = root / name
    if direct.exists():
        return direct
    for mapping in support_map['mappings']:
        source = mapping['source'].rstrip('/')
        if name == source or name.startswith(source + '/'):
            return root / (mapping['destination'] + name[len(source):])
    return direct


for name, point in publication['copies'].items():
    for path in (retained_source(point['source']), docs / 'delivery' / name):
        if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Delivery evidence copy differs from its source: ' + name)
    copied += 1
if sha((docs / 'delivery/README.md').read_bytes()) != publication['readme_sha256']:
    raise ValueError('Public delivery README differs from its binding.')
if sha((docs / 'delivery/raw-numerical-crosscheck.json').read_bytes()) != publication['raw_numerical_crosscheck_sha256']:
    raise ValueError('Public raw numerical crosscheck differs from its publication binding.')
sleep_evidence = read(docs / 'delivery/windows-sleep-evidence.json')
cost_duration = read(docs / 'delivery/observed-cost-duration.json')
if (sleep_evidence['original_observation_sha256'] != sha((docs / 'delivery/observed-cost-duration.json').read_bytes())
        or sleep_evidence['original_raw_csv_sha256'] != cost_duration['raw_cost_csv_sha256']
        or sha((root / cost_duration['raw_cost_csv']).read_bytes()) != cost_duration['raw_cost_csv_sha256']
        or sleep_evidence['wake']['selected_event_data']['SleepEntered'] != 'true'
        or sleep_evidence['formal_timing_data_modified'] is not False
        or sleep_evidence['power_settings_modified'] is not False
        or abs(sleep_evidence['sleep_seconds'] -
               int(sleep_evidence['wake']['selected_event_data']['SleepDurationInUs']) / 1e6) > 1e-9
        or abs(sleep_evidence['observed_request_seconds'] - cost_duration['long_request_seconds']) > 1e-9
        or abs(sleep_evidence['difference_seconds'] -
               (sleep_evidence['sleep_seconds'] - sleep_evidence['observed_request_seconds'])) > 1e-9):
    raise ValueError('Published Windows sleep evidence is detached from its observed original request.')
training_sleep = read(docs / 'delivery/windows-training-sleep-evidence.json')
training_observation = read(docs / 'delivery/observed-training-duration-544.json')
if (training_sleep['original_observation_sha256'] != sha((docs / 'delivery/observed-training-duration-544.json').read_bytes())
        or sha((root / training_sleep['original_trajectory']).read_bytes()) != training_sleep['original_trajectory_sha256']
        or training_sleep['original_training_data_modified'] is not False
        or training_sleep['wake']['selected_event_data']['SleepEntered'] != 'true'
        or abs(training_sleep['sleep_seconds'] -
               int(training_sleep['wake']['selected_event_data']['SleepDurationInUs']) / 1e6) > 1e-9
        or abs(training_sleep['epoch_seconds'] - training_observation['epoch_seconds']) > 1e-9):
    raise ValueError('Published training sleep evidence is detached from the retained original epoch.')
curve_binding = read(docs / 'curves/plot-binding.json')
for data in (publication, curve_binding):
    if sha(index_bytes(data['source_script'])) != data['source_script_sha256']:
        raise ValueError('Public export script is not bound to its staged source.')
for name, point in curve_binding['output_files'].items():
    path = docs / 'curves' / name
    if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
        raise ValueError('Published curve changed after its independent reconstruction: ' + name)
if (curve_binding['evaluation_summary_sha256'] != sha(
        (root / 'outputs/experiments/round14/runs/evaluation-20261121/summary.json').read_bytes())
        or curve_binding['evaluation_audit_summary_sha256'] != sha(
        (root / 'outputs/experiments/round14/audits/formal-20261121/evaluation/summary.json').read_bytes())):
    raise ValueError('Published curve is detached from its passing formal evaluation audit.')
support_binding = read(docs / 'support-evidence/publication-binding.json')
for name, point in support_binding['copies'].items():
    for path in (root / point['source'], docs / 'support-evidence' / name):
        if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Public support archive evidence differs from its source: ' + name)
    copied += 1
if sha(index_bytes(support_binding['source_script'])) != support_binding['source_script_sha256']:
    raise ValueError('Supplementary archive script is not bound to its staged source.')
for name, field in [('recovery-map-support.json', 'recovery_map_support_sha256'),
                    ('archives-support.md', 'archives_support_sha256')]:
    if sha((docs / name).read_bytes()) != support_binding[field]:
        raise ValueError('Supplementary archive navigation differs from its binding.')
cost_observation_binding = read(docs / 'cost-observations/publication-binding.json')
if sha(index_bytes(cost_observation_binding['source_script'])) != cost_observation_binding['source_script_sha256']:
    raise ValueError('Cost observation script differs from its staged source binding.')
for name, point in cost_observation_binding['files'].items():
    path = docs / 'cost-observations' / name
    if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
        raise ValueError('Cost observation public file differs from its source binding.')
observations = read(docs / 'cost-observations/observations.json')
for name, expected in observations['raw_block_csv_sha256'].items():
    if sha((root / name).read_bytes()) != expected:
        raise ValueError('Cost observation is detached from its original retained raw block: ' + name)
if (len(observations['raw_block_csv_sha256']) != 100
        or observations['formal_data_changed'] is not False
        or observations['new_timing'] is not False or observations['new_bootstrap'] is not False
        or observations['cost_summary_sha256'] != sha(
        (root / 'outputs/experiments/round14/runs/cost-20261121/summary.json').read_bytes())
        or observations['cost_audit_summary_sha256'] != sha(
        (root / 'outputs/experiments/round14/audits/formal-20261121/cost/summary.json').read_bytes())):
    raise ValueError('Cost observations must preserve the complete passing formal workload.')

precision_binding = read(docs / 'cost-precision/publication-binding.json')
if sha(index_bytes(precision_binding['source_script'])) != precision_binding['source_script_sha256']:
    raise ValueError('Precision evidence publisher differs from its staged source binding.')
for name, point in precision_binding['copies'].items():
    for path in (retained_source(point['source']), docs / 'cost-precision' / name):
        if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Public precision evidence differs from its retained source: ' + name)
    copied += 1
if sha((docs / 'cost-precision/README.md').read_bytes()) != precision_binding['readme_sha256']:
    raise ValueError('Public precision README differs from its publication binding.')
precision_audit = read(docs / 'cost-precision/compensated-audit.json')
precision_regression = read(docs / 'cost-precision/regression.json')
if (precision_binding['cost_audit_summary_sha256'] != observations['cost_audit_summary_sha256']
        or precision_binding['cost_summary_sha256'] != observations['cost_summary_sha256']
        or precision_binding['formal_source_files_changed'] is not False
        or precision_binding['experiment_gates_changed'] is not False
        or precision_binding['new_timing'] is not False
        or precision_audit['pass'] is not True or precision_audit['requests_recomputed'] != 2088000
        or precision_audit['auditor_sha256'] != sha(index_bytes('scripts/audit_round14_cost_precision.py'))
        or precision_audit['reference_auditor_sha256'] != source_config['source_sha256']['scripts/audit_pipeline_cost_round14.py']
        or precision_regression['pass'] is not True or precision_regression['tests_run'] != 2
        or precision_regression['source_sha256']['tests/round14_supplemental/test_cost_precision.py'] !=
           sha(index_bytes('tests/round14_supplemental/test_cost_precision.py'))):
    raise ValueError('Precision evidence must bind the complete original-workload audit and its exact regressions.')

slow_binding = read(docs / 'cost-events/publication-binding.json')
if sha(index_bytes(slow_binding['source_script'])) != slow_binding['source_script_sha256']:
    raise ValueError('Slow request inspection source differs from the staged bound source.')
for name, point in slow_binding['files'].items():
    path = docs / 'cost-events' / name
    if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
        raise ValueError('Slow request public evidence changed after inspection: ' + name)
slow_events = read(docs / 'cost-events/events.json')
if (slow_events['cost_summary_sha256'] != observations['cost_summary_sha256']
        or slow_events['cost_audit_summary_sha256'] != observations['cost_audit_summary_sha256']
        or slow_events['raw_block_csv_sha256'] != observations['raw_block_csv_sha256']
        or slow_events['formal_data_changed'] is not False or slow_events['new_timing'] is not False
        or slow_events['new_bootstrap'] is not False or slow_events['confirmatory_gate_changed'] is not False):
    raise ValueError('Slow request description must preserve the original complete workload and confirmatory gates.')

repository_binding = read(docs / 'repository/publication-binding.json')
for name, point in repository_binding['copies'].items():
    for path in (root / point['source'], docs / 'repository' / name):
        if sha(path.read_bytes()) != point['sha256'] or path.stat().st_size != point['bytes']:
            raise ValueError('Repository maintenance evidence differs from its retained source: ' + name)
    copied += 1
for name, expected in repository_binding['sources'].items():
    if sha(index_bytes(name)) != expected:
        raise ValueError('Repository maintenance tool differs from its recorded source: ' + name)
for name, expected in repository_binding['documents'].items():
    if sha(index_bytes(name)) != expected:
        raise ValueError('Repository maintenance document changed after verification: ' + name)
maintenance = read(docs / 'recovery-map-maintenance.json')
if (maintenance['formal_recovery_map_sha256'] != sha((docs / 'recovery-map.json').read_bytes())
        or maintenance['support_recovery_map_sha256'] != sha((docs / 'recovery-map-support.json').read_bytes())):
    raise ValueError('Repository maintenance changed a previous recovery map.')
for batch in maintenance['batches']:
    receipt = root / batch['receipt']
    if sha(receipt.read_bytes()) != batch['receipt_sha256']:
        raise ValueError('A native repository move receipt changed.')
leakage_docs = root / 'docs/experiments/shared/data-leakage-20261121'
leakage_binding = read(leakage_docs / 'evidence-manifest.json')
maintenance_moves = [move for batch in maintenance['batches']
                     for move in read(root / batch['receipt'])['Moves']]
for name, point in leakage_binding['copied_files'].items():
    original = root / point['source']
    if not original.exists():
        for move in maintenance_moves:
            source = move['Source'].rstrip('/')
            if point['source'] == source or point['source'].startswith(source + '/'):
                original = root / (move['Destination'] + point['source'][len(source):])
                break
    public = leakage_docs / name
    if (original.stat().st_size != point['bytes'] or public.stat().st_size != point['bytes']
            or sha(original.read_bytes()) != point['sha256']
            or sha(index_bytes(public.relative_to(root).as_posix())) != point['sha256']):
        raise ValueError('Leakage audit evidence is detached from its retained original: ' + name)
    copied += 1
registry = read(root / 'docs/experiments/runs.json')
baseline = read(root / 'outputs/experiments/round14/audits/finalization-20261121/registry-before.json')
if registry['runs'][:161] != baseline['runs'] or registry['relocations'] != baseline['relocations']:
    raise ValueError('Repository maintenance changed the historical registry prefix or relocations.')
for row in registry['runs']:
    if not (root / row['current_path']).exists() or not (root / row['current_entry']).exists():
        raise ValueError('A registered retained artifact is absent: ' + row['name'])

local_links, local_artifacts, unresolved = [], [], []
pattern = re.compile(r'!?\[[^\]\n]*\]\(([^\n)]*)\)')
entry_documents = {'README.md', 'docs/README.md', 'docs/guides/folders.md',
                   'docs/guides/maintenance.md', 'outputs/README.md', 'scripts/README.md', 'src/README.md'}
for name in entries:
    if not ((name.startswith('docs/experiments/round14/') and name.endswith('.md')) or name in entry_documents):
        continue
    for target in pattern.findall(index_bytes(name).decode('utf-8')):
        if target.startswith(('http:', 'https:', '#', 'mailto:')):
            continue
        target = unquote(target.strip('<>').split('#', 1)[0])
        resolved = (root / name).parent / target
        resolved = resolved.resolve()
        if not resolved.is_relative_to(root):
            unresolved.append({'document': name, 'target': target, 'reason': 'outside workspace'})
            continue
        relative = resolved.relative_to(root).as_posix()
        if relative in entries or any(entry.startswith(relative.rstrip('/') + '/') for entry in entries):
            local_links.append({'document': name, 'target': relative})
        elif resolved.exists() and relative.startswith('outputs/') and (
                name.endswith('archives.md') or name == 'outputs/README.md'):
            local_artifacts.append({'document': name, 'target': relative,
                                    'reason': 'full local history; public receipts in round14/delivery'})
        else:
            unresolved.append({'document': name, 'target': relative, 'reason': 'not available after clone'})
if unresolved:
    raise ValueError('Public entry points have unresolved links: ' + json.dumps(unresolved, ensure_ascii=False))

check = subprocess.run(['git', 'diff', '--cached', '--check'], cwd=root, capture_output=True, text=True)
if check.returncode:
    raise ValueError('Staged whitespace check failed: ' + check.stdout + check.stderr)
result = {'schema': 'round14-git-index-prepublication-check-v1', 'pass': True,
          'git_head_before_commit': run('rev-parse', 'HEAD').decode('ascii').strip(),
          'staged_files': len(staged), 'formal_source_files_verified': source_count,
          'round14_public_files_exact_bytes': fixed_files, 'bound_evidence_copies_verified': copied,
          'registry_rows_verified': len(registry['runs']), 'historical_registry_rows_preserved': 161,
          'historical_relocations_preserved': 279,
          'public_local_links_verified': len(local_links), 'local_archive_links': local_artifacts,
          'excluded_artifacts_staged': 0, 'source_script_sha256': sha(Path(__file__).read_bytes()),
          'git_cached_diff_check': 'passed'}
with args.output.open('x', encoding='utf-8') as handle:
    json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    handle.write('\n')
print({key: value for key, value in result.items() if key != 'local_archive_links'}, flush=True)
