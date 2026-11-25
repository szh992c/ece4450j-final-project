"""Verify round15's staged source, compact evidence and public links before publishing."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


ROOT = Path(__file__).absolute().parents[1]
DOCS = ROOT / 'docs/experiments/round15'
BASE = ROOT / 'outputs/experiments/round15'
PRIVATE_SUFFIXES = {'.pt', '.pth', '.ckpt', '.joblib', '.npy', '.npz', '.zip', '.log'}
MAINTENANCE_COMMIT = 'a77060c7d2d6ace17bf9af0e0a03cad087e23a0f'


def git(*arguments):
    return subprocess.check_output(['git', *arguments], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(suffix, output):
    output = output.resolve()
    archive_products = BASE / f'analysis/archive-{suffix}'
    if output.exists() or not (output.is_relative_to(BASE / 'audits') or output.parent == archive_products):
        raise ValueError('Publication verification must use a new round15 audit or final archive receipt file.')
    delivery = read(BASE / f'analysis/archive-{suffix}/delivery-verification.json')
    if delivery['pass'] is not True or delivery['terminal'] != 'completed':
        raise ValueError('Publication requires the completed final file and metric verification.')
    entries = {}
    for record in git('ls-files', '--stage', '-z').split(b'\0'):
        if not record:
            continue
        metadata, name = record.split(b'\t', 1)
        mode, object_id, stage = metadata.decode('ascii').split()
        if stage != '0':
            raise ValueError('The index contains an unresolved merge.')
        entries[name.decode('utf-8')] = object_id
    cached = {}

    def staged_bytes(name):
        if name not in entries:
            raise ValueError('A public source or evidence file is missing from the index: ' + name)
        oid = entries[name]
        if oid not in cached:
            cached[oid] = git('cat-file', 'blob', oid)
        return cached[oid]

    if staged_bytes('scripts/verify_auxiliary_publication.py') != Path(__file__).read_bytes():
        raise ValueError('The running publication verifier differs from its staged source.')
    staged = [name for name in git('diff', '--cached', '--name-only', '-z').decode('utf-8').split('\0') if name]
    excluded = []
    for name in staged:
        path = Path(name)
        if (path.suffix.lower() in PRIVATE_SUFFIXES or path.parts[0] in {'data', 'tmp', '.venv', '.deja'}
                or name == 'docs/experiments/round15/evidence/final-summary.json'
                or (name.startswith('outputs/') and name not in {'outputs/README.md', 'outputs/.gitkeep'}
                    and not name.startswith('outputs/experiments/shared/audits/'))):
            excluded.append(name)
    if excluded:
        raise ValueError('Excluded artifacts entered the publication index: ' + repr(excluded))
    source_counts = {}
    for label, manifest_path in (
            ('round15', BASE / f'runs/execution-{suffix}/implementation-source-sha256.json'),
            ('round14', ROOT / 'outputs/experiments/round14/runs/continuation-20261121/config.json')):
        manifest = read(manifest_path)
        sources = manifest if label == 'round15' else manifest['source_sha256']
        for name, expected in sources.items():
            if sha(staged_bytes(name)) != expected or sha((ROOT / name).read_bytes()) != expected:
                raise ValueError('Staged execution source differs from the experiment freeze: ' + name)
        source_counts[label] = len(sources)
    # The original maintenance receipt describes its historical versions. Two
    # maintained files have explicit round15 revisions; retain the old receipt
    # and require its exact bytes in a reachable committed object.
    old_docs = ROOT / 'docs/experiments/round14'
    old_binding = read(old_docs / 'repository/publication-binding.json')
    revisions = {'scripts/verify_round14_repository.py', 'docs/guides/maintenance.md'}
    test_evidence = read(BASE / 'audits/complete-verification-with-delivery-entry-20261124.json')
    tested_sources = read(ROOT / test_evidence['source_manifest'])
    compatibility_path = ROOT / 'outputs/experiments/round14/audits/round15-final-compatibility-20261125/summary.json'
    compatibility = read(compatibility_path)
    verifier_sha = sha(staged_bytes('scripts/verify_round14_repository.py'))
    if (test_evidence['pass'] is not True or compatibility['pass'] is not True
            or tested_sources['scripts/verify_round14_repository.py'] != verifier_sha
            or compatibility['source_script_sha256'] != verifier_sha
            or compatibility['current_registry_rows_verified'] != delivery['registry_rows_verified']):
        raise ValueError('The maintained round14 verifier lacks current-source tests and an actual compatibility check.')
    git('merge-base', '--is-ancestor', MAINTENANCE_COMMIT, 'HEAD')
    historical_revisions = []
    for name, expected in {**old_binding['sources'], **old_binding['documents']}.items():
        current = sha(staged_bytes(name))
        if current == expected:
            continue
        if name not in revisions:
            raise ValueError('An immutable historical publication source or document changed: ' + name)
        old_object = git('rev-parse', MAINTENANCE_COMMIT + ':' + name).decode('ascii').strip()
        if sha(git('cat-file', 'blob', old_object)) != expected:
            raise ValueError('The historical maintenance bytes are no longer retained: ' + name)
        historical_revisions.append({'path': name, 'old_commit': MAINTENANCE_COMMIT,
                                     'old_git_object': old_object, 'historical_sha256': expected,
                                     'current_sha256': current})
    retained_copies = 0
    for name, record in old_binding['copies'].items():
        for path in (ROOT / record['source'], old_docs / 'repository' / name):
            if path.stat().st_size != record['bytes'] or sha(path.read_bytes()) != record['sha256']:
                raise ValueError('A retained historical repository receipt changed: ' + name)
        retained_copies += 1
    unchanged_historical_files = 0
    for name in entries:
        if not name.startswith('docs/experiments/round14/'):
            continue
        if staged_bytes(name) != git('show', 'HEAD:' + name) or sha(staged_bytes(name)) != sha((ROOT / name).read_bytes()):
            raise ValueError('Round15 must retain the original round14 publication bytes: ' + name)
        unchanged_historical_files += 1
    copied = 0
    local_only = []
    for name, record in read(DOCS / 'evidence-manifest.json')['copied_files'].items():
        public = DOCS / name
        source = ROOT / record['source']
        for path in (public, source):
            if path.stat().st_size != record['bytes'] or sha(path.read_bytes()) != record['sha256']:
                raise ValueError('A copied formal evidence file differs from its original: ' + name)
        relative = public.relative_to(ROOT).as_posix()
        if name == 'evidence/final-summary.json':
            if relative in entries:
                raise ValueError('The complete local diagnostics should not be published as small evidence.')
            local_only.append(relative)
        else:
            if sha(staged_bytes(relative)) != record['sha256']:
                raise ValueError('The staged evidence is different from its verified original: ' + name)
            copied += 1
    supplementary = read(DOCS / 'supplemental-evidence-binding.json')
    for name, record in supplementary['copies'].items():
        for path in (ROOT / record['source'], DOCS / name):
            if path.stat().st_size != record['bytes'] or sha(path.read_bytes()) != record['sha256']:
                raise ValueError('Supplemental evidence is detached from its retained original: ' + name)
        if sha(staged_bytes((DOCS / name).relative_to(ROOT).as_posix())) != record['sha256']:
            raise ValueError('Staged supplemental evidence bytes differ: ' + name)
        copied += 1
    comparison = read(DOCS / 'comparison-binding.json')
    for name, expected in comparison['source_sha256'].items():
        if sha((ROOT / name).read_bytes()) != expected:
            raise ValueError('The comparison source changed after its report was generated: ' + name)
        if name.startswith('scripts/') and sha(staged_bytes(name)) != expected:
            raise ValueError('The staged comparison helper differs from the generated report source: ' + name)
    for name, record in comparison['files'].items():
        path = DOCS / name
        if path.stat().st_size != record['bytes'] or sha(path.read_bytes()) != record['sha256']:
            raise ValueError('A comparison report or figure changed after binding: ' + name)
        if sha(staged_bytes(path.relative_to(ROOT).as_posix())) != record['sha256']:
            raise ValueError('The staged comparison does not match its verified bytes: ' + name)
    if sha(staged_bytes('docs/experiments/round15/results.md')) != delivery['report_sha256']:
        raise ValueError('The staged formal report differs from the audited delivery.')
    public_files = [name for name in entries if name.startswith('docs/experiments/round15/')]
    for name in public_files:
        if sha(staged_bytes(name)) != sha((ROOT / name).read_bytes()):
            raise ValueError('Round15 publication bytes differ from the working evidence: ' + name)
    pattern = re.compile(r'!?\[[^\]\n]*\]\(([^\n)]*)\)')
    links, unresolved = [], []
    entry_documents = {'README.md', 'docs/README.md', 'docs/project-status.md', 'docs/experiments/README.md',
                       'docs/guides/folders.md', 'docs/guides/maintenance.md', 'docs/guides/running.md',
                       'docs/guides/github.md', 'outputs/README.md', 'scripts/README.md', 'src/README.md'}
    linked_documents = set(public_files) | entry_documents | {
        name for name in entries if name.startswith('docs/experiments/round14/')}
    local_archive_links = []
    for name in sorted(linked_documents):
        if not name.endswith('.md'):
            continue
        for target in pattern.findall(staged_bytes(name).decode('utf-8')):
            if target.startswith(('http:', 'https:', '#', 'mailto:')):
                continue
            target = unquote(target.strip('<>').split('#', 1)[0])
            resolved = ((ROOT / name).parent / target).resolve()
            if not resolved.is_relative_to(ROOT):
                unresolved.append((name, target, 'outside workspace'))
                continue
            relative = resolved.relative_to(ROOT).as_posix()
            if relative in entries or any(entry.startswith(relative.rstrip('/') + '/') for entry in entries):
                links.append({'document': name, 'target': relative})
            elif resolved.exists() and relative.startswith('outputs/') and (
                    name.endswith('archives.md') or name == 'outputs/README.md'):
                local_archive_links.append({'document': name, 'target': relative,
                                            'scope': 'local full archive; public receipts separately retained'})
            else:
                unresolved.append((name, target, 'unavailable after clone'))
    if unresolved:
        raise ValueError('Public round15 links cannot resolve: ' + repr(unresolved))
    sizes = sorted(((len(staged_bytes(name)), name) for name in staged), reverse=True)
    result = {'schema': 'round15-git-index-publication-verification-v1', 'pass': True,
              'git_head_before_commit': git('rev-parse', 'HEAD').decode('ascii').strip(),
              'staged_files': len(staged), 'staged_bytes': sum(size for size, _ in sizes),
              'largest_staged_files': [{'bytes': size, 'path': name} for size, name in sizes[:8]],
              'frozen_sources_verified': source_counts, 'bound_copies_verified': copied,
              'comparison_files_verified': len(comparison['files']), 'round15_public_files': len(public_files),
              'public_links_verified': len(links), 'excluded_artifacts_staged': 0, 'local_only_evidence': local_only,
              'retained_round14_publication': {'files_unchanged_from_HEAD': unchanged_historical_files,
                                              'repository_receipt_copies_verified': retained_copies,
                                              'explicit_historical_revisions': historical_revisions,
                                              'current_verifier_test_source_sha256': verifier_sha,
                                              'compatibility_check_sha256': sha(compatibility_path.read_bytes()),
                                              'original_publication_verifier_modified': False},
              'local_archive_links': local_archive_links,
              'delivery_verification_sha256': sha((BASE / f'analysis/archive-{suffix}/delivery-verification.json').read_bytes()),
              'source_script_sha256': sha(Path(__file__).read_bytes()), 'new_training': False,
              'new_scoring': False, 'new_timing': False, 'new_bootstrap': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    print({'pass': True, 'staged_files': len(staged), 'bound_copies': copied, 'public_links': len(links)}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suffix', default='20261124')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.suffix, args.output)
