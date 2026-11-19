"""Stage and archive course materials, code, frozen models and full final records."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT/'outputs/course-materials'
STAGE = OUTPUT/'reproduction'


def sha256(filename):
    with filename.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def source_files():
    paths = [ROOT/n for n in ('README.md', 'CHANGELOG.md', 'requirements.txt', '.gitignore')]
    for directory in ('src', 'scripts', 'tests', 'docs'):
        paths += [p for p in (ROOT/directory).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo')]
    return paths


def evidence_files():
    protocol = json.loads((ROOT/'outputs/final-protocol-v1.json').read_text(encoding='utf-8'))
    paths = [ROOT/'outputs/final-protocol-v1.json', *map(Path, protocol['input_sha256'])]
    for directory in ('outputs/rm-clean-mvp-20261114-212830-479925', protocol['model_run'],
                      'outputs/final-experiments-20261114-235920-226123',
                      'outputs/final-analysis-20261115-002450-037160',
                      'outputs/course-materials/deliverables', 'outputs/course-materials/paper-assets'):
        paths += [p for p in (ROOT/directory).rglob('*') if p.is_file()]
    paths += [ROOT/'outputs/train-20261114-154340-749171'/name for name in
              ('config.json', 'summary.json', 'history.json', 'environment.txt')
              if (ROOT/'outputs/train-20261114-154340-749171'/name).is_file()]
    paths.append(OUTPUT/'course-data.json')
    paths += list((OUTPUT/'review').glob('*.json'))
    return sorted(set(paths))


def copy_files(paths):
    for source in paths:
        relative = source.relative_to(ROOT)
        target = STAGE/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def archive_file(destination, entries):
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for source, relative in entries:
            archive.write(source, relative.as_posix())
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP CRC check failed.')
    return {'file': destination.name, 'bytes': destination.stat().st_size, 'sha256': sha256(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-stage', action='store_true', help='Refresh text sources and archive an already verified stage.')
    args = parser.parse_args()
    if not args.archive_stage:
        STAGE.mkdir(parents=True, exist_ok=False)
        paths = source_files()+evidence_files()
        copy_files(paths)
        print(json.dumps({'stage': str(STAGE), 'source_files': len(set(paths))}))
        return
    if not STAGE.is_dir():
        raise FileNotFoundError('Stage the package first.')
    selected = sorted(set(source_files()+evidence_files()))
    copy_files(selected)
    # Package only declared sources and evidence, excluding local verification
    # runs and protocols rebound to the temporary staging directory.
    files = [STAGE/p.relative_to(ROOT) for p in selected]
    manifest = {p.relative_to(STAGE).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in sorted(files)}
    manifest_file = STAGE/'package-manifest.json'
    manifest_file.write_text(json.dumps({'files': manifest, 'dataset_pixels_included': False}, indent=2)+'\n', encoding='utf-8')
    files.append(manifest_file)
    full = archive_file(OUTPUT/'reproduction-package.zip', [(p, p.relative_to(STAGE)) for p in files])
    compact_files = [*list((OUTPUT/'deliverables').glob('*.pdf')), OUTPUT/'deliverables/presentation.pptx']
    compact_files += [p for p in (ROOT/'docs/course').glob('*') if p.is_file()]
    compact_files += list((OUTPUT/'paper-assets').glob('*.png'))
    compact_files += list((ROOT/'outputs/final-analysis-20261115-002450-037160').glob('case-*.png'))
    compact_entries = [(p, p.relative_to(ROOT)) for p in compact_files]
    compact = archive_file(OUTPUT/'course-materials.zip', compact_entries)
    summary = {'files': len(files), 'packages': [compact, full], 'stage': str(STAGE)}
    (OUTPUT/'package-summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
