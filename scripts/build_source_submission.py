"""Build a source-code submission package without datasets or model weights."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_SUFFIXES = {'.pyc', '.pyo', '.pt', '.pth', '.bin', '.npy', '.npz'}


def file_sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def source_paths():
    paths = [ROOT/name for name in (
        '.gitignore', '.gitattributes', 'README.md', 'REPRODUCE.md', 'requirements.txt',
    )]
    for directory in ('src', 'scripts', 'tests', 'third_party'):
        paths.extend(path for path in (ROOT/directory).rglob('*')
                     if path.is_file() and path.suffix.lower() not in EXCLUDED_SUFFIXES
                     and '__pycache__' not in path.parts)
    docs_roots = (
        ROOT/'docs/README.md',
        ROOT/'docs/course',
        ROOT/'docs/experiments/round27',
        ROOT/'docs/experiments/round28',
        ROOT/'docs/experiments/round29',
        ROOT/'docs/experiments/b3-ensemble',
        ROOT/'docs/experiments/round16/README.md',
        ROOT/'docs/guides/running.md',
    )
    for item in docs_roots:
        if item.is_file():
            paths.append(item)
        elif item.is_dir():
            paths.extend(path for path in item.rglob('*')
                         if path.is_file() and path.suffix.lower() not in EXCLUDED_SUFFIXES
                         and '__pycache__' not in path.parts and '_archive' not in path.parts)
    source_root = ROOT/'outputs/experiments/round14/runs/sources-20261121'
    for name in ('split-manifest.json', 'manifest.json', 'summary.json', 'cifar-origins.npz'):
        path = source_root/name
        if path.is_file():
            paths.append(path)
    paths.extend((ROOT/'outputs/experiments/round14/runs/pipelines-20261121').glob('group-*/*/*/config.json'))
    manifest_path = ROOT/'docs/course/deliverables/manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        receipt = manifest.get('presentation_verification', {}).get('path')
        if receipt:
            paths.append(ROOT/receipt)
    return sorted(set(paths))


def archive(destination, paths):
    files = {path.relative_to(ROOT).as_posix(): path for path in paths}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing package sources: ' + ', '.join(missing))
    manifest = {
        'schema': 'source-code-submission-v1',
        'dataset_pixels_included': False,
        'model_weights_included': False,
        'files': {name: {'bytes': path.stat().st_size, 'sha256': file_sha256(path)}
                  for name, path in sorted(files.items())},
    }
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as package:
        for name, path in sorted(files.items()):
            package.write(path, name)
        package.writestr('package-manifest.json',
                         json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    with zipfile.ZipFile(destination) as package:
        if package.testzip() is not None:
            raise ValueError('ZIP CRC check failed.')
        saved = json.loads(package.read('package-manifest.json').decode('utf-8'))['files']
        for name, info in saved.items():
            with package.open(name) as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != info['sha256']:
                    raise ValueError(f'ZIP content differs from its manifest: {name}')
    return {'file': destination.name, 'bytes': destination.stat().st_size,
            'sha256': file_sha256(destination), 'source_files': len(files),
            'dataset_pixels_included': False, 'model_weights_included': False}


def main():
    default = ROOT/'outputs/course-materials/source-code-20261215.zip'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=default)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Package output must stay in the project workspace.')
    output.parent.mkdir(parents=True, exist_ok=True)
    result = archive(output, source_paths())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
