"""Rebind a copied frozen protocol to a new workspace after verifying every asset."""

import argparse
from pathlib import Path

from src.evaluate_baselines import file_sha256
from src.asset_paths import AssetResolver
from src.final_protocol import load_protocol, save_protocol, verify_assets


def relocate(source, new_root, output):
    source, new_root, output = Path(source), Path(new_root).resolve(), Path(output)
    protocol = load_protocol(source)
    previous = protocol.get('relocation', {})
    old_root = Path(previous.get('new_root', Path(protocol['checkpoint']).parent.parent.parent))

    resolver = AssetResolver(new_root)

    def destination(value, expected=None, *, source_snapshot=False, physical_hint=None):
        old_path = Path(value)
        try:
            relative = old_path.relative_to(old_root) if old_path.is_absolute() else old_path
        except ValueError as error:
            raise ValueError(f'Frozen path lies outside the original workspace: {old_path}') from error
        logical = new_root / relative
        try:
            target = resolver.resolve(logical, expected, source_snapshot=source_snapshot) if expected else logical.resolve()
        except ValueError:
            if physical_hint is None:
                raise
            hint = new_root / Path(physical_hint).relative_to(old_root)
            target = resolver.resolve(hint, expected, source_snapshot=source_snapshot)
        if not target.is_relative_to(new_root):
            raise ValueError('Relocated asset escapes the new workspace.')
        return str(target)

    # Preserve all digests. A copy with changed bytes is never accepted as a
    # relocation, and the original pre-test protocol remains unchanged.
    originals = {group: dict(previous.get('logical_' + group, {})) or
                 {Path(path).relative_to(old_root).as_posix(): checksum for path, checksum in protocol[group].items()}
                 for group in ('input_sha256', 'source_sha256')}
    for mapping in ('input_sha256', 'source_sha256'):
        rebound = {}
        for old_path, digest in originals[mapping].items():
            hints = [path for path, value in protocol[mapping].items() if value == digest]
            target = destination(old_path, digest, source_snapshot=mapping == 'source_sha256',
                                 physical_hint=hints[0] if len(hints) == 1 else None)
            if not Path(target).is_file() or file_sha256(Path(target)) != digest:
                raise ValueError(f'Relocated asset is absent or changed: {target}')
            rebound[target] = digest
        protocol[mapping] = rebound
    for key in ('checkpoint', 'model_run', 'train_cache', 'split_manifest'):
        protocol[key] = destination(protocol[key])
    protocol['relocation'] = {'original_protocol_sha256': previous.get('original_protocol_sha256', file_sha256(source)),
                              'source_protocol_sha256': file_sha256(source),
                              'original_root': str(old_root), 'new_root': str(new_root),
                              'logical_input_sha256': originals['input_sha256'],
                              'logical_source_sha256': originals['source_sha256'],
                              'execution_revision_manifest': str(new_root / 'docs/experiments/execution-sources.json')
                              if (new_root / 'docs/experiments/execution-sources.json').exists() else None,
                              'kind': 'path-rebinding-only; original settings and asset digests retained'}
    verify_assets(protocol)
    save_protocol(output, protocol)
    # Check the serialized copy through the same production loader.
    verify_assets(load_protocol(output))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/final-protocol-v1.json'))
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('outputs/final-protocol-local.json'))
    args = parser.parse_args()
    print(relocate(args.source, args.root, args.output))


if __name__ == '__main__':
    main()
