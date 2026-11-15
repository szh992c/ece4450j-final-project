"""Rebind a copied frozen protocol to a new workspace after verifying every asset."""

import argparse
from pathlib import Path

from src.evaluate_baselines import file_sha256
from src.final_protocol import load_protocol, save_protocol, verify_assets


def relocate(source, new_root, output):
    source, new_root, output = Path(source), Path(new_root).resolve(), Path(output)
    protocol = load_protocol(source)
    old_root = Path(protocol['checkpoint']).parent.parent.parent

    def destination(value):
        old_path = Path(value)
        try:
            relative = old_path.relative_to(old_root)
        except ValueError as error:
            raise ValueError(f'Frozen path lies outside the original workspace: {old_path}') from error
        target = (new_root / relative).resolve()
        if not target.is_relative_to(new_root):
            raise ValueError('Relocated asset escapes the new workspace.')
        return str(target)

    # Preserve all digests. A copy with changed bytes is never accepted as a
    # relocation, and the original pre-test protocol remains unchanged.
    for mapping in ('input_sha256', 'source_sha256'):
        rebound = {}
        for old_path, digest in protocol[mapping].items():
            target = destination(old_path)
            if not Path(target).is_file() or file_sha256(Path(target)) != digest:
                raise ValueError(f'Relocated asset is absent or changed: {target}')
            rebound[target] = digest
        protocol[mapping] = rebound
    for key in ('checkpoint', 'model_run', 'train_cache', 'split_manifest'):
        protocol[key] = destination(protocol[key])
    protocol['relocation'] = {'original_protocol_sha256': file_sha256(source),
                              'original_root': str(old_root), 'new_root': str(new_root),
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
