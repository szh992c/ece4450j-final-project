import json
import tempfile
import unittest
import hashlib
from pathlib import Path

from src.final_protocol import load_protocol, save_protocol


class ProtocolTests(unittest.TestCase):
    def test_relocated_logical_digest_swap_is_rejected(self):
        from src.final_protocol import verify_assets, POLICIES, FIT_SETTINGS, AUGMENTATION_SETTINGS, FEATURE_NAMES, SOURCE_NAMES
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'outputs/model'
            run.mkdir(parents=True)
            sources = {}
            (root / 'src').mkdir()
            for name in SOURCE_NAMES:
                path = root / 'src' / name
                path.write_bytes(name.encode())
                sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root / 'requirements.txt').write_bytes(b'dependencies')
            sources[str(root / 'requirements.txt')] = hashlib.sha256(b'dependencies').hexdigest()
            paths = [run / 'best.pt', run / 'source-hashes.json', root / 'train.npz', root / 'split.json',
                     run / 'models.joblib', run / 'models.json', run / 'manifest.json', run / 'thresholds.json',
                     run / 'validation_clean/records.npz']
            for path in paths:
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b'{}' if path.name == 'thresholds.json' else path.name.encode())
            inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
            logical_inputs = {path.relative_to(root).as_posix(): inputs[str(path)] for path in paths}
            logical_sources = {Path(path).relative_to(root).as_posix(): digest for path, digest in sources.items()}
            protocol = {'policies': POLICIES, 'final_test_data_used': False,
                'checkpoint': str(paths[0]), 'checkpoint_sha256': inputs[str(paths[0])], 'model_run': str(run),
                'train_cache': str(root / 'train.npz'), 'split_manifest': str(root / 'split.json'),
                'thresholds': {}, 'input_sha256': inputs, 'source_sha256': sources, 'fit_settings': FIT_SETTINGS,
                'augmentation': AUGMENTATION_SETTINGS, 'feature_names': FEATURE_NAMES,
                'relocation': {'new_root': str(root), 'logical_input_sha256': logical_inputs, 'logical_source_sha256': logical_sources}}
            verify_assets(protocol)
            a, b = 'outputs/model/models.joblib', 'outputs/model/models.json'
            logical_inputs[a], logical_inputs[b] = logical_inputs[b], logical_inputs[a]
            with self.assertRaises(ValueError):
                verify_assets(protocol)
            logical_inputs[a], logical_inputs[b] = logical_inputs[b], logical_inputs[a]
            # Move a copied package to another root. Historical logical keys must
            # remain workspace-relative and every old digest must still match.
            import shutil
            from scripts.relocate_protocol import relocate
            source = root / 'protocol.json'
            content = {k: v for k, v in protocol.items() if k != 'relocation'}
            save_protocol(source, {'kind': 'frozen-final-v1', **content})
            with tempfile.TemporaryDirectory() as destination:
                new_root = Path(destination)
                shutil.copytree(root / 'outputs', new_root / 'outputs')
                shutil.copytree(root / 'src', new_root / 'src')
                for name in ('train.npz', 'split.json', 'requirements.txt'):
                    shutil.copyfile(root / name, new_root / name)
                rebound_path = new_root / 'protocol-local.json'
                relocate(source, new_root, rebound_path)
                rebound = load_protocol(rebound_path)
                verify_assets(rebound)
                self.assertTrue(all(not Path(k).is_absolute() for k in rebound['relocation']['logical_input_sha256']))
                second_path = new_root / 'protocol-local-again.json'
                relocate(rebound_path, new_root, second_path)
                verify_assets(load_protocol(second_path))
                with tempfile.TemporaryDirectory() as last:
                    final_root = Path(last)
                    shutil.copytree(new_root / 'outputs', final_root / 'outputs')
                    shutil.copytree(new_root / 'src', final_root / 'src')
                    for name in ('train.npz', 'split.json', 'requirements.txt'):
                        shutil.copyfile(new_root / name, final_root / name)
                    final_path = final_root / 'protocol-last.json'
                    relocate(second_path, final_root, final_path)
                    verify_assets(load_protocol(final_path))

    def test_protocol_rejects_modified_content_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'protocol.json'
            content = {'kind': 'frozen-final-v1', 'thresholds': {'RM-Clean': .8}}
            save_protocol(path, content)
            self.assertEqual(load_protocol(path), content)
            with self.assertRaises(FileExistsError):
                save_protocol(path, content)
            modified = json.loads(path.read_text())
            modified['thresholds']['RM-Clean'] = .5
            path.write_text(json.dumps(modified))
            with self.assertRaises(ValueError):
                load_protocol(path)


if __name__ == '__main__':
    unittest.main()
