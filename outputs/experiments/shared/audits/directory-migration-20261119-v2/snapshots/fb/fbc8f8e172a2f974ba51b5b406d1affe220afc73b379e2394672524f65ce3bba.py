import json
import tempfile
import unittest
from pathlib import Path

from src.train_reliability import main


class MvpEntryTests(unittest.TestCase):
    def test_failed_run_has_trajectory_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'mvp'
            args = ['--train-cache', str(Path(directory) / 'missing.npz'),
                    '--validation-cache', 'missing-validation.npz', '--checkpoint', 'missing.pt',
                    '--output-dir', str(output)]
            with self.assertRaises(FileNotFoundError):
                main(args)
            events = [json.loads(line) for line in (output / 'trajectory.jsonl').read_text().splitlines()]
            self.assertEqual([e['event'] for e in events], ['started', 'failed'])
            self.assertFalse((output / 'summary.json').exists())
            original = (output / 'trajectory.jsonl').read_bytes()
            with self.assertRaises(FileExistsError):
                main(args)
            self.assertEqual((output / 'trajectory.jsonl').read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
