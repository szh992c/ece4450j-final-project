import json
import tempfile
import unittest
from pathlib import Path

from src.final_protocol import load_protocol, save_protocol


class ProtocolTests(unittest.TestCase):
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
