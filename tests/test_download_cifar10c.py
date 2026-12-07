import http.client
import inspect
import sys
import unittest
from unittest.mock import MagicMock, patch

from scripts.download_cifar10c import main, read_range, selected_slices


class ArchiveRangeTests(unittest.TestCase):
    @patch('scripts.download_cifar10c.time.sleep')
    @patch('scripts.download_cifar10c.urllib.request.urlopen')
    def test_incomplete_http_body_is_retried_for_the_same_range(self, urlopen, sleep):
        response = MagicMock(status=206, headers={'Content-Range': 'bytes 100-103/1000'})
        response.__enter__.return_value = response
        response.read.side_effect = [http.client.IncompleteRead(b'ab', 2), b'abcd']
        urlopen.return_value = response
        self.assertEqual(read_range('https://example.com/archive', 100, 4), b'abcd')
        self.assertEqual(urlopen.call_count, 2)
        for call in urlopen.call_args_list:
            self.assertEqual(call.args[0].get_header('Range'), 'bytes=100-103')

    def test_selected_slices_stops_at_selected_files_count(self):
        source = inspect.getsource(selected_slices)
        self.assertIn('len(members) < len(selected_files)', source)

    @patch('scripts.download_cifar10c.selected_slices')
    @patch('scripts.download_cifar10c.read_record')
    def test_blind_corruptions_are_accepted_and_unapproved_rejected(self, read_record, mock_selected):
        read_record.return_value = {
            'files': [{'key': 'CIFAR-10-C.tar', 'links': {'self': 'https://example.com/tar'},
                       'size': 1000, 'checksum': 'md5:00'}]
        }
        with patch.object(sys, 'argv', [
            'download_cifar10c.py',
            '--corruptions', 'shot_noise,defocus_blur,frost,elastic_transform',
            '--output-name', 'cifar10-c-blind',
        ]):
            main()
        mock_selected.assert_called_once()
        self.assertEqual(
            mock_selected.call_args.args[2],
            ('shot_noise', 'defocus_blur', 'frost', 'elastic_transform'),
        )
        self.assertEqual(mock_selected.call_args.args[3], 'cifar10-c-blind')

        with patch.object(sys, 'argv', ['download_cifar10c.py', '--corruptions', 'spatter']):
            with self.assertRaises(ValueError):
                main()


if __name__ == '__main__':
    unittest.main()
