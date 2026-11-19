import http.client
import unittest
from unittest.mock import MagicMock, patch

from scripts.download_cifar10c import read_range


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


if __name__ == '__main__':
    unittest.main()
