"""Fetch the pinned CIFAR-10.2 test Git object when the raw endpoint is unreliable."""

import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path
import urllib.request


COMMIT = '521467a52ad494b78ff9c70051099c0d9ba74d40'
BLOB = '7a3829681be56af70ea80ec99cf3822e2f5edff3'


def main():
    destination = Path('data/cifar10.2/cifar102_test.npz')
    endpoints = [f'https://api.github.com/repos/modestyachts/cifar-10.2/git/blobs/{BLOB}',
                 f'https://raw.githubusercontent.com/modestyachts/cifar-10.2/{COMMIT}/cifar102_test.npz?download=1']
    if destination.exists():
        content = destination.read_bytes()
        source = 'existing local file'
    else:
        failures = []
        for source in endpoints:
            for attempt in range(2):
                try:
                    request = urllib.request.Request(source, headers={'User-Agent': 'cifar-reproducibility-fetch/1.0'})
                    with urllib.request.urlopen(request, timeout=30) as response:
                        payload = response.read()
                    if 'api.github.com' in source:
                        entry = json.loads(payload)
                        if entry['sha'] != BLOB or entry['encoding'] != 'base64':
                            raise ValueError('Unexpected Git blob response.')
                        content = base64.b64decode(entry['content'])
                    else:
                        content = payload
                    digest = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
                    if digest != BLOB:
                        raise ValueError('Fetched object does not match the frozen Git blob.')
                    break
                except (OSError, ValueError) as error:
                    failures.append(str(error))
                    print(json.dumps({'retry': attempt+1, 'endpoint': source, 'error': str(error)}), flush=True)
            else:
                continue
            break
        else:
            raise RuntimeError('Pinned download failed: '+'; '.join(failures))
    if hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest() != BLOB:
        raise ValueError('Local data differs from frozen Git blob.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with destination.open('xb') as handle:
            handle.write(content)
    metadata = {'source': source, 'commit': COMMIT, 'git_blob_sha1': BLOB,
                'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content),
                'downloaded_at': datetime.now().astimezone().isoformat()}
    (destination.parent/'download-source.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
