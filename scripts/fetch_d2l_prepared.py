"""Fetch an exact prepared dataset manifest for a region-local training job."""
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen


def main():
    root = Path(os.environ['JOBS_DATA_DIR'])
    with urlopen(os.environ['PREPARED_MANIFEST_URL'], timeout=60) as response:
        files = json.load(response)
    def fetch(item):
        relative = Path(item['relative'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe prepared-data path')
        target = root / relative
        if target.is_file() and target.stat().st_size == item['size']:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.download-' + str(os.getpid()))
        deadline = time.monotonic() + 1800
        while True:
            try:
                with urlopen(item['url'], timeout=600) as response, partial.open('wb') as output:
                    while chunk := response.read(8 * 1024 * 1024):
                        output.write(chunk)
                if partial.stat().st_size != item['size']:
                    raise RuntimeError('Prepared file size mismatch')
                partial.replace(target)
                return
            except Exception:
                partial.unlink(missing_ok=True)
                if time.monotonic() >= deadline:
                    # Do not log signed URLs or credentials.
                    raise RuntimeError('Could not fetch prepared file: ' + str(relative)) from None
                time.sleep(10)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, _ in enumerate(pool.map(fetch, files), 1):
            if count % 10 == 0:
                print('PREPARED_FILES_READY', count, '/', len(files), flush=True)
    print('MATCHED_PREPARED_DATA_READY', len(files), flush=True)


if __name__ == '__main__':
    main()
