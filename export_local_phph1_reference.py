"""Export exact content hashes from the six trusted local historical PKL trees."""
import argparse
import gzip
import json
from pathlib import Path
import pickle
import os
import uuid

from phph1_content_store import content_digest


FOLDERS = ('extracted_19_6', 'phph1_data', 'phph1_data_227533',
           'phph1_data_252345', 'phph1_data_252347', 'phph1_data_252353')


def export_reference(root, destination):
    hashes = set()
    counts = {}
    for name in FOLDERS:
        folder = Path(root) / name
        if not folder.is_dir():
            raise ValueError(f'Missing historical folder: {folder}')
        count = 0
        for path in folder.rglob('*.pkl'):
            try:
                with path.open('rb') as handle:
                    hashes.add(content_digest(pickle.load(handle)))
            except Exception as exc:
                raise ValueError(f'Cannot fingerprint {path}: {exc}') from exc
            count += 1
            if count % 25000 == 0:
                print(f'{name}: {count} files, {len(hashes)} unique contents', flush=True)
        if not count:
            raise ValueError(f'Historical folder has no PKLs: {folder}')
        counts[name] = count
        print(f'Completed {name}: {count}', flush=True)
    data = dict(format='phph1-log-moments-float64-v1',
                source_root=str(Path(root).resolve()), counts=counts, hashes=sorted(hashes))
    destination = Path(destination)
    temp = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with gzip.open(temp, 'wt', encoding='utf-8') as handle:
            json.dump(data, handle, separators=(',', ':'))
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps(dict(files=sum(counts.values()), unique=len(hashes),
                         reference=str(destination.resolve())), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='C:/TEST/phph1_backup/extracted_by_archive')
    parser.add_argument('--output', default='local_six_content_reference.json.gz')
    args = parser.parse_args()
    export_reference(args.root, args.output)
