"""Exact numeric deduplication for cooperating writers on shared filesystems."""
from contextlib import contextmanager
import hashlib
import gzip
import json
import os
from pathlib import Path
import pickle
import time
import uuid

import numpy as np


def content_digest(payload):
    if isinstance(payload, dict):
        arrays = (payload['log_input_moments'], payload['log_sojourn_moments'])
    elif isinstance(payload, (tuple, list)) and len(payload) == 2:
        arrays = payload
    else:
        raise ValueError('Expected a generator dictionary or two moment arrays')
    digest = hashlib.sha256(b'phph1-log-moments-float64-v1')
    for value in arrays:
        array = np.array(value, dtype='<f8', copy=True).reshape(-1)
        if array.size != 20 or not np.all(np.isfinite(array)):
            raise ValueError('Expected 20 finite input and 20 finite target log moments')
        array[array == 0] = 0  # Canonicalize signed zero, not numerical precision.
        digest.update(array.tobytes())
    return digest.hexdigest()


class ContentStore:
    def __init__(self, output_dir, index_dir=None, existing_roots=(), timeout=86400,
                 reference=None):
        self.output = Path(output_dir).resolve()
        self.index = Path(index_dir or self.output / '.content_index').resolve()
        self.roots = sorted({str(self.output), *(str(Path(p).resolve()) for p in existing_roots)})
        self.timeout = timeout
        self.reference_hashes = set()
        reference_sha = None
        if reference is not None:
            with open(reference, 'rb') as handle:
                reference_sha = hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(handle.read()).hexdigest()
            with gzip.open(reference, 'rt', encoding='utf-8') as handle:
                data = json.load(handle)
            if data.get('format') != 'phph1-log-moments-float64-v1':
                raise ValueError('Unsupported reference format')
            self.reference_hashes = set(data['hashes'])
            if any(len(key) != 64 or any(c not in '0123456789abcdef' for c in key)
                   for key in self.reference_hashes):
                raise ValueError('Invalid reference hashes')
        self.index.mkdir(parents=True, exist_ok=True)
        with self.lock():
            ready = self.index / 'ready.json'
            if ready.exists():
                if json.loads(ready.read_text())['roots'] != self.roots:
                    raise ValueError('Dedup roots differ from initialized index; use a new shared index')
                if json.loads(ready.read_text()).get('reference_sha256') != reference_sha:
                    raise ValueError('Dedup reference changed; use a new shared index')
            else:
                for root in self.roots:
                    if not Path(root).is_dir():
                        raise ValueError(f'Missing existing-data directory: {root}')
                    for path in Path(root).rglob('*.pkl'):
                        with path.open('rb') as handle:
                            key = content_digest(pickle.load(handle))
                        record = self.record(key)
                        if not record.exists():
                            self.atomic_bytes(record, str(path.resolve()).encode('utf-8'))
                self.atomic_bytes(ready, json.dumps({'roots': self.roots, 'version': 1,
                    'reference_sha256': reference_sha}).encode())

    @contextmanager
    def lock(self):
        lock = self.index / 'writer.lock'
        started = time.monotonic()
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                if time.monotonic() - started >= self.timeout:
                    raise TimeoutError(f'Dedup lock timeout: {lock}; inspect owner before recovery')
                time.sleep(0.1)
        try:
            (lock / 'owner.json').write_text(json.dumps({
                'pid': os.getpid(), 'host': os.environ.get('HOSTNAME', os.environ.get('COMPUTERNAME')),
                'slurm_job': os.environ.get('SLURM_JOB_ID'), 'time': time.time()}))
            yield
        finally:
            (lock / 'owner.json').unlink(missing_ok=True)
            lock.rmdir()

    def record(self, key):
        path = self.index / 'hashes' / key[:2] / key[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def atomic_bytes(path, data):
        temp = path.with_name('.' + uuid.uuid4().hex + '.tmp')
        try:
            with temp.open('xb') as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def save(self, path, payload):
        path = Path(path).resolve()
        key = content_digest(payload)
        if key in self.reference_hashes:
            return False, 'historical-reference:' + key, key
        with self.lock():
            record = self.record(key)
            if record.exists():
                return False, record.read_text(encoding='utf-8'), key
            if path.exists():
                raise FileExistsError(f'Refusing to overwrite existing PKL: {path}')
            self.atomic_bytes(path, pickle.dumps(payload, protocol=pickle.DEFAULT_PROTOCOL))
            try:
                self.atomic_bytes(record, str(path).encode('utf-8'))
            except BaseException:
                path.unlink()
                raise
            return True, str(path), key
