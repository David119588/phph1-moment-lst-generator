"""Resumable SLURM campaign: exactly one unique PKL per requested slot."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import secrets
import subprocess
import sys
import time

import numpy as np

from phph1_content_store import ContentStore, content_digest


HERE = Path(__file__).resolve().parent


def algorithm_hash():
    digest = hashlib.sha256()
    for name in ('generate_unique_campaign.py', 'generate_phph1_sojourn_moments.py',
                 'phph1_content_store.py'):
        digest.update((HERE / name).read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


@contextmanager
def exclusive_directory(path):
    path.mkdir()
    try:
        (path / 'owner.json').write_text(json.dumps(dict(pid=os.getpid(),
            host=os.environ.get('HOSTNAME'), job=os.environ.get('SLURM_JOB_ID'))))
        yield
    finally:
        (path / 'owner.json').unlink(missing_ok=True)
        path.rmdir()


def campaign(root, target=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'campaign.json'
    if not config_path.exists():
        if target is None or target < 1:
            raise ValueError('Initialize with a positive --target')
        with exclusive_directory(root / 'init.lock'):
            if any(p.name != 'init.lock' for p in root.iterdir()):
                raise ValueError('New campaign requires an empty output directory')
            ContentStore.atomic_bytes(config_path, json.dumps(dict(
                target=target, seed=secrets.randbits(128), algorithm=algorithm_hash())).encode())
    config = json.loads(config_path.read_text())
    if target is not None and config['target'] != target:
        raise ValueError('Target differs from existing campaign')
    if config['algorithm'] != algorithm_hash():
        raise ValueError('Algorithm changed since campaign initialization')
    for name in ('data', 'logs', 'slots', 'receipts'):
        (root / name).mkdir(exist_ok=True)
    return root, config


def slot_path(root, slot):
    return root / 'data' / f'{slot:06d}.pkl'


class SlotStore:
    def __init__(self, shared, path):
        self.shared, self.path = shared, path

    def save(self, unused_path, payload):
        return self.shared.save(self.path, payload)


def fill_slot(root, config, slot, store, generator, max_attempts=30):
    if not 1 <= slot <= config['target']:
        raise ValueError('Slot outside campaign target')
    path = slot_path(root, slot)
    with exclusive_directory(root / 'slots' / f'{slot:06d}.lock'):
        if path.exists():
            with path.open('rb') as handle:
                digest = content_digest(pickle.load(handle))
            record = store.record(digest)
            if not record.exists() or Path(record.read_text()) != path:
                raise ValueError('Existing slot is not consistent with shared index')
            return True
        failures = []
        for attempt in range(max_attempts):
            # Retry only rejected samples. Every draw still uses the original PH sampler.
            words = np.random.SeedSequence([config['seed'], slot, attempt]).generate_state(4)
            seed = sum(int(word) << (32 * i) for i, word in enumerate(words))
            args = generator['args'](seed)
            args._content_store = SlotStore(store, path)
            try:
                row = generator['generate'](args, root / 'data',
                    generator['rng'](seed, slot), generator['families'], example_id=slot)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures.append(dict(attempt=attempt, error=str(exc)))
                print(json.dumps(dict(slot=slot, attempt=attempt, error=str(exc))), flush=True)
                continue
            if row['saved']:
                row.update(path=str(path), attempt=attempt, slot=slot, failures=failures)
                ContentStore.atomic_bytes(root / 'receipts' / f'{slot:06d}.json',
                                          json.dumps(row).encode())
                return True
            failures.append(dict(attempt=attempt, duplicate=row['retained_path']))
        ContentStore.atomic_bytes(root / 'receipts' / f'failed_{slot:06d}.json',
                                  json.dumps(failures).encode())
        raise RuntimeError(f'Slot {slot}: exhausted {max_attempts} attempts; campaign incomplete')


def run_worker(root, max_attempts):
    root, config = campaign(root)
    slot = int(os.environ['CAMPAIGN_OFFSET']) + int(os.environ['SLURM_ARRAY_TASK_ID']) + 1
    import generate_phph1_sojourn_moments as g

    def args_for_seed(seed):
        previous = sys.argv
        try:
            sys.argv = ['generator', '--seed', str(seed), '--payload-format', 'tuple',
                        '--random-service-mean', '1', '--service-mean-min', '0.3',
                        '--service-mean-max', '0.99']
            return g.parse_args()
        finally:
            sys.argv = previous

    args = args_for_seed(config['seed'])
    store = ContentStore(root / 'data')
    fill_slot(root, config, slot, store, dict(args=args_for_seed,
        generate=g.generate_example, rng=g.example_rng,
        families=g.parse_families(args.families)), max_attempts)
    print(json.dumps(dict(slot=slot, saved=True)), flush=True)


def missing_indices(root, offset, count):
    return [i for i in range(count) if not slot_path(root, offset + i + 1).exists()]


def submit(root, target, concurrency, poll):
    root, config = campaign(root, target)
    state_path = root / 'submission.json'
    with exclusive_directory(root / 'controller.lock'):
        state = json.loads(state_path.read_text()) if state_path.exists() else dict(offset=0)
        while state['offset'] < config['target']:
            offset = state['offset']
            count = min(1000, config['target'] - offset)
            if state.get('job'):
                active = subprocess.run(['squeue', '-h', '-j', state['job']],
                    capture_output=True, text=True)
                if active.returncode and 'Invalid job id' not in active.stderr:
                    raise RuntimeError(active.stderr)
                if active.stdout.strip():
                    print(f'Array {state["job"]} active; slots {offset+1}..{offset+count}', flush=True)
                    time.sleep(poll)
                    continue
                del state['job']
            missing = missing_indices(root, offset, count)
            if not missing:
                state = dict(offset=offset + count)
                ContentStore.atomic_bytes(state_path, json.dumps(state).encode())
                print(f'Completed {state["offset"]}/{config["target"]} unique slots', flush=True)
                continue
            if state.get('round', 0) >= 3:
                raise RuntimeError(f'{len(missing)} slots incomplete in batch {offset}; inspect logs/locks. '
                                   'No success declared. Resume after diagnosis.')
            command = ['sbatch', '--parsable', '--job-name=phph1_200k',
                '--partition=power-general-shared-pool', '--nodes=1', '--ntasks=1',
                '--cpus-per-task=1', '--exclusive', '--mem=0', '--time=24:00:00',
                '--array=' + ','.join(map(str, missing)) + f'%{concurrency}',
                f'--chdir={HERE}', f'--output={root}/logs/%A_%a.out',
                f'--error={root}/logs/%A_%a.err',
                f'--export=ALL,CAMPAIGN_DIR={root},CAMPAIGN_OFFSET={offset}',
                str(HERE / 'run_unique_campaign.sbatch')]
            job = subprocess.check_output(command, text=True).strip().split(';')[0]
            state.update(job=job, round=state.get('round', 0) + 1)
            ContentStore.atomic_bytes(state_path, json.dumps(state).encode())
            print(f'Submitted array {job}: {len(missing)} individual exclusive-node samples', flush=True)
            time.sleep(poll)
        print('COMPLETE: requested number of unique PKLs saved. Run verify before download.', flush=True)


def verify(root):
    root, config = campaign(root)
    seen = set()
    for slot in range(1, config['target'] + 1):
        with slot_path(root, slot).open('rb') as handle:
            key = content_digest(pickle.load(handle))
        if key in seen:
            raise ValueError(f'Duplicate content at slot {slot}')
        seen.add(key)
    if len(list((root / 'data').glob('*.pkl'))) != config['target']:
        raise ValueError('Unexpected extra PKLs')
    report = dict(target=config['target'], unique=len(seen), verified=True,
                  excludes_local_historical_data=False)
    ContentStore.atomic_bytes(root / 'verified.json', json.dumps(report).encode())
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['submit', 'worker', 'verify'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--target', type=int, default=200000)
    parser.add_argument('--concurrency', type=int, default=100)
    parser.add_argument('--poll', type=int, default=30)
    parser.add_argument('--max-attempts', type=int, default=30)
    args = parser.parse_args()
    if args.concurrency < 1 or args.poll < 1 or args.max_attempts < 1:
        parser.error('concurrency, poll and max-attempts must be positive')
    if args.mode == 'worker':
        run_worker(args.root, args.max_attempts)
    elif args.mode == 'verify':
        verify(args.root)
    else:
        submit(args.root, args.target, args.concurrency, args.poll)


if __name__ == '__main__':
    main()
