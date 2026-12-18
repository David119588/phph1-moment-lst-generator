"""Preserve the original dataset; submit ordinary jobs of up to 1,000 missing slots."""
import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import signal
import socket
import subprocess
import sys
import time

from generate_unique_campaign import HERE, campaign, exclusive_directory, fill_slot, slot_path
from phph1_content_store import ContentStore, content_digest
from rolling_campaign import find_campaign_jobs, process_alive


def stop_old_campaign(root):
    root, config = campaign(root)
    lock = root / 'controller.lock'
    if lock.exists():
        owner = json.loads((lock / 'owner.json').read_text())
        host = owner.get('host')
        if host and host.split('.')[0] != socket.gethostname().split('.')[0]:
            raise RuntimeError('Stop from the same login host as the campaign controller')
        pid = int(owner['pid'])
        if not host and not process_alive(pid):
            raise RuntimeError('Unverifiable legacy lock; inspect owner before stopping')
        if process_alive(pid):
            argv = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
            allowed = any(Path(v).name in ('rolling_campaign.py', 'generate_unique_campaign.py')
                          for v in argv)
            if not allowed or '--root' not in argv or not any(v in argv for v in ('run', 'submit')):
                raise RuntimeError('Controller PID does not match; no process stopped')
            if Path(argv[argv.index('--root')+1]).resolve() != root:
                raise RuntimeError('Controller belongs to another campaign')
            os.kill(pid, signal.SIGSTOP)
            try:
                children = [int(v) for v in Path(f'/proc/{pid}/task/{pid}/children').read_text().split()]
                deadline = time.monotonic() + 30
                while any(process_alive(p) for p in children):
                    if time.monotonic() > deadline:
                        raise RuntimeError('Scheduler subprocess busy; retry stop later')
                    time.sleep(0.2)
                os.kill(pid, signal.SIGTERM)
            finally:
                if process_alive(pid):
                    os.kill(pid, signal.SIGCONT)
            deadline = time.monotonic() + 30
            while process_alive(pid):
                if time.monotonic() > deadline:
                    raise RuntimeError('Controller did not exit')
                time.sleep(0.2)
        if lock.exists():
            if json.loads((lock / 'owner.json').read_text()) != owner:
                raise RuntimeError('Lock owner changed')
            (lock / 'owner.json').unlink()
            lock.rmdir()
    jobs = find_campaign_jobs(root)
    if jobs:
        subprocess.run(['scancel', *sorted(jobs)], check=True)
    deadline = time.monotonic() + 180
    while find_campaign_jobs(root):
        if time.monotonic() > deadline:
            raise RuntimeError('Old tasks still completing; rerun stop, do not submit yet')
        time.sleep(2)
    count = len(inventory(root / 'data', config['target']))
    ContentStore.atomic_bytes(root / 'stopped_for_batch.json', json.dumps(dict(
        preserved_files=count, cancelled_arrays=sorted(jobs), time=time.time())).encode())
    print(f'Old campaign stopped; preserved {count} PKLs. No PKL deleted.', flush=True)


def inventory(folder, target):
    slots = set()
    for path in Path(folder).glob('*.pkl'):
        if not path.stem.isdigit() or not 1 <= int(path.stem) <= target:
            raise ValueError(f'Unexpected slot filename: {path}')
        slots.add(int(path.stem))
    return slots


def prepare(root, existing):
    existing = Path(existing).resolve()
    root = Path(root).resolve()
    if root == existing or existing in root.parents or root in existing.parents:
        raise ValueError('New output must be separate from the preserved campaign tree')
    if not (existing / 'stopped_for_batch.json').exists() or (existing / 'controller.lock').exists():
        raise RuntimeError('Stop the old campaign with this script before preparing batches')
    if find_campaign_jobs(existing):
        raise RuntimeError('Old campaign still has active tasks')
    source = json.loads((existing / 'campaign.json').read_text())
    root, config = campaign(root, source['target'])
    if 'existing_root' in config and config['existing_root'] != str(existing):
        raise ValueError('Existing-data source differs from the batch campaign')
    config['existing_root'] = str(existing)
    ContentStore.atomic_bytes(root / 'campaign.json', json.dumps(config).encode())
    (root / 'batch_locks').mkdir(exist_ok=True)
    return root, config


def job_active(job):
    result = subprocess.run(['squeue', '-h', '-j', job], capture_output=True, text=True)
    if result.returncode and 'invalid job id' not in result.stderr.lower():
        raise RuntimeError(result.stderr)
    return bool(result.stdout.strip())


def submit(root, existing, delay):
    root, config = prepare(root, existing)
    existing = Path(config['existing_root'])
    state_path = root / 'batch_submissions.json'
    with exclusive_directory(root / 'submit.lock'):
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        covered = inventory(existing / 'data', config['target']) | inventory(root / 'data', config['target'])
        print(f'Preserved/already saved: {len(covered)}/{config["target"]}', flush=True)
        for index, first in enumerate(range(1, config['target']+1, 1000)):
            slots = range(first, min(first+1000, config['target']+1))
            if all(slot in covered for slot in slots):
                continue
            previous = state.get(str(index))
            if previous and job_active(previous['job']):
                print(f'Batch {index} already active: JOB {previous["job"]}', flush=True)
                continue
            if previous and previous['round'] >= 3:
                raise RuntimeError(f'Batch {index} remains incomplete after 3 submissions; inspect logs')
            command = ['sbatch', '--parsable', '--job-name=phph1_batch200k',
                '--partition=power-general-shared-pool', '--nodes=1', '--ntasks=1',
                '--cpus-per-task=1', '--exclusive', '--mem=0', '--time=24:00:00',
                f'--chdir={HERE}', f'--output={root}/logs/batch_{index}_%j.out',
                f'--error={root}/logs/batch_{index}_%j.err',
                f'--export=ALL,MANUAL_JOB_INDEX={index},BATCH_CAMPAIGN_ROOT={root}',
                str(HERE / 'run_phph1_batched_200000.sbatch')]
            job = subprocess.check_output(command, text=True).strip().split(';')[0]
            state[str(index)] = dict(job=job, round=previous['round']+1 if previous else 1)
            ContentStore.atomic_bytes(state_path, json.dumps(state, indent=2).encode())
            print(f'Batch {index}: submitted JOB {job}, slots {first}..{slots.stop-1}', flush=True)
            time.sleep(delay)
        print('Submission loop finished; jobs continue on compute nodes.', flush=True)


def valid_existing(path, store):
    with path.open('rb') as handle:
        key = content_digest(pickle.load(handle))
    record = store.record(key)
    if not record.exists() or not Path(record.read_text()).exists():
        raise ValueError(f'Unindexed existing sample: {path}')


def fill_batch(root, config, index, store, generator, attempts=30):
    first = index*1000+1
    if first < 1 or first > config['target']:
        raise ValueError('Invalid batch index')
    existing = Path(config['existing_root'])
    saved = skipped = 0
    failed = []
    with exclusive_directory(root / 'batch_locks' / f'{index:04d}.lock'):
        for slot in range(first, min(first+1000, config['target']+1)):
            old, new = slot_path(existing, slot), slot_path(root, slot)
            if old.exists() or new.exists():
                valid_existing(old if old.exists() else new, store)
                skipped += 1
                continue
            try:
                fill_slot(root, config, slot, store, generator, attempts)
                saved += 1
            except RuntimeError as exc:
                if not (root / 'receipts' / f'failed_{slot:06d}.json').exists():
                    raise
                failed.append(slot)
                print(json.dumps(dict(slot=slot, error=str(exc))), flush=True)
            print(json.dumps(dict(batch=index, saved=saved, skipped=skipped,
                                  failed=len(failed), last_slot=slot)), flush=True)
    if failed:
        raise RuntimeError(f'Batch {index}: incomplete slots {failed}')
    return dict(saved=saved, skipped=skipped)


def worker(root):
    root, config = campaign(root)
    import generate_phph1_sojourn_moments as g
    previous = sys.argv
    try:
        sys.argv = ['generator', '--payload-format', 'tuple', '--random-service-mean', '1',
                    '--service-mean-min', '0.3', '--service-mean-max', '0.99']
        template = g.parse_args()
    finally:
        sys.argv = previous

    def args_for_seed(seed):
        args = copy.copy(template)
        args.seed = seed
        return args

    store = ContentStore(root / 'data', existing_roots=[Path(config['existing_root']) / 'data'])
    result = fill_batch(root, config, int(os.environ['MANUAL_JOB_INDEX']), store,
        dict(args=args_for_seed, generate=g.generate_example, rng=g.example_rng,
             families=g.parse_families(template.families)))
    print(json.dumps(result), flush=True)


def verify(root):
    root, config = campaign(root)
    existing = Path(config['existing_root'])
    seen = set()
    for slot in range(1, config['target']+1):
        old, new = slot_path(existing, slot), slot_path(root, slot)
        if old.exists() and new.exists():
            raise ValueError(f'Slot {slot} exists in both datasets')
        with (old if old.exists() else new).open('rb') as handle:
            key = content_digest(pickle.load(handle))
        if key in seen:
            raise ValueError(f'Duplicate content at slot {slot}')
        seen.add(key)
    report = dict(target=config['target'], unique=len(seen), verified=True,
                  existing_root=str(existing), new_root=str(root))
    ContentStore.atomic_bytes(root / 'verified.json', json.dumps(report, indent=2).encode())
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['stop', 'submit', 'worker', 'verify'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--existing-root')
    parser.add_argument('--delay', type=float, default=1)
    args = parser.parse_args()
    if args.delay < 0:
        parser.error('delay cannot be negative')
    if args.mode == 'stop':
        stop_old_campaign(args.root)
    elif args.mode == 'submit':
        if not args.existing_root:
            parser.error('--existing-root required for submit')
        submit(args.root, args.existing_root, args.delay)
    elif args.mode == 'worker':
        worker(args.root)
    else:
        verify(args.root)


if __name__ == '__main__':
    main()
