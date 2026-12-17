"""Replace only the submission controller; preserve original worker code and samples."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from generate_unique_campaign import HERE, campaign, exclusive_directory, missing_indices
from phph1_content_store import ContentStore


def save_state(root, state):
    ContentStore.atomic_bytes(root / 'rolling_submission.json', json.dumps(state, indent=2).encode())


def process_alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except FileNotFoundError:
        return False


def check_job_error(result, allow_finished=False):
    if not result.returncode:
        return
    messages = [line.strip().lower() for line in result.stderr.splitlines() if line.strip()]
    terminal = ('invalid job id', 'job has already finished') if allow_finished else ('invalid job id',)
    # Array updates can partially succeed while already-finished elements report errors.
    # Ignore only terminal-job races, never permission/resource or mixed failures.
    if messages and all(any(reason in line for reason in terminal) for line in messages):
        return
    raise RuntimeError(result.stderr or result.stdout or f'Scheduler command failed: {result.returncode}')


def job_states(job):
    result = subprocess.run(['squeue', '-r', '-h', '-j', str(job), '-o', '%T'],
                            capture_output=True, text=True)
    check_job_error(result)
    return Counter(result.stdout.split())


def find_campaign_jobs(root):
    result = subprocess.run(['squeue', '-h', '-u', os.environ['USER'], '-n', 'phph1_200k',
                             '-o', '%F'], capture_output=True, text=True, check=True)
    found = set()
    for job in set(result.stdout.split()):
        if not job.isdigit() or job == '0':
            continue
        info = subprocess.run(['scontrol', 'show', 'job', '-o', job],
                              capture_output=True, text=True)
        check_job_error(info)
        if f'StdOut={root}/logs/' in info.stdout:
            found.add(job)
    return found


def stop_controller(root):
    lock = root / 'controller.lock'
    if not lock.exists():
        return
    owner_path = lock / 'owner.json'
    owner = json.loads(owner_path.read_text())
    if owner.get('host') and owner['host'].split('.')[0] != socket.gethostname().split('.')[0]:
        raise RuntimeError('Run handoff on the same login host as the old controller')
    pid = int(owner['pid'])
    if not owner.get('host') and not process_alive(pid):
        raise RuntimeError('Legacy lock has no hostname and no verifiable local owner; inspect manually')
    if process_alive(pid):
        command = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
        expected = any(Path(value).name == 'generate_unique_campaign.py' for value in command)
        if '--root' not in command or not expected or 'submit' not in command:
            raise RuntimeError('Owner PID is not the expected original controller; not stopping it')
        if Path(command[command.index('--root')+1]).resolve() != root:
            raise RuntimeError('Controller root mismatch')
        # Freeze only the controller so it cannot launch another sbatch during handoff.
        os.kill(pid, signal.SIGSTOP)
        try:
            children_path = Path(f'/proc/{pid}/task/{pid}/children')
            children = [int(value) for value in children_path.read_text().split()]
            deadline = time.monotonic() + 30
            while any(process_alive(child) for child in children):
                if time.monotonic() > deadline:
                    raise RuntimeError('Scheduler subprocess still active; retry handoff later')
                time.sleep(0.2)
            os.kill(pid, signal.SIGTERM)
        finally:
            if process_alive(pid):
                os.kill(pid, signal.SIGCONT)
        deadline = time.monotonic() + 30
        while process_alive(pid):
            if time.monotonic() > deadline:
                raise RuntimeError('Original controller did not exit')
            time.sleep(0.2)
    if lock.exists():
        if json.loads(owner_path.read_text()) != owner:
            raise RuntimeError('Lock ownership changed; refusing cleanup')
        owner_path.unlink()
        lock.rmdir()
    print(f'Original controller stopped; no SLURM task cancelled (PID {pid})', flush=True)


def handoff(root):
    root, config = campaign(root)
    stop_controller(root)
    if (root / 'rolling_submission.json').exists():
        print('Rolling state already exists; original worker tasks remain untouched')
        return
    old = json.loads((root / 'submission.json').read_text())
    known = {str(old['job'])} if old.get('job') else set()
    unknown = find_campaign_jobs(root) - known
    if unknown:
        raise RuntimeError(f'Unjournaled arrays {sorted(unknown)} detected; inspect before submitting more')
    offset = old['offset']
    count = min(1000, config['target'] - offset)
    batch = dict(offset=offset, count=count, round=old.get('round', 0))
    if old.get('job'):
        batch['job'] = str(old['job'])
    state = dict(next_offset=offset+count, finished_slots=offset,
                 batches=[batch] if count else [], version=1)
    save_state(root, state)
    print(json.dumps(state, indent=2), flush=True)


def budgets(needs, total):
    """Share capacity, transferring unused shares from small remaining tails."""
    result = [0] * len(needs)
    while total:
        changed = False
        for i, need in enumerate(needs):
            if result[i] < need:
                result[i] += 1
                total -= 1
                changed = True
                if not total:
                    break
        if not changed:
            break
    return result


def throttle(job, value):
    result = subprocess.run(['scontrol', 'update', f'JobId={job}', f'ArrayTaskThrottle={value}'],
                            capture_output=True, text=True)
    check_job_error(result, allow_finished=True)


def submit_batch(root, batch, cap):
    missing = missing_indices(root, batch['offset'], batch['count'])
    if batch.get('round', 0) >= 3:
        raise RuntimeError(f'Batch {batch["offset"]} still missing {len(missing)} slots; inspect logs')
    command = ['sbatch', '--parsable', '--job-name=phph1_200k',
        '--partition=power-general-shared-pool', '--nodes=1', '--ntasks=1',
        '--cpus-per-task=1', '--exclusive', '--mem=0', '--time=24:00:00',
        '--array=' + ','.join(map(str, missing)) + f'%{cap}', f'--chdir={HERE}',
        f'--output={root}/logs/%A_%a.out', f'--error={root}/logs/%A_%a.err',
        f'--export=ALL,CAMPAIGN_DIR={root},CAMPAIGN_OFFSET={batch["offset"]}',
        str(HERE / 'run_unique_campaign.sbatch')]
    batch['job'] = subprocess.check_output(command, text=True).strip().split(';')[0]
    batch['round'] = batch.get('round', 0) + 1
    print(f'Submitted {batch["job"]}: slots {batch["offset"]+1}..'
          f'{batch["offset"]+batch["count"]}, cap={cap}', flush=True)


def tick(root, config, state, window, concurrency):
    retained = []
    for batch in state['batches']:
        states = job_states(batch['job']) if batch.get('job') else Counter()
        if states:
            retained.append(batch)
            continue
        batch.pop('job', None)
        if missing_indices(root, batch['offset'], batch['count']):
            retained.append(batch)
        else:
            state['finished_slots'] += batch['count']
    state['batches'] = retained
    while len(retained) < window and state['next_offset'] < config['target']:
        offset = state['next_offset']
        count = min(1000, config['target'] - offset)
        retained.append(dict(offset=offset, count=count, round=0))
        state['next_offset'] += count
    save_state(root, state)
    # Lower all current caps before raising any: never cancel already running tasks.
    for batch in retained:
        if batch.get('job'):
            throttle(batch['job'], 1)
    statuses = [job_states(b['job']) if b.get('job') else Counter() for b in retained]
    needs = [sum(s.values()) if b.get('job') else
             len(missing_indices(root, b['offset'], b['count'])) for b, s in zip(retained, statuses)]
    caps = budgets(needs, concurrency)
    occupied = [sum(n for status, n in s.items() if status != 'PENDING') for s in statuses]
    reservation = sum(max(cap, running) for cap, running in zip(caps, occupied))
    if reservation <= concurrency:
        for batch, cap in zip(retained, caps):
            if cap:
                if batch.get('job'):
                    throttle(batch['job'], cap)
                else:
                    submit_batch(root, batch, cap)
                    save_state(root, state)
    else:
        print('Waiting for existing running tasks to drain before increasing caps', flush=True)
    save_state(root, state)
    print(json.dumps(dict(finished_batches_slots=state['finished_slots'],
        next_offset=state['next_offset'], active_arrays=[b.get('job') for b in retained],
        planned_caps=caps, concurrency=concurrency)), flush=True)
    return not retained and state['next_offset'] == config['target']


def run(root, window, concurrency, poll):
    root, config = campaign(root)
    if not (root / 'rolling_submission.json').exists():
        raise RuntimeError('Run handoff first; do not run alongside the original controller')
    with exclusive_directory(root / 'controller.lock'):
        state = json.loads((root / 'rolling_submission.json').read_text())
        while not tick(root, config, state, window, concurrency):
            time.sleep(poll)
        print('COMPLETE: all target slots saved; run final content verification', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['handoff', 'run'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--window', type=int, default=2)
    parser.add_argument('--concurrency', type=int, default=100)
    parser.add_argument('--poll', type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.window <= args.concurrency or args.poll < 1:
        parser.error('Require 1 <= window <= concurrency, and positive poll')
    if args.mode == 'handoff':
        handoff(Path(args.root))
    else:
        run(args.root, args.window, args.concurrency, args.poll)


if __name__ == '__main__':
    main()
