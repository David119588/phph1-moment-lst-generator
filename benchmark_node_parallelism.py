"""Isolated same-node process-count pilot; never modify the production campaign."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import csv
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import socket
import statistics
import threading
import time

import numpy as np

from generate_unique_campaign import algorithm_hash, campaign, run_worker, slot_path
from phph1_content_store import ContentStore, content_digest


def worker_init(pid_dir):
    Path(pid_dir, str(os.getpid())).touch()


def sample(root, slot):
    root = Path(root)
    started = time.perf_counter()
    os.environ['CAMPAIGN_OFFSET'] = str(slot - 1)
    os.environ['SLURM_ARRAY_TASK_ID'] = '0'
    with (root / 'logs' / f'{slot:06d}.log').open('w') as handle:
        with redirect_stdout(handle), redirect_stderr(handle):
            try:
                run_worker(root, 30)
                result = dict(slot=slot, ok=True)
            except Exception as exc:
                result = dict(slot=slot, ok=False, error=repr(exc))
                print(repr(exc), flush=True)
    result.update(seconds=time.perf_counter() - started, pid=os.getpid())
    return result


def rss_bytes(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return 0


class RssMonitor:
    """Sample summed parent/worker RSS; shared pages may be counted multiple times."""
    def __init__(self, pid_dir):
        self.pid_dir = pid_dir
        self.stop = threading.Event()
        self.peak = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            pids = [os.getpid()] + [int(p.name) for p in self.pid_dir.iterdir()]
            self.peak = max(self.peak, sum(rss_bytes(pid) for pid in pids))
            self.stop.wait(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop.set()
        self.thread.join()


def run_configuration(root, source, slots, workers, repeat):
    folder, config = campaign(root / f'p{workers}_r{repeat}', source['target'])
    config['seed'] = source['seed']
    ContentStore.atomic_bytes(folder / 'campaign.json', json.dumps(config).encode())
    ContentStore(folder / 'data')  # Bootstrap before the timed concurrent work.
    pid_dir = folder / 'pids'
    pid_dir.mkdir()
    results = []
    started = time.perf_counter()
    with RssMonitor(pid_dir) as memory:
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=worker_init, initargs=(str(pid_dir),)) as pool:
            futures = [pool.submit(sample, str(folder), slot) for slot in slots]
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(ok=False, error=repr(exc))
                results.append(result)
                print(json.dumps(dict(processes=workers, repeat=repeat,
                    finished=len(results), total=len(slots), result=result)), flush=True)
                ContentStore.atomic_bytes(folder / 'tasks.json', json.dumps(results).encode())
    elapsed = time.perf_counter() - started
    successes = sum(r['ok'] for r in results)
    summary = dict(processes=workers, repeat=repeat, samples=len(slots), saved=successes,
        failures=len(slots)-successes, wall_seconds=elapsed,
        samples_per_hour=successes / elapsed * 3600,
        sampled_peak_summed_rss_gib=memory.peak / 2**30, folder=str(folder))
    ContentStore.atomic_bytes(folder / 'summary.json', json.dumps(summary, indent=2).encode())
    return summary


def compare_results(baseline, folder, slots):
    exact = True
    max_delta = 0.0
    for slot in slots:
        with slot_path(baseline, slot).open('rb') as handle:
            a = pickle.load(handle)
        with slot_path(folder, slot).open('rb') as handle:
            b = pickle.load(handle)
        exact = exact and content_digest(a) == content_digest(b)
        for left, right in zip(a, b):
            left, right = np.asarray(left), np.asarray(right)
            max_delta = max(max_delta, float(np.max(np.abs(left-right))))
            if not np.allclose(left, right, rtol=1e-10, atol=1e-12):
                return dict(numeric_match=False, exact_match=False, max_log_moment_delta=max_delta)
        receipt_a = json.loads((baseline / 'receipts' / f'{slot:06d}.json').read_text())
        receipt_b = json.loads((folder / 'receipts' / f'{slot:06d}.json').read_text())
        if receipt_a['attempt'] != receipt_b['attempt']:
            return dict(numeric_match=False, exact_match=False, max_log_moment_delta=max_delta)
    return dict(numeric_match=True, exact_match=exact, max_log_moment_delta=max_delta)


def aggregate(rows, configs, repeats):
    groups = []
    for workers in configs:
        selected = [r for r in rows if r['processes'] == workers]
        eligible = len(selected) == repeats and all(
            not r['failures'] and r.get('numeric_match', False) for r in selected)
        groups.append(dict(processes=workers, eligible=eligible,
            median_samples_per_hour=statistics.median(r['samples_per_hour'] for r in selected),
            max_sampled_summed_rss_gib=max(r['sampled_peak_summed_rss_gib'] for r in selected)))
    valid = [r for r in groups if r['eligible']]
    best = max(valid, key=lambda r: r['median_samples_per_hour']) if valid else None
    baseline = next((r for r in valid if r['processes'] == 1), None)
    return dict(configurations=groups, fastest_processes=best['processes'] if best else None,
        pilot_speedup_vs_one=(best['median_samples_per_hour']/baseline['median_samples_per_hour']
                              if best and baseline else None),
        production_changed=False, recommendation_is_pilot_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-campaign', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--processes', type=int, nargs='+', default=[1, 2, 4, 8])
    args = parser.parse_args()
    configs = sorted(set(args.processes))
    if args.samples < 1 or args.repeats < 1 or 1 not in configs or min(configs) < 1:
        parser.error('Positive samples/repeats/processes and a 1-process baseline required')
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    allocated = int(os.environ.get('SLURM_CPUS_PER_TASK', cpus))
    if max(configs) > min(cpus, allocated):
        parser.error('Requested process count exceeds allocated/available CPUs')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        if os.environ.get(name) != '1':
            parser.error(f'{name} must be 1 before Python starts')
    source_path = Path(args.source_campaign).resolve()
    output = Path(args.output).resolve()
    if output == source_path or source_path in output.parents or output in source_path.parents:
        parser.error('Benchmark output must be outside the production campaign tree')
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((source_path / 'campaign.json').read_text())
    if source['algorithm'] != algorithm_hash():
        raise ValueError('Current generator differs from production campaign algorithm')
    if args.samples > source['target']:
        parser.error('Sample count exceeds production target')
    rng = random.Random(572901)
    slots = rng.sample(range(1, source['target'] + 1), args.samples)
    orders = []
    for repeat in range(args.repeats):
        order = configs.copy()
        rng.shuffle(order)
        orders.append(order)
    plan = dict(source_campaign=str(source_path), source=source, slots=slots, orders=orders,
        samples=args.samples, repeats=args.repeats, host=socket.gethostname(), cpus=cpus,
        allocated_cpus=allocated, algorithm=algorithm_hash(), slurm_job=os.environ.get('SLURM_JOB_ID'))
    ContentStore.atomic_bytes(output / 'plan.json', json.dumps(plan, indent=2).encode())
    rows = []
    for repeat, order in enumerate(orders, start=1):
        for workers in order:
            print(f'Starting {workers} processes, repeat {repeat}', flush=True)
            rows.append(run_configuration(output, source, slots, workers, repeat))
            ContentStore.atomic_bytes(output / 'runs.json', json.dumps(rows, indent=2).encode())
    baseline = next((Path(r['folder']) for r in rows if r['processes'] == 1 and not r['failures']), None)
    for row in rows:
        if not row['failures'] and baseline is not None:
            row.update(compare_results(baseline, Path(row['folder']), slots))
        else:
            row.update(numeric_match=False, exact_match=False, max_log_moment_delta=None)
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = aggregate(rows, configs, args.repeats)
    ContentStore.atomic_bytes(output / 'report.json', json.dumps(report, indent=2).encode())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
