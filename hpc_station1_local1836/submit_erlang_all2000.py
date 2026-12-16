"""Validate frozen inputs; submit two 1000-task arrays and dependent plots."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from erlang_all2000 import HERE, OUT, prepare, atomic


def main(concurrency, dry_run):
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = prepare()
        receipt_path = OUT/'submission.json'
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else dict(
            algorithm_sha256=config['algorithm_sha256'], arrays={})
        if receipt['algorithm_sha256'] != config['algorithm_sha256']:
            raise ValueError('Submission code version mismatch')
        print('2000 queues; 11 K values per queue; no Pade; no queue re-solves.', flush=True)
        print('Each queue requests one exclusive whole node and all node memory; computation remains single-process.', flush=True)
        if dry_run:
            print('Dry run; no jobs submitted. Existing receipt:', json.dumps(receipt))
            return
        if not os.environ.get('PYTHON_BIN'):
            raise ValueError('Set PYTHON_BIN to the existing virtual environment')
        logs = OUT/'logs'
        logs.mkdir(exist_ok=True)

        def submit(arguments):
            result = subprocess.run(['sbatch', '--parsable', *arguments], cwd=HERE,
                                    check=True, capture_output=True, text=True)
            job = result.stdout.strip().split(';')[0]
            if not job.isdigit():
                raise ValueError(f'Unexpected sbatch response; inspect queue before retry: {result.stdout}')
            return job

        for offset in (0, 1000):
            key = str(offset)
            if key not in receipt['arrays']:
                job = submit([f'--array=0-999%{concurrency}',
                    f'--export=ALL,ERLANG_OFFSET={offset}',
                    f'--output={logs}/array_%A_%a.out', f'--error={logs}/array_%A_%a.err',
                    'erlang_all2000.sbatch'])
                receipt['arrays'][key] = job
                atomic(receipt_path, receipt)
                print(f'Array {job}: queues {offset}..{offset+999}', flush=True)
        if 'merge_job' not in receipt:
            dependency = ':'.join(receipt['arrays'][str(v)] for v in (0, 1000))
            receipt['merge_job'] = submit([f'--dependency=afterany:{dependency}', '--export=ALL',
                f'--output={logs}/merge_%j.out', f'--error={logs}/merge_%j.err',
                'erlang_all2000_merge.sbatch'])
            atomic(receipt_path, receipt)
        print('Submission:', json.dumps(receipt, indent=2), flush=True)
        print(f'At most {2*concurrency} exclusive-node array tasks concurrently; site policy may allow fewer.')
        print('Final archive:', OUT.with_suffix('.tar.gz'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concurrency', type=int, default=25, help='Per array, default 25 (50 total)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 1000:
        parser.error('concurrency must be 1..1000')
    main(args.concurrency, args.dry_run)
