"""Submit only unrecorded queue indices as a Slurm array (default 25 at once)."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def read_ledger(path,total):
    records={}
    if path.exists():
        with path.open(newline='') as handle:
            for row in csv.reader(handle,delimiter='\t'):
                if not row:
                    continue
                if len(row)!=2 or not row[0].isdigit() or not re.fullmatch(r'\d+(?:_\d+)?(?:;[^\s;]+)?',row[1]):
                    raise ValueError(f'Malformed ledger row: {row}')
                index=int(row[0])
                if index in records or not 0<=index<total:
                    raise ValueError(f'Duplicate or invalid ledger index: {index}')
                records[index]=row[1]
    return records


def append_receipt(ledger,receipt,total):
    records=read_ledger(ledger,total)
    with ledger.open('a',newline='') as handle:
        for task,index in enumerate(receipt['indices']):
            job=f'{receipt["job_id"]}_{task}'
            if index in records:
                if records[index]!=job:
                    raise ValueError(f'Conflicting existing submission for index {index}')
                continue
            handle.write(f'{index}\t{job}\n')
        handle.flush()
        os.fsync(handle.fileno())


def main(concurrency,dry_run):
    import fcntl
    total=len(json.loads((HERE/'manifest.json').read_text())['jobs'])
    ledger=HERE/'submitted_jobs.tsv'
    with (HERE/'.submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipts=HERE/'array_submissions'
        if receipts.exists():
            for path in sorted(receipts.glob('receipt_*.json')):
                receipt=json.loads(path.read_text())
                if dry_run:
                    continue
                append_receipt(ledger,receipt,total)
        submitted=read_ledger(ledger,total)
        indices=[i for i in range(total) if i not in submitted]
        print(f'Recorded: {len(submitted)}; remaining to submit: {len(indices)}',flush=True)
        if not indices or dry_run:
            return
        if len(indices)>1000:
            raise ValueError('More than 1000 missing indices: ask for a site-sized array split before submitting')
        env=dict(os.environ,STATION1_BUNDLE=str(HERE),
                 BUTOOLS_PATH=os.environ.get('BUTOOLS_PATH','/scratch200/davidfine/butools2/Python'))
        python=env.get('PYTHON_BIN')
        if not python:
            raise ValueError('Set PYTHON_BIN to the existing virtual environment')
        subprocess.run([python,'run_pipeline.py','--prepare'],cwd=HERE,env=env,check=True)
        receipts.mkdir(exist_ok=True)
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        mapping=receipts/f'map_{stamp}.json'
        with mapping.open('x') as handle:
            json.dump(indices,handle)
        env['STATION1_ARRAY_MAP']=str(mapping)
        (HERE/'logs').mkdir(exist_ok=True)
        result=subprocess.run(['sbatch','--parsable',f'--array=0-{len(indices)-1}%{concurrency}',
            '--export=ALL',f'--output={HERE}/logs/array_%A_%a.out',
            f'--error={HERE}/logs/array_%A_%a.err','run.sbatch'],
            cwd=HERE,env=env,check=True,text=True,capture_output=True)
        job_id=result.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise ValueError(f'Unexpected sbatch output; inspect map before retry: {result.stdout}')
        receipt=dict(job_id=job_id,indices=indices,map=str(mapping),concurrency=concurrency)
        receipt_path=receipts/f'receipt_{stamp}.json'
        with receipt_path.open('x') as handle:
            json.dump(receipt,handle,indent=2)
        append_receipt(ledger,receipt,total)
        print(f'Submitted array {job_id}: {len(indices)} tasks, at most {concurrency} running together',flush=True)
        print('All existing standalone jobs left unchanged; ledger includes array task IDs',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concurrency',type=int,default=25)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.concurrency<1:
        parser.error('--concurrency must be positive')
    main(args.concurrency,args.dry_run)
