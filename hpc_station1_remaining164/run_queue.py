"""Run one frozen pending queue, without changing the numerical generator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    return json.loads((HERE/'manifest.json').read_text())


def prepare():
    data = manifest()
    archive = HERE/'frozen_inputs.tar.gz'
    assert sha(archive)==data['archive_sha256'], 'Archive checksum mismatch'
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            target = (HERE/member.name).resolve()
            if not member.isfile() or HERE not in target.parents or member.name not in data['input_sha256']:
                raise ValueError(f'Unexpected archive member: {member.name}')
            payload = handle.extractfile(member).read()
            assert hashlib.sha256(payload).hexdigest()==data['input_sha256'][member.name]
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                assert sha(target)==data['input_sha256'][member.name], f'Existing input changed: {target}'
            else:
                target.write_bytes(payload)
    verify(data)
    # Existing cluster environment must provide these; never install into it silently.
    if os.environ.get('BUTOOLS_PATH'):
        sys.path.insert(0,os.environ['BUTOOLS_PATH'])
    import numpy, pandas, scipy, matplotlib, tqdm
    from butools.ph import MEFromMoments
    from butools.queues import MAPMAP1
    for name in data['input_sha256']:
        if name.endswith('/ph_pools.pkl'):
            with (HERE/name).open('rb') as handle:
                pools = pickle.load(handle)
            assert len(pools['arrival_pool'])==len(pools['service_pool'])==45
    print('Environment:',sys.version,numpy.__version__,pandas.__version__,scipy.__version__)
    print(f'Ready: {data["pending"]} frozen queues, unchanged generator')


def verify(data):
    for name,digest in data['input_sha256'].items():
        assert sha(HERE/name)==digest, f'Input checksum mismatch: {name}'


def run(index):
    import fcntl
    data = manifest()
    if not 0 <= index < len(data['jobs']):
        raise ValueError('Job index must be from 0 to 163')
    verify(data)
    job = data['jobs'][index]
    out = HERE/'results'/f'queue_{job["queue_index"]:04d}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.running.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pool = HERE/'inputs'/job['group']/f'task_{job["task"]}'/'ph_pools.pkl'
        dest = out/'ph_pools.pkl'
        if dest.exists():
            assert sha(dest)==sha(pool)
        else:
            shutil.copy2(pool,dest)
        plan = out/'experiment_plan.csv'
        if plan.exists():
            with plan.open(newline='') as handle:
                assert list(csv.DictReader(handle))==[job['plan']]
        else:
            with plan.open('w',newline='') as handle:
                writer = csv.DictWriter(handle,fieldnames=list(job['plan']))
                writer.writeheader()
                writer.writerow(job['plan'])
        generator = HERE/'inputs/generate_phph1_dataset_snapshot.py'
        env = dict(os.environ,MPLBACKEND='Agg')
        threads = os.environ.get('SLURM_CPUS_PER_TASK','4')
        env.update({key:threads for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
        args = [sys.executable,'-u',str(generator),'--num-examples','20',
                '--arrival-size',str(job['arrival_size']),'--service-size',str(job['service_size']),
                '--rho-min','.3','--rho-max','.95','--num-moments','21',
                '--k-list',','.join(map(str,range(1,22,2))),'--s-max','20','--s-points','200',
                '--per-family-per-band','3','--seed',str(job['seed']),'--output-dir',str(out),'--resume','1']
        print(json.dumps(job),flush=True)
        subprocess.run(args,env=env,check=True,cwd=HERE)
        with (out/'examples_summary.csv').open(newline='') as handle:
            records = list(csv.DictReader(handle))
        assert any(int(r['example_id'])==int(job['plan']['example_id']) and r['status']=='ok' for r in records), 'Queue calculation failed; inspect failures.csv'
        with (out/'fits_summary.csv').open(newline='') as handle:
            fits = [r for r in csv.DictReader(handle) if int(r['example_id'])==int(job['plan']['example_id'])]
        assert len(fits)==11 and {int(r['K']) for r in fits}==set(range(1,22,2)), 'Incomplete K grid'
        assert (out/'examples_pkl'/f'example_{int(job["plan"]["example_id"]):06d}.pkl').is_file()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--index',type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.index is not None:
        run(args.index)
    else:
        parser.error('Specify --prepare or --index')
