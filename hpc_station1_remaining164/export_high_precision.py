"""Export high-precision moments and saved LSTs, without resolving any queue."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tarfile

import numpy as np
from flint import arb_mat, ctx

HERE=Path(__file__).resolve().parent
OUT=HERE/'high_precision_inputs'


def extract(alpha,matrix,count=21):
    for digits in (110,160,220):
        ctx.dps=digits
        inverse=arb_mat((-matrix).tolist()).inv()
        left=arb_mat(np.asarray(alpha).reshape(1,-1).tolist())
        vector=arb_mat([[1]]*len(matrix))
        raw=[]
        for k in range(1,count+1):
            vector=inverse*vector
            raw.append((left*vector)[0,0]*math.factorial(k))
        mean=raw[0]
        normalized=[v/mean**k for k,v in enumerate(raw,1)]
        bits=min(v.rel_accuracy_bits() for v in normalized)
        if bits>=270 and mean>0:
            return dict(mean=mean.mid().str(90,radius=False),
                        normalized_moments=[v.mid().str(90,radius=False) for v in normalized],
                        extraction_digits=digits,certified_moment_accuracy_bits=int(bits))
    raise ValueError('Could not certify 80 decimal digits conditional on saved ME matrices')


def run(index):
    manifest=json.loads((HERE/'manifest.json').read_text())
    job=manifest['jobs'][index]
    assert job['job_index']==index
    OUT.mkdir(exist_ok=True)
    target=OUT/f'queue_{job["queue_index"]:04d}.json'
    if target.exists():
        raise ValueError(f'Export already exists; inspect before retry: {target}')
    source=HERE/'results'/f'queue_{job["queue_index"]:04d}'/'examples_pkl'/f'example_{int(job["plan"]["example_id"]):06d}.pkl'
    with source.open('rb') as handle:
        saved=pickle.load(handle)
    assert saved['example_id']==int(job['plan']['example_id'])
    grid=np.asarray(saved['s_grid'])
    assert np.array_equal(grid,np.linspace(0,20,200))
    result=extract(saved['sojourn_beta'],saved['sojourn_T'])
    mean_delta=abs(float(result['mean'])/float(saved['mean_sojourn'])-1)
    if mean_delta>1e-8:
        raise ValueError(f'Mean changed materially; saved reference needs reevaluation: {mean_delta}')
    result.update(queue_index=job['queue_index'],group=job['group'],task=job['task'],
                  example_id=saved['example_id'],source_pickle_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  original_mean=float(saved['mean_sojourn']),
                  relative_mean_change=mean_delta,
                  reference_lst=np.asarray(saved['true_lst_norm']).tolist(),grid=grid.tolist(),
                  limitation='Precision conditional on original float64 queue-solver matrices; no queue re-solve')
    temporary=target.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result,indent=2))
    temporary.replace(target)
    print('Exported',job['queue_index'],result['certified_moment_accuracy_bits'],'accuracy bits',flush=True)


def pack():
    manifest=json.loads((HERE/'manifest.json').read_text())
    paths=[]
    for job in manifest['jobs']:
        path=OUT/f'queue_{job["queue_index"]:04d}.json'
        row=json.loads(path.read_text())
        assert row['queue_index']==job['queue_index'] and len(row['normalized_moments'])==21
        assert row['certified_moment_accuracy_bits']>=270 and len(row['reference_lst'])==200
        paths.append(path)
    archive=HERE/'station1_remaining164_high_precision.tar.gz'
    with tarfile.open(archive,'w:gz') as handle:
        handle.add(HERE/'manifest.json',arcname='manifest.json')
        for path in paths:
            handle.add(path,arcname=f'high_precision_inputs/{path.name}')
    print('Ready to download:',archive,'bytes:',archive.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=int,choices=range(164))
    parser.add_argument('--pack',action='store_true')
    args=parser.parse_args()
    if args.pack:
        pack()
    elif args.index is not None:
        run(args.index)
    else:
        parser.error('Specify --index or --pack')
