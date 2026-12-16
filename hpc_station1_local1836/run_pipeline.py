"""One frozen queue: original solve, accurate moments, adaptive Appie fit."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from hpc_station1_remaining164 import run_queue as original
from hpc_station1_remaining164 import export_high_precision as hp
from numerics import mp, np, arb, arb_mat, ctx, KS, GRID, evaluate, matrices, all_moments_pass


def configure():
    original.HERE=HERE
    hp.HERE=HERE
    hp.OUT=HERE/'high_precision_inputs'


def reconstruct(index, data=None, input_dir=None, output_dir=None):
    data=original.manifest() if data is None else data
    job=data['jobs'][index]
    source=(hp.OUT if input_dir is None else Path(input_dir))/f'queue_{job["queue_index"]:04d}.json'
    saved=json.loads(source.read_text())
    assert saved['queue_index']==job['queue_index']
    assert saved['certified_moment_accuracy_bits']>=270 and np.array_equal(saved['grid'],GRID)
    moments=saved['normalized_moments']
    reference=np.array(saved['reference_lst'])
    direct=[]
    candidates={}
    for k in KS:
        row=dict(K=k,valid=False,status='not_run')
        try:
            curve80,_=evaluate(moments,k,80)
            curve,checks=evaluate(moments,k,120)
            delta=float(np.max(abs(curve80-curve)))
            if delta>1e-12:
                raise ValueError('80/120 digit reconstruction disagreement')
            with mp.workdps(120):
                ctx.dps=120
                left,mat,_=matrices(moments,k,120)
                inverse=(-mat).inv()
                vector=arb_mat([[1]]*mat.nrows())
                residuals=[]
                for j in range(1,22):
                    vector=inverse*vector
                    residuals.append(abs((left*vector)[0,0]*math.factorial(j)/arb(moments[j-1])-1))
                if not all_moments_pass(residuals,k):
                    raise ValueError('Required moment residual exceeds 1e-8')
                candidates[k]=dict(curve=curve,residuals=residuals)
            row.update(valid=True,status='ok',precision_check=delta,**checks)
        except Exception as exc:
            row['status']=f'{type(exc).__name__}: {exc}'
        direct.append(row)
    fits=[]
    curves=[]
    for row in direct:
        k=row['K'];selected=None
        for used in ([k] if row['valid'] else sorted((v for v in candidates if v<k),reverse=True)):
            if all_moments_pass(candidates[used]['residuals'],k):
                selected=used
                break
        fit=dict(K=k,direct_valid=row['valid'],direct_status=row['status'],valid=selected is not None,
                 used_K=selected,l2=None,moment_relative_residual=None)
        if selected is not None:
            curve=candidates[selected]['curve']
            fit['l2']=float(np.sqrt(np.trapezoid((curve-reference)**2,GRID)))
            fit['moment_relative_residual']=max(float(v.upper()) for v in candidates[selected]['residuals'][:k])
        else:
            curve=np.full(200,np.nan)
        fits.append(fit);curves.append(curve)
    result=dict(queue_index=job['queue_index'],job_index=index,group=job['group'],task=job['task'],
                example_id=int(job['plan']['example_id']),fits=fits,
                complete_all_K=all(f['valid'] for f in fits),
                method='80/120-digit MEFromMoments/Appie with all-K-verified adaptive order; no Pade',
                limitation='Original float64 queue solver and analytic reference')
    dest=HERE/'adaptive_results' if output_dir is None else Path(output_dir)
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/f'queue_{job["queue_index"]:04d}.npz',grid=GRID,reference_lst=reference,fitted_lst=np.array(curves))
    target=dest/f'queue_{job["queue_index"]:04d}.json'
    temporary=target.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result,indent=2));temporary.replace(target)
    print(json.dumps(dict(queue=job['queue_index'],complete_all_K=result['complete_all_K'])),flush=True)


def run(index):
    import fcntl
    data=original.manifest()
    assert 0<=index<len(data['jobs'])
    locks=HERE/'pipeline_locks';locks.mkdir(exist_ok=True)
    with (locks/f'{index}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original.run(index)
        job=data['jobs'][index]
        if not (hp.OUT/f'queue_{job["queue_index"]:04d}.json').exists():
            hp.run(index)
        reconstruct(index)


def pack():
    data=original.manifest()
    files=[HERE/'manifest.json']
    failed=0
    for job in data['jobs']:
        name=f'queue_{job["queue_index"]:04d}.json'
        for sub in ('high_precision_inputs','adaptive_results'):
            path=HERE/sub/name
            row=json.loads(path.read_text())
            assert row['queue_index']==job['queue_index']
            if sub=='adaptive_results':
                assert [r['K'] for r in row['fits']]==list(KS)
                failed+=not row['complete_all_K']
            files.append(path)
    archive=HERE/'station1_local1836_precision_results.tar.gz'
    with tarfile.open(archive,'w:gz') as handle:
        for path in files:
            handle.add(path,arcname=path.relative_to(HERE).as_posix())
    print('Ready to download:',archive,'incomplete reconstructions:',failed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--pack',action='store_true')
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    configure()
    if args.prepare:
        original.prepare()
        print('High-precision dependencies OK')
    elif args.pack:
        pack()
    elif args.index is not None:
        run(args.index)
    else:
        parser.error('Use --prepare, --pack or --index')
