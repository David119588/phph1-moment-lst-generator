"""Freeze only pending inputs from the stopped original experiment."""
import csv
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import tarfile
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'station1_original_git_full_rerun_k21_20261207'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config = json.loads((ROOT/'config.json').read_text())
    snapshot = ROOT/'generate_phph1_dataset_snapshot.py'
    assert sha(snapshot) == config['generator_sha256']
    tree = ast.parse(snapshot.read_text(encoding='utf-8-sig'))
    module = ast.fix_missing_locations(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]))
    namespace = dict(np=np,pd=pd,math=math,os=os,sys=sys,Path=Path,warnings=warnings,__file__=str(snapshot))
    exec(compile(module,str(snapshot),'exec'),namespace)
    jobs, inputs, completed = [], {}, 0
    for group_index, group in enumerate(config['groups']):
        for task in range(20):
            folder = ROOT/group/f'task_{task}'
            summary = folder/'examples_summary.csv'
            done = set()
            if summary.exists() and summary.stat().st_size > 2:
                with summary.open(newline='') as handle:
                    done = {int(row['example_id']) for row in csv.DictReader(handle) if row['status']=='ok'}
            completed += len(done)
            if len(done)==20:
                continue
            if not (folder/'ph_pools.pkl').exists():
                prepared = HERE/'prepared_inputs'/group/f'task_{task}'
                prepared.mkdir(parents=True,exist_ok=True)
                seed = 50000+20*group_index+task
                if not (prepared/'ph_pools.pkl').exists():
                    print('Preparing original seeded pool:',group,task,flush=True)
                    pools = {}
                    for role,size,offset in [('arrival',config['sizes'][group_index][0],1),('service',config['sizes'][group_index][1],2)]:
                        pools[role+'_pool'] = namespace['build_diverse_ph_pool'](ph_size=size,per_band=3,
                            families=['general','coxian','hyper_erlang'],
                            scv_bands=[(.15,.3),(.3,.6),(.6,1.),(1.,2.),(2.,5.)],seed=seed+offset)
                    with (prepared/'ph_pools.pkl').open('wb') as handle:
                        pickle.dump(pools,handle)
                if not (prepared/'experiment_plan.csv').exists():
                    rng = np.random.default_rng(seed+100)
                    plan = [dict(example_id=i,arrival_pool_id=int(rng.choice(45)),
                                 service_pool_id=int(rng.choice(45)),rho_target=float(rng.uniform(.3,.95))) for i in range(20)]
                    pd.DataFrame(plan).to_csv(prepared/'experiment_plan.csv',index=False)
                folder = prepared
            with (folder/'experiment_plan.csv').open(newline='') as handle:
                plan = list(csv.DictReader(handle))
            for row in plan:
                example = int(row['example_id'])
                if example in done:
                    continue
                key = f'{group}/task_{task}'
                inputs[key] = folder
                jobs.append(dict(job_index=len(jobs), queue_index=group_index*400+task*20+example,
                                 group=group, task=task, plan=row,
                                 arrival_size=config['sizes'][group_index][0],
                                 service_size=config['sizes'][group_index][1],
                                 seed=50000+20*group_index+task))
    assert completed == 1836 and len(jobs)==164
    files = {'inputs/generate_phph1_dataset_snapshot.py':snapshot,'inputs/config.json':ROOT/'config.json'}
    for key, folder in inputs.items():
        for name in ('ph_pools.pkl','experiment_plan.csv'):
            files[f'inputs/{key}/{name}'] = folder/name
    hashes = {name:sha(path) for name,path in files.items()}
    with tarfile.open(HERE/'frozen_inputs.tar.gz','w:gz') as archive:
        for name,path in files.items():
            archive.add(path,arcname=name,recursive=False)
    manifest = dict(completed_locally=completed,pending=len(jobs),jobs=jobs,
                    input_sha256=hashes,archive_sha256=sha(HERE/'frozen_inputs.tar.gz'),
                    source_generator_sha256=config['generator_sha256'])
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Frozen queues:',len(jobs),'archive bytes:',(HERE/'frozen_inputs.tar.gz').stat().st_size)


if __name__=='__main__':
    main()
