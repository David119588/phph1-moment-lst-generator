"""Freeze local original cases and portable, unchanged numerical recurrences."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT/'station1_original_git_full_rerun_k21_20261207'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    config=json.loads((SOURCE/'config.json').read_text())
    files={'inputs/config.json':SOURCE/'config.json',
           'inputs/generate_phph1_dataset_snapshot.py':SOURCE/'generate_phph1_dataset_snapshot.py'}
    assert digest(files['inputs/generate_phph1_dataset_snapshot.py'])==config['generator_sha256']
    jobs=[]
    for g,group in enumerate(config['groups']):
        for task in range(20):
            folder=SOURCE/group/f'task_{task}'
            path=folder/'examples_summary.csv'
            if not path.exists():
                continue
            with path.open(newline='') as handle:
                done={int(r['example_id']) for r in csv.DictReader(handle) if r['status']=='ok'}
            with (folder/'experiment_plan.csv').open(newline='') as handle:
                plan=list(csv.DictReader(handle))
            for name in ('ph_pools.pkl','experiment_plan.csv'):
                files[f'inputs/{group}/task_{task}/{name}']=folder/name
            for row in plan:
                if int(row['example_id']) in done:
                    jobs.append(dict(job_index=len(jobs),queue_index=g*400+task*20+int(row['example_id']),
                        group=group,task=task,plan=row,arrival_size=config['sizes'][g][0],
                        service_size=config['sizes'][g][1],seed=50000+20*g+task))
    prior=json.loads((ROOT/'hpc_station1_remaining164/manifest.json').read_text())
    ids={j['queue_index'] for j in jobs};other={j['queue_index'] for j in prior['jobs']}
    assert len(jobs)==len(ids)==1836 and not ids&other and ids|other==set(range(2000))
    with tarfile.open(HERE/'frozen_inputs.tar.gz','w:gz') as archive:
        for name,path in files.items():
            archive.add(path,arcname=name,recursive=False)
    manifest=dict(pending=1836,jobs=jobs,input_sha256={n:digest(p) for n,p in files.items()},
                  archive_sha256=digest(HERE/'frozen_inputs.tar.gz'),
                  source_generator_sha256=config['generator_sha256'])
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    pieces=['import math\nimport mpmath as mp\nimport numpy as np\nfrom flint import arb, arb_mat, ctx\nGRID=np.linspace(0.,20.,200)\nKS=tuple(range(1,22,2))\nTOL="1e-8"\n']
    sources={
      'station1_precision_audit.py':['me_from_moments'],
      'station2_mefrommoments_high_precision_200.py':['evaluate'],
      'diagnose_station2_appie_failures.py':['matrices','all_moments_pass']}
    for file,names in sources.items():
        tree=ast.parse((ROOT/file).read_text(encoding='utf-8-sig'))
        for name in names:
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            pieces.append(ast.unparse(node)+'\n')
    (HERE/'numerics.py').write_text('\n'.join(pieces),encoding='utf-8')
    print('Frozen queues',len(jobs),'archive bytes',(HERE/'frozen_inputs.tar.gz').stat().st_size)


if __name__=='__main__':
    main()
