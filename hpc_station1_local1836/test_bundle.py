import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import mpmath as mp
import numpy as np
import numerics

HERE=Path(__file__).resolve().parent


class BundleTests(unittest.TestCase):
    def test_all_original_cases_are_disjoint(self):
        data=json.loads((HERE/'manifest.json').read_text())
        prior=json.loads((HERE.parent/'hpc_station1_remaining164/manifest.json').read_text())
        ids={j['queue_index'] for j in data['jobs']}
        others={j['queue_index'] for j in prior['jobs']}
        self.assertEqual(len(ids),1836)
        self.assertFalse(ids&others)
        self.assertEqual(ids|others,set(range(2000)))
        archive=HERE/'frozen_inputs.tar.gz'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),data['archive_sha256'])
        with tarfile.open(archive) as handle:
            contents={m.name:handle.extractfile(m).read() for m in handle.getmembers()}
        for name,digest in data['input_sha256'].items():
            self.assertEqual(hashlib.sha256(contents[name]).hexdigest(),digest)
        for job in data['jobs']:
            key=f'inputs/{job["group"]}/task_{job["task"]}'
            rows=list(csv.DictReader(io.StringIO(contents[key+'/experiment_plan.csv'].decode())))
            self.assertIn(job['plan'],rows)
            self.assertEqual(job['queue_index'],data['jobs'][job['job_index']]['queue_index'])

    def test_numerical_recurrences_unchanged(self):
        portable=ast.parse((HERE/'numerics.py').read_text())
        original_files={'me_from_moments':'station1_precision_audit.py',
                        'evaluate':'station2_mefrommoments_high_precision_200.py',
                        'matrices':'diagnose_station2_appie_failures.py',
                        'all_moments_pass':'diagnose_station2_appie_failures.py'}
        for name,file in original_files.items():
            tree=ast.parse((HERE.parent/file).read_text())
            before=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            after=next(n for n in portable.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(before),ast.dump(after))

    def test_analytic_distribution(self):
        values,info=numerics.evaluate(['1'],1,120)
        np.testing.assert_allclose(values,1/(1+numerics.GRID),rtol=1e-14)
        self.assertLess(info['moment_relative_error'],1e-90)

    def test_single_queue_pipeline(self):
        import run_pipeline as pipeline
        job=json.loads((HERE/'manifest.json').read_text())['jobs'][0]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            out=root/'results'/f'queue_{job["queue_index"]:04d}'
            out.mkdir(parents=True)
            source=HERE/'inputs'/job['group']/f'task_{job["task"]}'
            shutil.copy2(source/'ph_pools.pkl',out/'ph_pools.pkl')
            with (out/'experiment_plan.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(job['plan']))
                writer.writeheader();writer.writerow(job['plan'])
            process=subprocess.run([sys.executable,str(HERE/'inputs/generate_phph1_dataset_snapshot.py'),
                '--output-dir',str(out),'--num-examples','20','--arrival-size',str(job['arrival_size']),
                '--service-size',str(job['service_size']),'--num-moments','21',
                '--k-list',','.join(map(str,range(1,22,2))),'--s-max','20','--s-points','200',
                '--seed',str(job['seed']),'--resume','1'],capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr[-2000:])
            with (out/'examples_pkl'/f'example_{int(job["plan"]["example_id"]):06d}.pkl').open('rb') as handle:
                saved=pickle.load(handle)
            data=pipeline.hp.extract(saved['sojourn_beta'],saved['sojourn_T'])
            data.update(queue_index=job['queue_index'],grid=saved['s_grid'].tolist(),reference_lst=saved['true_lst_norm'].tolist())
            hp=root/'high_precision_inputs';hp.mkdir()
            name=f'queue_{job["queue_index"]:04d}.json'
            (hp/name).write_text(json.dumps(data))
            (root/'manifest.json').write_text(json.dumps({'jobs':[job]}))
            try:
                pipeline.HERE=root;pipeline.configure()
                pipeline.reconstruct(0)
                result=json.loads((root/'adaptive_results'/name).read_text())
                self.assertEqual([r['K'] for r in result['fits']],list(range(1,22,2)))
            finally:
                pipeline.HERE=HERE;pipeline.configure()
        with mp.workdps(120):
            weights=list(map(mp.mpf,['.2','.3','.5']))
            rates=list(map(mp.mpf,['.7','2','5']))
            moments=[mp.nstr(mp.factorial(k)*sum(w/r**k for w,r in zip(weights,rates)),110) for k in range(1,6)]
        values,info=numerics.evaluate(moments,5,120)
        expected=sum(float(w)*float(r)/(float(r)+numerics.GRID) for w,r in zip(weights,rates))
        np.testing.assert_allclose(values,expected,rtol=1e-14)
        self.assertLess(info['moment_relative_error'],1e-90)


if __name__=='__main__':
    unittest.main()
