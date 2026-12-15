"""Read-only checks of the frozen input bundle and its pending queue map."""
import csv
import hashlib
import io
import json
import pickle
from pathlib import Path
import tarfile
import unittest

HERE=Path(__file__).resolve().parent


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((HERE/'manifest.json').read_text())

    def test_pending_cohort(self):
        data=self.manifest
        self.assertEqual(data['pending'],164)
        self.assertEqual(data['completed_locally'],1836)
        self.assertEqual(len(set(j['queue_index'] for j in data['jobs'])),164)
        self.assertEqual([j['job_index'] for j in data['jobs']],list(range(164)))
        self.assertTrue(all(j['group']=='PH100_PH40' for j in data['jobs']))
        for job in data['jobs']:
            self.assertEqual(job['queue_index'],1600+job['task']*20+int(job['plan']['example_id']))
            self.assertEqual(job['seed'],50080+job['task'])
        self.assertEqual({j['queue_index'] for j in data['jobs']},set(range(1818,1820))|set(range(1838,2000)))

    def test_hashes_and_original_plans(self):
        archive=HERE/'frozen_inputs.tar.gz'
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),self.manifest['archive_sha256'])
        with tarfile.open(archive) as handle:
            members={m.name:handle.extractfile(m).read() for m in handle.getmembers()}
        self.assertEqual(set(members),set(self.manifest['input_sha256']))
        for name,payload in members.items():
            self.assertEqual(hashlib.sha256(payload).hexdigest(),self.manifest['input_sha256'][name])
        self.assertEqual(hashlib.sha256(members['inputs/generate_phph1_dataset_snapshot.py']).hexdigest(),self.manifest['source_generator_sha256'])
        for job in self.manifest['jobs']:
            key=f'inputs/{job["group"]}/task_{job["task"]}/experiment_plan.csv'
            plan=list(csv.DictReader(io.StringIO(members[key].decode())))
            self.assertEqual(job['plan'],next(row for row in plan if row['example_id']==job['plan']['example_id']))
            pool_key=f'inputs/{job["group"]}/task_{job["task"]}/ph_pools.pkl'
            pools=pickle.loads(members[pool_key])
            for role,size in [('arrival',job['arrival_size']),('service',job['service_size'])]:
                pool=pools[role+'_pool']
                self.assertEqual(len(pool),45)
                item=next(p for p in pool if p['id']==int(job['plan'][role+'_pool_id']))
                self.assertEqual(item['T'].shape,(size,size))


if __name__=='__main__':
    unittest.main()
