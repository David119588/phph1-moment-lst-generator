import copy
import tempfile
import unittest
from unittest.mock import patch
import json
import types
from pathlib import Path

from merge_plot_2000 import KS, main, summarize, validate_fit, write_csv


class MergeTests(unittest.TestCase):
    def fixture(self):
        job = dict(queue_index=7, group='test', task=2, plan={'example_id': '3'})
        row = dict(queue_index=7, group='test', task=2, example_id=3,
                   complete_all_K=True, fits=[dict(K=k, valid=True, direct_valid=True,
                   used_K=k, l2=1/k, moment_relative_residual=1e-10) for k in KS])
        return job, row

    def test_fixed_cohort_not_per_k_selection(self):
        job, row = self.fixture()
        other = copy.deepcopy(row)
        other['complete_all_K'] = False
        other['fits'][-1].update(valid=False, l2=None, used_K=None)
        validate_fit(row, job)
        validate_fit(other, job)
        cohort, summary = summarize([row, other])
        self.assertEqual(len(cohort), 1)
        self.assertEqual(summary[0]['valid_at_K'], 2)
        self.assertEqual(summary[-1]['valid_at_K'], 1)
        self.assertEqual(summary[-1]['mean_l2'], 1/21)
        self.assertTrue(all(s['fixed_cohort'] == 1 for s in summary))

    def test_invalid_results_rejected(self):
        job, row = self.fixture()
        row['fits'][-1]['used_K'] = 23
        with self.assertRaises(ValueError):
            validate_fit(row, job)
        row['fits'][-1]['used_K'] = 21
        row['fits'][-1]['l2'] = float('nan')
        with self.assertRaises(ValueError):
            validate_fit(row, job)

    def test_no_success_keeps_failure_counts(self):
        _, row = self.fixture()
        row['complete_all_K'] = False
        row['fits'][0].update(valid=False, l2=None, used_K=None)
        cohort, summary = summarize([row])
        self.assertEqual(cohort, [])
        self.assertIsNone(summary[0]['mean_l2'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'summary.csv'
            write_csv(path, summary)
            self.assertEqual(len(path.read_text().splitlines()), 12)

    def test_full_merge_and_four_figures(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            roots = [base/'local', base/'remaining']
            for root, indices in zip(roots, (range(1836), range(1836, 2000))):
                (root/'high_precision_inputs').mkdir(parents=True)
                dest = root/'adaptive_results' if root == roots[0] else base/'out'/'remaining164_fits'
                dest.mkdir(parents=True)
                jobs = []
                for index in indices:
                    job, row = self.fixture()
                    job['queue_index'] = row['queue_index'] = index
                    jobs.append(job)
                    name = f'queue_{index:04d}.json'
                    saved = dict(queue_index=index, group=job['group'], task=job['task'], example_id=3,
                                 certified_moment_accuracy_bits=300, normalized_moments=['1']*21,
                                 grid=np.linspace(0, 20, 200).tolist(), reference_lst=[1.0]*200)
                    (root/'high_precision_inputs'/name).write_text(json.dumps(saved))
                    (dest/name).write_text(json.dumps(row))
                (root/'manifest.json').write_text(json.dumps({'jobs': jobs}))
            stub = types.ModuleType('run_pipeline')
            def unexpected(*args, **kwargs):
                raise AssertionError('Cached fits must not be recomputed')
            stub.reconstruct = unexpected
            args = types.SimpleNamespace(local=roots[0], remaining=roots[1], output=base/'out')
            with patch.dict('sys.modules', {'run_pipeline': stub}):
                main(args)
            report = json.loads((base/'out'/'report.json').read_text())
            self.assertEqual(report['complete_all_K'], 2000)
            self.assertEqual(len(list((base/'out').glob('*.png'))), 4)
            self.assertEqual(len(list((base/'out').glob('*.pdf'))), 4)
            self.assertTrue((base/'out.tar.gz').exists())


if __name__ == '__main__':
    unittest.main()
