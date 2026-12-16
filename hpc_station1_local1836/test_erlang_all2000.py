import copy
from dataclasses import asdict
import json
from pathlib import Path
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

import mpmath as mp
import numpy as np

import erlang_all2000 as pipeline
from erlang_moment_extension import ErlangMixture


class All2000Tests(unittest.TestCase):
    def saved(self):
        with mp.workdps(120):
            source = ErlangMixture(8, ('.2', '.3', '.5'), ('4', '8', '16'))
            return dict(queue_index=0, normalized_moments=[mp.nstr(v, 100) for v in source.moments(21)],
                        reference_lst=source.lst(pipeline.GRID).tolist())

    def test_all_K_to_21(self):
        result = pipeline.fit_case(self.saved())
        self.assertTrue(result['complete_all_K'], result)
        self.assertEqual([f['K'] for f in result['fits']], list(pipeline.KS))

    def test_reference_and_higher_moments_do_not_change_model(self):
        source = self.saved()
        original = pipeline.fit_case(source, ks=(5,))
        changed = copy.deepcopy(source)
        changed['normalized_moments'][5:] = ['not accessible']*16
        changed['reference_lst'] = [.5]*200
        other = pipeline.fit_case(changed, ks=(5,))
        self.assertTrue(other['complete_all_K'])
        self.assertEqual(original['fits'][0]['model'], other['fits'][0]['model'])
        self.assertNotEqual(original['fits'][0]['l2'], other['fits'][0]['l2'])

    def test_failure_not_replaced(self):
        source = self.saved()
        source['normalized_moments'][4] = 'invalid'
        result = pipeline.fit_case(source, ks=(3, 5, 7))
        self.assertEqual([r['valid'] for r in result['fits']], [True, False, False])
        self.assertIsNone(result['fits'][1]['l2'])

    def test_full_merge_with_fixed_cohort_and_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'run'
            (out/'queues').mkdir(parents=True)
            config = dict(algorithm_sha256=pipeline.algorithm_id(), entries=[
                dict(queue_index=i, sha256=str(i)) for i in range(2000)])
            pipeline.atomic(out/'input_index.json', config)
            for i in range(2000):
                fits = [dict(K=k, valid=True, l2=1/k, moment_residual=0.) for k in pipeline.KS]
                if i == 1999:
                    fits[-1].update(valid=False, l2=None)
                pipeline.atomic(out/'queues'/f'queue_{i:04d}.json', dict(queue_index=i,
                    input_sha256=str(i), algorithm_sha256=config['algorithm_sha256'],
                    fits=fits, complete_all_K=i != 1999))
            with patch.object(pipeline, 'HERE', Path(directory)), patch.object(
                    pipeline, 'algorithm_id', return_value=config['algorithm_sha256']):
                pipeline.merge(out)
            report = json.loads((out/'report.json').read_text())
            self.assertEqual(report['complete_all_K'], 1999)
            self.assertEqual(len(list(out.glob('*.png'))), 4)
            with tarfile.open(out.with_suffix('.tar.gz')) as archive:
                self.assertIn('queues/queue_1999.json', archive.getnames())


if __name__ == '__main__':
    unittest.main()
