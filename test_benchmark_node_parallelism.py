import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from benchmark_node_parallelism import aggregate, compare_results


class BenchmarkTests(unittest.TestCase):
    def test_fastest_requires_all_repeats_and_matching_results(self):
        rows = []
        for workers, rate in ((1, 100), (2, 190), (4, 400), (8, 500)):
            for repeat in (1, 2):
                rows.append(dict(processes=workers, repeat=repeat, failures=0,
                    numeric_match=workers != 8, samples_per_hour=rate,
                    sampled_peak_summed_rss_gib=workers))
        report = aggregate(rows, [1, 2, 4, 8], 2)
        self.assertEqual(report['fastest_processes'], 4)
        self.assertEqual(report['pilot_speedup_vs_one'], 4)
        self.assertFalse(report['production_changed'])
        rows.pop(5)
        self.assertEqual(aggregate(rows, [1, 2, 4, 8], 2)['fastest_processes'], 2)

    def test_numerical_comparison_and_retry_identity(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ('baseline', 'candidate')]
            for path in paths:
                (path / 'data').mkdir(parents=True)
                (path / 'receipts').mkdir()
                (path / 'data' / '000001.pkl').write_bytes(pickle.dumps(
                    (np.arange(20.), np.arange(20.) + 1)))
                (path / 'receipts' / '000001.json').write_text(json.dumps({'attempt': 0}))
            self.assertTrue(compare_results(*paths, [1])['exact_match'])
            (paths[1] / 'receipts' / '000001.json').write_text(json.dumps({'attempt': 1}))
            self.assertFalse(compare_results(*paths, [1])['numeric_match'])
            (paths[1] / 'receipts' / '000001.json').write_text(json.dumps({'attempt': 0}))
            (paths[1] / 'data' / '000001.pkl').write_bytes(pickle.dumps(
                (np.arange(20.), np.arange(20.) + 2)))
            self.assertFalse(compare_results(*paths, [1])['numeric_match'])


if __name__ == '__main__':
    unittest.main()
