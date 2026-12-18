import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from batched_campaign import fill_batch, prepare, stop_old_campaign, submit, verify
from generate_unique_campaign import campaign
from phph1_content_store import ContentStore


class BatchedTests(unittest.TestCase):
    def setup_source(self, folder, target=3):
        old, config = campaign(Path(folder) / 'old', target)
        (old / 'stopped_for_batch.json').write_text('{}')
        return old

    def test_preserve_old_retry_duplicate_and_finish_union(self):
        with tempfile.TemporaryDirectory() as folder:
            old = self.setup_source(folder)
            payload = (np.arange(20.), np.arange(20.) + 1)
            (old / 'data' / '000001.pkl').write_bytes(pickle.dumps(payload))
            (old / 'data' / '000002.pkl').write_bytes(pickle.dumps(
                (np.arange(20.), np.arange(20.) + 2)))
            before = (old / 'data' / '000001.pkl').read_bytes()
            with patch('batched_campaign.find_campaign_jobs', return_value=set()):
                root, config = prepare(Path(folder) / 'new', old)
            store = ContentStore(root / 'data', existing_roots=[old / 'data'])
            seeds = []

            def generate(args, output, rng, families, example_id):
                seeds.append(args.seed)
                candidate = payload if len(seeds) == 1 else (np.arange(20.), np.arange(20.) + 3)
                saved, retained, _ = args._content_store.save(output / 'ignored.pkl', candidate)
                return dict(saved=saved, retained_path=retained)

            generator = dict(args=lambda seed: SimpleNamespace(seed=seed),
                             rng=lambda seed, slot: seed, generate=generate, families=[])
            self.assertEqual(fill_batch(root, config, 0, store, generator), dict(saved=1, skipped=2))
            self.assertEqual(len(set(seeds)), 2)
            self.assertEqual(fill_batch(root, config, 0, store, generator), dict(saved=0, skipped=3))
            self.assertEqual((old / 'data' / '000001.pkl').read_bytes(), before)
            verify(root)
            self.assertEqual(json.loads((root / 'verified.json').read_text())['unique'], 3)

    def test_submit_ordinary_jobs_and_skip_active_jobs_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            old = self.setup_source(folder, 1001)
            with patch('batched_campaign.find_campaign_jobs', return_value=set()), \
                 patch('batched_campaign.subprocess.check_output', side_effect=['111\n', '222\n']) as command, \
                 patch('batched_campaign.time.sleep'):
                submit(Path(folder) / 'new', old, 1)
                self.assertEqual(command.call_count, 2)
                first = command.call_args_list[0].args[0]
                self.assertIn('--exclusive', first)
                self.assertFalse(any(arg.startswith('--array') for arg in first))
                self.assertTrue(any('MANUAL_JOB_INDEX=0' in arg for arg in first))
            with patch('batched_campaign.find_campaign_jobs', return_value=set()), \
                 patch('batched_campaign.job_active', return_value=True), \
                 patch('batched_campaign.subprocess.check_output') as command:
                submit(Path(folder) / 'new', old, 0)
                command.assert_not_called()

    def test_stop_only_matching_campaign_jobs_preserves_files(self):
        with tempfile.TemporaryDirectory() as folder:
            old = self.setup_source(folder)
            path = old / 'data' / '000001.pkl'
            path.write_bytes(b'preserved bytes')
            with patch('batched_campaign.find_campaign_jobs', side_effect=[{'123', '456'}, set()]), \
                 patch('batched_campaign.subprocess.run') as command:
                stop_old_campaign(old)
                command.assert_called_once_with(['scancel', '123', '456'], check=True)
            self.assertEqual(path.read_bytes(), b'preserved bytes')

    def test_live_old_campaign_blocks_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            old = self.setup_source(folder)
            with patch('batched_campaign.find_campaign_jobs', return_value={'123'}):
                with self.assertRaises(RuntimeError):
                    prepare(Path(folder) / 'new', old)


if __name__ == '__main__':
    unittest.main()
