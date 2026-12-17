import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from generate_unique_campaign import campaign, fill_slot, missing_indices, verify, submit
from phph1_content_store import ContentStore


class CampaignTests(unittest.TestCase):
    def fake_generator(self, callback):
        return dict(args=lambda seed: SimpleNamespace(seed=seed), families=[],
                    rng=lambda seed, slot: seed, generate=callback)

    def test_unique_target_resume_and_verify(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 3)
            store = ContentStore(root / 'data')
            calls = []

            def generate(args, output, rng, families, example_id):
                calls.append(example_id)
                saved, retained, key = args._content_store.save(output / 'ignored.pkl',
                    (np.arange(20.), np.arange(20.) + example_id))
                return dict(saved=saved, retained_path=retained, content_sha256=key)

            generator = self.fake_generator(generate)
            for slot in range(1, 4):
                self.assertTrue(fill_slot(root, config, slot, store, generator))
            self.assertTrue(fill_slot(root, config, 1, store, generator))
            self.assertEqual(calls, [1, 2, 3])
            self.assertEqual(missing_indices(root, 0, 3), [])
            verify(root)
            self.assertEqual(json.loads((root / 'verified.json').read_text())['unique'], 3)
            with self.assertRaises(ValueError):
                fill_slot(root, config, 4, store, generator)

    def test_duplicate_then_retry_without_extra_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 2)
            store = ContentStore(root / 'data')
            payload = (np.arange(20.), np.arange(20.))
            store.save(root / 'data' / '000001.pkl', payload)
            seeds = []

            def generate(args, output, rng, families, example_id):
                seeds.append(args.seed)
                value = payload if len(seeds) == 1 else (np.arange(20.), np.arange(20.) + 1)
                saved, retained, _ = args._content_store.save(output / 'ignored.pkl', value)
                return dict(saved=saved, retained_path=retained)

            fill_slot(root, config, 2, store, self.fake_generator(generate))
            self.assertEqual(len(set(seeds)), 2)
            self.assertEqual(len(list((root / 'data').glob('*.pkl'))), 2)

    def test_failure_not_counted_or_silently_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 1)
            store = ContentStore(root / 'data')

            def fail(*args, **kwargs):
                raise ValueError('synthetic solver failure')

            with self.assertRaises(RuntimeError):
                fill_slot(root, config, 1, store, self.fake_generator(fail), 2)
            self.assertEqual(missing_indices(root, 0, 1), [0])
            self.assertFalse(list((root / 'data').glob('*.pkl')))
            with self.assertRaises(FileNotFoundError):
                verify(root)

    def test_incomplete_submission_cannot_be_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 4)
            self.assertEqual(missing_indices(root, 0, 4), [0, 1, 2, 3])
            with self.assertRaises(ValueError):
                campaign(folder, 5)

    def test_controller_exclusive_one_sample_tasks_and_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 3)

            def scheduler(command, **kwargs):
                self.assertIn('--exclusive', command)
                self.assertIn('--nodes=1', command)
                self.assertIn('--array=0,1,2%2', command)
                store = ContentStore(root / 'data')
                for slot in range(1, 4):
                    store.save(root / 'data' / f'{slot:06d}.pkl',
                        (np.arange(20.), np.arange(20.) + slot))
                return '12345\n'

            with patch('generate_unique_campaign.subprocess.check_output', side_effect=scheduler), \
                 patch('generate_unique_campaign.subprocess.run',
                       return_value=SimpleNamespace(returncode=0, stdout='', stderr='')), \
                 patch('generate_unique_campaign.time.sleep'):
                submit(root, 3, 2, 1)
            self.assertEqual(json.loads((root / 'submission.json').read_text()), {'offset': 3})


if __name__ == '__main__':
    unittest.main()
