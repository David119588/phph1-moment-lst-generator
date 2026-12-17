import multiprocessing
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from phph1_content_store import ContentStore, content_digest
from export_local_phph1_reference import FOLDERS, export_reference


def worker(root, number, result):
    store = ContentStore(root)
    result.put(store.save(Path(root) / f'new_{number}.pkl',
                          (np.arange(20.), np.arange(20.) + 3))[0])


class ContentStoreTests(unittest.TestCase):
    def test_portable_six_folder_reference(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            payload = (np.arange(20.), np.arange(20.) + 3)
            for name in FOLDERS:
                folder = root / name
                folder.mkdir()
                (folder / 'old.pkl').write_bytes(pickle.dumps(payload))
            reference = root / 'reference.json.gz'
            export_reference(root, reference)
            output = root / 'new'
            output.mkdir()
            store = ContentStore(output, reference=reference)
            self.assertFalse(store.save(output / 'duplicate.pkl', payload)[0])
            self.assertTrue(store.save(output / 'unique.pkl',
                (np.arange(20.), np.arange(20.) + 4))[0])
            self.assertFalse(ContentStore(output, reference=reference).save(
                output / 'repeat.pkl', (np.arange(20.), np.arange(20.) + 4))[0])
            with self.assertRaises(ValueError):
                ContentStore(output)

    def test_numeric_content_not_names_or_metadata(self):
        x, y = np.arange(20.), np.arange(20.) + 3
        self.assertEqual(content_digest((x, y)), content_digest({
            'log_input_moments': x.reshape(1, 20), 'log_sojourn_moments': y,
            'seed': 999}))
        y[0] = np.nextafter(y[0], np.inf)
        self.assertNotEqual(content_digest((x, y)), content_digest((x, np.arange(20.) + 3)))

    def test_existing_nested_tree_and_duplicate_log(self):
        with tempfile.TemporaryDirectory() as root:
            old = Path(root) / 'old'
            old.mkdir()
            payload = (np.arange(20.), np.arange(20.))
            (old / 'existing.pkl').write_bytes(pickle.dumps(payload))
            store = ContentStore(root)
            saved, retained, _ = store.save(Path(root) / 'other.pkl', payload)
            self.assertFalse(saved)
            self.assertEqual(Path(retained), old / 'existing.pkl')
            self.assertFalse((Path(root) / 'other.pkl').exists())

    def test_additional_tree(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as old:
            payload = (np.arange(20.), np.arange(20.))
            Path(old, 'existing.pkl').write_bytes(pickle.dumps(payload))
            store = ContentStore(root, existing_roots=[old])
            self.assertFalse(store.save(Path(root, 'new.pkl'), payload)[0])
            with self.assertRaises(ValueError):
                ContentStore(root)

    def test_parallel_only_one_writer_and_reopen(self):
        with tempfile.TemporaryDirectory() as root:
            ctx = multiprocessing.get_context('spawn')
            result = ctx.Queue()
            jobs = [ctx.Process(target=worker, args=(root, i, result)) for i in range(4)]
            for job in jobs:
                job.start()
            for job in jobs:
                job.join(30)
                if job.is_alive():
                    job.terminate()
                    job.join()
                self.assertEqual(job.exitcode, 0)
            self.assertEqual(sum(result.get(timeout=5) for _ in jobs), 1)
            self.assertEqual(len(list(Path(root).glob('*.pkl'))), 1)
            store = ContentStore(root)
            self.assertFalse(store.save(Path(root, 'again.pkl'),
                (np.arange(20.), np.arange(20.) + 3))[0])

    def test_bad_existing_data_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, 'bad.pkl').write_bytes(pickle.dumps((np.ones(15), np.ones(15))))
            with self.assertRaises(ValueError):
                ContentStore(root)
            self.assertFalse(Path(root, '.content_index', 'ready.json').exists())

    def test_lock_is_not_stolen(self):
        with tempfile.TemporaryDirectory() as root:
            store = ContentStore(root, timeout=0)
            with store.lock():
                with self.assertRaises(TimeoutError):
                    store.save(Path(root, 'new.pkl'), (np.ones(20), np.ones(20)))


if __name__ == '__main__':
    unittest.main()
