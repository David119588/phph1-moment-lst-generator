from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from generate_unique_campaign import algorithm_hash, campaign
from rolling_campaign import budgets, handoff, stop_controller, tick, throttle, check_job_error


class RollingTests(unittest.TestCase):
    def test_finished_array_elements_during_throttle_are_benign(self):
        result = SimpleNamespace(returncode=1, stdout='', stderr=
            '24179215_[0-75,77-80,82-86,88,90,95,97-98,100,104,110]: Job has already finished\n')
        with patch('rolling_campaign.subprocess.run', return_value=result):
            throttle('24179215', 1)

    def test_missing_job_race_allowed_but_mixed_errors_not_hidden(self):
        check_job_error(SimpleNamespace(returncode=1, stdout='',
                                       stderr='slurm_load_jobs error: Invalid job id specified'))
        for message in ('Access/permission denied',
                        '123: Job has already finished\n124: Access/permission denied',
                        'Invalid job id specified\nUnable to contact slurm controller'):
            with self.subTest(message=message):
                with self.assertRaises(RuntimeError):
                    check_job_error(SimpleNamespace(returncode=1, stdout='', stderr=message),
                                    allow_finished=True)

    def test_tick_continues_after_partial_array_throttle_finishes(self):
        with tempfile.TemporaryDirectory() as folder:
            state = dict(next_offset=1000, finished_slots=0,
                batches=[dict(offset=0, count=1000, round=1, job='24179215')])

            def scheduler(command, **unused):
                if command[0] == 'scontrol':
                    return SimpleNamespace(returncode=1, stdout='',
                        stderr='24179215_[0-75]: Job has already finished')
                return SimpleNamespace(returncode=0, stdout='RUNNING\nPENDING\n', stderr='')

            def submit(root, batch, cap):
                batch.update(job='999', round=1)

            with patch('rolling_campaign.subprocess.run', side_effect=scheduler), \
                 patch('rolling_campaign.missing_indices', side_effect=lambda r, o, c: list(range(c))), \
                 patch('rolling_campaign.submit_batch', side_effect=submit) as submitted:
                tick(Path(folder), {'target': 200000}, state, 2, 100)
                submitted.assert_called_once()
            self.assertEqual(state['batches'][0]['job'], '24179215')

    def test_budget_transfers_unused_tail_capacity(self):
        self.assertEqual(budgets([39, 1000], 100), [39, 61])
        self.assertEqual(budgets([1000, 1000], 100), [50, 50])
        self.assertEqual(budgets([1, 2], 100), [1, 2])
        self.assertEqual(budgets([], 100), [])

    def test_submit_next_batch_before_previous_finishes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'existing.pkl'
            data.write_bytes(b'unchanged example')
            state = dict(next_offset=1000, finished_slots=0,
                batches=[dict(offset=0, count=1000, round=1, job='123')])

            def submit(root, batch, cap):
                self.assertEqual(batch['offset'], 1000)
                self.assertEqual(cap, 61)
                batch.update(job='456', round=1)

            with patch('rolling_campaign.job_states', return_value=Counter(RUNNING=27, PENDING=12)), \
                 patch('rolling_campaign.missing_indices', side_effect=lambda r, o, c: list(range(c))), \
                 patch('rolling_campaign.throttle') as throttle, \
                 patch('rolling_campaign.submit_batch', side_effect=submit) as submitted:
                self.assertFalse(tick(root, {'target': 200000}, state, 2, 100))
                submitted.assert_called_once()
                self.assertEqual(throttle.call_args_list[0].args, ('123', 1))
                self.assertEqual(throttle.call_args_list[1].args, ('123', 39))
            self.assertEqual(state['batches'][0]['job'], '123')
            self.assertEqual(state['next_offset'], 2000)
            self.assertEqual(data.read_bytes(), b'unchanged example')

    def test_no_new_array_while_existing_tasks_exceed_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            state = dict(next_offset=1000, finished_slots=0,
                batches=[dict(offset=0, count=1000, round=1, job='123')])
            with patch('rolling_campaign.job_states', return_value=Counter(RUNNING=100)), \
                 patch('rolling_campaign.missing_indices', side_effect=lambda r, o, c: list(range(c))), \
                 patch('rolling_campaign.throttle'), \
                 patch('rolling_campaign.submit_batch') as submitted:
                tick(root, {'target': 200000}, state, 2, 100)
                submitted.assert_not_called()

    def test_handoff_preserves_original_config_state_and_array(self):
        with tempfile.TemporaryDirectory() as folder:
            root, config = campaign(folder, 200000)
            original = dict(offset=0, job='123', round=1)
            (root / 'submission.json').write_text(json.dumps(original))
            before = (root / 'campaign.json').read_bytes()
            with patch('rolling_campaign.find_campaign_jobs', return_value={'123'}):
                handoff(root)
            state = json.loads((root / 'rolling_submission.json').read_text())
            self.assertEqual(state['batches'][0]['job'], '123')
            self.assertEqual(state['next_offset'], 1000)
            self.assertEqual(json.loads((root / 'submission.json').read_text()), original)
            self.assertEqual((root / 'campaign.json').read_bytes(), before)
            self.assertEqual(config['algorithm'], algorithm_hash())

    def test_unknown_array_aborts_handoff(self):
        with tempfile.TemporaryDirectory() as folder:
            root, _ = campaign(folder, 200000)
            (root / 'submission.json').write_text(json.dumps(dict(offset=0, job='123')))
            with patch('rolling_campaign.find_campaign_jobs', return_value={'123', '999'}):
                with self.assertRaises(RuntimeError):
                    handoff(root)
            self.assertFalse((root / 'rolling_submission.json').exists())

    def test_other_host_not_stopped(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock = root / 'controller.lock'
            lock.mkdir()
            (lock / 'owner.json').write_text(json.dumps(dict(host='not-this-host', pid=123)))
            with patch('rolling_campaign.os.kill') as kill:
                with self.assertRaises(RuntimeError):
                    stop_controller(root)
                kill.assert_not_called()
            self.assertTrue(lock.exists())


if __name__ == '__main__':
    unittest.main()
