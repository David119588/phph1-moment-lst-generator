import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import submit_erlang_all2000 as submission


class SubmissionTests(unittest.TestCase):
    def test_whole_node_request_per_queue(self):
        script = (submission.HERE/'erlang_all2000.sbatch').read_text()
        for directive in ('#SBATCH --nodes=1', '#SBATCH --exclusive', '#SBATCH --mem=0'):
            self.assertIn(directive, script.splitlines())
        self.assertNotIn('#SBATCH --mem=2G', script.splitlines())

    def test_two_arrays_merge_dependency_and_no_duplicate_submit(self):
        fake_fcntl = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            responses = [types.SimpleNamespace(stdout=f'{i}\n') for i in (100, 101, 102)]
            with patch.dict('sys.modules', {'fcntl': fake_fcntl}), patch.object(submission, 'OUT', out), \
                 patch.object(submission, 'prepare', return_value={'algorithm_sha256': 'test'}), \
                 patch.dict('os.environ', {'PYTHON_BIN': '/existing/env/python'}), \
                 patch.object(submission.subprocess, 'run', side_effect=responses) as run:
                submission.main(25, False)
                submission.main(25, False)
                self.assertEqual(run.call_count, 3)
                self.assertIn('--array=0-999%25', run.call_args_list[0].args[0])
                self.assertIn('--export=ALL,ERLANG_OFFSET=1000', run.call_args_list[1].args[0])
                self.assertIn('--dependency=afterany:100:101', run.call_args_list[2].args[0])
            receipt = json.loads((out/'submission.json').read_text())
            self.assertEqual(receipt['arrays'], {'0': '100', '1000': '101'})
            self.assertEqual(receipt['merge_job'], '102')


if __name__ == '__main__':
    unittest.main()
