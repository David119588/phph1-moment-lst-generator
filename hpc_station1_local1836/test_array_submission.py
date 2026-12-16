import json
from pathlib import Path
import tempfile
import unittest

from submit_remaining_array import read_ledger,append_receipt


class ArrayTests(unittest.TestCase):
    def test_only_missing_are_added_and_recovery_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'ledger.tsv'
            path.write_text(''.join(f'{i}\t{24000000+i}\n' for i in range(1033)))
            existing=read_ledger(path,1836)
            missing=[i for i in range(1836) if i not in existing]
            self.assertEqual(len(missing),803)
            receipt=dict(job_id='25000000',indices=missing)
            append_receipt(path,receipt,1836)
            append_receipt(path,receipt,1836)
            records=read_ledger(path,1836)
            self.assertEqual(len(records),1836)
            self.assertEqual(records[1032],'24001032')
            self.assertEqual(records[1033],'25000000_0')
            self.assertEqual(records[1835],'25000000_802')

    def test_duplicate_index_is_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'ledger.tsv'
            path.write_text('0\t123\n0\t124\n')
            with self.assertRaises(ValueError):
                read_ledger(path,1836)


if __name__=='__main__':
    unittest.main()
