import ast
from pathlib import Path
import secrets
import tempfile
import unittest
import re
import numpy as np


class SeedPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path('generate_phph1_sojourn_moments.py').read_text()
        tree = ast.parse(source)
        names = {'resolve_generation_seed','seeded_prefix','example_rng','existing_example_ids'}
        cls.env = dict(secrets=secrets, np=np, Path=Path, re=re)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<generator>','exec'), cls.env)

    def test_fresh_default_and_explicit_replay(self):
        f = self.env['resolve_generation_seed']
        self.assertEqual(len({f(None) for _ in range(100)}),100)
        self.assertEqual(f(12345),12345)
        with self.assertRaises(ValueError): f(-1)
        rng = self.env['example_rng']
        np.testing.assert_array_equal(rng(12345,1000).random(20),rng(12345,1000).random(20))
        self.assertFalse(np.array_equal(rng(f(None),1000).random(20),rng(f(None),1000).random(20)))

    def test_resume_is_scoped_to_seed_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ('phph1_seed_1_arr_n_2_ex_000001.pkl','phph1_seed_2_arr_n_2_ex_000002.pkl','phph1_arr_n_2_ex_000003.pkl'):
                (Path(directory)/name).touch()
            self.assertEqual(self.env['existing_example_ids'](directory,'phph1_seed_1'),{1})


if __name__ == '__main__': unittest.main()
