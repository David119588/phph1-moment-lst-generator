import unittest
from dataclasses import asdict
import numpy as np
import mpmath as mp
from three_moment_extension import Model, fit_three


class ThreeMomentTests(unittest.TestCase):
    def check_model(self, original):
        with mp.workdps(120):
            moments = [mp.nstr(v, 110) for v in original.moments()]
            fitted = fit_three(moments)
            residual = max(abs(a/mp.mpf(b)-1) for a, b in zip(fitted.moments(), moments))
            self.assertLess(residual, mp.mpf('1e-40'))
            grid = np.linspace(0, 20, 200)
            curve = fitted.lst(grid)
            self.assertEqual(curve[0], 1)
            self.assertTrue(np.all((curve >= 0) & (curve <= 1)))
            self.assertTrue(np.all(np.diff(curve) <= 0))
            # Passing a longer moment sequence is forbidden, not silently sliced.
            with self.assertRaises(ValueError):
                fit_three(moments+['100'])
            self.assertEqual(asdict(fitted), asdict(fit_three(moments)))

    def test_exponential(self):
        self.check_model(Model(1, 'exponential', '1', '2', '2'))

    def test_both_aph_structures(self):
        self.check_model(Model(4, 'optional_erlang_then_exp', '.2', '1.7', '6'))
        self.check_model(Model(6, 'erlang_then_optional_exp', '.7', '3', '8'))

    def test_closed_moments_equal_matrix_moments(self):
        from flint import arb_mat, ctx
        ctx.dps = 100
        for structure in ('optional_erlang_then_exp', 'erlang_then_optional_exp'):
            model = Model(4, structure, '.3', '2', '5')
            a = [0.]*4
            t = [[0.]*4 for _ in range(4)]
            if structure == 'optional_erlang_then_exp':
                a[0], a[-1] = .3, .7
                for i in range(4):
                    t[i][i] = -2 if i == 3 else -5
                    if i < 3:
                        t[i][i+1] = 5
            else:
                a[0], a[1] = .3, .7
                for i in range(4):
                    t[i][i] = -2 if i == 0 else -5
                    if i < 3:
                        t[i][i+1] = -t[i][i]
            inverse = (-arb_mat(t)).inv()
            vector = arb_mat([[1]]*4)
            for j, expected in enumerate(model.moments(), 1):
                vector = inverse*vector
                import math
                actual = float((arb_mat([a])*vector)[0, 0])*math.factorial(j)
                self.assertAlmostEqual(actual, float(expected), places=12)

    def test_erlang(self):
        self.check_model(Model(5, 'erlang_then_optional_exp', '1', '5', '5'))

    def test_infeasible_and_phase_limit(self):
        with self.assertRaises(ValueError):
            fit_three(['1', '.9', '2'])
        with self.assertRaises(ValueError):
            fit_three(['1', '1.1', '1.32'], max_phases=2)


if __name__ == '__main__':
    unittest.main()
