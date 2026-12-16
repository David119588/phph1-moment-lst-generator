import unittest
import mpmath as mp
import numpy as np
from erlang_moment_extension import ErlangMixture, fit_moments, certify


class ErlangMomentTests(unittest.TestCase):
    def test_known_mixture_all_pilot_K(self):
        source = ErlangMixture(8, ('.2', '.3', '.5'), ('4', '8', '16'))
        for k in (1, 3, 5, 7, 9):
            with mp.workdps(120):
                moments = [mp.nstr(v, 110) for v in source.moments(k)]
                model = fit_moments(moments)
                self.assertLess(certify(model, moments), 1e-25)
                curve = model.lst(np.linspace(0, 20, 200))
                self.assertAlmostEqual(curve[0], 1)
                self.assertTrue(np.all((curve >= 0) & (curve <= 1)))
                self.assertTrue(np.all(np.diff(curve) <= 0))

    def test_invalid_inputs_rejected(self):
        for moments in ([], ['1', '2'], ['1', '.9', '3'], ['1', 'nan', '3']):
            with self.assertRaises(ValueError):
                fit_moments(moments)

    def test_shape_limit_not_moment_clamping(self):
        source = ErlangMixture(10, ('1',), ('10',))
        moments = [str(v) for v in source.moments(5)]
        with self.assertRaises(ValueError):
            fit_moments(moments, max_shape=1)

    def test_time_scale_equivariance(self):
        with mp.workdps(120):
            source = ErlangMixture(4, ('.25', '.75'), ('2', '7'))
            raw = source.moments(5)
            first = fit_moments([mp.nstr(v, 110) for v in raw])
            scaled = fit_moments([mp.nstr(v*3**j, 110) for j, v in enumerate(raw, 1)])
            self.assertEqual(first.shape, scaled.shape)
            np.testing.assert_allclose(first.lst([0, 1, 2]), scaled.lst([0, 1/3, 2/3]), atol=1e-14)

    def test_formula_against_independent_PH_matrices(self):
        from flint import arb_mat, ctx
        ctx.dps = 100
        source = ErlangMixture(2, ('.25', '.75'), ('2', '5'))
        alpha = arb_mat([['.25', '0', '.75', '0']])
        matrix = arb_mat([[-2, 2, 0, 0], [0, -2, 0, 0],
                          [0, 0, -5, 5], [0, 0, 0, -5]])
        inverse = (-matrix).inv()
        one = arb_mat([[1]]*4)
        vector = one
        import math
        for j, expected in enumerate(source.moments(9), 1):
            vector = inverse*vector
            actual = float((alpha*vector)[0, 0])*math.factorial(j)
            self.assertAlmostEqual(actual/float(expected), 1, places=12)
        exits = -matrix*one
        identity = arb_mat(np.eye(4).tolist())
        expected = [float((alpha*(identity*float(s)-matrix).solve(exits))[0, 0]) for s in (0, 1, 5)]
        np.testing.assert_allclose(source.lst([0, 1, 5]), expected, rtol=1e-14)

    def test_inconsistent_higher_moments_not_silently_discarded(self):
        with self.assertRaises(ValueError):
            fit_moments(['1', '2', '1', '1', '1'], max_shape=16)


if __name__ == '__main__':
    unittest.main()
