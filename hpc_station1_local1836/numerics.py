import math
import mpmath as mp
import numpy as np
from flint import arb, arb_mat, ctx
GRID=np.linspace(0.,20.,200)
KS=tuple(range(1,22,2))
TOL="1e-8"

def me_from_moments(moments):
    m = (len(moments) + 1) // 2
    rm = [mp.mpf(1)] + [v / mp.factorial(k) for (k, v) in enumerate(moments, 1)]
    (f, y) = ([mp.mpf(0)] * (2 * m), [mp.mpf(0)] * (2 * m))
    f[0] = mp.mpf(1)
    n = k = 0
    q = mp.mpf(1)
    d = [0] * m
    (a, b) = (mp.matrix(m), [mp.mpf(0)] * m)
    shift = lambda v: [mp.mpf(0)] + v[:-1]
    for _ in range(2 * m):
        ro = q * mp.fdot(rm, f)
        (old_n, old_y) = (n, y)
        n += 1
        if n > 0 and ro != 0:
            if k > 0:
                b[k - 1] = ro / rm[1] ** (d[k - 1] + n - 1)
            k += 1
            d[k - 1] = n
            n = -n
            q /= ro
            y = shift(f)
        elif n <= 0:
            j = old_n + d[k - 1]
            a[k - 1, j] = ro / rm[1] ** j
        f = [v - ro * w for (v, w) in zip(shift(f), old_y)]
    if sum(d) != m:
        raise ValueError('Insufficient matrix order!')
    matrix = mp.matrix(m)
    matrix[0, 0] = rm[1]
    for i in range(m - 1):
        matrix[i, i + 1] = rm[1]
    index = d[0]
    for i in range(1, m):
        if index < m:
            inc = d[i]
            index += inc
            if index <= m:
                matrix[index - 1, index - inc - d[i - 1]] = b[i - 1]
                for j in range(1, inc + 1):
                    matrix[index - 1, index - j] = a[i, j - 1]
    (lower, upper) = (mp.matrix(m), mp.matrix(m))
    for i in range(m):
        for j in range(i + 1):
            lower[i, j] = 1
        for j in range(i, m):
            upper[i, j] = mp.mpf(1) / (m - i)
    alpha = mp.matrix([[1] + [0] * (m - 1)]) * lower ** (-1) * upper
    transformed = upper ** (-1) * lower * matrix * lower ** (-1) * upper
    return (alpha, (-transformed) ** (-1))

def evaluate(moments, k, digits):
    with mp.workdps(digits):
        (alpha, matrix) = me_from_moments([mp.mpf(v) for v in moments[:k]])
        ctx.dps = digits
        left = arb_mat([[mp.nstr(v, digits) for v in alpha]])
        mat = arb_mat([[mp.nstr(matrix[i, j], digits) for j in range(matrix.cols)] for i in range(matrix.rows)])
        one = arb_mat([[1]] * matrix.rows)
        identity = arb_mat(np.eye(matrix.rows).tolist())
        exits = -mat * one
        values = [(left * (identity * float(s) - mat).solve(exits))[0, 0] for s in GRID]
        curve = np.array([float(v) for v in values])
        if not np.isfinite(curve).all():
            raise ValueError('Nonfinite LST')
        if abs(values[0] - 1) > arb('1e-7'):
            raise ValueError('LST(0) is not one')
        if any((v < arb('-1e-7') or v > arb('1.0000001') for v in values)):
            raise ValueError('LST outside [0,1]')
        if any((b - a > arb('1e-7') for (a, b) in zip(values, values[1:]))):
            raise ValueError('Increasing LST')
        poles = [matrix[0, 0]] if matrix.rows == 1 else mp.eig(matrix, left=False, right=False)
        rightmost = max((mp.re(v) for v in poles))
        if rightmost >= 0:
            raise ValueError('Unstable ME: nonnegative real part of a pole')
        inverse = (-mat).inv()
        vector = one
        residuals = []
        for j in range(1, k + 1):
            vector = inverse * vector
            predicted = (left * vector)[0, 0] * math.factorial(j)
            residuals.append(abs(predicted / arb(moments[j - 1]) - 1))
        residual = max((float(v) for v in residuals))
        if not np.isfinite(residual) or residual > 0.0001:
            raise ValueError(f'Moment mismatch {residual}')
        times = np.r_[0.0, np.geomspace(1e-05, 100, 48)]
        density = [(left * (mat * float(t)).exp() * exits)[0, 0] for t in times]
        density_min = min((float(v) for v in density))
        if not np.isfinite(density_min) or density_min < -1e-07:
            raise ValueError('Negative or nonfinite density on screening grid')
        return (curve, dict(moment_relative_error=residual, density_grid_min=density_min, rightmost_eigenvalue=float(rightmost)))

def matrices(moments, k, digits):
    (alpha, matrix) = me_from_moments([mp.mpf(v) for v in moments[:k]])
    left = arb_mat([[mp.nstr(v, digits) for v in alpha]])
    mat = arb_mat([[mp.nstr(matrix[i, j], digits) for j in range(matrix.cols)] for i in range(matrix.rows)])
    return (left, mat, matrix)

def all_moments_pass(residuals, k):
    return len(residuals) >= k and all((v <= arb(TOL) for v in residuals[:k]))
