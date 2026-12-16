"""High-precision three-moment APH extension, not the Appie recurrence.

Construction follows the two APH structures in Bobbio, Horvath and Telek
(2005), as implemented in BuTools ph/canonical.py APHFrom3Moments.
Unlike that float64 implementation, input moments are NEVER moved to bounds.
Only three supplied moments select the first feasible phase count/structure.
"""
from dataclasses import dataclass
import math

import mpmath as mp
import numpy as np


@dataclass(frozen=True)
class Model:
    phases: int
    structure: str
    p: str
    lam: str
    mu: str

    def moments(self, digits=120):
        with mp.workdps(digits):
            p, lam, mu = map(mp.mpf, (self.p, self.lam, self.mu))
            if self.structure == 'exponential':
                return [mp.factorial(k)/lam**k for k in (1, 2, 3)]
            e = [mp.mpf(1)] + [mp.factorial(k)/lam**k for k in (1, 2, 3)]
            g = [mp.mpf(1)] + [mp.rf(self.phases-1, k)/mu**k for k in (1, 2, 3)]
            if self.structure == 'optional_erlang_then_exp':
                g = [g[0]] + [p*v for v in g[1:]]
            else:
                e = [e[0]] + [p*v for v in e[1:]]
            return [sum(math.comb(k, j)*e[j]*g[k-j] for j in range(k+1)) for k in (1, 2, 3)]

    def lst(self, grid, digits=120):
        with mp.workdps(digits):
            p, lam, mu = map(mp.mpf, (self.p, self.lam, self.mu))
            values = []
            for s in grid:
                s = mp.mpf(str(s))
                if s < 0:
                    raise ValueError('Nonnegative LST arguments required')
                e = lam/(lam+s)
                if self.structure == 'exponential':
                    value = e
                else:
                    g = (mu/(mu+s))**(self.phases-1)
                    value = e*(1-p+p*g) if self.structure == 'optional_erlang_then_exp' else g*(1-p+p*e)
                values.append(float(value))
            return np.array(values)


def fit_three(moments, digits=120, max_phases=100):
    """Fit from EXACTLY three moments; no reference curve or higher moments."""
    if len(moments) != 3:
        raise ValueError('Exactly three moments required')
    with mp.workdps(digits):
        moms = [mp.mpf(v) for v in moments]
        if any(not mp.isfinite(v) or v <= 0 for v in moms):
            raise ValueError('Positive finite moments required')
        mean = moms[0]
        n2, n3 = moms[1]/mean**2, moms[2]/moms[1]/mean
        if n2 <= 1 or n3 < n2:
            raise ValueError('Infeasible positive-time moments')
        tolerance = mp.mpf('1e-40')

        def candidate(n, structure, p, lam, mu):
            if any(not mp.isfinite(v) or mp.im(v) != 0 for v in (p, lam, mu)):
                return None
            if not 0 <= p <= 1 or lam <= 0 or mu <= 0:
                return None
            model = Model(n, structure, *(mp.nstr(v, digits) for v in (p, lam, mu)))
            residual = max(abs(a/b-1) for a, b in zip(model.moments(digits), moms))
            return model if residual <= tolerance else None

        exponential = candidate(1, 'exponential', mp.mpf(1), 1/mean, 1/mean)
        if exponential is not None:
            return exponential
        for n in range(2, max_phases+1):
            # Each n has a second-moment lower bound, independent of structure.
            if n2 < mp.mpf(n+1)/n:
                continue
            if n2 > 2 or n3 < 2*n2-1:
                rad = 12*n2**2*(n+1)+16*n3*(n+1)+n2*(n*(n3-15)*(n3+1)-8*(n3+3))
                if rad < 0:
                    continue
                denominator = n2*(4+n-n*n3)+mp.sqrt(n*n2)*mp.sqrt(rad)
                if denominator == 0:
                    continue
                b = 2*(4-n*(3*n2-4))/denominator
                if b == 1:
                    continue
                a = (b*n2-2)*(n-1)*b/(b-1)/n
                if a == 0:
                    continue
                p = (b-1)/a
                lam = (p*a+1)/mean
                model = candidate(n, 'optional_erlang_then_exp', p, lam, (n-1)*lam/a)
                if model is not None:
                    return model
            else:
                coeff = [n2*(3*n2-2*n3)*(n-1)**2,
                         2*n2*(n3-3)*(n-1)**2, 6*(n-1)*(n-n2),
                         mp.mpf(4*n*(2-n)), mp.mpf(n*(n-2))]
                while coeff and coeff[0] == 0:
                    coeff.pop(0)
                if len(coeff) < 2:
                    continue
                # Double roots initialize only; all accepted parameters are refined
                # against the high-precision polynomial and original moments.
                scale = max(abs(v) for v in coeff)
                seeds = sorted(np.roots([float(v/scale) for v in coeff]), key=lambda v: (v.real, v.imag))
                for seed in seeds:
                    if abs(seed.imag) > 1e-6:
                        continue
                    try:
                        f = mp.findroot(lambda x: mp.polyval(coeff, x),
                                        mp.mpf(str(seed.real)), tol=mp.mpf(10)**(-digits+15), maxsteps=150)
                        denominator = (n-1)*(n2*f*f-2*f+2)-n
                        if denominator == 0:
                            continue
                        a = 2*(f-1)*(n-1)/denominator
                        p = (f-1)*a
                        lam = (a+p)/mean
                        if lam == 0 or mean-p/lam == 0:
                            continue
                        mu = (n-1)/(mean-p/lam)
                        model = candidate(n, 'erlang_then_optional_exp', p, lam, mu)
                        if model is not None:
                            return model
                    except (ValueError, ZeroDivisionError):
                        continue
        raise ValueError(f'No verified APH found up to {max_phases} phases; moments unchanged')
