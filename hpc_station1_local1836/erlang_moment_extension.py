"""Positive common-order Erlang mixtures from ONLY an odd list of moments.

Related construction: Johnson and Taaffe (1989), Matching moments to phase
distributions: mixtures of Erlang distributions of common order.
Gaussian quadrature is obtained with mpmath Cholesky/eigsy, not Pade.
The Erlang shape search and all acceptance checks use moments only.
"""
from dataclasses import dataclass
import math

import mpmath as mp
import numpy as np
from flint import arb, ctx


@dataclass(frozen=True)
class ErlangMixture:
    shape: int
    weights: tuple
    rates: tuple

    @property
    def phases(self):
        return self.shape*len(self.weights)

    def moments(self, count, digits=120):
        with mp.workdps(digits):
            weights = [mp.mpf(v) for v in self.weights]
            rates = [mp.mpf(v) for v in self.rates]
            return [mp.rf(self.shape, j)*sum(w/r**j for w, r in zip(weights, rates))
                    for j in range(1, count+1)]

    def lst(self, grid, digits=120):
        with mp.workdps(digits):
            weights = [mp.mpf(v) for v in self.weights]
            rates = [mp.mpf(v) for v in self.rates]
            result = []
            for s in grid:
                s = mp.mpf(str(s))
                if s < 0:
                    raise ValueError('Nonnegative LST arguments required')
                result.append(float(sum(w*mp.exp(-self.shape*mp.log1p(s/r))
                                        for w, r in zip(weights, rates))))
            return np.array(result)


def certify(model, moments, digits=120):
    """Independent Arb checks on parameters and EVERY supplied moment."""
    ctx.dps = digits
    weights, rates = [arb(v) for v in model.weights], [arb(v) for v in model.rates]
    if not all(w > 0 for w in weights) or not all(r > 0 for r in rates):
        raise ValueError('Nonpositive mixture parameters')
    if not abs(sum(weights, arb(0))-1) <= arb('1e-30'):
        raise ValueError('Weights do not sum to one')
    residuals = []
    for j, target in enumerate(moments, 1):
        factor = math.prod(range(model.shape, model.shape+j))
        predicted = arb(factor)*sum((w/r**j for w, r in zip(weights, rates)), arb(0))
        residuals.append(abs(predicted/arb(target)-1))
    if not all(v <= arb('1e-8') for v in residuals):
        raise ValueError('Not all input moments pass the 1e-8 interval check')
    return max(float(v.upper()) for v in residuals)


def fit_moments(moments, digits=120, max_shape=65536):
    """Use exactly len(moments) moments; no reference or hidden higher moments.

For shape n, divide normalized moments by (n)_j/n**j. Positive
Gaussian nodes/weights for this latent sequence yield a positive mixture
of Erlang(n) distributions matching the original moments. Search n=1,2,4,...
and select the FIRST certified candidate, never the smallest reference error.
Large PH matrices are represented compactly, never allocated.
"""
    k = len(moments)
    if k < 1 or k > 21 or k % 2 != 1:
        raise ValueError('An odd number of moments between 1 and 21 is required')
    if max_shape < 1:
        raise ValueError('Positive shape limit required')
    with mp.workdps(digits):
        target = [mp.mpf(v) for v in moments]
        if any(not mp.isfinite(v) or v <= 0 for v in target):
            raise ValueError('Positive finite moments required')
        mean = target[0]
        normalized = [mp.mpf(1)] + [v/mean**j for j, v in enumerate(target, 1)]
        if k >= 3 and normalized[2] <= 1:
            raise ValueError('Positive variance required')
        branches = (k+1)//2
        shape = 1
        last_error = 'not attempted'
        while shape <= max_shape:
            latent = [mp.mpf(1)] + [normalized[j]/(mp.rf(shape, j)/mp.mpf(shape)**j)
                                        for j in range(1, k+1)]
            try:
                h0 = mp.matrix([[latent[i+j] for j in range(branches)] for i in range(branches)])
                h1 = mp.matrix([[latent[i+j+1] for j in range(branches)] for i in range(branches)])
                lower = mp.cholesky(h0)
                mp.cholesky(h1)
                inverse = lower**-1
                jacobi = inverse*h1*inverse.T
                nodes, vectors = mp.eigsy((jacobi+jacobi.T)/2)
                weights = [vectors[0, j]**2 for j in range(branches)]
                rates = [mp.mpf(shape)/(nodes[j]*mean) for j in range(branches)]
                if min(nodes) <= 0 or min(weights) <= 0 or min(rates) <= 0:
                    raise ValueError('Nonpositive Gaussian node or weight')
                model = ErlangMixture(shape,
                    tuple(mp.nstr(v, digits) for v in weights),
                    tuple(mp.nstr(v, digits) for v in rates))
                residual = max(abs(a/b-1) for a, b in zip(model.moments(k, digits), target))
                if residual > mp.mpf('1e-30'):
                    raise ValueError('Construction moment residual exceeds 1e-30')
                certify(model, moments, digits)
                return model
            except (ValueError, ZeroDivisionError) as exc:
                last_error = str(exc)
            shape *= 2
        raise ValueError(f'No verified mixture up to shape {max_shape}: {last_error}')
