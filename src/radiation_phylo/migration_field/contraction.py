"""Fused CPU contractions for the unchanged positive regional cubature.

No node truncation or fast-math. Region multiplicities, multinomial
constants and posterior expectations match the reference numpy formula.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def contract(counts, multiplicity, logp, logw, constants, derivatives):
    n, k = logp.shape
    posterior = np.zeros(n)
    expected = np.zeros((n, k))
    scores = np.empty(len(counts))
    work = np.empty(n)
    for r in range(len(counts)):
        maximum = -np.inf
        for j in range(n):
            value = logw[j]
            for q in range(k):
                value += counts[r, q] * logp[j, q]
            work[j] = value
            maximum = max(maximum, value)
        mass = 0.
        for j in range(n):
            work[j] = np.exp(work[j] - maximum)
            mass += work[j]
        scores[r] = maximum + np.log(mass) + constants[r]
        if derivatives:
            factor = multiplicity[r] / mass
            for j in range(n):
                response = work[j] * factor
                posterior[j] += response
                for q in range(k):
                    expected[j, q] += response * counts[r, q]
    return scores, posterior, expected
