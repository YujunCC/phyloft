"""Positive CTMC propagation by uniformization, with a bounded Poisson tail.

Unlike eigendecomposition this also handles zero and highly asymmetric
migration without cancellation. Cache keys include the complete generator.
"""
from functools import lru_cache
import numpy as np
from scipy.special import gammaln


@lru_cache(maxsize=256)
def _powers(size, raw, degree):
    q=np.frombuffer(raw,dtype=np.float64).reshape(size,size)
    rate=float(np.max(-np.diag(q)))
    p=np.eye(size)+q/rate
    if p.min() < -2e-14 or np.max(p.sum(1))>1+2e-14:
        raise ValueError("Sub-Markov generator required")
    p=np.maximum(p,0.)
    result=np.empty((degree+1,size,size));result[0]=np.eye(size)
    for j in range(degree):result[j+1]=result[j]@p
    return result


def propagate(q,dt):
    q=np.asarray(q,dtype=np.float64)
    t=np.asarray(dt,dtype=float)
    if np.any(t < 0):raise ValueError("Nonnegative duration required")
    if not np.count_nonzero(q-np.diag(np.diag(q))):
        return np.eye(len(q))*np.exp(t[...,None,None]*np.diag(q))
    rate=float(np.max(-np.diag(q)))
    z=t*rate
    maximum=float(np.max(z))
    # Chernoff bound for Poisson upper tails is far below 1e-15 on this grid.
    degree=int(np.ceil(maximum+12*np.sqrt(maximum+1)+24))
    p=_powers(len(q),q.tobytes(),degree)
    n=np.arange(degree+1)
    safe=np.maximum(z,np.finfo(float).tiny)
    weight=np.exp(-z[...,None]+np.log(safe)[...,None]*n-gammaln(n+1))
    weight=np.where(z[...,None]==0,np.eye(1,degree+1).ravel(),weight)
    return np.einsum("...n,nij->...ij",weight,p,optimize=True)
