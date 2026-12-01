"""Forward sensitivities of small CTMC semigroups by uniformization.

The dominating Poisson rate is held fixed within each derivative calculation;
this is valid because exp(Q t) is independent of the chosen dominating rate.
Differentiating matrix powers avoids eigenvector cancellation at zero rates.
"""
from functools import lru_cache
import numpy as np
from scipy.special import gammaln
from .semigroup import propagate


class Jet:
    def __init__(self,value,gradient):
        self.value=np.asarray(value);self.gradient=np.asarray(gradient)

    def __getitem__(self,index):
        if not isinstance(index,tuple):index=(index,)
        return Jet(self.value[index],self.gradient[(slice(None),)+index])

    def __mul__(self,constant):
        value=self.value*constant
        gradient=self.gradient.reshape((len(self.gradient),)+(1,)*(value.ndim-self.value.ndim)+self.value.shape)
        return Jet(value,gradient*constant)

    __rmul__=__mul__

    def __truediv__(self,constant):return self*(1/constant)

    def reshape(self,*shape):
        return Jet(self.value.reshape(*shape),self.gradient.reshape((len(self.gradient),)+tuple(shape)))

    def sum(self,axis):return Jet(self.value.sum(axis),self.gradient.sum(axis+1))

    def copy(self):return Jet(self.value.copy(),self.gradient.copy())


def einsum(expression,*operands):
    jets=[(j,a) for j,a in enumerate(operands) if isinstance(a,Jet)]
    if not jets:return np.einsum(expression,*operands)
    values=[a.value if isinstance(a,Jet) else a for a in operands]
    left,right=expression.split('->');labels=left.split(',')
    gradient=None
    for j,a in jets:
        local=values.copy();local[j]=a.gradient
        sub=labels.copy();sub[j]='z'+sub[j]
        term=np.einsum(','.join(sub)+'->z'+right,*local)
        gradient=term if gradient is None else gradient+term
    return Jet(np.einsum(expression,*values),gradient)


@lru_cache(maxsize=64)
def _sensitivity_powers(size,raw,d_raw,dimension,degree):
    q=np.frombuffer(raw,dtype=float).reshape(size,size)
    dq=np.frombuffer(d_raw,dtype=float).reshape(dimension,size,size)
    rate=float(np.max(-np.diag(q)))
    p=np.eye(size)+q/rate;dp=dq/rate
    powers=np.empty((degree+1,size,size));powers[0]=np.eye(size)
    derivatives=np.zeros((dimension,degree+1,size,size))
    for j in range(degree):
        powers[j+1]=powers[j]@p
        derivatives[:,j+1]=derivatives[:,j]@p+powers[j]@dp
    return powers,derivatives


def propagate_sensitivity(q,dq,dt):
    t=np.asarray(dt,float);dimension=len(dq)
    if not np.count_nonzero(dq):
        v=propagate(q,t)
        return Jet(v,np.zeros((dimension,)+v.shape))
    rate=float(np.max(-np.diag(q)));z=t*rate
    degree=int(np.ceil(float(z.max())+12*np.sqrt(float(z.max())+1)+24))
    p,dp=_sensitivity_powers(len(q),q.tobytes(),dq.tobytes(),dimension,degree)
    n=np.arange(degree+1);safe=np.maximum(z,np.finfo(float).tiny)
    weight=np.exp(-z[...,None]+np.log(safe)[...,None]*n-gammaln(n+1))
    weight=np.where(z[...,None]==0,np.eye(1,degree+1).ravel(),weight)
    return Jet(np.einsum('...n,nij->...ij',weight,p,optimize=True),
               np.einsum('...n,znij->z...ij',weight,dp,optimize=True))
