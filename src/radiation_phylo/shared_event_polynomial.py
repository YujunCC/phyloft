"""Bernstein representation of source likelihood versus pulse probability.

At most d surviving recipient lineages route independently. Marginalizing
genealogies, missing states and mutation rates preserves a degree-d positive
Bernstein polynomial. A terminal recipient needs one extra likelihood, with
the no-pulse likelihood reused at gamma=0. Shared gamma is integrated only
after multiplying independent source likelihoods.
"""
import numpy as np
from scipy.special import comb,logsumexp,logit,expit,ndtri
from scipy.stats import qmc


def bernstein(degree,x):
    x=np.asarray(x,float).reshape(-1,1);k=np.arange(degree+1)
    return comb(degree,k)*x**k*(1-x)**(degree-k)


def interpolate_source_likelihood(logvalues,gammas):
    values=np.asarray(logvalues,float);degree=len(values)-1
    maximum=values.max(0);scaled=np.exp(values-maximum)
    coefficients=np.linalg.solve(bernstein(degree,np.linspace(0,1,degree+1)),scaled.reshape(degree+1,-1))
    error=float(max(0.,-coefficients.min()))
    if error>1e-8:raise ArithmeticError('Positive routing polynomial failed; inspect source integrals')
    coefficients=np.maximum(coefficients,0.)
    probability=bernstein(degree,gammas)@coefficients
    with np.errstate(divide='ignore'):answer=np.log(probability).reshape((len(gammas),)+maximum.shape)+maximum
    return answer,error


def geometry_proposal(points,log_likelihood,count,seed,alpha=.7):
    """Full-support, corrected logistic-normal KDE proposal on prior coordinates."""
    u=np.asarray(points,float);ll=np.asarray(log_likelihood,float);d=u.shape[1];y=logit(u.clip(1e-8,1-1e-8))
    # Temper only the numerical proposal, to retain several possible modes.
    beta=1.
    while beta>.001:
        w=np.exp(beta*(ll-ll.max()));w/=w.sum()
        if 1/(w@w)>=min(4.,len(w)/2):break
        beta*=.7
    mean=w@y;centered=y-mean;cov=(centered*w[:,None]).T@centered+.4*np.eye(d)
    chol=np.linalg.cholesky(cov);inverse=np.linalg.inv(cov);logdet=np.linalg.slogdet(cov)[1]
    z=qmc.Sobol(d+2,scramble=True,seed=seed).random_base2(int(np.log2(count)))
    proposed=z[:,2:].copy();selected=z[:,0]<alpha;component=np.searchsorted(np.cumsum(w),z[:,1]).clip(0,len(w)-1)
    proposed[selected]=expit(y[component[selected]]+ndtri(z[selected,2:].clip(1e-12,1-1e-12))@chol.T)
    proposed=proposed.clip(1e-10,1-1e-10);t=logit(proposed);diff=t[:,None,:]-y[None,:,:]
    normal=-.5*(d*np.log(2*np.pi)+logdet+np.einsum('bkd,de,bke->bk',diff,inverse,diff))
    logqy=logsumexp(normal+np.log(w)[None,:],axis=1)
    adaptive=logqy-np.log(proposed*(1-proposed)).sum(1)
    logq=np.logaddexp(np.log1p(-alpha),np.log(alpha)+adaptive)
    return proposed,logq,dict(tempering=beta,component_ess=float(1/(w@w)),weights=w,covariance=cov)
