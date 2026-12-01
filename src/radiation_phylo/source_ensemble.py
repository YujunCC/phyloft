"""Learn a proper mixture of overlapping source predictors from DNA alone."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .locus_units import observations
from .source_transfer import predict_confirmation_dna


def conditional_log_ratios(x,models,panels=None,tau=2.):
    if not models:return np.zeros((len(x),0))
    mem=np.stack([m.members for m in models]);n=len(x);o=observations(x);total=o.sum(axis=0)
    active=np.flatnonzero((total>0).sum(axis=1)>1)
    if not len(active):return np.zeros((n,len(models)))
    o=o[:,active];total=total[active]
    fg=np.einsum('cn,nmb->cmb',mem.astype(float),o,optimize=True);bg=total[None]-fg
    discovery=[]
    for k,m in enumerate(models):
        choose=np.ones(len(m.sites),bool) if panels is None else np.isin(m.sites,panels[k])
        discovery.append(m.loo_site_ratio[:,choose].sum(axis=1))
    discovery=np.stack(discovery,axis=1)
    prior=(mem.sum(axis=1)[None]-mem.T+.5)/n;logit=discovery+np.log(prior)-np.log1p(-prior)
    lf=-np.logaddexp(0.,-logit);lb=-np.logaddexp(0.,logit);gain=[]
    for i in range(n):
        f=fg-mem[:,i,None,None]*o[i,None];g=bg-(~mem[:,i,None,None])*o[i,None]
        pooled=total-o[i]+.01;pooled/=pooled.sum(axis=-1)[:,None]
        p=(f+tau*pooled[None])/(f.sum(axis=-1)[:,:,None]+tau)
        q=(g+tau*pooled[None])/(g.sum(axis=-1)[:,:,None]+tau)
        fp=np.sum(o[i,None]*(np.log(p)-np.log(pooled[None])),axis=-1)
        bp=np.sum(o[i,None]*(np.log(q)-np.log(pooled[None])),axis=-1)
        tied=((total-o[i])>0).sum(axis=-1)<2;fp[:,tied]=0.;bp[:,tied]=0.
        gain.append(np.logaddexp(lf[i]+fp.sum(axis=-1),lb[i]+bp.sum(axis=-1)))
    return np.array(gain)


def stack_predictors(log_ratios,penalty=.01):
    a=np.c_[np.zeros(len(log_ratios)),log_ratios];k=a.shape[1]
    if k==1:return np.ones(1),{'success':True,'objective':0.}
    def objective(w):
        ld=logsumexp(a+np.log(np.maximum(w,1e-300))[None],axis=1)
        value=-ld.mean()+penalty*np.sum(w*w)
        grad=-np.mean(np.exp(np.minimum(a-ld[:,None],700)),axis=0)+2*penalty*w
        return value,grad
    fit=minimize(objective,np.full(k,1/k),jac=True,method='SLSQP',bounds=[(1e-10,1.)]*k,
        constraints=[{'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones_like(w)}],
        options={'maxiter':300,'ftol':1e-10})
    weights=fit.x/fit.x.sum()
    return weights,{'success':bool(fit.success),'objective':float(fit.fun),'message':str(fit.message)}


def predict_stacked(models,panels,weights,confirmation_train,confirmation_test,discovery_test):
    gains=[]
    for m,p in zip(models,panels):
        g,_=predict_confirmation_dna(m,confirmation_train,confirmation_test,discovery_test,sites=p);gains.append(g)
    a=np.r_[np.zeros((1,len(discovery_test))),np.array(gains).reshape(-1,len(discovery_test))].T
    return logsumexp(a+np.log(np.maximum(weights,1e-300))[None],axis=1)
