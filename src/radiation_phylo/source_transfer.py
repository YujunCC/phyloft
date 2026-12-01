"""Conditional validation between two sequence views.

Candidate memberships and diagnostic features see the discovery view only.
Confirmation fits leave-one-row-out profiles, then scores actual held-out
DNA using membership inferred from the other view. Whole confirmation
haplotypes, rather than individual SNPs, generate the conditional null.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from .locus_units import observations


def conditional_dna_gain(x,models,tau=2.):
    if not models:return np.array([])
    mem=np.stack([m.members for m in models]);x=np.asarray(x);n=len(x)
    o=observations(x);total=o.sum(axis=0);active=np.flatnonzero((total>0).sum(axis=1)>1)
    if not len(active):return np.zeros(len(models))
    o=o[:,active];total=total[active]
    fg=np.einsum('cn,nmb->cmb',mem.astype(float),o,optimize=True);bg=total[None]-fg
    discovery=np.stack([m.loo_site_ratio.sum(axis=1) for m in models],axis=1)
    prior=(mem.sum(axis=1)[None,:]-mem.T+.5)/n
    logit=discovery+np.log(prior)-np.log1p(-prior)
    lf=-np.logaddexp(0.,-logit);lb=-np.logaddexp(0.,logit)
    gains=[]
    for i in range(n):
        f=fg-mem[:,i,None,None]*o[i,None];g=bg-(~mem[:,i,None,None])*o[i,None]
        pooled=total-o[i]+.01;pooled/=pooled.sum(axis=-1)[:,None]
        p=(f+tau*pooled[None])/(f.sum(axis=-1)[:,:,None]+tau)
        q=(g+tau*pooled[None])/(g.sum(axis=-1)[:,:,None]+tau)
        fp=np.sum(o[i,None]*(np.log(p)-np.log(pooled[None])),axis=-1)
        bp=np.sum(o[i,None]*(np.log(q)-np.log(pooled[None])),axis=-1)
        tied=((total-o[i])>0).sum(axis=-1)<2
        fp[:,tied]=0.;bp[:,tied]=0.
        gains.append(np.logaddexp(lf[i]+fp.sum(axis=-1),lb[i]+bp.sum(axis=-1)))
    return np.mean(gains,axis=0)


def permute_confirmation(x,rng,strata=None):
    strata=np.zeros(len(x),int) if strata is None else np.asarray(strata)
    called=(x<4).sum(axis=1);availability=np.digitize(called/max(1,x.shape[1]),[1e-12,.4,.8])
    out=x.copy()
    for s in np.unique(strata):
        for a in np.unique(availability):
            ids=np.flatnonzero((strata==s)&(availability==a))
            out[ids]=x[rng.permutation(ids)]
    return out


def calibrate_confirmation(x,models,*,permutations=99,strata=None,seed=1,tau=2.):
    observed=conditional_dna_gain(x,models,tau=tau);rng=np.random.default_rng(seed);null=[]
    for _ in range(permutations):
        scores=conditional_dna_gain(permute_confirmation(x,rng,strata),models,tau=tau)
        null.append(float(max(scores,default=-np.inf)))
    null=np.asarray(null)
    p=np.array([(1+np.sum(null>=s))/(permutations+1) for s in observed])
    return observed,p,null


def predict_confirmation_dna(model,confirmation_train,confirmation_test,discovery_test,sites=None):
    """Proper heldout DNA log density relative to a pooled training profile."""
    from .dense_components import fit_contrast
    ref=fit_contrast(confirmation_train,model.members,departure=0.,tau=model.tau)
    if ref is None:return np.zeros(len(confirmation_test)),None
    counts=observations(confirmation_train).sum(axis=0)[ref.sites]+.01
    pooled=counts/counts.sum(axis=-1)[:,None]
    obs=observations(np.asarray(confirmation_test)[:,ref.sites])
    fg=np.einsum('nmb,mb->n',obs,np.log(ref.foreground)-np.log(pooled),optimize=True)
    bg=np.einsum('nmb,mb->n',obs,np.log(ref.background)-np.log(pooled),optimize=True)
    logit=model.evidence(discovery_test,sites=sites)[0]
    prior=(model.members.sum()+.5)/(len(model.members)+1)
    logit+=np.log(prior)-np.log1p(-prior)
    gain=np.logaddexp(-np.logaddexp(0.,-logit)+fg,-np.logaddexp(0.,logit)+bg)
    return gain,ref
