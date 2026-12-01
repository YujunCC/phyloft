"""Development model: compete overlapping partitions by crossed DNA prediction.

Every dictionary element is a proper foreground/background conditional
predictor. Simplex stacking can retain several alternative partitions without
turning a weak local scan threshold into an irreversible topology decision.
"""
from __future__ import annotations
import numpy as np
from .locus_units import observations
from .source_ensemble import stack_predictors


def crossed_predictors(x,models,blocks,partitions=8,diagnostic_panels=None):
    if not models:return np.empty((len(x)*2*partitions,0))
    sites=models[0].sites;o=observations(np.asarray(x)[:,sites]);total=o.sum(axis=0)
    unique,b=np.unique(np.asarray(blocks)[sites],return_inverse=True)
    if len(unique)<2:return np.zeros((len(x)*2*partitions,len(models)))
    fgq=np.zeros((len(x),len(models),len(sites)));bgq=np.zeros_like(fgq)
    for k,m in enumerate(models):
        if not np.array_equal(m.sites,sites):raise ValueError('Candidate profiles must share input coordinates')
        f=o[m.members].sum(axis=0);g=total-f
        for i in range(len(x)):
            ff=f-o[i] if m.members[i] else f;gg=g if m.members[i] else g-o[i]
            pool=ff+gg+.01;pool/=pool.sum(axis=-1)[:,None]
            pp=(ff+m.tau*pool)/(ff.sum(axis=-1)[:,None]+m.tau)
            qq=(gg+m.tau*pool)/(gg.sum(axis=-1)[:,None]+m.tau)
            fgq[i,k]=np.sum(o[i]*(np.log(pp)-np.log(pool)),axis=-1)
            bgq[i,k]=np.sum(o[i]*(np.log(qq)-np.log(pool)),axis=-1)
            tied=((ff+gg)>0).sum(axis=-1)<2;fgq[i,k,tied]=0.;bgq[i,k,tied]=0.
    f=np.stack([fgq[:,:,b==j].sum(axis=-1) for j in range(len(unique))],axis=-1)
    z=np.stack([bgq[:,:,b==j].sum(axis=-1) for j in range(len(unique))],axis=-1)
    discovery_masks=np.array([np.ones(len(sites),bool) if diagnostic_panels is None else np.isin(sites,diagnostic_panels[k]) for k in range(len(models))])
    df=np.stack([(fgq[:,:,b==j]*discovery_masks[None,:,b==j]).sum(axis=-1) for j in range(len(unique))],axis=-1)
    dz=np.stack([(bgq[:,:,b==j]*discovery_masks[None,:,b==j]).sum(axis=-1) for j in range(len(unique))],axis=-1)
    eps=np.array([m.departure for m in models])[None,:,None]
    with np.errstate(divide='ignore'):
        fg=np.logaddexp(np.log1p(-eps)+f,np.log(eps)+z)
        bg=np.logaddexp(np.log1p(-eps)+z,np.log(eps)+f)
        dfg=np.logaddexp(np.log1p(-eps)+df,np.log(eps)+dz)
        dbg=np.logaddexp(np.log1p(-eps)+dz,np.log(eps)+df)
    mem=np.array([m.members for m in models]);prior=(mem.sum(axis=1)[None,:]-mem.T+.5)/len(x)
    logit_prior=np.log(prior)-np.log1p(-prior);rng=np.random.default_rng(1029);output=[]
    for _ in range(partitions):
        left=np.zeros(len(unique),bool);left[rng.choice(len(unique),max(1,len(unique)//2),replace=False)]=True
        for mask in [left,~left]:
            logit=logit_prior+(dfg[:,:,mask]-dbg[:,:,mask]).sum(axis=-1)
            a=-np.logaddexp(0.,-logit);c=-np.logaddexp(0.,logit)
            output.append(np.logaddexp(a+fg[:,:,~mask].sum(axis=-1),c+bg[:,:,~mask].sum(axis=-1)))
    return np.concatenate(output,axis=0)


def fit_predictive_ensemble(x,models,blocks,penalty=.01,diagnostic_panels=None):
    ratios=crossed_predictors(x,models,blocks,diagnostic_panels=diagnostic_panels)
    weights,optimization=stack_predictors(ratios,penalty=penalty)
    return weights,optimization,ratios


def heldout_crossed_predictors(training,test,models,blocks,partitions=8,diagnostic_panels=None):
    """Conditional test-DNA log density, with no test-dependent fitting.

    A diagnostic panel may restrict discovery-side membership evidence;
    confirmation still predicts every fitted variable column in other views.
    """
    if not models:return np.empty((len(test)*2*partitions,0))
    sites=models[0].sites;o=observations(np.asarray(test)[:,sites]);counts=observations(np.asarray(training)[:,sites]).sum(axis=0)
    pool=counts+.01;pool/=pool.sum(axis=-1)[:,None]
    unique,b=np.unique(np.asarray(blocks)[sites],return_inverse=True);f=[];g=[];df=[];dg=[]
    if len(unique)<2:return np.zeros((len(test)*2*partitions,len(models)))
    for k,m in enumerate(models):
        a=np.einsum('nmb,mb->nm',o,np.log(m.foreground)-np.log(pool),optimize=True)
        c=np.einsum('nmb,mb->nm',o,np.log(m.background)-np.log(pool),optimize=True)
        take=np.ones(len(sites),bool) if diagnostic_panels is None else np.isin(sites,diagnostic_panels[k])
        f.append(np.stack([a[:,b==j].sum(axis=-1) for j in range(len(unique))],axis=-1));g.append(np.stack([c[:,b==j].sum(axis=-1) for j in range(len(unique))],axis=-1))
        df.append(np.stack([a[:,(b==j)&take].sum(axis=-1) for j in range(len(unique))],axis=-1));dg.append(np.stack([c[:,(b==j)&take].sum(axis=-1) for j in range(len(unique))],axis=-1))
    f=np.stack(f,axis=1);g=np.stack(g,axis=1);df=np.stack(df,axis=1);dg=np.stack(dg,axis=1)
    eps=np.array([m.departure for m in models])[None,:,None]
    with np.errstate(divide='ignore'):
        fg=np.logaddexp(np.log1p(-eps)+f,np.log(eps)+g);bg=np.logaddexp(np.log1p(-eps)+g,np.log(eps)+f)
        dfg=np.logaddexp(np.log1p(-eps)+df,np.log(eps)+dg);dbg=np.logaddexp(np.log1p(-eps)+dg,np.log(eps)+df)
    prior=np.array([(m.members.sum()+.5)/(len(training)+1) for m in models]);logit_prior=np.log(prior)-np.log1p(-prior)
    rng=np.random.default_rng(1029);output=[]
    for _ in range(partitions):
        left=np.zeros(len(unique),bool);left[rng.choice(len(unique),max(1,len(unique)//2),replace=False)]=True
        for mask in [left,~left]:
            logit=logit_prior+(dfg[:,:,mask]-dbg[:,:,mask]).sum(axis=-1)
            output.append(np.logaddexp(-np.logaddexp(0.,-logit)+fg[:,:,~mask].sum(axis=-1),-np.logaddexp(0.,logit)+bg[:,:,~mask].sum(axis=-1)))
    return np.concatenate(output,axis=0)
