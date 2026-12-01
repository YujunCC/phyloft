"""Compile complete ROEF transport predictions into a mixture of products.

This representation preserves shared sequence-level latent components. It also
supports target self-exclusion for fitting observation extensions on training
materials. Source discovery and existing fitted weights stay fixed there.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit,logsumexp,softmax
from .locus_units import observations
from .calibrated_source_ensemble import evidence_channels
from .compositional_source_ensemble import centered_gates,_contrast_profiles
from .structured_source_tilt import structured_baseline


@dataclass
class ProductMixture:
    sites: np.ndarray
    pool: np.ndarray
    log_weights: np.ndarray
    probabilities: np.ndarray

    def predict(self,y):
        obs=observations(np.asarray(y)[:,self.sites])
        ratios=np.log(self.probabilities)-np.log(self.pool)[:,None]
        values=np.einsum('nmb,nkmb->nk',obs,ratios,optimize=True)
        return logsumexp(self.log_weights+values,axis=1)

    def marginal(self):
        return np.einsum('nk,nkmb->nmb',np.exp(self.log_weights),self.probabilities,optimize=True)


def compile_transport(model,x,*,leave_one_out=False):
    original=model.baseline.fitted.original
    y=original.confirmation;n=len(x);train_n=len(y)
    ref=observations(y);total=ref.sum(0);sites=np.flatnonzero((total>0).sum(-1)>1)
    ref=ref[:,sites];total=total[sites]
    if leave_one_out and (n!=train_n or not np.array_equal(x,model.transports[0].discovery)):
        raise ValueError('Training query rows in original order required for self exclusion')
    count=total[None]-ref if leave_one_out else np.broadcast_to(total,(n,*total.shape))
    pool=(count+.01)/(count.sum(-1,keepdims=True)+.04)
    active=(count>0).sum(-1)>1
    models=original.models
    mem=np.stack([m.members for m in models]) if models else np.empty((0,train_n),bool)
    foreground=np.einsum('cn,nmb->cmb',mem.astype(float),ref,optimize=True)
    fg=foreground[None]-mem.T[:,:,None,None]*ref[:,None] if leave_one_out else np.broadcast_to(foreground,(n,*foreground.shape))
    bg=count[:,None]-fg
    p=(fg+2.*pool[:,None])/(fg.sum(-1,keepdims=True)+2.)
    q=(bg+2.*pool[:,None])/(bg.sum(-1,keepdims=True)+2.)
    p=np.where(active[:,None,:,None],p,pool[:,None]);q=np.where(active[:,None,:,None],q,pool[:,None])
    weights=[];profiles=[]

    def add(w,probs,mass):
        if mass<=0:return
        w=np.asarray(w)*mass
        weights.append(w)
        profiles.append(np.broadcast_to(probs,(n,w.shape[1],len(sites),4)))

    add(np.ones((n,1)),pool[:,None],model.weights[0])
    prior=((mem.sum(1)[None]-mem.T+.5)/train_n if leave_one_out else
           np.broadcast_to((mem.sum(1)+.5)/(train_n+1),(n,len(mem))))

    def gates(ensemble,panels,query):
        e=evidence_channels(models,ensemble.reliable,panels,query)
        return expit(np.log(prior)-np.log1p(-prior)+e@ensemble.temperature)

    for k,name in enumerate(['full','balanced','adaptive','safe','blind']):
        ensemble=original.ensembles['full' if name=='blind' else name]
        panels=original.panels['full' if name=='blind' else name]
        g=gates(ensemble,panels,np.full_like(x,4) if name=='blind' else x)
        w=ensemble.weights
        mass=model.weights[k+1]
        add(np.full((n,1),w[0]),pool[:,None],mass)
        add(w[None,1:]*g,p,mass);add(w[None,1:]*(1-g),q,mass)

    family=model.baseline.fitted.family
    g=gates(family,original.panels['adaptive'],x)
    add(np.full((n,1),family.weights[0]),pool[:,None],model.weights[6])
    for j,group in enumerate(family.groups):
        mass=model.weights[6]*family.weights[j+1]/len(group)
        add(g[:,group],p[:,group],mass);add(1-g[:,group],q[:,group],mass)

    composition=model.baseline.fitted.composition
    if len(composition.weights) and len(composition.sites):
        cg=centered_gates(models,original.panels['adaptive'],composition.reliable,composition.temperature,
                          composition.groups,composition.descriptions,x)
        if leave_one_out:
            ss,cc,pp=_contrast_profiles(y,models,composition.groups,composition.descriptions,leave_one_out=True)
        else:
            ss=composition.sites;cc=composition.profiles[None];pp=composition.log_pool[None]
        assert np.array_equal(ss,sites)
        logits=pp+np.einsum('ng,g,ngmb->nmb',cg,composition.weights,np.broadcast_to(cc,(n,*cc.shape[1:])),optimize=True)
        add(np.ones((n,1)),softmax(logits,axis=-1)[:,None],model.weights[7])
    else:add(np.ones((n,1)),pool[:,None],model.weights[7])

    structured=model.baseline.fitted.structured
    if len(structured.weights) and len(structured.sites):
        cg=centered_gates(models,original.panels['adaptive'],structured.reliable,structured.temperature,
                          structured.groups,structured.descriptions,x)
        if leave_one_out:
            _,cc,_=_contrast_profiles(y,models,structured.groups,structured.descriptions,leave_one_out=True)
            ss,base,lw,_=structured_baseline(y,models,family,leave_one_out=True)
        else:
            ss=structured.sites;cc=structured.profiles[None];base=structured.log_base;lw=structured.log_weights
        assert np.array_equal(ss,sites)
        offset=np.einsum('ng,g,ngmb->nmb',cg,structured.weights,np.broadcast_to(cc,(n,*cc.shape[1:])),optimize=True)
        logits=base+offset[:,None];norm=logsumexp(logits,axis=-1)
        add(softmax(lw+norm.sum(-1),axis=1),softmax(logits,axis=-1),model.weights[8])
    else:add(np.ones((n,1)),pool[:,None],model.weights[8])

    for k,transport in enumerate(model.transports):
        local=np.einsum('rs,smb->rmb',transport.smoothing,ref,optimize=True)
        if leave_one_out:local=local[None]-transport.smoothing.T[:,:,None,None]*ref[:,None]
        else:local=local[None]
        local=np.maximum(local,0.)
        tp=(local+transport.tau*pool[:,None])/(local.sum(-1,keepdims=True)+transport.tau)
        tp=np.where(active[:,None,:,None],tp,pool[:,None])
        for blind,mass in [(False,model.weights[9+k]),(True,model.weights[13+k])]:
            if mass<=0:continue
            kernels=transport.kernels(np.full_like(x,4) if blind else x)
            logits=np.einsum('h,irh->ir',transport.parameters[1:],kernels,optimize=True)
            logits=np.c_[np.full(n,transport.parameters[0]),logits-np.log(train_n)]
            if leave_one_out:logits[:,1:][np.eye(n,dtype=bool)]=-np.inf
            rw=softmax(logits,axis=1)
            add(rw[:,:1],pool[:,None],mass);add(rw[:,1:],tp,mass)
    w=np.concatenate(weights,axis=1);p=np.concatenate(profiles,axis=1)
    # Keep numerical zeros exact; log(0) correctly removes a component.
    logw=np.full_like(w,-np.inf);np.log(w,out=logw,where=w>0)
    logw-=logsumexp(logw,axis=1)[:,None]
    return ProductMixture(sites,pool,logw,p)
