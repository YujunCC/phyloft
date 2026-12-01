"""Empirical-Bayes shared units with locus-specific departures, without names.

A global latent unit generates each sample's locus state through a retention
transition, and each locus state generates observed categorical nucleotides.
Background profiles are fixed to pooled training frequencies; unobserved and
invariant columns do not manufacture class evidence. Profiles shrink towards
the background, accumulating weak effects rather than selecting strong SNPs.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from .local_components import pairwise_distances


def observations(x):
    return np.stack([x==b for b in range(4)],axis=-1).astype(float)


@dataclass
class LocusUnitModel:
    sites: np.ndarray
    blocks: np.ndarray
    background: np.ndarray
    profiles: np.ndarray
    weights: np.ndarray
    departure: float
    train_memberships: np.ndarray
    train_local: np.ndarray
    objective: float
    iterations: int
    tau: float

    def infer(self,x,sites=None):
        a=np.asarray(x)[:,self.sites]
        if sites is not None:
            chosen=np.isin(self.sites,sites)
        else:chosen=np.ones(len(self.sites),bool)
        o=observations(a)
        h=len(self.weights);n=len(a);l=int(self.blocks.max()+1)
        evidence=np.zeros((n,l,h))
        for block in range(l):
            cols=np.flatnonzero((self.blocks==block)&chosen)
            if len(cols):
                evidence[:,block]=np.einsum('nmb,hmb->nh',o[:,cols],np.log(self.profiles[:,cols]),optimize=True)
        return posterior(evidence,self.weights,self.departure)

    def predict(self,x,sites=None,threshold=.8):
        r,local,_,_=self.infer(x,sites)
        labels=np.argmax(r,axis=1)
        labels[np.max(r,axis=1)<threshold]=-1
        return labels,r,local


def posterior(evidence,weights,departure):
    h=len(weights)
    transition=(1-departure)*np.eye(h)+departure*weights[None,:]
    log_joint=np.log(transition)[None,None,:,:]+evidence[:,:,None,:]
    local_norm=logsumexp(log_joint,axis=-1)
    log_global=np.log(weights)[None,:]+local_norm.sum(axis=1)
    marginal=logsumexp(log_global,axis=1)
    r=np.exp(log_global-marginal[:,None])
    conditional=np.exp(log_joint-local_norm[:,:,:,None])
    joint=r[:,None,:,None]*conditional
    local=joint.sum(axis=2)
    return r,local,float(marginal.sum()),joint


def _initializations(x,k,seed,starts):
    n=len(x);rng=np.random.default_rng(seed)
    d=pairwise_distances(x)
    tree=linkage(squareform(d,checks=False),method='average')
    result=[]
    for clusters in [k,k+1]:
        lab=fcluster(tree,clusters,criterion='maxclust')-1
        r=np.zeros((n,k+1))
        groups=sorted(set(lab),key=lambda c:-np.sum(lab==c))
        for j,c in enumerate(groups):r[lab==c,1+j if j<k else 0]=1
        r=.98*r+.02/(k+1)
        result.append(r)
    for _ in range(max(0,starts-len(result))):
        centers=rng.choice(n,k,replace=False)
        scale=max(float(np.median(d[d>0])) if np.any(d>0) else 1.,1e-9)
        logits=np.c_[np.full(n,-1.5),-d[:,centers]/scale*5]
        r=np.exp(logits-logsumexp(logits,axis=1)[:,None])
        result.append(r)
    return result[:starts]


def fit_units(x,blocks=None,*,units=3,tau=2.,departure=.05,learn_departure=True,
              starts=5,seed=1,max_iter=160,tolerance=1e-5):
    x=np.asarray(x,np.uint8)
    if x.ndim!=2 or np.any(x>4) or len(x)<4:raise ValueError('ACGT=0..3, unknown=4; >=4 rows required')
    counts=observations(x).sum(axis=0)
    active=np.flatnonzero((counts>0).sum(axis=1)>1)
    if not len(active):raise ValueError('No variable training sites')
    a=x[:,active];o=observations(a);valid=o.sum(axis=-1)
    original_blocks=np.zeros(x.shape[1],int) if blocks is None else np.asarray(blocks)
    _,b=np.unique(original_blocks[active],return_inverse=True)
    l=int(b.max()+1);h=units+1;n=len(x)
    q=counts[active]+.01
    q=q/q.sum(axis=1)[:,None]
    best=None
    for r in _initializations(x,units,seed,starts):
        eps=departure if l>1 else 0.
        local=np.repeat(r[:,None,:],l,axis=1)
        weights=(r.sum(axis=0)+.25)/(n+.25*h)
        previous=-np.inf
        for iteration in range(max_iter):
            profiles=np.empty((h,len(active),4))
            for block in range(l):
                cols=np.flatnonzero(b==block)
                c=np.einsum('nh,nmb->hmb',local[:,block],o[:,cols],optimize=True)
                profiles[:,cols]=(c+tau*q[None,cols,:])/(c.sum(axis=-1)[:,:,None]+tau)
            profiles[0]=q
            evidence=np.zeros((n,l,h))
            for block in range(l):
                cols=np.flatnonzero(b==block)
                evidence[:,block]=np.einsum('nmb,hmb->nh',o[:,cols],np.log(profiles[:,cols]),optimize=True)
            r,local,likelihood,joint=posterior(evidence,weights,eps)
            # Pseudocount regularization corresponds to a MAP profile update;
            # objective is for choosing starts, not a calibrated marginal score.
            penalty=tau*np.sum(q[None,:,:]*np.log(profiles[1:]))
            objective=float(likelihood+penalty)
            new_weights=(r.sum(axis=0)+.25)/(n+.25*h)
            new_eps=eps
            if learn_departure and l>1:
                transition=(1-eps)*np.eye(h)+eps*weights[None,:]
                local_departure=eps*weights[None,:]/transition
                expected=float(np.sum(joint*local_departure[None,None,:,:]))
                # Weak Beta(1.1,3) regularization avoids boundary collapse.
                new_eps=float(np.clip((expected+.1)/(n*l+2.1),.005,.45))
            if iteration>3 and abs(objective-previous)<tolerance*(1+abs(previous)):
                break
            previous=objective;weights=new_weights;eps=new_eps
        model=LocusUnitModel(active,b,q,profiles,weights,eps,r,local,objective,iteration+1,tau)
        if best is None or model.objective>best.objective:best=model
    return best


def profile_site_evidence(x,r,tau=2.):
    """LOO predictive contributions for label-free distillation of soft units."""
    o=observations(x);n,m,_=o.shape;h=r.shape[1]
    counts=np.einsum('nh,nmb->hmb',r,o,optimize=True)
    q=o.sum(axis=0)+.01;q=q/q.sum(axis=1)[:,None]
    result=np.zeros((n,m,h))
    for i in range(n):
        c=counts-r[i,:,None,None]*o[i,None,:,:]
        p=(c+tau*q[None,:,:])/(c.sum(axis=-1)[:,:,None]+tau)
        result[i]=np.einsum('hmb,mb->mh',np.log(p),o[i],optimize=True)
    return result


def distill_sites(x,model,*,max_sites=64,one_se=True):
    """Forward LOO distillation; all targets are inferred soft memberships.

    Discovery can use every variable position. Signature length is chosen by
    training-only predictive loss, independently from the discovery budget.
    """
    a=x[:,model.sites];r=model.train_memberships
    contributions=profile_site_evidence(a,r,model.tau)
    logits=np.tile(np.log(model.weights),(len(x),1))
    candidates=list(range(len(model.sites)));chosen=[];history=[]
    for step in range(min(max_sites,len(candidates))):
        proposal=logits[:,None,:]+contributions[:,candidates,:]
        normalized=proposal-logsumexp(proposal,axis=-1)[:,:,None]
        losses=-(normalized*r[:,None,:]).sum(axis=-1)
        mean=losses.mean(axis=0)
        best=int(np.argmin(mean));j=candidates.pop(best)
        chosen.append(j);logits+=contributions[:,j,:]
        history.append((float(mean[best]),float(losses[:,best].std(ddof=1)/np.sqrt(len(x)))))
    if not chosen:return np.array([],int),[]
    optimum=int(np.argmin([v[0] for v in history]))
    if one_se:
        threshold=history[optimum][0]+history[optimum][1]
        optimum=next(j for j,v in enumerate(history) if v[0]<=threshold)
    return model.sites[np.array(chosen[:optimum+1])],history
