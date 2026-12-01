"""Unlabelled recurrent coancestry contrasts across inherited blocks.

Each block is one exchangeable genealogy view, regardless of its length.
Candidate units are tested by an unbiased within/between distance contrast.
Independent-view replication replaces fitting a nucleotide parameter at every
column during discovery. Categorical profiles remain the diagnostic decoder.
"""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from .dense_components import fit_many


def genealogy_distances(x, blocks):
    x=np.asarray(x);blocks=np.asarray(blocks);views=[]
    for b in np.unique(blocks):
        a=x[:,blocks==b];called=a<4
        overlap=called.astype(float)@called.T
        matches=sum((a==s).astype(float)@(a==s).T for s in range(4))
        d=np.divide(overlap-matches,overlap,out=np.full_like(overlap,np.nan),where=overlap>0)
        np.fill_diagonal(d,0.)
        off=d[np.triu_indices(len(x),1)];scale=np.nanmean(off)
        if scale>1e-12:views.append(d/scale)
    return np.stack(views) if views else np.zeros((0,len(x),len(x)))


def recurrent_scores(views, memberships):
    """Studentized U-statistic; diagonals never supply group support."""
    mem=np.asarray(memberships,bool);n=views.shape[1];eye=np.eye(n,dtype=bool)
    left=mem[:,:,None]&mem[:,None,:]&~eye
    right=(~mem)[:,:,None]&(~mem)[:,None,:]&~eye
    across=mem[:,:,None]&(~mem)[:,None,:]
    def mean(mask):
        good=np.isfinite(views)
        numerator=np.einsum('lij,cij->lc',np.nan_to_num(views),mask)
        denominator=np.einsum('lij,cij->lc',good.astype(float),mask.astype(float))
        return np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
    contrasts=mean(across)-.5*mean(left)-.5*mean(right)
    count=np.isfinite(contrasts).sum(axis=0)
    avg=np.nanmean(contrasts,axis=0)
    var=np.nanvar(contrasts,axis=0,ddof=1)
    score=avg/np.sqrt((var+.01)/np.maximum(count,1))
    score[count<3]=-np.inf
    return score,contrasts


def propose_recurrent(views, *, seed=1,bootstraps=6,min_members=3):
    n=views.shape[1];groups={};rng=np.random.default_rng(seed)
    def add(matrix):
        good=np.isfinite(matrix);count=good.sum(axis=0)
        d=np.divide(np.nansum(matrix,axis=0),count,out=np.ones_like(matrix[0]),where=count>0)
        d=np.nan_to_num(d,nan=1.);np.fill_diagonal(d,0.)
        tree=linkage(squareform(d,checks=False),method='average')
        clusters=[np.array([i]) for i in range(n)]
        for a,b,_,_ in tree:
            ids=np.r_[clusters[int(a)],clusters[int(b)]];clusters.append(ids)
            if min_members<=len(ids)<=n/2:
                mem=np.zeros(n,bool);mem[ids]=1;groups[np.packbits(mem).tobytes()]=mem
    if not len(views):return []
    add(views)
    for _ in range(bootstraps):add(views[rng.choice(len(views),max(1,len(views)//2),replace=False)])
    return list(groups.values())


def scan_views(views, *,seed=1,bootstraps=6,min_members=3,max_components=30):
    memberships=propose_recurrent(views,seed=seed,bootstraps=bootstraps,min_members=min_members)
    if not memberships:return [],np.array([])
    scores,_=recurrent_scores(views,memberships)
    chosen=[]
    for k in np.argsort(-scores,kind='stable'):
        m=memberships[k]
        if any((m&memberships[j]).sum()/max(1,(m|memberships[j]).sum())>=.8 for j in chosen):continue
        chosen.append(k)
        if len(chosen)>=max_components:break
    return [memberships[k] for k in chosen],scores[chosen]


def fit_recurrent(x,blocks,*,seed=1,bootstraps=6,min_members=3,max_components=30,
                  tau=2.,departure=.1):
    views=genealogy_distances(x,blocks)
    sets,scores=scan_views(views,seed=seed,bootstraps=bootstraps,min_members=min_members,max_components=max_components)
    models=fit_many(x,sets,blocks,tau=tau,departure=departure)
    for m,s in zip(models,scores):m.score=float(s)
    return models,views


def permute_views(views,rng,strata=None):
    n=views.shape[1];strata=np.zeros(n,int) if strata is None else np.asarray(strata)
    out=views.copy()
    for l,d in enumerate(views):
        # An absent haplotype remains absent; observed haplotypes exchange
        # within study. Within-source pairwise geometry is exactly preserved.
        present=np.isfinite(d).sum(axis=1)>1
        order=np.arange(n)
        for s in np.unique(strata):
            for availability in [False,True]:
                ids=np.flatnonzero((strata==s)&(present==availability));order[ids]=rng.permutation(ids)
        out[l]=d[np.ix_(order,order)]
    return out


def calibrate_recurrent(views,models,*,strata=None,permutations=199,seed=1,discovery_seed=1,**cfg):
    rng=np.random.default_rng(seed);null=[]
    for _ in range(permutations):
        _,scores=scan_views(permute_views(views,rng,strata),seed=discovery_seed,**cfg)
        null.append(float(max(scores,default=-np.inf)))
    p=np.array([(1+np.sum(np.asarray(null)>=m.score))/(permutations+1) for m in models])
    return p,np.asarray(null)


def stability_recurrent(views,models,*,replicates=50,seed=1,**cfg):
    rng=np.random.default_rng(seed);hits=np.zeros(len(models));eligible=np.zeros(len(models))
    for _ in range(replicates):
        rows=np.sort(rng.choice(views.shape[1],max(5,int(views.shape[1]*.8)),replace=False))
        loci=rng.choice(len(views),max(1,int(len(views)*.8)),replace=False)
        sets,_=scan_views(views[np.ix_(loci,rows,rows)],seed=seed+1000,**cfg)
        for k,m in enumerate(models):
            target=m.members[rows]
            if target.sum()<3 or (~target).sum()<2:continue
            eligible[k]+=1
            hits[k]+=max(((target&z).sum()/max(1,(target|z).sum()) for z in sets),default=0.)>=.75
    return [{'eligible':int(e),'frequency':float(h/e) if e else None} for h,e in zip(hits,eligible)]
