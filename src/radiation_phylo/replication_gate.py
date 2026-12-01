"""Global inherited-view replication test, separate from local resolution.

An exact conditional permutation gate controls reporting any units under a
global no-shared-structure null. It does not claim control of local biological
false discoveries when broad shared structure exists.
"""
from __future__ import annotations
import numpy as np
from .coancestry_units import genealogy_distances,permute_views


def centered_views(views):
    n=views.shape[1];result=[]
    for d in views:
        good=np.isfinite(d);np.fill_diagonal(good,False)
        ids=np.flatnonzero(good.sum(axis=1)>1)
        residual=np.full((n,n),np.nan)
        if len(ids)<4:continue
        a=d[np.ix_(ids,ids)];pairs=np.triu_indices(len(ids),1);v=a[pairs]
        design=np.zeros((len(v),len(ids)));design[np.arange(len(v)),pairs[0]]=1;design[np.arange(len(v)),pairs[1]]=1
        called=np.isfinite(v)
        fit=np.linalg.lstsq(design[called],v[called],rcond=None)[0]
        r=v-design@fit;scale=np.sqrt(np.nanmean(r*r))
        if scale<1e-12:continue
        local=np.zeros_like(a);local[pairs]=r/scale;local[(pairs[1],pairs[0])]=r/scale
        residual[np.ix_(ids,ids)]=local;np.fill_diagonal(residual,0.)
        result.append(residual)
    return np.array(result) if result else np.zeros((0,n,n))


def replication_statistic(views):
    if len(views)<2:return 0.
    ids=np.triu_indices(views.shape[1],1);values=views[:,ids[0],ids[1]];called=np.isfinite(values)
    a=np.nan_to_num(values);denominator=np.sum(called.sum(axis=0)*(called.sum(axis=0)-1))
    return float(np.sum(a.sum(axis=0)**2-(a*a).sum(axis=0))/max(1,denominator))


def replication_gate(x,blocks,*,strata=None,permutations=199,seed=1):
    views=centered_views(genealogy_distances(x,blocks));observed=replication_statistic(views)
    if len(views)<2:return {'p':1.,'statistic':observed,'informative_blocks':len(views),'null':[]}
    rng=np.random.default_rng(seed);null=np.array([replication_statistic(permute_views(views,rng,strata)) for _ in range(permutations)])
    return {'p':float((1+np.sum(null>=observed))/(permutations+1)),'statistic':observed,
        'informative_blocks':len(views),'null':null.tolist(),'permutations':permutations}
