"""Multiscale coancestry proposals that remove terminal-row effects."""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist
from .coancestry_units import genealogy_distances,recurrent_scores
from .dense_components import fit_many


def small_kmeans(x,k,seed=1):
    """Deterministic tiny-matrix Lloyd solver, five k-means++ restarts."""
    rng=np.random.default_rng(seed);best=None
    for _ in range(5):
        centers=[x[int(rng.integers(len(x)))]]
        while len(centers)<k:
            d=np.min(np.sum((x[:,None]-np.array(centers)[None])**2,axis=-1),axis=1)
            if d.sum()<1e-15:break
            centers.append(x[rng.choice(len(x),p=d/d.sum())])
        centers=np.array(centers)
        for iteration in range(30):
            dist=np.sum((x[:,None]-centers[None])**2,axis=-1);lab=dist.argmin(axis=1)
            new=np.array([x[lab==j].mean(axis=0) if np.any(lab==j) else centers[j] for j in range(len(centers))])
            if np.max(np.abs(new-centers))<1e-10:break
            centers=new
        objective=float(np.sum((x-centers[lab])**2))
        if best is None or objective<best[0]:best=(objective,lab.copy())
    return best[1]


def coancestry_kernel(views):
    n=views.shape[1];good=np.isfinite(views);count=good.sum(axis=0)
    d=np.divide(np.nansum(views,axis=0),count,out=np.ones((n,n)),where=count>0)
    # Estimate off-diagonal row effects before centering. The diagonal then
    # contains no direct reward for a material's private substitutions.
    off=~np.eye(n,dtype=bool);row=(d*off).sum(axis=1)/(n-1);grand=(d*off).sum()/(n*(n-1))
    k=-.5*(d-row[:,None]-row[None,:]+grand);np.fill_diagonal(k,0.)
    return k


def spectral_sets(views,seed=1,min_members=3,bootstraps=0):
    n=views.shape[1];sets={};rng=np.random.default_rng(seed)
    def add(ids):
        if min_members<=len(ids)<=n/2:
            mem=np.zeros(n,bool);mem[ids]=1;sets[np.packbits(mem).tobytes()]=mem
    matrices=[views]
    for _ in range(bootstraps):matrices.append(views[rng.choice(len(views),max(1,len(views)//2),replace=False)])
    for matrix in matrices:
        kernel=coancestry_kernel(matrix)
        eig,vec=np.linalg.eigh(kernel);order=np.argsort(-eig);eig=eig[order];vec=vec[:,order]
        for i in range(n):
            ranks=np.argsort(-kernel[i],kind='stable');ranks=ranks[ranks!=i]
            for size in range(min_members,min(n//2,8)+1):add(np.r_[i,ranks[:size-1]])
        for rank in range(1,min(6,n-3)+1):
            embedding=vec[:,:rank]*np.sqrt(np.maximum(eig[:rank],0.))[None,:]
            if np.max(np.abs(embedding))<1e-12:continue
            tree=linkage(pdist(embedding),method='ward');clusters=[np.array([i]) for i in range(n)]
            for a,b,_,_ in tree:
                ids=np.r_[clusters[int(a)],clusters[int(b)]];clusters.append(ids);add(ids)
            for k in range(2,min(6,n//3)+1):
                labs=small_kmeans(embedding,k,seed=seed)
                for label in np.unique(labs):add(np.flatnonzero(labs==label))
        for j in range(min(6,n-3)):
            ranks=np.argsort(vec[:,j])
            for size in range(min_members,n//2+1):add(ranks[:size]);add(ranks[-size:])
    return list(sets.values())


def discover_spectral(x,blocks,*,seed=1,max_components=60):
    views=genealogy_distances(x,blocks);sets=spectral_sets(views,seed=seed)
    models=fit_many(x,sets,blocks,tau=2.,departure=.1)
    models.sort(key=lambda m:-m.score)
    chosen=[]
    for m in models:
        if any((m.members&z.members).sum()/max(1,(m.members|z.members).sum())>=.8 for z in chosen):continue
        chosen.append(m)
        if len(chosen)>=max_components:break
    return chosen
