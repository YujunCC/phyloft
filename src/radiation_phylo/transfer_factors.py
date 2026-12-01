"""Dense evolutionary factors with an empirical null discovery budget.

Keeps overlapping replicated factors instead of suppressing one by another.
The expected null scan count estimates the false-pattern budget. It is an
empirical criterion, not an exact finite-sample FDR theorem; negative-control
evaluation is part of the protocol.
"""
from __future__ import annotations
import numpy as np
from .dense_components import discover_dense,permute_loci


def discover_factors(x,blocks,*,seed=9129,proposal_mode='multi',departure=.1):
    if proposal_mode=='spectral':
        from .spectral_units import discover_spectral
        return discover_spectral(x,blocks,seed=seed,max_components=30)
    if proposal_mode=='nj':
        from Bio.Phylo.TreeConstruction import DistanceMatrix,DistanceTreeConstructor
        from .local_components import pairwise_distances
        from .dense_components import fit_many
        d=pairwise_distances(x);names=[str(i) for i in range(len(x))]
        tree=DistanceTreeConstructor().nj(DistanceMatrix(names,[[float(d[i,j]) for j in range(i+1)] for i in range(len(x))]))
        sets=[]
        for clade in tree.get_nonterminals():
            ids=[int(t.name) for t in clade.get_terminals()]
            if 3<=len(ids)<=len(x)/2:sets.append(np.isin(np.arange(len(x)),ids))
        models=fit_many(x,sets,blocks,tau=2.,departure=departure)
        return sorted(models,key=lambda m:-m.score)[:30]
    return discover_dense(x,blocks,seed=seed,proposal_mode=proposal_mode,
        departure=departure,tau=2.,bootstraps=6,min_members=3,max_components=30)


def empirical_scan_budget(x,blocks,models,*,strata=None,seed=1,permutations=99,q=.1,
                          proposal_mode='multi',departure=.1,discovery_seed=9129):
    rng=np.random.default_rng(seed);null=[]
    for _ in range(permutations):
        found=discover_factors(permute_loci(x,blocks,rng,strata),blocks,
            seed=discovery_seed,proposal_mode=proposal_mode,departure=departure)
        null.append(np.array([m.score for m in found]))
    scores=np.array([m.score for m in models]);threshold=np.inf;estimated=None
    trace=[]
    for value in sorted(set(scores),reverse=True):
        expected=(1+sum(np.sum(z>=value) for z in null))/(permutations+1)
        count=max(1,np.sum(scores>=value));ratio=expected/count
        trace.append({'threshold':float(value),'observed_factors':int(count),
            'expected_null_factors':float(expected),'estimated_ratio':float(ratio)})
        if ratio<=q:threshold=value;estimated=ratio
    return scores>=threshold,{'threshold':float(threshold),'estimated_ratio':float(estimated) if estimated is not None else None,
        'target_budget':q,'permutations':permutations,'trace':trace,'null_scores':[z.tolist() for z in null]}


def factor_stability(x,blocks,models,*,seed=1,replicates=50,proposal_mode='multi',departure=.1):
    rng=np.random.default_rng(seed);hits=np.zeros(len(models));eligible=np.zeros(len(models));unique=np.unique(blocks)
    for _ in range(replicates):
        rows=np.sort(rng.choice(len(x),max(5,int(len(x)*.8)),replace=False))
        chosen=rng.choice(unique,max(1,int(len(unique)*.8)),replace=False);cols=np.flatnonzero(np.isin(blocks,chosen))
        found=discover_factors(x[np.ix_(rows,cols)],blocks[cols],seed=9129,proposal_mode=proposal_mode,departure=departure)
        for k,m in enumerate(models):
            target=m.members[rows]
            if target.sum()<3 or (~target).sum()<2:continue
            eligible[k]+=1
            hits[k]+=max(((target&z.members).sum()/max(1,(target|z.members).sum()) for z in found),default=0.)>=.75
    return [{'frequency':float(h/e) if e else None,'eligible':int(e)} for h,e in zip(hits,eligible)]
