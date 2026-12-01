"""Temporal equality and exact-zero history reduction on training information."""
import numpy as np
from .resolution_fit import reconfigure,fit,project_rates
from .history_resolution import canonical,fit_path as equality_path


def reduction(likelihood,candidate):
    x=np.asarray(candidate['parameters']);gs=np.asarray(candidate['groups']);mask=np.asarray(candidate['mask'],bool)
    scores=likelihood.regional_scores(x);info=scores.T@scores/len(scores)
    eigen,vectors=np.linalg.eigh(info);floor=max(1e-9,float(eigen.max())*1e-7)
    covariance=(vectors/np.maximum(eigen,floor))@vectors.T/len(scores)
    proposals=[]
    for j in range(len(x)):
        closed=mask.copy();closed[gs==j]=False
        if not closed.any():continue
        # Delta-method score for the rate-to-zero displacement. This only
        # proposes a model; the exact constrained likelihood is refitted.
        cost=float(1/max(covariance[j,j],1e-15))
        proposals.append((cost,0,j,canonical(gs,closed),closed,dict(operation='close',group=j,wald=cost)))
    seen=set()
    for direction in range(2):
        for b in range(gs.shape[1]-1):
            if not (mask[direction,b] and mask[direction,b+1]):continue
            a,j=map(int,gs[direction,b:b+2])
            if a==j or (a,j) in seen:continue
            seen.add((a,j));var=covariance[a,a]+covariance[j,j]-2*covariance[a,j]
            cost=float((x[a]-x[j])**2/max(var,1e-15))
            merged=gs.copy();merged[merged==j]=a
            proposals.append((cost,1,b,canonical(merged,mask),mask.copy(),dict(operation='merge',direction=direction,boundary=b+1,wald=cost)))
    if not proposals:return None
    chosen=min(proposals,key=lambda a:a[:3]);return chosen[3],chosen[4],dict(chosen[5],information_eigenvalues=eigen.tolist())


def fit_path(shared,full_fit,save_candidate=None,maxiter=70):
    original=equality_path(shared,full_fit,save_candidate,maxiter)
    current=dict(full_fit,label='sparse_resolution_6',family='resolution');extra=[]
    known={(tuple(np.ravel(c['groups'])),tuple(np.ravel(c['mask']))) for c in original}
    while current['complexity']>1:
        local=reconfigure(shared,current['groups'],current['mask'])
        proposal=reduction(local,current)
        if proposal is None:break
        gs,mask,diagnostic=proposal;l=reconfigure(shared,gs,mask)
        eta=np.asarray(current['eta']);rates=np.maximum(eta/np.diff(shared.spec['breaks']),1e-4)
        start=np.array([np.log(rates[(gs==j)&mask]).mean() for j in range(l.dimension)])
        f=fit(l,[start],maxiter)
        if not f['success']:f=fit(l,[f['parameters']],2*maxiter)
        f.update(label=f'sparse_resolution_{l.dimension}',family='resolution',reduction=diagnostic)
        current=f;key=(tuple(gs.ravel()),tuple(mask.ravel()))
        if key not in known:
            extra.append(f);known.add(key)
            if save_candidate:save_candidate(f)
    return original+extra
