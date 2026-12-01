"""Information-guided temporal coarsening with exact equality refits.

The training Fisher geometry proposes a nested path of histories. Every
proposed merge is an actual equality constraint on rates, not a visual
rounding or a smoothness penalty. Held-out regions decide the resolution.
"""
import numpy as np
from .resolution_fit import reconfigure,fit,project_rates


def canonical(groups,mask=None):
    groups=np.asarray(groups,int);mask=np.ones_like(groups,bool) if mask is None else np.asarray(mask,bool)
    labels=sorted(set(groups[mask].tolist()))
    result=np.zeros_like(groups)
    for j,old in enumerate(labels):result[(groups==old)&mask]=j
    return result


def merge_proposal(likelihood,candidate):
    x=np.asarray(candidate['parameters']);groups=np.asarray(candidate['groups'])
    scores=likelihood.regional_scores(x)
    information=scores.T@scores/len(scores)
    eigen,vectors=np.linalg.eigh(information)
    floor=max(1e-9,float(eigen.max())*1e-7)
    covariance=(vectors/np.maximum(eigen,floor))@vectors.T/len(scores)
    options=[]
    seen=set()
    for direction in range(2):
        for bin_id in range(groups.shape[1]-1):
            a,b=map(int,groups[direction,bin_id:bin_id+2])
            if a==b or (a,b) in seen:continue
            seen.add((a,b));variance=covariance[a,a]+covariance[b,b]-2*covariance[a,b]
            wald=float((x[a]-x[b])**2/max(variance,1e-15))
            options.append(dict(direction=direction,boundary=bin_id+1,left=a,right=b,wald=wald))
    if not options:return None
    chosen=min(options,key=lambda r:(r['wald'],r['direction'],r['boundary']))
    merged=groups.copy();merged[merged==chosen['right']]=chosen['left']
    return canonical(merged),dict(**chosen,information_eigenvalues=eigen.tolist())


def fit_path(shared,full_fit,save_candidate=None,maxiter=60):
    candidates=[dict(full_fit,label=f"resolution_{full_fit['complexity']}",family='resolution')]
    current=candidates[0]
    while current['complexity']>2:
        local=reconfigure(shared,current['groups'])
        proposal=merge_proposal(local,current)
        if proposal is None:break
        groups,diagnostic=proposal
        l=reconfigure(shared,groups)
        start=project_rates(current['eta'],np.diff(shared.spec['breaks']),groups)
        f=fit(l,[start],maxiter)
        f.update(label=f'resolution_{l.dimension}',family='resolution',merge=diagnostic)
        candidates.append(f);current=f
        if save_candidate is not None:save_candidate(f)
    return candidates
