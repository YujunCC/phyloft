"""Memory-bounded joint scoring of many histories on one cubature geometry."""
import numpy as np
from scipy.special import gammaln
from .deterministic_quartet import support,validate_geometry
from .full_quartet import probabilities


def score_many(counts,spec,candidates,order=4,root_order=(8,12,3),batch_nodes=4096):
    spec=validate_geometry(spec)
    if not candidates or len({c['label'] for c in candidates})!=len(candidates):
        raise ValueError('Nonempty candidates with unique labels required')
    counts=np.asarray(counts)
    children=times=weights=None;diagnostics={}
    for j,c in enumerate(candidates):
        eta=np.exp(np.asarray(c['parameters'])[np.asarray(c['groups'])])*np.diff(spec['breaks'])*np.asarray(c['mask'])
        model=spec.copy();model.update(eta_ab=eta[0].tolist(),eta_ba=eta[1].tolist())
        forbid=np.asarray(c['forbid'],bool) if 'forbid' in c else None
        if forbid is not None and forbid.shape!=eta.shape:raise ValueError('Path restrictions must be 2 x bins')
        ch,t,w=support(model,order,root_order,forbid=forbid)
        if weights is None:
            children,times=ch,t
            weights=np.empty((len(w),len(candidates)))
        weights[:,j]=w
        diagnostics[c['label']]=dict(mass=float(w.sum()),nodes=len(w))
    keep=np.any(weights>0,axis=1)
    children,times,weights=children[keep],times[keep],weights[keep]
    result=np.full((len(counts),len(candidates)),-np.inf)
    for lo in range(0,len(weights),batch_nodes):
        hi=min(lo+batch_nodes,len(weights))
        lp=np.log(probabilities(children[lo:hi],times[lo:hi],spec['mu']))
        values=counts@lp.T;shift=values.max(1)
        mixture=np.exp(values-shift[:,None])@weights[lo:hi]
        with np.errstate(divide='ignore'):
            result=np.logaddexp(result,np.log(mixture)+shift[:,None])
    constant=gammaln(counts.sum(1)+1)-gammaln(counts+1).sum(1)
    result+=constant[:,None]
    if not np.isfinite(result).all():raise ArithmeticError('No positive quadrature support for a region')
    return {c['label']:result[:,j].tolist() for j,c in enumerate(candidates)},diagnostics
