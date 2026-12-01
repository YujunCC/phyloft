"""Hierarchical predictive update with a baseline mass prior and duplicate removal."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def conservative_update(base_log_density, new_log_densities):
    """Convex density-mixture fit; one prior belongs to the existing full model.

    The baseline is kept as one predictor. New components do not refit its
    internal weights. A log baseline-mass prior of log(1+K) pseudo observations
    regularizes the total update, rather than each candidate separately.
    Exact duplicate inner predictions receive one family mass.
    """
    base=np.asarray(base_log_density,float)
    new=np.asarray(new_log_densities,float)
    if new.ndim!=2 or len(new)!=len(base) or not np.isfinite(new).all() or not np.isfinite(base).all():
        raise ValueError('Finite paired OOF log densities are required')
    groups=[]
    for j in range(new.shape[1]):
        for group in groups:
            if np.allclose(new[:,j],new[:,group[0]],atol=1e-10,rtol=0.):
                group.append(j);break
        else:groups.append([j])
    if not groups:return np.ones(1),{'success':True,'groups':[],'prior_pseudocount':0.}
    values=np.c_[np.zeros(len(base)),np.stack([logsumexp(new[:,g],axis=1)-np.log(len(g))-base for g in groups],axis=1)]
    prior=np.log1p(len(groups))
    def objective(weights):
        density=logsumexp(values+np.log(np.maximum(weights,1e-300))[None],axis=1)
        ratio=np.exp(np.minimum(values-density[:,None],700))
        gradient=-ratio.sum(0);gradient[0]-=prior/max(weights[0],1e-300)
        # Scaling changes no optimum and prevents near-boundary gradients from
        # overwhelming SLSQP's equality-constraint line search.
        return float(-density.sum()-prior*np.log(max(weights[0],1e-300)))/len(base),gradient/len(base)
    baseline=np.r_[1.,np.zeros(len(groups))]
    def gap(weights):
        _,gradient=objective(weights)
        return max(0.,float(gradient@weights-gradient.min()))
    # At this vertex the directional derivatives certify the global optimum.
    # Return exact zero extra mass: epsilon weights can change predictions of
    # heldout rows with extreme target likelihood ratios.
    if gap(baseline)<=1e-9:
        w=baseline;iterations=0;success=True;message='baseline vertex certified'
    else:
        start=np.full(len(groups)+1,1./(len(groups)+1))
        fitted=minimize(objective,start,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(start),
            constraints=[{'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones_like(w)}],
            options={'ftol':1e-12,'maxiter':600})
        candidate=np.maximum(fitted.x,1e-100);candidate/=candidate.sum()
        w=candidate if objective(candidate)[0]<objective(start)[0] else start
        # EM is a monotone maximizer of this same concave mixture objective.
        # Its baseline pseudo-count implements exactly the existing prior.
        for iterations in range(20001):
            if gap(w)<=1e-7:break
            logw=np.log(np.maximum(w,1e-300))
            density=logsumexp(values+logw[None],axis=1)
            responsibility=np.exp(values+logw[None]-density[:,None])
            counts=responsibility.sum(0);counts[0]+=prior
            w=np.maximum(counts,1e-100);w/=w.sum()
        success=gap(w)<=1e-6
        message='convex optimum certified' if success else 'exact baseline fallback; optimum certificate not reached'
        if not success or objective(w)[0]>objective(baseline)[0]+1e-12:w=baseline
    weights=np.zeros(new.shape[1]+1);weights[0]=w[0]
    for mass,group in zip(w[1:],groups):weights[np.asarray(group)+1]=mass/len(group)
    return weights,{'success':bool(success),'message':message,'solver':'scaled SLSQP + monotone EM; simplex gap certificate',
        'iterations':iterations,'optimality_gap_per_material':gap(w),
        'groups':groups,'prior_pseudocount':float(prior),'baseline_mass':float(w[0]),
        'objective':objective(w)[0]*len(base)}


def updated_strategy_weights(old_inner, old_weights, new_inner):
    base=logsumexp(np.c_[np.zeros(len(old_inner)),old_inner]
        +np.log(np.maximum(old_weights,1e-300))[None],axis=1)
    update,info=conservative_update(base,new_inner)
    return np.r_[update[0]*np.asarray(old_weights),update[1:]],info
