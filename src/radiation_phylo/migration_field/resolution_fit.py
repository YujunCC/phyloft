"""Rate fitting and exact equality-constrained cache reuse."""
import copy
import time
import numpy as np
from scipy.optimize import minimize
from .deterministic_quartet import DeterministicLikelihood

def fit(likelihood,starts,maxiter=60):
    began=time.perf_counter();trials=[]
    for start in starts:
        def objective(x):
            value,g=likelihood.value_gradient(x)
            return -value,-g
        r=minimize(objective,np.asarray(start),jac=True,method='L-BFGS-B',
                   bounds=[(np.log(1e-4),np.log(20.))]*likelihood.dimension,
                   options=dict(maxiter=maxiter,ftol=1e-10,gtol=2e-5))
        trials.append(dict(parameters=r.x.tolist(),loss=float(r.fun),success=bool(r.success),
                           message=str(r.message),iterations=int(r.nit),evaluations=int(r.nfev)))
    best=min(trials,key=lambda r:r['loss'])
    result=dict(**best,eta=likelihood.eta(best['parameters']).tolist(),
                groups=likelihood.groups.tolist(),mask=likelihood.mask.tolist(),
                complexity=likelihood.dimension,trials=trials,seconds=time.perf_counter()-began)
    if isinstance(likelihood,DeterministicLikelihood):
        result['observation_cache']=dict(likelihood.cache_diagnostics,active_threshold=likelihood.cache_threshold)
    return result


def reconfigure(likelihood,groups,mask=None):
    """Reuse sequence contractions: only the demographic weights will change."""
    if not isinstance(likelihood,DeterministicLikelihood):
        raise TypeError('Only the fixed full-quartet cache can be shared')
    local=copy.copy(likelihood);local.groups=np.asarray(groups,int)
    local.dimension=int(local.groups.max())+1
    if mask is not None:local.mask=np.asarray(mask,bool)
    return local


def project_rates(eta,widths,groups):
    rates=np.maximum(np.asarray(eta)/widths,1e-4)
    groups=np.asarray(groups,int)
    # Average log rates only supplies a starting point; equality-constrained
    # models are subsequently refitted to the complete training likelihood.
    return np.array([np.log(rates[groups==j]).mean() for j in range(groups.max()+1)])
