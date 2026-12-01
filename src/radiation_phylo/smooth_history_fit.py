"""Joint geometry/clock optimization for conditioned coalescent quadrature."""
import numpy as np
from scipy.optimize import minimize
from .multiscale_contact import population_chart
from .unified_history import relative_pulse,pulse_interval


def joint_refine(engine,chart,pulse,initial,family,iterations=45):
    n=engine.materials;k=len(engine.classes)
    children={int(p):tuple(map(int,ch)) for ch,p in zip(chart.children,chart.parents)}
    age={i:0. for i in range(n)};age.update({int(p):float(t) for p,t in zip(chart.parents,chart.ages)})
    gaps=[max(age[p]-max(age[ch] for ch in children[p]),1e-5) for p in range(n,2*n-1)]
    x0=np.r_[np.log(gaps),np.log(initial['mu']),np.asarray(initial['sigma'])**2]
    if pulse is not None:
        lo,hi=pulse_interval(chart,pulse);x0=np.r_[x0,(pulse.time-lo)/(hi-lo)]
    active=np.array([sum(len(b.source_ids) for b in engine.batches if b.clock==c)>=8 for c in engine.classes])
    bounds=[(np.log(1e-5),np.log(12.))]*(n-1)+[(np.log(.00005),np.log(.3))]*k
    bounds += [(0.,1.96) if a else (0.,0.) for a in active]
    if pulse is not None:bounds += [(.001,.999)]
    best_c,best_p=chart,pulse
    best=engine.fit_point(chart,pulse,initial['mu'],initial['sigma'],family)
    original=best['score'];calls=0
    if iterations==0:return chart,pulse,dict(best,joint_optimization=dict(initial_score=original,calls=0,iterations=0,message='No geometry iterations requested',improvement=0.))
    def loss(x):
        nonlocal best_c,best_p,best,calls
        h={i:0. for i in range(n)}
        for j,p in enumerate(range(n,2*n-1)):h[p]=max(h[ch] for ch in children[p])+np.exp(x[j])
        c=population_chart(chart.tree,[h[p] for p in range(n,2*n-1)])
        p=relative_pulse(c,pulse,x[-1]) if pulse is not None else None
        if pulse is not None and p is None:return 1e9
        mu=np.exp(x[n-1:n-1+k]);sigma=np.sqrt(np.maximum(x[n-1+k:n-1+2*k],0.))
        f=engine.fit_point(c,p,mu,sigma,family);calls+=1
        if f['score']>best['score']:best_c,best_p,best=c,p,f
        return -f['score']/engine.regions
    opt=minimize(loss,x0,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=iterations,
        maxfun=max(100,12*iterations),ftol=1e-10,gtol=1e-5,maxls=20,eps=2e-5))
    return best_c,best_p,dict(best,joint_optimization=dict(initial_score=original,calls=calls,
        iterations=int(opt.nit),message=str(opt.message),improvement=best['score']-original))
