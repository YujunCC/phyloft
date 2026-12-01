"""Positive rate-grid proposals for whole-locus clock optimization.

Linear hat functions form a partition of unity on log rate (with clamped
tails). Their Gaussian expectations are analytic. A grid mixture therefore
remains a normalized DNA density and avoids repeated sparse Hermite rules
while exploring the mean and variance. Final scores can use a finer grid or
the original continuous integral independently.
"""
import numpy as np
from scipy.special import ndtr,logsumexp
from scipy.optimize import minimize,minimize_scalar
from .linked_sequence_batch import PopulationPulse,terminal_parent,profile_mixture,profile_polynomial


def normal_hat_weights(grid,mean,sd):
    x=np.asarray(grid,float)
    if x.ndim!=1 or len(x)<2 or not np.all(np.diff(x)>0) or sd<0:
        raise ValueError('Increasing log-rate grid and nonnegative deviation required')
    w=np.zeros(len(x))
    if sd==0:
        j=int(np.searchsorted(x,mean))
        if j==0:w[0]=1.
        elif j==len(x):w[-1]=1.
        else:
            f=(mean-x[j-1])/(x[j]-x[j-1]);w[j-1]=1-f;w[j]=f
        return w
    z=(x-mean)/sd;cdf=ndtr(z);pdf=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    mass=np.diff(cdf);first=mean*mass+sd*(pdf[:-1]-pdf[1:])
    width=np.diff(x)
    w[:-1]+=(x[1:]*mass-first)/width
    w[1:]+=(first-x[:-1]*mass)/width
    w[0]+=cdf[0];w[-1]+=1-cdf[-1]
    w=np.maximum(w,0.);return w/w.sum()


class ClockDictionary:
    def __init__(self,engine,chart,pulse=None,*,grid=None):
        self.grid=np.arange(-12.,1.0001,.125)if grid is None else np.asarray(grid,float)
        self.pulse=pulse
        values=[]
        for x in self.grid:
            rate=float(np.exp(x))
            if isinstance(pulse,PopulationPulse):
                coefficients,_=engine.source_polynomial(chart,rate,0.,pulse)
            elif pulse is None:
                coefficients=engine.tree_scores(chart,rate)[:,None]
            else:
                a=engine.tree_scores(chart,rate)
                b=engine.tree_scores(terminal_parent(chart,pulse.recipient,pulse.donor,pulse.time),rate)
                coefficients=np.column_stack([a,b])
            values.append(coefficients)
        self.log_coefficients=np.stack(values,axis=-1)

    def profile(self,mu,sigma):
        w=normal_hat_weights(self.grid,np.log(mu)-sigma*sigma/2,sigma)
        with np.errstate(divide='ignore'):lw=np.log(w)
        c=logsumexp(self.log_coefficients+lw,axis=-1)
        if self.pulse is None:return 0.,c[:,0]
        if isinstance(self.pulse,PopulationPulse):return profile_polynomial(c)
        return profile_mixture(c[:,0],c[:,1])

    def fit(self,initial_mu,initial_sigma=0.):
        best=None
        def loss(x):
            nonlocal best
            mu=float(np.exp(x[0]));sigma=float(np.sqrt(max(x[1],0.)))
            gamma,scores=self.profile(mu,sigma);score=float(scores.sum())
            if best is None or score>best['score']:
                best=dict(mu=mu,sigma=sigma,gamma=gamma,score=score,source_scores=scores)
            return -score
        bounds=[(np.log(.00005),np.log(.15)),(0.,1.4**2)]
        for sd in sorted(set([0.,float(initial_sigma),.4,.8,1.2])):
            minimize(loss,[np.log(initial_mu),sd*sd],bounds=bounds,method='L-BFGS-B',
                     options=dict(maxiter=70,ftol=1e-9))
        minimize_scalar(lambda x:loss([x,0.]),bounds=bounds[0],method='bounded',options=dict(xatol=1e-6))
        return dict(best,grid=self.grid)
