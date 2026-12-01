"""Whole-locus introgression with heterogeneous genomic permeability.

At one shared ancestral contact, the local inheritance fraction Q_l follows
a beta distribution. Surviving lineages route independently conditional on
Q_l. Its mean is gamma and its intralocus routing correlation is rho. Existing
coalescence before contact still occurs in the MSC; rho represents additional
variation of genomic permeability, not a replacement for neutral drift.
"""
import numpy as np
from scipy.special import betaln,gammaln,ndtr,logsumexp
from scipy.optimize import minimize,minimize_scalar
from .rate_dictionary import normal_hat_weights
from .shared_event_polynomial import bernstein
from .linked_sequence_batch import profile_polynomial,profile_mixture


def routing_weights(degree,gamma,rho=0.):
    if degree<1 or not 0<=gamma<=1 or not 0<=rho<=1:
        raise ValueError('Positive routing degree and mean/correlation in [0,1] required')
    if gamma==0:return np.r_[1.,np.zeros(degree)]
    if gamma==1:return np.r_[np.zeros(degree),1.]
    if rho==0:return bernstein(degree,[gamma])[0]
    if rho==1:return np.r_[1.-gamma,np.zeros(degree-1),gamma]
    # A difference of large betaln values loses precision as rho -> 0 and
    # can underflow every weight. Low-degree rising factorials avoid that
    # cancellation, also when gamma or 1-rho is extremely small.
    logk=np.log1p(-rho)-np.log(rho)
    loga=logk+np.log(gamma);logb=logk+np.log1p(-gamma)
    with np.errstate(divide='ignore'):logh=np.log(np.arange(degree,dtype=float))
    pa=np.logaddexp(loga,logh);pb=np.logaddexp(logb,logh);pk=np.logaddexp(logk,logh)
    j=np.arange(degree+1)
    lw=gammaln(degree+1)-gammaln(j+1)-gammaln(degree-j+1)
    for z in range(degree+1):lw[z]+=pa[:z].sum()+pb[:degree-z].sum()-pk.sum()
    lw-=logsumexp(lw)
    return np.exp(lw)


def quadratic_weights(gamma,rho):
    cross=gamma*(1.-gamma)
    w=np.array([(1.-gamma)**2+rho*cross,2*cross*(1.-rho),gamma**2+rho*cross])
    dg=np.array([-2*(1.-gamma)+rho*(1.-2*gamma),2*(1.-rho)*(1.-2*gamma),2*gamma+rho*(1.-2*gamma)])
    dr=np.array([cross,-2*cross,cross])
    return w,dg,dr


def profile_routing(log_coefficients,heterogeneous=False):
    """Profile ancestry at fixed clock; rho is conditionally a concave mixture."""
    c=np.asarray(log_coefficients,float);degree=c.shape[1]-1
    if degree==1:
        gamma,values=profile_mixture(c[:,0],c[:,1]);return gamma,0.,values
    if degree!=2:raise ValueError('This profiler supports one or two recipient lineages')
    if not heterogeneous:
        gamma,values=profile_polynomial(c);return gamma,0.,values
    from .inheritance_moments import profile_exchangeable
    result=profile_exchangeable(c)
    return result['mean'],result['correlation'],result['source_scores']


def clock_weights_gradient(grid,logmu,sigma):
    mean=logmu-sigma*sigma/2
    w=normal_hat_weights(grid,mean,sigma);width=np.diff(grid)
    dm=np.zeros(len(grid));ds=np.zeros(len(grid))
    if sigma==0:
        j=int(np.searchsorted(grid,mean))
        if 0<j<len(grid):dm[j-1]=-1/width[j-1];dm[j]=1/width[j-1]
        return w,dm,ds
    z=(grid-mean)/sigma;pdf=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    mass=np.diff(ndtr(z));first=pdf[:-1]-pdf[1:]
    dm[:-1]-=mass/width;dm[1:]+=mass/width
    ds[:-1]-=first/width;ds[1:]+=first/width
    ds-=sigma*dm
    return w,dm,ds


class CoupledRoutingClock:
    """Positive cached emissions; simultaneous analytic nuisance/route gradients.

    ``log_coefficients`` has dimensions independent source x routing basis x
    log-rate grid. A degree-two recipient is fitted here. Other degrees can
    still be scored with ``routing_weights``; degree one contains no rho signal.
    """
    def __init__(self,log_coefficients,grid):
        c=np.asarray(log_coefficients,float);self.grid=np.asarray(grid,float)
        if c.ndim!=3 or c.shape[1]not in (1,2,3)or c.shape[2]!=len(self.grid)or not np.isfinite(c).all():
            raise ValueError('Finite source x 3 x rate-grid log coefficients required')
        self.routing_degree=c.shape[1]-1
        if self.routing_degree==0:c=np.repeat(c,3,axis=1)
        if self.routing_degree==1:
            c=np.stack([c[:,0],np.logaddexp(c[:,0],c[:,1])-np.log(2),c[:,1]],axis=1)
        self.shift=c.max(axis=(1,2));self.coefficients=np.exp(c-self.shift[:,None,None])

    def evaluate(self,x):
        logmu,sigma,gamma,rho=np.asarray(x,float)
        w,dm,ds=clock_weights_gradient(self.grid,logmu,sigma)
        b,dg,dr=quadratic_weights(gamma,rho)
        c=self.coefficients
        emission=c@w
        density=np.maximum(emission@b,1e-300)
        derivatives=np.column_stack([(c@dm)@b,(c@ds)@b,emission@dg,emission@dr])
        return self.shift+np.log(density),derivatives/density[:,None]

    def fit(self,model='heterogeneous',initial_mu=.01,initial_sigma=.4,incumbent=None):
        if model not in ('tree','homogeneous','heterogeneous'):raise ValueError(model)
        identifiable=self.routing_degree>=2
        active=[0,1]+([]if model=='tree'else[2])+([3]if model=='heterogeneous'and identifiable else[])
        bounds=[(np.log(.00005),np.log(.15)),(0.,1.4),(0.,1.),(0.,1.)]
        best=None;fits=[]
        def loss(y):
            nonlocal best
            x=np.zeros(4);x[active]=y;scores,gradient=self.evaluate(x);total=float(scores.sum())
            if best is None or total>best['score']:
                best=dict(parameters=x,score=total,source_scores=scores)
            return -total,-gradient.sum(0)[active]
        if incumbent is not None:
            x=np.array([np.log(incumbent['mu']),incumbent['sigma'],incumbent['gamma'],incumbent.get('rho',0.)])
            loss(x[active])
            opt=minimize(loss,x[active],jac=True,bounds=[bounds[i]for i in active],method='L-BFGS-B',
                         options=dict(maxiter=160,ftol=1e-11,gtol=1e-6,maxls=30))
            fits.append(dict(success=bool(opt.success),score=float(-opt.fun)))
        for sd in sorted(set([0.,float(initial_sigma),.8])):
            for gamma in ([0.]if model=='tree'else[.2,.5,.8]):
                for rho in ([0.,.7]if model=='heterogeneous'else[0.]):
                    x=np.array([np.log(initial_mu),sd,gamma,rho])
                    opt=minimize(loss,x[active],jac=True,bounds=[bounds[i]for i in active],method='L-BFGS-B',
                                 options=dict(maxiter=160,ftol=1e-11,gtol=1e-6,maxls=30))
                    fits.append(dict(success=bool(opt.success),score=float(-opt.fun)))
        x=best.pop('parameters')
        return dict(best,mu=float(np.exp(x[0])),sigma=float(x[1]),gamma=float(x[2]),rho=float(x[3]),
                    model=model,starts=fits,rho_identifiable=identifiable)
