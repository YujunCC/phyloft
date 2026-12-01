"""Signed, regularized source contrasts for masked categorical prediction.

Nonnegative donor mixtures interpolate reference genomes. This model can
combine and subtract reference contrasts, with one common source kernel and
target-mask-specific ridge systems. Predictions are projected to the categorical
simplex and mixed with a training background. Every choice is material-crossfit.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .locus_units import observations
from .conservative_transport_stacking import conservative_update


def project_simplex(a):
    s=np.sort(a,axis=-1)[...,::-1];c=np.cumsum(s,axis=-1)-1
    k=np.arange(1,a.shape[-1]+1)
    rho=np.maximum(1,(s-c/k>0).sum(-1))
    theta=np.take_along_axis(c,(rho-1)[...,None],axis=-1)[...,0]/rho
    return np.maximum(a-theta[...,None],0.)


@dataclass
class SignedProfile:
    reference: np.ndarray
    sites: np.ndarray
    qx: np.ndarray
    allele_scale: np.ndarray
    kernel_scale: float
    pool: np.ndarray
    active_target: np.ndarray
    coefficients: np.ndarray
    regularization: float

    def kernel(self,query):
        a=observations(np.asarray(query)[:,self.sites]);a=(a-a.sum(-1,keepdims=True)*self.qx[None])*self.allele_scale[None]
        r=observations(self.reference[:,self.sites]);r=(r-r.sum(-1,keepdims=True)*self.qx[None])*self.allele_scale[None]
        return np.einsum('imb,jmb->ij',a,r,optimize=True)/self.kernel_scale

    def probabilities(self,query,amplitude):
        raw=self.pool[None]+np.einsum('ir,rmb->imb',self.kernel(query),self.coefficients,optimize=True)
        projected=project_simplex(raw)
        return amplitude*projected+(1-amplitude)*self.pool[None]

    def predict(self,query,target,amplitude=.9):
        p=self.probabilities(query,amplitude)
        t=observations(np.asarray(target)[:,self.active_target])
        return np.einsum('imb,imb->i',t,np.log(np.maximum(p,1e-300))-np.log(self.pool)[None],optimize=True)


def fit_signed_profile(x,y,*,reliable=None,regularization=1.,balanced=True):
    x,y=np.asarray(x),np.asarray(y)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2:raise ValueError('Paired matrices required')
    if regularization<=0:raise ValueError('Positive regularization required')
    count=observations(x).sum(0)
    mask=(count>0).sum(-1)>1
    if reliable is not None:mask&=np.asarray(reliable,bool)
    sites=np.flatnonzero(mask);ox=observations(x[:,sites]);count=count[sites]
    qx=count/np.maximum(1,count.sum(-1))[:,None]
    scale=1/np.sqrt(qx+1/len(x)) if balanced else np.ones_like(qx)
    ux=(ox-ox.sum(-1,keepdims=True)*qx[None])*scale[None]
    kernel=np.einsum('imb,jmb->ij',ux,ux,optimize=True)
    kscale=max(float(np.trace(kernel)/len(x)),1e-12);kernel/=kscale
    oy=observations(y);cy=oy.sum(0);active=np.flatnonzero((cy>0).sum(-1)>1)
    oy=oy[:,active];cy=cy[active]
    pool=(cy+.01)/(cy.sum(-1,keepdims=True)+.04)
    coefficients=np.zeros((len(x),len(active),4))
    called=oy.sum(-1)>0
    masks={}
    for j in range(len(active)):masks.setdefault(np.packbits(called[:,j]).tobytes(),[]).append(j)
    for cols in masks.values():
        idx=np.flatnonzero(called[:,cols[0]])
        kk=kernel[np.ix_(idx,idx)]+regularization*np.eye(len(idx))
        response=(oy[idx][:,cols]-pool[None,cols]).reshape(len(idx),-1)
        coef=np.linalg.solve(kk,response).reshape(len(idx),len(cols),4)
        coefficients[np.ix_(idx,cols,np.arange(4))]=coef
    return SignedProfile(x.copy(),sites,qx,scale,kscale,pool,active,coefficients,float(regularization))


@dataclass
class CrossfitSignedSource:
    models: list
    amplitudes: np.ndarray
    weights: np.ndarray
    inner_scores: np.ndarray
    optimization: dict
    candidates: list

    def predict(self,x,y):
        values=np.stack([m.predict(x,y,a) for m,a in zip(self.models,self.amplitudes)],axis=1)
        blind=np.stack([m.predict(np.full_like(x,4),y,a) for m,a in zip(self.models,self.amplitudes)],axis=1)
        def mix(v):return logsumexp(np.c_[np.zeros(len(x)),v]+np.log(np.maximum(self.weights,1e-300))[None],axis=1)
        g,b=mix(values),mix(blind)
        return dict(gain=g,blind_gain=b,transfer_gain=g-b,strategy_gains=values,strategy_blind_gains=blind)


def fit_crossfit_signed_source(x,y,*,reliability_factory=None,folds=3,seed=731044,
                               regularizations=(.1,1.,10.),amplitudes=(.5,.9,.99)):
    x,y=np.asarray(x),np.asarray(y)
    order=np.random.default_rng(seed).permutation(len(x))
    candidates=[dict(regularization=l,balanced=balanced,amplitude=a)
                for balanced in [False,True] for l in regularizations for a in amplitudes]
    inner=np.zeros((len(x),len(candidates)))
    for fold in range(folds):
        test=np.sort(order[fold::folds]);train=np.setdiff1d(np.arange(len(x)),test)
        reliable=None if reliability_factory is None else reliability_factory(train)
        k=0
        for balanced in [False,True]:
            for l in regularizations:
                model=fit_signed_profile(x[train],y[train],reliable=reliable,regularization=l,balanced=balanced)
                for a in amplitudes:
                    inner[test,k]=model.predict(x[test],y[test],a);k+=1
    weights,opt=conservative_update(np.zeros(len(x)),inner)
    reliable=None if reliability_factory is None else reliability_factory(np.arange(len(x)))
    models=[]
    for balanced in [False,True]:
        for l in regularizations:
            model=fit_signed_profile(x,y,reliable=reliable,regularization=l,balanced=balanced)
            models.extend([model]*len(amplitudes))
    return CrossfitSignedSource(models,np.asarray([c['amplitude'] for c in candidates]),weights,inner,opt,candidates)
