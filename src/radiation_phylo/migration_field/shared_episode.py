"""Couple reciprocal triplet views through one four-species exchange history.

Backbone ((0,1),(2,3)). The two ancestral populations share one contact
interval and intensity, but have distinct coalescence hazards. Four exact
regional triplet marginals form a composite likelihood. All observations
from one region stay together in prediction and resampling.
"""
import numpy as np
from scipy.optimize import minimize
from .episode import EpisodeLikelihood,BOUNDS_BASE,counts_from_chars


def reciprocal_counts(chars):
    a=np.asarray(chars)
    if a.ndim!=3 or a.shape[1]!=4:raise ValueError('Region x four taxa x sites DNA required')
    return (np.concatenate([counts_from_chars(a[:,[0,1,b]]) for b in [2,3]]),
            np.concatenate([counts_from_chars(a[:,[2,3,b]]) for b in [0,1]]))


def local_vector(x,kind,side):
    # Global: logT, splitA/T, splitB/T, logmu, lograteA, lograteB, time(s), eta.
    s=x[1+side]
    out=[x[0],s,x[3],x[4+side],x[5-side]]
    if kind=='pulse':out +=[(x[6]-s)/(1-s),x[7]]
    if kind=='band':out +=[(x[6]-s)/(1-s),(x[7]-s)/(1-s),x[8]]
    return np.array(out)


def describe(x,kind,direction):
    T=np.exp(x[0]);result=dict(root=T,split_a=T*x[1],split_b=T*x[2],mu=np.exp(x[3]),rate_a=np.exp(x[4]),rate_b=np.exp(x[5]))
    if kind=='null':result.update(lo=None,hi=None,eta=0.)
    elif kind=='pulse':result.update(lo=T*x[6],hi=T*x[6],eta=np.exp(x[7]))
    else:result.update(lo=T*x[6],hi=T*x[7],eta=np.exp(x[8]))
    result['backward_direction']='A_to_B' if direction==0 else 'B_to_A'
    return result


class SharedEpisodeLikelihood:
    def __init__(self,counts_a,counts_b,order=12,root_order=6):
        if len(counts_a)!=len(counts_b) or len(counts_a)%2:raise ValueError('Paired reciprocal views required')
        self.regions=len(counts_a)//2
        self.local=[EpisodeLikelihood(c,order,root_order) for c in [counts_a,counts_b]]
        self.calls=0

    def evaluate(self,x,kind,direction,individual=False):
        from .episode import decode
        scores=[]
        for side,l in enumerate(self.local):
            v=local_vector(x,kind,side);m=decode(v,kind,direction if side==0 else 1-direction)
            scores.append(l.evaluate(m,True).reshape(2,self.regions).mean(0))
        r=np.mean(scores,axis=0)
        return r if individual else float(r.mean())

    def value_gradient(self,x,kind,direction):
        x=np.asarray(x);values=[];gradient=np.zeros(len(x))
        for side,l in enumerate(self.local):
            v=local_vector(x,kind,side);value,g=l.value_gradient(v,kind,direction if side==0 else 1-direction)
            J=np.zeros((len(v),len(x)))
            J[0,0]=1.;J[1,1+side]=1.;J[2,3]=1.;J[3,4+side]=1.;J[4,5-side]=1.
            s=x[1+side]
            if kind!='null':
                J[5,6]=1/(1-s);J[5,1+side]=(x[6]-1)/(1-s)**2
                if kind=='pulse':J[6,7]=1.
                else:
                    J[6,7]=1/(1-s);J[6,1+side]=(x[7]-1)/(1-s)**2;J[7,8]=1.
            values.append(value);gradient+=g@J/2
        self.calls+=1
        return float(np.mean(values)),gradient


def fit_shared(likelihood,kind,direction=0,maxiter=120):
    bounds=[BOUNDS_BASE[0],(.02,.85),(.02,.85),*BOUNDS_BASE[2:]]
    base=[np.log(.7),.12,.2,np.log(.012),0.,0.]
    constraints=[]
    if kind=='null':starts=[base]
    else:
        # Absolute times normalized by T give linear ancestral constraints.
        constraints=[dict(type='ineq',fun=lambda x:x[6]-x[1]-.002),dict(type='ineq',fun=lambda x:x[6]-x[2]-.002)]
        if kind=='pulse':
            bounds +=[(.025,.995),(np.log(.005),np.log(3.))]
            starts=[base+[t,np.log(.5)] for t in [.35,.7]]
        else:
            bounds +=[(.025,.98),(.04,.998),(np.log(.005),np.log(3.))]
            constraints.append(dict(type='ineq',fun=lambda x:x[7]-x[6]-.005))
            starts=[base+[a,b,np.log(.5)] for a,b in [(.25,.9),(.4,.65)]]
    def objective(x):
        f,g=likelihood.value_gradient(x,kind,direction);return -f,-g
    trials=[]
    for x in starts:
        r=minimize(objective,np.array(x),jac=True,method='SLSQP',bounds=bounds,constraints=constraints,
                   options=dict(maxiter=maxiter,ftol=1e-8))
        trials.append(dict(parameters=r.x.tolist(),loss=float(r.fun),success=bool(r.success),message=str(r.message),iterations=int(r.nit),evaluations=int(r.nfev)))
    best=min(trials,key=lambda r:r['loss'])
    return dict(kind=kind,direction=direction,**best,model=describe(best['parameters'],kind,direction),trials=trials)
