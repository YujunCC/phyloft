"""Algebraically equivalent v25 CPU kernel; reference v24 remains frozen."""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln,logsumexp,roots_laguerre
from scipy.optimize import minimize
from .contraction import contract


@lru_cache(maxsize=16)
def legendre(order):
    x,w=np.polynomial.legendre.leggauss(order)
    return (x+1)/2,w/2


@lru_cache(maxsize=16)
def tail_rule(order):
    gx,gw=legendre(order);x=[];w=[]
    edges=[0.,.25,.5,.75,1.,1.5,2.,3.,4.,6.,9.,14.,22.]
    for a,b in zip(edges[:-1],edges[1:]):
        v=a+(b-a)*gx;x.extend(v);w.extend((b-a)*gw*np.exp(-v))
    rx,rw=roots_laguerre(order);x.extend(22+rx);w.extend(np.exp(-22)*rw)
    return np.array(x),np.array(w)


def generator(k,ra,rb,mab,mba):
    N=1<<k;Q=np.zeros((N,N))
    for v in range(N):
        b=v.bit_count();a=k-b
        for j in range(k):Q[v,v^(1<<j)]=mba if (v>>j)&1 else mab
        Q[v,v]=-Q[v].sum()-ra*a*(a-1)/2-rb*b*(b-1)/2
    return Q


def propagate(Q,dt):
    dt=np.asarray(dt)
    if not np.count_nonzero(Q-np.diag(np.diag(Q))):
        return np.eye(len(Q))*np.exp(dt[...,None,None]*np.diag(Q))
    return expm(dt[...,None,None]*Q)


def merger_maps(ra,rb):
    maps=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        c=next(j for j in range(3) if j not in (a,b));J=np.zeros((8,4))
        for state in range(8):
            p=(state>>a)&1;q=(state>>b)&1
            if p==q:J[state,p+2*((state>>c)&1)]=rb if p else ra
        maps.append(J)
    return np.array(maps)


@dataclass
class Episode:
    root:float
    split:float
    mu:float
    rate_a:float
    rate_b:float
    lo:float
    hi:float
    eta_ab:float
    eta_ba:float=0.

    def validate(self):
        if not (0<self.split<self.root and self.mu>0 and min(self.rate_a,self.rate_b)>0):
            raise ValueError('Positive scales and ordered species splits required')
        if not (self.split<=self.lo<=self.hi<=self.root and min(self.eta_ab,self.eta_ba)>=0):
            raise ValueError('Exchange must lie between the species splits')
        return self


def support(model,order=12,root_order=6):
    """Return (first pair, first time, root time, positive density weights).

    No normalization correction is applied: total mass is an independent
    quadrature diagnostic, rather than silently forcing integration to one.
    """
    m=model.validate();gx,gw=legendre(order);rx,rw=tail_rule(root_order)
    J=merger_maps(m.rate_a,m.rate_b);kill=np.array([m.rate_a,0.,0.,m.rate_b])
    q0=[generator(k,m.rate_a,m.rate_b,0.,0.) for k in [2,3]]
    duration=m.hi-m.lo
    epochs=[]
    if m.lo>m.split:epochs.append((m.split,m.lo,*q0))
    if duration>0:
        epochs.append((m.lo,m.hi,*[generator(k,m.rate_a,m.rate_b,m.eta_ab/duration,m.eta_ba/duration) for k in [2,3]]))
    if m.hi<m.root:epochs.append((m.hi,m.root,*q0))
    impulse=duration==0 and m.eta_ab+m.eta_ba>0
    P2=expm(generator(2,0.,0.,m.eta_ab,m.eta_ba)) if impulse else np.eye(4)
    P3=expm(generator(3,0.,0.,m.eta_ab,m.eta_ba)) if impulse else np.eye(8)
    v3=np.zeros(8);v3[4]=1.;parts=[];pulse_passed=False

    def finish(pair,first,second,weight):
        second,weight=np.broadcast_arrays(second,weight)
        first=np.broadcast_to(first,second.shape)
        parts.append((np.full(second.size,pair,int),first.ravel(),second.ravel(),weight.ravel()))

    for i,(start,end,Q2,Q3) in enumerate(epochs):
        if impulse and not pulse_passed and start>=m.lo:
            v3=v3@P3;pulse_passed=True
        dt=(end-start)*gx;t1=start+dt
        first_rows=np.einsum('i,nij->nj',v3,propagate(Q3,dt))
        rem=end-t1;d2=rem[:,None]*gx;ts=t1[:,None]+d2
        within=propagate(Q2,d2);remaining=propagate(Q2,rem)
        later_operators=[]
        for later,stop,R2,R3 in epochs[i+1:]:
            delta=(stop-later)*gx
            later_operators.append((later,stop,delta,propagate(R2,delta),propagate(R2,stop-later)))
        for pair in range(3):
            row=first_rows@J[pair]
            # Complete the second merger in the first-merger epoch.
            U=within
            mass=np.einsum('ni,nqij,j->nq',row,U,kill)
            w=(end-start)*gw[:,None]*rem[:,None]*gw[None,:]*mass
            finish(pair,t1[:,None],ts,w)
            row=np.einsum('ni,nij->nj',row,remaining)
            for later,stop,delta,U,full in later_operators:
                if impulse and later==m.lo and end<=m.lo:row=row@P2
                mass=np.einsum('ni,qij,j->nq',row,U,kill)
                w=(end-start)*gw[:,None]*(stop-later)*gw[None,:]*mass
                finish(pair,t1[:,None],later+delta[None,:],w)
                row=row@full
            # If an impulse is exactly at the species root, handle it too;
            # it preserves total mass, and root coalescence ignores locations.
            w=(end-start)*gw[:,None]*row.sum(axis=1)[:,None]*rw[None,:]
            finish(pair,t1[:,None],m.root+rx[None,:],w)
        v3=v3@propagate(Q3,end-start)
    for pair in range(3):
        first=m.root+rx/3
        finish(pair,first[:,None],first[:,None]+rx[None,:],v3.sum()/3*rw[:,None]*rw[None,:])
    arrays=tuple(np.concatenate([p[j] for p in parts]) for j in range(4))
    weights=arrays[-1]
    if weights.min()<-2e-13:raise ArithmeticError('Negative CTMC/quadrature weight')
    keep=weights>0
    return tuple(v[keep] for v in arrays)


def probabilities(pair,first,root,mu):
    qa=np.exp(-8/3*mu*first);qb=np.exp(-8/3*mu*root);qc=np.exp(-4/3*mu*(first+2*root))
    same=1/16+3/16*(qa+2*qb)+3/8*qc
    equal=np.broadcast_to((.25+.75*qb)[:,None],(len(first),3)).copy()
    equal[np.arange(len(first)),pair]=.25+.75*qa
    p=np.column_stack([same,equal-same[:,None],1-equal.sum(axis=1)+2*same])
    if p.min()<-2e-13:raise ArithmeticError('Negative sequence probability')
    return np.maximum(p,1e-300)


def counts_from_chars(chars):
    a=np.asarray(chars)
    if a.ndim!=3 or a.shape[1]!=3 or not np.isin(a,[0,1,2,3]).all():raise ValueError('Region x 3 x sites called DNA required')
    ab=a[:,0]==a[:,1];ac=a[:,0]==a[:,2];bc=a[:,1]==a[:,2]
    return np.array([(ab&ac).sum(1),(ab&~ac).sum(1),(ac&~ab).sum(1),(bc&~ab).sum(1),(~(ab|ac|bc)).sum(1)]).T


class EpisodeLikelihood:
    def __init__(self,counts,order=12,root_order=6):
        c=np.asarray(counts)
        if c.ndim!=2 or c.shape[1]!=5 or not np.isfinite(c).all() or np.any(c<0) or np.any(c!=np.floor(c)) or np.any(c.sum(1)<1):
            raise ValueError('Region x five nonnegative integer JC counts required')
        self.counts=c;self.order=order;self.root_order=root_order
        self.values,self.inverse,self.multiplicity=np.unique(c,axis=0,return_inverse=True,return_counts=True)
        self.constants=gammaln(self.values.sum(1)+1)-gammaln(self.values+1).sum(1)
        self.calls=0

    def evaluate(self,model,individual=False):
        pair,a,b,w=support(model,self.order,self.root_order)
        logp=np.log(probabilities(pair,a,b,model.mu));lw=np.log(w)
        scores,_,_=contract(self.values,self.multiplicity,logp,lw,self.constants,False)
        self.calls+=1
        return scores[self.inverse] if individual else float(scores@self.multiplicity/len(self.counts))

    def value_gradient(self,x,kind,direction=0,step=1e-5):
        """Differentiate the small demographic support, reuse DNA contraction.

        Central differences act only on CTMC/cubature geometry. Conditional
        sequence derivatives and posterior contraction are analytic. This
        avoids rebuilding every region-by-genealogy matrix per parameter.
        """
        x=np.asarray(x);m=decode(x,kind,direction)
        pair,a,b,w=support(m,self.order,self.root_order);D=len(x)
        da=np.empty((len(w),D));db=da.copy();dw=da.copy()
        for j in range(D):
            if j==2:
                da[:,j]=0.;db[:,j]=0.;dw[:,j]=0.;continue
            h=step*max(1.,abs(x[j]));xp=x.copy();xm=x.copy();xp[j]+=h;xm[j]-=h
            plus=support(decode(xp,kind,direction),self.order,self.root_order)
            minus=support(decode(xm,kind,direction),self.order,self.root_order)
            if not (np.array_equal(pair,plus[0]) and np.array_equal(pair,minus[0])):
                raise ArithmeticError('Support sparsity changed during numerical geometry differentiation')
            da[:,j]=(plus[1]-minus[1])/(2*h);db[:,j]=(plus[2]-minus[2])/(2*h)
            dw[:,j]=(plus[3]-minus[3])/(2*h)
        prob=probabilities(pair,a,b,m.mu);lw=np.log(w);lp=np.log(prob)
        logs,posterior,expected=contract(self.values,self.multiplicity,lp,lw,self.constants,True)
        total=logs@self.multiplicity
        # Partial derivatives with respect to first time, root time, log(mu).
        qa=np.exp(-8/3*m.mu*a);qb=np.exp(-8/3*m.mu*b);qc=np.exp(-4/3*m.mu*(a+2*b))
        ga=qa[:,None]*np.column_stack([np.full(len(a),-8/3*m.mu),np.zeros(len(a)),-8/3*m.mu*a])
        gb=qb[:,None]*np.column_stack([np.zeros(len(a)),np.full(len(a),-8/3*m.mu),-8/3*m.mu*b])
        gc=qc[:,None]*np.column_stack([np.full(len(a),-4/3*m.mu),np.full(len(a),-8/3*m.mu),-4/3*m.mu*(a+2*b)])
        gall=3/16*(ga+2*gb)+3/8*gc
        gequal=np.broadcast_to((.75*gb)[:,None,:],(len(a),3,3)).copy()
        gequal[np.arange(len(a)),pair]=.75*ga
        gp=np.concatenate([gall[:,None,:],gequal-gall[:,None,:],(-gequal.sum(1)+2*gall)[:,None,:]],axis=1)
        score=np.einsum('nk,nkj->nj',expected/prob,gp)
        gradient=posterior@(dw/w[:,None])+score[:,0]@da+score[:,1]@db
        gradient[2]+=score[:,2].sum()
        self.calls+=1
        return float(total/len(self.counts)),gradient/len(self.counts)


def decode(x,kind,direction=0):
    T=np.exp(x[0]);s=T*x[1];mu=np.exp(x[2]);ra,rb=np.exp(x[3:5]);width=T-s
    if kind=='null':lo=hi=s+.5*width;eta=0.
    elif kind=='pulse':lo=hi=s+x[5]*width;eta=np.exp(x[6])
    elif kind=='band':lo=s+x[5]*width;hi=s+x[6]*width;eta=np.exp(x[7])
    else:raise ValueError(kind)
    return Episode(T,s,mu,ra,rb,lo,hi,eta if direction==0 else 0.,eta if direction==1 else 0.)


BOUNDS_BASE=[(np.log(.03),np.log(6.)),(.02,.95),(np.log(.001),np.log(.08)),(np.log(.1),np.log(10.)),(np.log(.1),np.log(10.))]


def fit(likelihood,kind,direction=0,starts=None,maxiter=160,fixed_fraction=None):
    bounds=BOUNDS_BASE.copy()
    if kind=='pulse':bounds +=[(.005,.995),(np.log(.005),np.log(3.))]
    if kind=='band':bounds +=[(.002,.98),(.02,.998),(np.log(.005),np.log(3.))]
    if starts is None:
        base=[np.log(.7),.3,np.log(.012),0.,0.]
        starts=[base] if kind=='null' else [base+[c,np.log(.5)] for c in [.25,.7]] if kind=='pulse' else [base+[a,b,np.log(.5)] for a,b in [(.1,.9),(.35,.65)]]
    if fixed_fraction is not None:
        if kind!='band' or not .005<=fixed_fraction<=.99:raise ValueError('Fixed positive duration fraction requires band family')
        starts=[np.r_[v[:5],(1-fixed_fraction)*c,(1-fixed_fraction)*c+fixed_fraction,v[-1]] for v,c in zip(starts,[.25,.7]*len(starts))]
    trials=[]
    def objective(x):
        value,grad=likelihood.value_gradient(x,kind,direction)
        return -value,-grad
    constraints=[dict(type='ineq',fun=lambda x:x[6]-x[5]-.005)] if kind=='band' else ()
    if fixed_fraction is not None:constraints.append(dict(type='eq',fun=lambda x:x[6]-x[5]-fixed_fraction))
    for initial in starts:
        result=minimize(objective,np.array(initial),method='SLSQP',jac=True,bounds=bounds,constraints=constraints,
                        options=dict(maxiter=maxiter,ftol=1e-8))
        trials.append(dict(parameters=result.x.tolist(),loss=float(result.fun),success=bool(result.success),message=str(result.message),iterations=int(result.nit),evaluations=int(result.nfev)))
    best=min(trials,key=lambda r:r['loss'])
    return dict(kind=kind,direction=direction,fixed_fraction=fixed_fraction,**best,model=decode(best['parameters'],kind,direction).__dict__,trials=trials)
