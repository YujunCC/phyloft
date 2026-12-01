"""Full quartet coalescent likelihood by deterministic positive cubature.

Enumerates 6 x 3 ranked merger histories and integrates all three merger
times. Migration paths are marginalized by 16/8/4-state CTMC semigroups.
No random genealogy bank or importance normalization is used.
"""
from functools import lru_cache
import time
import numpy as np
from scipy.special import roots_laguerre,gammaln
from .full_quartet import probabilities
from .field import generator,legendre,contract,tail_rule
from .semigroup import propagate
from .sensitivity import Jet,einsum,propagate_sensitivity
from .observation_cache import build_cache,storage,error_bounds,CacheAccuracyError


def validate_geometry(spec):
    keys=('root','split_a','split_b','mu','rate_a','rate_b','breaks')
    if any(key not in spec for key in keys):raise ValueError('Missing demographic geometry coordinates')
    scalars=np.array([spec[k] for k in keys[:-1]],float)
    breaks=np.asarray(spec['breaks'],float)
    if not np.isfinite(scalars).all() or np.any(scalars<=0):
        raise ValueError('Finite positive times, mutation and coalescence rates required')
    if (breaks.ndim!=1 or not 2<=len(breaks)<=4 or not np.isfinite(breaks).all() or
        np.any(np.diff(breaks)<=0) or breaks[0]<max(spec['split_a'],spec['split_b']) or
        breaks[-1]>spec['root'] or max(spec['split_a'],spec['split_b'])>=spec['root']):
        raise ValueError('One to three ordered contact bins must lie on both ancestral branches')
    return dict(spec,breaks=breaks.tolist())


@lru_cache(maxsize=256)
def merger(k,ra,rb):
    result=[];pairs=[]
    for a in range(k):
        for b in range(a+1,k):
            remaining=[i for i in range(k) if i not in (a,b)]
            J=np.zeros((1<<k,1<<(k-1)))
            for state in range(1<<k):
                p=(state>>a)&1
                if p!=((state>>b)&1):continue
                target=p
                for j,c in enumerate(remaining):target|=((state>>c)&1)<<(j+1)
                J[state,target]=rb if p else ra
            result.append(J);pairs.append((a,b))
    return pairs,np.array(result)


def topology(first_pair,second_pair):
    nodes=list(range(4));children=[]
    for parent,pair in ((4,first_pair),(5,second_pair)):
        a,b=pair;children.append([nodes[a],nodes[b]])
        nodes=[parent]+[v for j,v in enumerate(nodes) if j not in pair]
    children.append(nodes)
    return np.array(children,np.int8)


def epochs(spec,groups=None,forbid=None):
    start=min(spec["split_a"],spec["split_b"]);root=spec["root"]
    bounds=np.unique(np.r_[start,spec["split_a"],spec["split_b"],spec["breaks"],root])
    result=[]
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        ra=spec["rate_a"] if lo>=spec["split_a"] else 0.
        rb=spec["rate_b"] if lo>=spec["split_b"] else 0.
        ab=ba=0.;active=None
        for j,(a,b,e,f) in enumerate(zip(spec["breaks"][:-1],spec["breaks"][1:],spec["eta_ab"],spec["eta_ba"])):
            if a<=lo<b:ab=e/(b-a);ba=f/(b-a);active=j
        kernels={k:generator(k,ra,rb,ab,ba) for k in (2,3,4)}
        if forbid is not None and active is not None:
            for k,q in kernels.items():
                for state in range(1<<k):
                    for lineage in range(k):
                        direction=(state>>lineage)&1
                        if forbid[direction,active]:q[state,state^(1<<lineage)]=0.
            if groups is not None:raise ValueError('Path-restricted support is scored without rate sensitivities')
        if groups is not None:
            dimension=int(groups.max())+1
            for k,q in list(kernels.items()):
                dq=np.zeros((dimension,1<<k,1<<k))
                if active is not None:
                    dq[groups[0,active]]+=generator(k,0.,0.,ab,0.)
                    dq[groups[1,active]]+=generator(k,0.,0.,0.,ba)
                kernels[k]=(q,dq)
        result.append((float(lo),float(hi),float(ra),float(rb),kernels))
    return result


def support(spec,order=4,root_order=12,groups=None,forbid=None):
    """All ranked trees, ordered times, and unnormalized probability masses."""
    ep=epochs(spec,groups,forbid);T=spec["root"];gx,gw=legendre(order)
    def transition(q,dt):
        return propagate(q,dt) if groups is None else propagate_sensitivity(q[0],q[1],dt)
    if isinstance(root_order,(list,tuple)):
        r1,w1=roots_laguerre(root_order[0]);r2,w2=roots_laguerre(root_order[1])
        r3,w3=tail_rule(root_order[2])
    else:
        r1,w1=roots_laguerre(root_order);r2,w2=r1,w1;r3,w3=r1,w1
    pieces=[]
    def save(first_pair,second_pair,t1,t2,t3,w):
        weight=w.value if isinstance(w,Jet) else w
        t1,t2,t3,weight=np.broadcast_arrays(t1,t2,t3,weight)
        times=np.zeros((weight.size,7));times[:,4]=t1.ravel();times[:,5]=t2.ravel();times[:,6]=t3.ravel()
        children=np.broadcast_to(topology(first_pair,second_pair),(weight.size,3,2))
        derivative=w.gradient.reshape(len(w.gradient),-1) if isinstance(w,Jet) else None
        pieces.append((children,times,weight.ravel(),derivative))
    def third(first_pair,second_pair,t1,t2,row2,e2):
        # row2 includes the first/second event quadrature masses.
        t1=np.asarray(t1).ravel();t2=np.asarray(t2).ravel();row=row2.reshape(-1,4)
        for e in range(e2,len(ep)):
            lo,hi,ra,rb,q=ep[e]
            start=t2 if e==e2 else np.full_like(t2,lo)
            width=hi-start;delta=width[:,None]*gx
            prob=einsum("ni,nqij,j->nq",row,transition(q[2],delta),[ra,0.,0.,rb])
            w=prob*width[:,None]*gw
            save(first_pair,second_pair,t1[:,None],t2[:,None],start[:,None]+delta,w)
            row=einsum("ni,nij->nj",row,transition(q[2],width))
        save(first_pair,second_pair,t1[:,None],t2[:,None],T+r3[None,:],row.sum(1)[:,None]*w3)
    def second(first_pair,t1,row3,e1):
        row=row3.copy()
        for e in range(e1,len(ep)):
            lo,hi,ra,rb,q=ep[e]
            start=t1 if e==e1 else np.full_like(t1,lo)
            width=hi-start;delta=width[:,None]*gx
            propagated=einsum("ni,nqij->nqj",row,transition(q[3],delta))
            pairs,J=merger(3,ra,rb)
            for pair,j in zip(pairs,J):
                r=einsum('nqi,ij->nqj',propagated,j)*width[:,None,None]*gw[None,:,None]
                t2=start[:,None]+delta
                third(first_pair,pair,np.broadcast_to(t1[:,None],t2.shape),t2,r,e)
            row=einsum("ni,nij->nj",row,transition(q[3],width))
        # Three lineages above the root: pair choices have probability 1/3.
        for pair in merger(3,1.,1.)[0]:
            t2=T+r2[None,:]/3
            save(first_pair,pair,t1[:,None,None],t2[:,:,None],
                 t2[:,:,None]+r3[None,None,:],
                 row.sum(1)[:,None,None]/3*w2[None,:,None]*w3[None,None,:])
    v4=np.zeros(16);v4[12]=1.
    if groups is not None:v4=Jet(v4,np.zeros((int(groups.max())+1,16)))
    for e,(lo,hi,ra,rb,q) in enumerate(ep):
        t1=lo+(hi-lo)*gx
        rows=einsum("i,qij->qj",v4,transition(q[4],(hi-lo)*gx))
        for pair,J in zip(*merger(4,ra,rb)):
            row3=einsum('ni,ij->nj',rows,J)*(hi-lo)*gw[:,None]
            second(pair,t1,row3,e)
        v4=einsum('i,ij->j',v4,transition(q[4],hi-lo))
    # All four survive to root. Each ranked ordering has probability 1/18.
    t1=T+r1[:,None,None]/6
    t2=t1+r2[None,:,None]/3
    t3=t2+r3[None,None,:]
    w=v4.sum(0)/18*w1[:,None,None]*w2[None,:,None]*w3[None,None,:]
    for p1 in merger(4,1.,1.)[0]:
        for p2 in merger(3,1.,1.)[0]:save(p1,p2,t1,t2,t3,w)
    children=np.concatenate([p[0] for p in pieces]);times=np.concatenate([p[1] for p in pieces]);weights=np.concatenate([p[2] for p in pieces])
    if np.min(weights)<-1e-13:raise ArithmeticError("Negative coalescent probability mass")
    if groups is not None:
        return children,times,np.maximum(weights,0.),np.concatenate([p[3] for p in pieces],axis=1)
    return children,times,np.maximum(weights,0.)


class DeterministicLikelihood:
    def __init__(self,counts,spec,order=4,root_order=12,mask=None,groups=None,cache_observations=True,
                 cache_threshold=1e-20,cache_tolerance=1e-8):
        self.spec=validate_geometry(spec);self.order=order;self.root_order=root_order
        self.k=len(spec['breaks'])-1
        self.mask=np.ones((2,self.k),bool) if mask is None else np.asarray(mask,bool)
        self.groups=np.arange(2*self.k).reshape(2,self.k) if groups is None else np.asarray(groups,int)
        self.dimension=int(self.groups.max())+1
        c=np.asarray(counts)
        if (c.ndim!=2 or c.shape[1]!=15 or len(c)<1 or not np.isfinite(c).all() or
            np.any(c<0) or np.any(c!=np.floor(c)) or np.any(c.sum(1)<1)):
            raise ValueError('Whole-region x 15 nonnegative integer pattern counts required')
        if (self.groups.shape!=(2,self.k) or self.mask.shape!=(2,self.k) or np.any(self.groups<0) or
            not np.array_equal(np.unique(self.groups),np.arange(self.dimension))):
            raise ValueError('Mask and consecutive nonnegative rate groups must be 2 x bins')
        if order<1 or min(np.atleast_1d(root_order))<1:
            raise ValueError('Positive quadrature orders required')
        self.values,self.inverse,self.multiplicity=np.unique(c,axis=0,return_inverse=True,return_counts=True)
        self.constants=gammaln(self.values.sum(1)+1)-gammaln(self.values+1).sum(1)
        self.regions=len(c);self.calls=0
        self._logp=None;self._geometry=None
        self.cache_observations=cache_observations
        self._observations=None
        self.cache_threshold=float(cache_threshold);self.cache_tolerance=float(cache_tolerance)
        if not 0<=self.cache_threshold<1 or not np.isfinite(self.cache_tolerance) or self.cache_tolerance<=0:
            raise ValueError('Nonnegative cache threshold below one and positive tolerance required')
        self.cache_diagnostics=dict(threshold=self.cache_threshold,dense_fallbacks=0,
                                    max_log_error_bound=0.,max_mean_gradient_error_bound=0.)

    def _exact_cache(self):
        self.cache_threshold=0.;self._geometry=None;self._observations=None;self._logp=None
        self.cache_diagnostics=dict(self.cache_diagnostics,dense_fallbacks=self.cache_diagnostics['dense_fallbacks']+1)

    def eta(self,x):
        # Group coordinates are rates, so equal coordinates mean constant
        # migration across bins of different duration.
        x=np.asarray(x,float)
        if x.shape!=(self.dimension,) or not np.isfinite(x).all() or np.max(x)>700:
            raise ValueError('One finite log migration rate per group required')
        return np.exp(x[self.groups])*np.diff(self.spec["breaks"])*self.mask

    def _support(self,x,derivatives=False):
        spec=self.spec.copy();eta=self.eta(x)
        spec.update(eta_ab=eta[0].tolist(),eta_ba=eta[1].tolist())
        result=support(spec,self.order,self.root_order,self.groups if derivatives else None)
        children,times,w=result[:3]
        if self._geometry is None:
            self._logp=np.empty((len(w),15))
            for lo in range(0,len(w),4096):
                hi=min(lo+4096,len(w))
                self._logp[lo:hi]=np.log(probabilities(children[lo:hi],times[lo:hi],spec["mu"]))
            self._geometry=True
            # The cache must also support histories with a different active
            # mask, and rates that were initially too small to retain a node.
            reference=spec.copy();width=np.diff(spec['breaks'])
            reference.update(eta_ab=(.8*width).tolist(),eta_ba=(.8*width).tolist())
            self._keep=support(reference,self.order,self.root_order)[2]>0
            if self.cache_observations:
                # Counts/geometry are fixed while migration rates are fitted.
                # Reuse region x genealogy likelihoods, including every node.
                lp=self._logp[self._keep]
                self._observations,self._offset=build_cache(self.values,lp,self.cache_threshold)
                if isinstance(self._observations,np.ndarray):self.cache_threshold=0.
                self._offset+=self.constants
                self.cache_diagnostics=dict(self.cache_diagnostics,storage=storage(self._observations))
                self._logp=None
        return (w,result[3]) if derivatives else w

    def _cached(self,w,gradient=False):
        v=w[self._keep]
        probability=self._observations@v
        self._cached_probability=probability
        bounds,_=error_bounds(probability,float(w.sum()),self.cache_threshold)
        self.cache_diagnostics=dict(self.cache_diagnostics,
            max_log_error_bound=max(self.cache_diagnostics['max_log_error_bound'],float(bounds.max())))
        if bounds.max()>self.cache_tolerance:raise CacheAccuracyError('Observation log-likelihood error bound exceeds tolerance')
        logs=np.log(probability)+self._offset
        derivative=self._observations.T@(self.multiplicity/probability) if gradient else None
        return logs,derivative

    def evaluate(self,x,individual=False):
        w=self._support(x)
        if self.cache_observations:
            try:logs,_=self._cached(w)
            except CacheAccuracyError:
                if self.cache_threshold==0:raise
                self._exact_cache();return self.evaluate(x,individual)
            self.calls+=1
            return logs[self.inverse] if individual else float(logs@self.multiplicity/self.regions)
        logw=np.full(len(w),-np.inf);positive=w>0;logw[positive]=np.log(w[positive])
        logs,_,_=contract(self.values,self.multiplicity,self._logp,logw,self.constants,False)
        self.calls+=1
        return logs[self.inverse] if individual else float(logs@self.multiplicity/self.regions)

    def value_gradient(self,x):
        x=np.asarray(x);w,dw=self._support(x,True)
        if self.cache_observations:
            try:
                logs,derivative=self._cached(w,True)
                p=self._cached_probability
                positive=w[self._keep]>0
                # Every regional score is a positive mixture of node scores.
                # A node-wise bound avoids another region x node contraction
                # for each parameter while retaining the error guarantee.
                node_scores=np.divide(np.abs(dw[:,self._keep]),w[self._keep],
                                      out=np.zeros_like(dw[:,self._keep]),where=positive)
                upper=np.broadcast_to(node_scores.max(1),(len(p),len(x)))
                _,bounds=error_bounds(p,float(w.sum()),self.cache_threshold,dw[:,self._keep],upper)
                bound=np.max(bounds.T@self.multiplicity/self.regions)
                self.cache_diagnostics=dict(self.cache_diagnostics,
                    max_mean_gradient_error_bound=max(self.cache_diagnostics['max_mean_gradient_error_bound'],float(bound)))
                if bound>self.cache_tolerance:raise CacheAccuracyError('Observation gradient error bound exceeds tolerance')
            except CacheAccuracyError:
                if self.cache_threshold==0:raise
                self._exact_cache();return self.value_gradient(x)
            gradient=dw[:,self._keep]@derivative/self.regions
            self.calls+=1
            return float(logs@self.multiplicity/self.regions),np.array(gradient)
        logw=np.full(len(w),-np.inf);positive=w>0;logw[positive]=np.log(w[positive])
        logs,posterior,_=contract(self.values,self.multiplicity,self._logp,logw,self.constants,True)
        derivative=np.divide(dw,w,out=np.zeros_like(dw),where=positive)
        gradient=derivative@posterior/self.regions
        self.calls+=1
        return float(logs@self.multiplicity/self.regions),np.array(gradient)

    def diagnostics(self,x):
        w=self._support(x)
        return dict(mass=float(w.sum()),nodes=len(w),positive_nodes=int(np.sum(w>0)),
                    order=self.order,root_order=self.root_order,stochastic=False,
                    observation_cache=self.cache_diagnostics)

    def regional_scores(self,x):
        """One score vector per independent region, for resolution diagnostics."""
        if not self.cache_observations:
            raise ValueError('Regional scores need the fixed-geometry observation cache')
        w,dw=self._support(x,True)
        p=self._observations@w[self._keep]
        score=(self._observations@dw[:,self._keep].T)/p[:,None]
        try:
            lb,gb=error_bounds(p,float(w.sum()),self.cache_threshold,dw[:,self._keep],score)
            if max(lb.max(),gb.max())>self.cache_tolerance:raise CacheAccuracyError('Regional score error exceeds tolerance')
        except CacheAccuracyError:
            if self.cache_threshold==0:raise
            self._exact_cache();return self.regional_scores(x)
        return score[self.inverse]
