"""Rao--Blackwellized complete-source MSC likelihood for small panels.

Enumerate ranked coalescent-pair choices and pulse routes. Sobol points only
integrate continuous waiting hazards and the single rate of a complete source.
Every discrete genealogy has support at every integration power. All weights
are positive, and linked markers share both their genealogy and rate draw.
"""
from collections import OrderedDict
import numpy as np
from numba import njit
from scipy.special import comb, logsumexp, ndtri, roots_hermitenorm
from scipy.stats import qmc
from .enumerated_coalescent import ranked_choices
from .joint_rate_likelihood import JointRateLikelihood, pruning_rate_vector
from .linked_sequence_batch import population_parent
from .global_event_smc import active_branches


@njit(cache=True)
def positive_log_integral(emission,weights):
    """Fused positive integration: one exponential per particle and source."""
    rows,particles=emission.shape;degree=weights.shape[1]
    out=np.empty((rows,degree));mass=weights.sum(axis=0)
    for r in range(rows):
        maximum=np.max(emission[r]);total=np.zeros(degree)
        for s in range(particles):
            value=np.exp(emission[r,s]-maximum)
            for j in range(degree):total[j]+=value*weights[s,j]
        for j in range(degree):
            if total[j]>1e-250:
                out[r,j]=maximum+np.log(total[j])-np.log(mass[j])
            else:
                # A routing basis can exclude all high-emission particles.
                m=-np.inf
                for s in range(particles):
                    if weights[s,j]>0:m=max(m,emission[r,s]+np.log(weights[s,j]))
                value=0.
                for s in range(particles):
                    if weights[s,j]>0:value+=np.exp(emission[r,s]+np.log(weights[s,j])-m)
                out[r,j]=m+np.log(value)-np.log(mass[j])
    return out


@njit(cache=True)
def _support(u, choices, ec, et, ep, source, dest, pulse_time, degree, scale):
    n = len(et)+1
    routes = 1 << degree
    size = len(u)*len(choices)*routes
    cc = np.zeros((size,n-1,2),np.int16)
    tt = np.zeros((size,2*n-1))
    rr = np.zeros((size,2),np.int16)
    ww = np.zeros(size)
    index = np.zeros(size,np.int32)
    cursor = 0
    for s in range(len(u)):
        for path in choices:
            for route in range(routes):
                pops=np.arange(n);live=np.arange(n);epoch=0;now=0.
                pulsed=source<0;weight=1./routes
                for rank in range(n-1):
                    k=n-rank
                    residual=-np.log(max(u[s,rank],1e-15))
                    while True:
                        while epoch<n-1 and et[epoch]<=now+1e-14:
                            a,b=ec[epoch]
                            for i in range(k):
                                if pops[i]==a or pops[i]==b:pops[i]=ep[epoch]
                            epoch+=1
                        if not pulsed and pulse_time<=now+1e-14:
                            routed=0
                            for i in range(k):
                                if pops[i]==source:
                                    move=(route>>routed)&1
                                    rr[cursor,0 if move else 1]+=1;routed+=1
                                    if move:pops[i]=dest
                            # Unused bits are duplicate routes after pre-pulse
                            # coalescence. Sum their mass, rather than emitting
                            # identical genealogies 2**(degree-routed) times.
                            if route>=(1<<routed):
                                weight=0.
                                break
                            weight*=2.**(degree-routed)
                            pulsed=True
                        boundary=et[epoch] if epoch<n-1 else np.inf
                        if not pulsed:boundary=min(boundary,pulse_time)
                        pairs=0
                        for i in range(k):
                            for j in range(i+1,k):
                                if pops[i]==pops[j]:pairs+=1
                        if pairs==0:now=boundary;continue
                        hazard=pairs*scale*(boundary-now)
                        if residual>=hazard:residual-=hazard;now=boundary;continue
                        now+=residual/(pairs*scale)
                        a,b=path[rank]
                        if pops[a]!=pops[b]:weight=0.
                        else:weight/=pairs
                        break
                    if weight==0:break
                    node=n+rank;cc[cursor,rank,0]=live[a];cc[cursor,rank,1]=live[b]
                    tt[cursor,node]=now;live[a]=node
                    for j in range(b,k-1):live[j]=live[j+1];pops[j]=pops[j+1]
                ww[cursor]=weight;index[cursor]=s;cursor+=1
    keep=ww>0
    return cc[keep],tt[keep],rr[keep],ww[keep]/len(u),index[keep]


class StratifiedRateLikelihood(JointRateLikelihood):
    """The same sequence model with summed, rather than sampled, choices.

    Power counts continuous quadrature points per ranked path. Its cost is
    deliberately different from the original forward-QMC power.
    """
    def __init__(self,*args,rate_mode='joint',**kwargs):
        super().__init__(*args,**kwargs)
        if rate_mode not in ('joint','hermite'):raise ValueError('Known rate quadrature required')
        self.rate_mode=rate_mode
        if not 2<=self.materials<=6 or self.power>12:
            raise ValueError('Stratified genealogy quadrature requires 2..6 units and power <=12')
        self.stratified_cache=OrderedDict()

    def support(self,chart,pulse=None):
        # Charts store events in chronological order. Cache by node identity,
        # so swapping the ages of two sister clades is a different history.
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),None if pulse is None else
             (pulse.recipient_mask,pulse.donor_mask,float(pulse.time)))
        if key not in self.stratified_cache:
            source=dest=-1;time=np.inf;degree=0
            if pulse is not None:
                lookup={int(m):i for i,m in enumerate(chart.masks)}
                source,dest=lookup[pulse.recipient_mask],lookup[pulse.donor_mask]
                active=active_branches(chart,pulse.time)
                if source==dest or source not in active or dest not in active:
                    raise ValueError('Contemporaneous distinct pulse branches required')
                if pulse.time<=0 or np.any(np.isclose(chart.ages,pulse.time,atol=1e-12,rtol=0)):
                    raise ValueError('Interior positive pulse time required')
                time=pulse.time;degree=int(pulse.recipient_mask).bit_count()
            u=qmc.Sobol(self.materials,scramble=True,seed=self.seed).random_base2(self.power)
            paths=ranked_choices(self.materials)
            if len(u)*len(paths)*(1<<degree)>6_000_000:
                raise ValueError('Requested discrete-path quadrature exceeds six million work particles; reduce power for this panel')
            cc,tt,rr,w,ix=_support(u,paths,chart.children,chart.ages,
                                   chart.parents,source,dest,time,degree,self.scale)
            z=ndtri(u[ix,-1].clip(1e-15,1-1e-15))
            if self.rate_mode=='hermite':
                rz,rw=roots_hermitenorm(self.rate_order);rw=rw/np.sqrt(2*np.pi)
                cc=np.tile(cc,(len(rz),1,1));tt=np.tile(tt,(len(rz),1))
                rr=np.tile(rr,(len(rz),1));z=np.repeat(rz,len(w));w=np.concatenate([w*v for v in rw])
            self.stratified_cache[key]=(cc,tt,rr,z,w)
            if len(self.stratified_cache)>8:self.stratified_cache.popitem(last=False)
        self.stratified_cache.move_to_end(key)
        return self.stratified_cache[key]

    def _joint_support(self,chart,pulse=None):
        return self.support(chart,pulse)[:4]

    def emissions(self,chart,mu,sigma,pulse=None):
        if not np.isfinite(mu) or mu<=0 or not np.isfinite(sigma) or sigma<0:
            raise ValueError('Positive rate and nonnegative finite log-rate deviation required')
        cc,tt,rr,z,w=self.support(chart,pulse)
        rates=mu*np.exp(sigma*z-sigma*sigma/2)
        emitted=np.zeros((self.regions,len(cc)))
        for marker,(relative,(patterns,counts)) in enumerate(zip(self.relative_rates,self.compressed)):
            pi=np.full(4,.25) if self.frequencies is None else self.frequencies[marker]
            emitted+=counts@np.log(pruning_rate_vector(cc,tt,patterns,rates*relative,pi)).T
        return emitted,rr,w

    def tree_scores(self,chart,mu,sigma=0.):
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),float(mu),float(sigma))
        if self.cache_scores and key in self.score_cache:
            self.cache_hits+=1;self.score_cache.move_to_end(key);return self.score_cache[key].copy()
        em,_,w=self.emissions(chart,mu,sigma)
        self.calls+=1
        result=positive_log_integral(em,w[:,None])[:,0]
        if self.cache_scores:
            self.score_cache[key]=result.copy()
            if len(self.score_cache)>256:self.score_cache.popitem(last=False)
        return result

    def source_polynomial(self,chart,mu,sigma,pulse):
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),pulse.recipient_mask,pulse.donor_mask,
             float(pulse.time),float(mu),float(sigma))
        if self.cache_scores and key in self.polynomial_cache:
            self.cache_hits+=1;self.polynomial_cache.move_to_end(key)
            co,audit=self.polynomial_cache[key];return co.copy(),audit
        degree=int(pulse.recipient_mask).bit_count()
        first=self.tree_scores(chart,mu,sigma)
        parent=population_parent(chart,pulse.recipient_mask,pulse.donor_mask,pulse.time)
        last=self.tree_scores(parent,mu,sigma)
        if degree==1:
            result=np.column_stack([first,last]);audit=dict(discrete_choices_summed=True,degree=1)
            if self.cache_scores:
                self.polynomial_cache[key]=(result.copy(),audit)
                if len(self.polynomial_cache)>128:self.polynomial_cache.popitem(last=False)
            return result,audit
        em,routed,w=self.emissions(chart,mu,sigma,pulse)
        moved,stayed=routed.T;k=moved+stayed
        coefficients=[first];masses=[];internal=[]
        for j in range(degree+1):
            weight=w*np.exp2(k.astype(float))*comb(degree-k,j-moved)/comb(degree,j)
            mass=float(weight.sum());masses.append(mass)
            if 0<j<degree:
                internal.append(weight)
        values=positive_log_integral(em,np.column_stack(internal))
        coefficients.extend(values[:,j] for j in range(values.shape[1]))
        coefficients.append(last);self.calls+=1
        result=np.column_stack(coefficients)
        audit=dict(raw_basis_mass=masses,discrete_choices_summed=True,
                   maximum_mass_error=float(np.max(np.abs(np.asarray(masses)-1))),points=2**self.power)
        if self.cache_scores:
            self.polynomial_cache[key]=(result.copy(),audit)
            if len(self.polynomial_cache)>128:self.polynomial_cache.popitem(last=False)
        return result,audit
