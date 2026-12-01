"""Smooth positive quadrature conditional on complete coalescent event paths.

Both pair choices and the population interval of each coalescence are summed.
Continuous points sample a truncated exponential within the chosen interval,
so parameter perturbations do not move particles across discrete boundaries.
"""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import ndtri,comb,logsumexp
from scipy.stats import qmc
from .stratified_rate_likelihood import StratifiedRateLikelihood
from .joint_rate_likelihood import pruning_rate_vector
from .linked_sequence_batch import population_parent
from .global_event_smc import active_branches


@lru_cache(maxsize=1024)
def programs(n,events,source=-1,dest=-1):
    """Enumerate parameter-free paths for one fixed order of species events.

    Each instruction is (coalescence?, next boundary index, available pairs).
    Boundary instructions include survival, even when their pair count is zero.
    Actual pulse routes carry uniform 2**(-active recipient lineages) mass.
    """
    paths=[]
    def visit(live,pops,epoch,steps,children,route,rweight):
        rank=len(children);k=len(live)
        if k==1:
            paths.append((steps,children,route,rweight));return
        pairs=[(i,j) for i in range(k) for j in range(i+1,k) if pops[i]==pops[j]]
        for i,j in pairs:
            visit(live[:i]+(n+rank,)+live[i+1:j]+live[j+1:],pops[:j]+pops[j+1:],epoch,
                  steps+((1,epoch,len(pairs)),),children+((live[i],live[j]),),route,rweight)
        if epoch>=len(events):return
        kind,a,b,parent=events[epoch]
        step=steps+((0,epoch,len(pairs)),)
        if kind==0:
            mapped=tuple(parent if p in (a,b) else p for p in pops)
            visit(live,mapped,epoch+1,step,children,route,rweight)
        else:
            recipients=[i for i,p in enumerate(pops) if p==source];count=len(recipients)
            for bits in range(1<<count):
                mapped=list(pops);moved=0
                for j,i in enumerate(recipients):
                    if bits&(1<<j):mapped[i]=dest;moved+=1
                visit(live,tuple(mapped),epoch+1,step,children,(moved,count-moved),rweight/(1<<count))
    visit(tuple(range(n)),tuple(range(n)),0,(),(),(0,0),1.)
    size=len(paths);length=max(len(p[0]) for p in paths)
    operations=np.full((size,length,3),-1,np.int16);cc=np.empty((size,n-1,2),np.int16)
    rr=np.empty((size,2),np.int16);weights=np.empty(size);lengths=np.empty(size,np.int16)
    for i,(steps,ch,r,w) in enumerate(paths):
        operations[i,:len(steps)]=steps;lengths[i]=len(steps);cc[i]=ch;rr[i]=r;weights[i]=w
    return operations,lengths,cc,rr,weights


@njit(cache=True)
def integrate_paths(u,boundaries,operations,lengths,children,routes,route_weights,scale):
    points=len(u);paths=len(children);n=children.shape[1]+1;size=points*paths
    cc=np.empty((size,n-1,2),np.int16);tt=np.zeros((size,2*n-1))
    rr=np.empty((size,2),np.int16);ww=np.empty(size);zz=np.empty(size)
    for s in range(points):
        for p in range(paths):
            index=s*paths+p;now=0.;weight=route_weights[p]/points;rank=0
            cc[index]=children[p];rr[index]=routes[p];zz[index]=u[s,-1]
            for j in range(lengths[p]):
                coal,boundary,pairs=operations[p,j];rate=pairs*scale
                end=boundaries[boundary] if boundary<len(boundaries) else np.inf
                if coal==0:
                    if pairs:weight*=np.exp(-rate*max(end-now,0.))
                    now=end
                else:
                    mass=1. if np.isinf(end) else -np.expm1(-rate*max(end-now,0.))
                    weight*=mass/pairs
                    now+=-np.log1p(-u[s,rank]*mass)/rate
                    tt[index,n+rank]=now;rank+=1
            ww[index]=weight
    return cc,tt,rr,zz,ww


class ConditionedRateLikelihood(StratifiedRateLikelihood):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.block_size=16384
        if self.frequencies is None:
            # JC69 is invariant under a global permutation of A/C/G/T. Counts
            # of such patterns can be combined without changing any likelihood.
            compressed=[]
            for patterns,counts in self.compressed:
                canonical=patterns.copy()
                for i,p in enumerate(patterns):
                    labels={}
                    for j,base in enumerate(p):
                        if base==4:continue
                        if int(base) not in labels:labels[int(base)]=len(labels)
                        canonical[i,j]=labels[int(base)]
                representatives,inverse=np.unique(canonical,axis=0,return_inverse=True)
                combined=np.zeros((len(counts),len(representatives)),counts.dtype)
                for j,k in enumerate(inverse):combined[:,k]+=counts[:,j]
                compressed.append((representatives,combined))
            self.compressed=compressed

    def support(self,chart,pulse=None):
        if len(chart.ages)+1!=self.materials:raise ValueError('One terminal lineage per observed population required')
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),None if pulse is None else
             (pulse.recipient_mask,pulse.donor_mask,float(pulse.time)))
        if key not in self.stratified_cache:
            events=[(float(t),(0,int(a),int(b),int(p))) for (a,b),p,t in zip(chart.children,chart.parents,chart.ages)]
            source=dest=-1
            if pulse is not None:
                lookup={int(m):i for i,m in enumerate(chart.masks)}
                if pulse.recipient_mask not in lookup or pulse.donor_mask not in lookup:
                    raise ValueError('Pulse endpoints must be population branches')
                source,dest=lookup[pulse.recipient_mask],lookup[pulse.donor_mask]
                active=active_branches(chart,pulse.time)
                if source==dest or source not in active or dest not in active or pulse.time<=0 or np.any(np.isclose(chart.ages,pulse.time,atol=1e-12,rtol=0)):
                    raise ValueError('Contemporaneous distinct pulse branches and an interior time required')
                events.append((float(pulse.time),(1,0,0,0)))
            events.sort();boundaries=np.array([t for t,e in events]);topology=tuple(e for t,e in events)
            ops,lengths,cc,rr,w=programs(self.materials,topology,source,dest)
            if 2**self.power*len(cc)>3_000_000:
                raise ValueError('Conditioned path quadrature exceeds three million particles; reduce power')
            u=qmc.Sobol(self.materials,scramble=True,seed=self.seed).random_base2(self.power)
            children,times,routes,z,weights=integrate_paths(u,boundaries,ops,lengths,cc,rr,w,self.scale)
            z=ndtri(z.clip(1e-15,1-1e-15))
            self.stratified_cache[key]=(children,times,routes,z,weights)
            if len(self.stratified_cache)>2:self.stratified_cache.popitem(last=False)
        self.stratified_cache.move_to_end(key)
        return self.stratified_cache[key]

    def _blocks(self,chart,mu,sigma,pulse=None,basis=None):
        if not np.isfinite(mu) or mu<=0 or not np.isfinite(sigma) or sigma<0:
            raise ValueError('Positive rate and nonnegative finite log-rate deviation required')
        cc,tt,rr,z,w=self.support(chart,pulse)
        degree=0 if pulse is None else pulse.recipient_mask.bit_count()
        for start in range(0,len(w),self.block_size):
            ix=slice(start,start+self.block_size);rates=mu*np.exp(sigma*z[ix]-sigma*sigma/2)
            emitted=np.zeros((self.regions,len(rates)))
            for marker,(relative,(patterns,counts)) in enumerate(zip(self.relative_rates,self.compressed)):
                pi=np.full(4,.25) if self.frequencies is None else self.frequencies[marker]
                emitted+=counts@np.log(pruning_rate_vector(cc[ix],tt[ix],patterns,rates*relative,pi)).T
            weights=w[ix].copy()
            if basis is not None:
                moved,stayed=rr[ix].T;k=moved+stayed
                weights*=np.exp2(k.astype(float))*comb(degree-k,basis-moved)/comb(degree,basis)
            yield emitted,weights,cc[ix],tt[ix]

    def integral(self,chart,mu,sigma,pulse=None,basis=None,expectations=False):
        norm=np.full(self.regions,-np.inf);mass=0.
        if expectations:
            from .unified_history import genealogy_relations
            second=np.full(self.regions,-np.inf);moments=np.zeros((self.regions,self.materials**2));prior=np.zeros(self.materials**2)
        for em,w,cc,tt in self._blocks(chart,mu,sigma,pulse,basis):
            if w.sum()==0:continue
            with np.errstate(divide='ignore'):joint=em+np.log(w)
            block=logsumexp(joint,axis=1);updated=np.logaddexp(norm,block)
            if expectations:
                rel=genealogy_relations(cc,tt).reshape(len(w),-1)
                post=np.exp(joint-block[:,None])@rel
                moments=moments*np.exp(norm-updated)[:,None]+post*np.exp(block-updated)[:,None]
                prior+=w@rel;second=np.logaddexp(second,logsumexp(2*joint,axis=1))
            norm=updated;mass+=w.sum()
        scores=norm-np.log(mass)
        if expectations:return scores,moments,prior/mass,np.exp(2*norm-second)
        return scores

    def tree_scores(self,chart,mu,sigma=0.):
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),float(mu),float(sigma))
        if self.cache_scores and key in self.score_cache:
            self.cache_hits+=1;return self.score_cache[key].copy()
        value=self.integral(chart,mu,sigma);self.calls+=1
        if self.cache_scores:
            self.score_cache[key]=value.copy()
            if len(self.score_cache)>256:self.score_cache.popitem(last=False)
        return value

    def source_polynomial(self,chart,mu,sigma,pulse):
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),pulse.recipient_mask,pulse.donor_mask,
             float(pulse.time),float(mu),float(sigma))
        if self.cache_scores and key in self.polynomial_cache:
            self.cache_hits+=1;co,audit=self.polynomial_cache[key];return co.copy(),audit
        degree=pulse.recipient_mask.bit_count()
        parent=population_parent(chart,pulse.recipient_mask,pulse.donor_mask,pulse.time)
        columns=[self.tree_scores(chart,mu,sigma)]
        if degree>1:
            norms=np.full((self.regions,degree-1),-np.inf);masses=np.zeros(degree-1)
            routes=self.support(chart,pulse)[2];offset=0
            for em,w,cc,tt in self._blocks(chart,mu,sigma,pulse):
                moved,stayed=routes[offset:offset+len(w)].T;k=moved+stayed;offset+=len(w)
                for j in range(1,degree):
                    weight=w*np.exp2(k.astype(float))*comb(degree-k,j-moved)/comb(degree,j)
                    if weight.sum()==0:continue
                    with np.errstate(divide='ignore'):block=logsumexp(em+np.log(weight),axis=1)
                    norms[:,j-1]=np.logaddexp(norms[:,j-1],block);masses[j-1]+=weight.sum()
            columns.extend((norms-np.log(masses)).T)
        columns.append(self.tree_scores(parent,mu,sigma))
        co=np.column_stack(columns);audit=dict(discrete_choices_summed=True,intervals_summed=True,degree=degree)
        if self.cache_scores:
            self.polynomial_cache[key]=(co.copy(),audit)
            if len(self.polynomial_cache)>128:self.polynomial_cache.popitem(last=False)
        self.calls+=1
        return co,audit

    def basis_posterior(self,chart,mu,sigma,pulse=None,basis=0):
        degree=0 if pulse is None else pulse.recipient_mask.bit_count()
        if basis in (0,degree):
            parent=chart if basis==0 else population_parent(chart,pulse.recipient_mask,pulse.donor_mask,pulse.time)
            return self.integral(parent,mu,sigma,expectations=True)
        return self.integral(chart,mu,sigma,pulse,basis,expectations=True)
