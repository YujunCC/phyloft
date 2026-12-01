"""Joint positive QMC over genealogy and the complete-locus mutation rate.

Tensor-product clock quadrature repeats pruning at every Hermite node. Here
one extra Sobol coordinate draws the lognormal rate jointly with each gene
history. The draw applies to all sites/linked markers of the source. This is
the same probability model with a different numerical integral, preserving
normalization and shared inheritance-moment profiling.
"""
from collections import OrderedDict
import numpy as np
from numba import njit
from scipy.special import ndtri,logsumexp,comb
from scipy.stats import qmc
from .linked_sequence_batch import BatchedLinkedLikelihood,population_parent
from .shared_event_history import _sample
from .global_event_smc import active_branches


@njit(cache=True)
def pruning_rate_vector(children,times,patterns,rates,pi):
    n=patterns.shape[1];output=np.empty((len(children),len(patterns)))
    v=np.empty((2*n-1,4));equilibrium=1.-np.sum(pi*pi)
    for s in range(len(children)):
        decay=np.empty((n-1,2))
        for j in range(n-1):
            for side in range(2):
                decay[j,side]=np.exp(-rates[s]*(times[s,n+j]-times[s,children[s,j,side]])/equilibrium)
        for p in range(len(patterns)):
            for leaf in range(n):
                for state in range(4):v[leaf,state]=1. if patterns[p,leaf]==4 or patterns[p,leaf]==state else 0.
            for j in range(n-1):
                a,b=children[s,j];sa=0.;sb=0.
                for state in range(4):sa+=pi[state]*v[a,state];sb+=pi[state]*v[b,state]
                da,db=decay[j]
                for state in range(4):v[n+j,state]=(da*v[a,state]+(1-da)*sa)*(db*v[b,state]+(1-db)*sb)
            result=0.
            for state in range(4):result+=pi[state]*v[2*n-2,state]
            output[s,p]=max(result,1e-300)
    return output


class JointRateLikelihood(BatchedLinkedLikelihood):
    def __init__(self,*args,**kwargs):
        if kwargs.get('integration','qmc')!='qmc':
            raise ValueError('Joint-rate integration currently supports QMC genealogies')
        super().__init__(*args,**kwargs)
        self.joint_cache=OrderedDict()

    def _joint_support(self,chart,pulse=None):
        n=len(chart.ages)+1
        if n!=self.materials:raise ValueError('One terminal lineage per observed population required')
        ages={int(p):float(t)for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p]for p in sorted(ages)),None if pulse is None else
             (pulse.recipient_mask,pulse.donor_mask,float(pulse.time)))
        if key not in self.joint_cache:
            source=dest=-1;time=np.inf
            if pulse is not None:
                lookup={int(mask):i for i,mask in enumerate(chart.masks)}
                if pulse.recipient_mask not in lookup or pulse.donor_mask not in lookup:
                    raise ValueError('Contact endpoints must be population branches')
                source,dest=lookup[pulse.recipient_mask],lookup[pulse.donor_mask];time=float(pulse.time)
                active=active_branches(chart,time)
                if source==dest or source not in active or dest not in active or time<=0 or np.any(np.isclose(chart.ages,time,atol=1e-12,rtol=0)):
                    raise ValueError('Contemporaneous branches and an interior time required')
            u=qmc.Sobol(6*n+1,scramble=True,seed=self.seed).random_base2(self.power)
            cc,tt,routed=_sample(u[:,:-1],chart.children,chart.ages,chart.parents,int(source),int(dest),time,self.scale)
            z=ndtri(u[:,-1].clip(1e-15,1-1e-15))
            self.joint_cache[key]=cc,tt,routed,z
            if len(self.joint_cache)>64:self.joint_cache.popitem(last=False)
        self.joint_cache.move_to_end(key)
        return self.joint_cache[key]

    def _joint_emissions(self,chart,mu,sigma,pulse=None):
        if not np.isfinite(mu)or mu<=0 or not np.isfinite(sigma)or sigma<0:
            raise ValueError('Positive rate and nonnegative finite log-rate deviation required')
        cc,tt,routed,z=self._joint_support(chart,pulse)
        rates=mu*np.exp(sigma*z-sigma*sigma/2)
        emission=np.zeros((self.regions,len(cc)))
        for marker,(relative,(patterns,counts))in enumerate(zip(self.relative_rates,self.compressed)):
            pi=np.full(4,.25)if self.frequencies is None else self.frequencies[marker]
            value=pruning_rate_vector(cc,tt,patterns,rates*relative,pi)
            emission+=counts@np.log(value).T
        return emission,routed

    def tree_scores(self,chart,mu,sigma=0.):
        ages={int(p):float(t)for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p]for p in sorted(ages)),float(mu),float(sigma))
        if self.cache_scores and key in self.score_cache:
            self.cache_hits+=1;self.score_cache.move_to_end(key);return self.score_cache[key].copy()
        emission,_=self._joint_emissions(chart,mu,sigma)
        values=logsumexp(emission,axis=1)-np.log(emission.shape[1]);self.calls+=1
        if self.cache_scores:
            self.score_cache[key]=values.copy()
            if len(self.score_cache)>256:self.score_cache.popitem(last=False)
        return values

    def source_polynomial(self,chart,mu,sigma,pulse):
        ages={int(p):float(t)for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p]for p in sorted(ages)),pulse.recipient_mask,pulse.donor_mask,
             float(pulse.time),float(mu),float(sigma))
        if self.cache_scores and key in self.polynomial_cache:
            self.cache_hits+=1;self.polynomial_cache.move_to_end(key)
            co,audit=self.polynomial_cache[key];return co.copy(),audit
        emission,routed=self._joint_emissions(chart,mu,sigma,pulse)
        degree=int(pulse.recipient_mask).bit_count();moved,stayed=routed.T;k=moved+stayed
        coefficients=[];masses=[]
        for j in range(degree+1):
            weight=np.exp2(k.astype(float))*comb(degree-k,j-moved)/comb(degree,j)
            mass=float(weight.sum());masses.append(mass/len(weight))
            if mass<=0:raise ArithmeticError('Increase QMC power to cover every route basis')
            with np.errstate(divide='ignore'):lw=np.log(weight)
            coefficients.append(logsumexp(emission+lw,axis=1)-np.log(mass))
        co=np.array(coefficients).T
        if self.anchor_endpoints:
            co[:,0]=self.tree_scores(chart,mu,sigma)
            parent=population_parent(chart,pulse.recipient_mask,pulse.donor_mask,pulse.time)
            co[:,-1]=self.tree_scores(parent,mu,sigma)
        audit=dict(raw_basis_mass=masses,maximum_mass_error=float(np.max(np.abs(np.array(masses)-1.))),
                   endpoints_anchored=self.anchor_endpoints,integration='joint_genealogy_rate_qmc',
                   samples=2**self.power,rate_dimensions=1)
        self.calls+=1
        if self.cache_scores:
            self.polynomial_cache[key]=(co.copy(),audit)
            if len(self.polynomial_cache)>128:self.polynomial_cache.popitem(last=False)
        return co,audit
