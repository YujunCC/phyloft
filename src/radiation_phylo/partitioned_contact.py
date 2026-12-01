"""One inherited genealogy with marker-specific observation processes.

Missing marker coverage changes which emissions are observed, never the
identity of the population or the number of independent inherited histories.
"""
from collections import OrderedDict
from functools import lru_cache
import numpy as np
from scipy.special import gammaln,xlogy,xlog1py,logsumexp
from .population_contact_fit import PairCountData,LinkedPairObjective
from .multiscale_contact import coalescent_kernel,_quadrature_nodes


@lru_cache(maxsize=12)
def _exponential_nodes(order):
    from scipy.special import roots_laguerre
    return roots_laguerre(order)


class PartitionedCountData:
    @classmethod
    def from_partitions(cls,regions,*,source_scales=None,rate_groups=None):
        self=cls();self.partitions=tuple(tuple(np.asarray(p,np.uint8) for p in r) for r in regions)
        if any(not len(r) for r in self.partitions):raise ValueError('At least one partition per inherited region')
        scales=[1.]*len(regions) if source_scales is None else source_scales
        if len(scales)!=len(regions):raise ValueError('One coalescence scale per inherited region')
        self.rate_ids=[];self.scales=[];families=[];cursor=0
        if rate_groups is None:
            rate_groups=[]
            for r in self.partitions:rate_groups.append(tuple(range(cursor,cursor+len(r))));cursor+=len(r)
        keys=sorted({k for group in rate_groups for k in group});lookup={k:i for i,k in enumerate(keys)}
        self.scales=[None]*len(keys)
        if len(rate_groups)!=len(regions):raise ValueError('One rate-group tuple per inherited region required')
        for r,s,group in zip(self.partitions,scales,rate_groups):
            if len(group)!=len(r):raise ValueError('One rate identifier per marker partition required')
            ids=tuple(lookup[k] for k in group);self.rate_ids.append(ids);families.append(ids[0])
            for i in ids:
                if self.scales[i] is not None and self.scales[i]!=s:raise ValueError('A source-rate family must have a consistent coalescence scale')
                self.scales[i]=s
        self.base=PairCountData.from_blocks([np.concatenate(r,axis=1) for r in self.partitions],families=families,scales=self.scales)
        self.partition_lengths=[];self.partition_differences=[]
        for r in self.partitions:
            counts=PairCountData.from_blocks(r)
            self.partition_lengths.append(counts.lengths.T);self.partition_differences.append(counts.differences.T)
        self.scales=tuple(self.scales);return self

    def __getattr__(self,key):return getattr(self.base,key)

    def distances(self,mapping):return self.base.distances(mapping)


def divergence_times(c):
    n=len(c.ages)+1;result=np.zeros((n,n))
    for children,t in zip(c.children,c.ages):
        a=[i for i in range(n) if c.masks[children[0]]&(1<<i)];b=[i for i in range(n) if c.masks[children[1]]&(1<<i)]
        result[np.ix_(a,b)]=t;result[np.ix_(b,a)]=t
    return result


def joint_count_emissions(times,mass,scale,lengths,differences,rates,*,quadrature=32,rate_sigma=0.,rate_quadrature=7,equilibrium_mismatch=.75):
    """Integrate a product of marker emissions over one common coalescent time.

    lengths/differences: observations x markers. times can be a vector of
    epoch starts, or a vector of pair-specific split times in the fast tree case.
    """
    x,w=_quadrature_nodes('legendre',quadrature);u=(x+1)/2;w=w/2
    times=np.asarray(times);mass=np.asarray(mass);lengths=np.asarray(lengths);differences=np.asarray(differences)
    if np.any(differences<0) or np.any(differences>lengths):raise ValueError('Valid per-marker difference counts required')
    t=times[:,None]-np.log1p(-mass[:,None]*u)/scale;weights=np.tile(w,(len(times),1))
    tail=mass>=1-1e-15
    if tail.any():
        lx,lw=_exponential_nodes(quadrature);t[tail]=times[tail,None]+lx/scale;weights[tail]=lw
    if rate_sigma:
        rx,rw=_quadrature_nodes('hermite',rate_quadrature);multipliers=np.exp(np.sqrt(2)*rate_sigma*rx-rate_sigma*rate_sigma/2);rw=rw/np.sqrt(np.pi)
    else:multipliers=np.ones(1);rw=np.ones(1)
    result=np.zeros((len(times),len(lengths)))
    for multiplier,weight in zip(multipliers,rw):
        logjoint=np.zeros((len(times),quadrature,len(lengths)))
        for j,rate in enumerate(rates):
            p=-equilibrium_mismatch*np.expm1(-2/equilibrium_mismatch*rate*multiplier*t);L=lengths[:,j];d=differences[:,j]
            comb=gammaln(L+1)-gammaln(d+1)-gammaln(L-d+1)
            logjoint+=comb+xlogy(d,p[...,None])+xlog1py(L-d,-p[...,None])
        result+=weight*np.einsum('eq,eqd->ed',weights,np.exp(logjoint),optimize=True)
    return result*mass[:,None]


def tree_pair_count_probabilities(split_times,scale,lengths,differences,rates,*,quadrature=32,rate_sigma=0.,rate_quadrature=7,equilibrium_mismatch=.75):
    """Shifted exponential tree marginal, O(pairs x quadrature x markers)."""
    x,w=_exponential_nodes(quadrature)
    t=np.asarray(split_times)[None,:]+x[:,None]/scale
    if rate_sigma:
        rx,rw=_quadrature_nodes('hermite',rate_quadrature);multipliers=np.exp(np.sqrt(2)*rate_sigma*rx-rate_sigma*rate_sigma/2);rw=rw/np.sqrt(np.pi)
    else:multipliers=np.ones(1);rw=np.ones(1)
    result=np.zeros(len(split_times))
    for multiplier,weight in zip(multipliers,rw):
        logjoint=np.zeros_like(t)
        for j,rate in enumerate(rates):
            p=-equilibrium_mismatch*np.expm1(-2/equilibrium_mismatch*rate*multiplier*t);L=lengths[:,j];d=differences[:,j]
            comb=gammaln(L+1)-gammaln(d+1)-gammaln(L-d+1)
            logjoint+=comb+xlogy(d,p)+xlog1py(L-d,-p)
        result+=weight*(w@np.exp(logjoint))
    return np.maximum(result,1e-300)


class PartitionedPairObjective(LinkedPairObjective):
    analytic_tree=True
    def __init__(self,data,mapping,quadrature=32,rate_quadrature=7,equilibrium_mismatch=.75):
        self.data=data;self.mapping=np.asarray(mapping,int);self.n=int(self.mapping.max())+1
        if self.mapping.shape!=(data.observations,) or sorted(set(self.mapping))!=list(range(self.n)):raise ValueError('Contiguous population mapping required')
        self.quadrature=quadrature;self.rate_quadrature=rate_quadrature;self.weight=2/max(data.observations-1,1)
        if not 0<equilibrium_mismatch<1:raise ValueError('Equilibrium mismatch must lie in (0,1)')
        self.equilibrium_mismatch=float(equilibrium_mismatch)
        self.groups=[];self.cache=OrderedDict()
        for ids in sorted(set(data.rate_ids)):
            all_L=[];all_D=[];all_a=[];all_b=[];region_ids=[]
            for region,other in enumerate(data.rate_ids):
                if other!=ids:continue
                L=data.partition_lengths[region];D=data.partition_differences[region];ok=L.sum(1)>0
                a,b=np.sort(self.mapping[data.pairs[ok]],axis=1).T
                all_L.append(L[ok]);all_D.append(D[ok]);all_a.extend(a);all_b.extend(b);region_ids.extend([region]*len(a))
            L=np.concatenate(all_L);D=np.concatenate(all_D)
            cases,pi=np.unique(np.column_stack([all_a,all_b,L,D]),axis=0,return_inverse=True);p=len(ids)
            a,b=cases[:,:2].T;L=cases[:,2:2+p];D=cases[:,2+p:]
            signature,inverse=np.unique(np.concatenate([L,D],axis=1),axis=0,return_inverse=True)
            population_pairs,population_inverse=np.unique(np.column_stack([a,b]),axis=0,return_inverse=True)
            self.groups.append(dict(region=ids,family=ids[0],ids=ids,a=a,b=b,lengths=L,differences=D,
                unique_lengths=signature[:,:p],unique_differences=signature[:,p:],inverse=inverse,
                population_pairs=population_pairs,population_inverse=population_inverse,
                pi=pi,regions=np.array(region_ids),hist=np.bincount(pi,minlength=len(cases))))

    def probabilities(self,c,epochs,rates,sigmas,grid=()):
        answer=[];kernels={};divergence=None
        if not epochs and not len(grid):divergence=divergence_times(c)
        for g in self.groups:
            f=g['family'];scale=self.data.scales[f];rr=np.array(rates)[list(g['ids'])];sigma=sigmas[f]
            if divergence is not None:
                tau=divergence[g['a'],g['b']];unique,ii=np.unique(tau,return_inverse=True)
                if len(unique)*len(g['unique_lengths'])<2*len(tau):
                    matrix=joint_count_emissions(unique,np.ones(len(unique)),scale,g['unique_lengths'],g['unique_differences'],rr,
                        quadrature=self.quadrature,rate_sigma=sigma,rate_quadrature=self.rate_quadrature,equilibrium_mismatch=self.equilibrium_mismatch)
                    value=np.maximum(matrix[ii,g['inverse']],1e-300)
                else:
                    value=tree_pair_count_probabilities(tau,scale,g['lengths'],g['differences'],rr,
                        quadrature=self.quadrature,rate_sigma=sigma,rate_quadrature=self.rate_quadrature,equilibrium_mismatch=self.equilibrium_mismatch)
            else:
                if scale not in kernels:kernels[scale]=coalescent_kernel(c,epochs,scale=scale,breakpoints=grid)
                k=kernels[scale];key=(g['region'],tuple(k['times']),scale,tuple(rr),float(sigma),self.quadrature,self.rate_quadrature)
                if key not in self.cache:
                    self.cache[key]=joint_count_emissions(k['times'],k['mass'],scale,g['unique_lengths'],g['unique_differences'],rr,
                        quadrature=self.quadrature,rate_sigma=sigma,rate_quadrature=self.rate_quadrature,equilibrium_mismatch=self.equilibrium_mismatch)
                    if len(self.cache)>12:self.cache.popitem(last=False)
                else:self.cache.move_to_end(key)
                pairs=g['population_pairs'];emission=self.cache[key]
                if len(pairs)*len(g['unique_lengths'])<2*len(k['times'])*len(g['a']):
                    matrix=k['coefficients'][:,pairs[:,0],pairs[:,1]].T@emission
                    value=np.maximum(matrix[g['population_inverse'],g['inverse']],1e-300)
                else:
                    coefficient=k['coefficients'][:,g['a'],g['b']]
                    value=np.maximum(np.sum(coefficient*emission[:,g['inverse']],axis=0),1e-300)
            answer.append(value)
        return answer

    def score_probabilities(self,probabilities,pointwise=False):
        if pointwise:
            result=np.zeros(len(self.data.blocks))
            for g,p in zip(self.groups,probabilities):np.add.at(result,g['regions'],np.log(np.maximum(p[g['pi']],1e-300))*self.weight)
            return result
        return float(self.weight*sum(np.log(np.maximum(p,1e-300))@g['hist'] for g,p in zip(self.groups,probabilities)))


class TiedPartitionObjective(LinkedPairObjective):
    """Nested equal-marker-rate model with the identical vector-count observation law."""
    analytic_tree=True
    def __init__(self,data,mapping,quadrature=48,rate_quadrature=7):
        self.inner=PartitionedPairObjective(data,mapping,quadrature=quadrature,rate_quadrature=rate_quadrature)
        self.original=data;groups=sorted(set(data.rate_ids));self.parameter_map={ids:j for j,ids in enumerate(groups)}
        families=[self.parameter_map[ids] for ids in data.rate_ids]
        scales=[data.scales[ids[0]] for ids in groups]
        self.data=PairCountData.from_blocks(data.blocks,families=families,scales=scales)
        self.mapping=np.asarray(mapping);self.n=self.inner.n;self.weight=self.inner.weight
        self.expansion=np.zeros(len(data.scales),int)
        for ids,j in self.parameter_map.items():self.expansion[list(ids)]=j

    def probabilities(self,c,epochs,rates,sigmas,grid=()):
        return self.inner.probabilities(c,epochs,np.asarray(rates)[self.expansion],np.asarray(sigmas)[self.expansion],grid)

    def score_probabilities(self,probabilities,pointwise=False):return self.inner.score_probabilities(probabilities,pointwise)


class TreeGradient:
    """Exact quadrature gradients for ordered tree ages and log marker rates."""
    def __init__(self,objective,chart,sigmas=None):
        self.objective=objective;self.chart=chart;self.n=len(chart.ages)+1
        self.inner=objective.inner if isinstance(objective,TiedPartitionObjective) else objective
        self.expansion=objective.expansion if isinstance(objective,TiedPartitionObjective) else np.arange(len(objective.data.scales))
        self.sigmas=np.zeros(len(self.expansion)) if sigmas is None else np.asarray(sigmas)[self.expansion]
        self.mrca=np.full((self.n,self.n),-1,int)
        for children,p in zip(chart.children,chart.parents):
            a=[i for i in range(self.n) if chart.masks[children[0]]&(1<<i)];b=[i for i in range(self.n) if chart.masks[children[1]]&(1<<i)]
            self.mrca[np.ix_(a,b)]=int(p)-self.n;self.mrca[np.ix_(b,a)]=int(p)-self.n
        self.groups=[]
        for g in self.inner.groups:
            L=g['lengths'];D=g['differences'];comb=(gammaln(L+1)-gammaln(D+1)-gammaln(L-D+1)).sum(1)
            self.groups.append((g,self.mrca[g['a'],g['b']],comb))

    def value_gradient(self,x):
        age=np.r_[x[:self.n-1],0.];rates=np.exp(x[self.n-1:]);marker_rates=rates[self.expansion]
        gradient=np.zeros_like(x);score=0.;qx,qw=_exponential_nodes(self.inner.quadrature)
        for g,mrca,comb in self.groups:
            scale=self.inner.data.scales[g['family']];sigma=self.sigmas[g['family']]
            if sigma:
                rx,rw=_quadrature_nodes('hermite',self.inner.rate_quadrature);multipliers=np.exp(np.sqrt(2)*sigma*rx-sigma*sigma/2);rw=rw/np.sqrt(np.pi)
            else:multipliers=np.ones(1);rw=np.ones(1)
            t=age[mrca][None,:]+qx[:,None]/scale;hist=g['hist'];L=g['lengths'];D=g['differences']
            logparts=[];time_terms=[];rate_terms=[]
            for mult,w in zip(multipliers,rw):
                logjoint=np.tile(comb,(len(qx),1));dt=np.zeros_like(t);dr=[]
                for k,parameter in enumerate(g['ids']):
                    mu=marker_rates[parameter]*mult;diversity=self.inner.equilibrium_mismatch
                    attenuation=np.exp(-2/diversity*mu*t);p=np.maximum(-diversity*np.expm1(-2/diversity*mu*t),1e-300)
                    logjoint+=xlogy(D[:,k],p)+xlog1py(L[:,k]-D[:,k],-p)
                    derivative=(D[:,k]/p-(L[:,k]-D[:,k])/(1-p))*(2*mu*attenuation)
                    dt+=derivative;dr.append(derivative*t)
                logparts.append(logjoint+np.log(qw[:,None])+np.log(w));time_terms.append(dt);rate_terms.append(dr)
            logparts=np.array(logparts);logp=logsumexp(logparts,axis=(0,1));posterior=np.exp(logparts-logp)
            score+=float(hist@logp)
            dtime=np.sum(posterior*np.array(time_terms),axis=(0,1))*hist;valid=mrca>=0
            gradient[:self.n-1]+=np.bincount(mrca[valid],weights=dtime[valid],minlength=self.n-1)
            for k,parameter in enumerate(g['ids']):
                derivative=np.array([terms[k] for terms in rate_terms])
                gradient[self.n-1+self.expansion[parameter]]+=float(np.sum(posterior*derivative*hist[None,None,:]))
        return score*self.inner.weight,gradient*self.inner.weight


def fit_partitioned_tree(objective,chart,rates,sigmas=None,*,maxiter=200,fit_sigma=False):
    """Joint smooth optimization with linear ancestor-order constraints.

    Every age gradient uses only pairs whose MRCA is that divergence. This
    avoids finite-difference refits of the entire material tree for every age.
    """
    from scipy.optimize import minimize,LinearConstraint
    from .multiscale_contact import population_chart
    n=len(chart.ages)+1;age={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
    base_size=n-1+len(rates);sigma=np.zeros(len(rates)) if sigmas is None else np.array(sigmas)
    initial=np.r_[[age[p] for p in range(n,2*n-1)],np.log(rates)]
    if fit_sigma:initial=np.r_[initial,sigma**2]
    engine=TreeGradient(objective,chart,sigma)
    constraints=[]
    for children,p in zip(chart.children,chart.parents):
        for ch in children:
            if ch>=n:
                row=np.zeros(len(initial));row[int(p)-n]=1.;row[int(ch)-n]=-1.;constraints.append(row)
    linear=LinearConstraint(np.array(constraints),0.,np.inf) if constraints else ()
    calls=0
    def loss(x):
        nonlocal calls
        calls+=1
        if not fit_sigma:
            value,gradient=engine.value_gradient(x);return -value,-gradient
        variance=x[base_size:];engine.sigmas=np.sqrt(np.maximum(variance,0.))[engine.expansion]
        value,gradient=engine.value_gradient(x[:base_size]);dv=[]
        for j,v in enumerate(variance):
            h=1e-5*max(1.,v);lo=max(0.,v-h);hi=v+h
            other=variance.copy();other[j]=hi;engine.sigmas=np.sqrt(np.maximum(other,0.))[engine.expansion]
            upper=engine.value_gradient(x[:base_size])[0]
            if lo==v:lower=value
            else:
                other[j]=lo;engine.sigmas=np.sqrt(np.maximum(other,0.))[engine.expansion];lower=engine.value_gradient(x[:base_size])[0]
            dv.append((upper-lower)/(hi-lo))
        return -value,-np.r_[gradient,dv]
    bounds=[(0.,16.)]*(n-1)+[(np.log(.00005),np.log(.15))]*len(rates)+([(0.,1.4**2)]*len(rates) if fit_sigma else [])
    fitted=minimize(loss,initial,jac=True,method='SLSQP',bounds=bounds,
        constraints=linear,options=dict(maxiter=maxiter,ftol=1e-9))
    h={i:0. for i in range(n)};children={int(p):list(map(int,ch)) for ch,p in zip(chart.children,chart.parents)};ages=[]
    for p in range(n,2*n-1):h[p]=max(0.,fitted.x[p-n],*(h[i] for i in children[p]));ages.append(h[p])
    other=population_chart(chart.tree,ages);mu=np.exp(fitted.x[n-1:base_size]);sigma=np.sqrt(np.maximum(fitted.x[base_size:],0.)) if fit_sigma else sigma
    return dict(chart=other,epochs=(),rates=mu,sigmas=sigma,score=objective.score(other,(),mu,sigma),calls=calls,
        success=bool(fitted.success),message=str(fitted.message))
