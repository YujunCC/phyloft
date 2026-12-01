"""Exact positive inheritance-basis densities for timed gene histories.

This complements forward coalescent quadrature: one sequence-conditioned
importance genealogy can be reused for many population-history candidates.
All surviving-lineage route choices are summed before fitting observable
inheritance moments. There is no interpolation from signed likelihood values.
"""
from math import comb
import numpy as np
from numba import njit
from scipy.special import logsumexp
from .global_event_smc import active_branches


@njit(cache=True)
def _basis_density(children,times,pc,pt,pp,source,dest,pulse_time,scale,degree,elevation):
    n=len(pt)+1;answer=np.full((len(children),degree+1),-np.inf)
    maxstates=1<<degree
    for s in range(len(children)):
        pops=np.full((maxstates,2*n-1),-1,np.int16)
        for i in range(n):pops[0,i]=i
        live=np.zeros(2*n-1,np.bool_);live[:n]=True
        logs=np.full(maxstates,-np.inf);logs[0]=0.;states=1
        moved=np.zeros(maxstates,np.int16);k=0
        epoch=0;j=0;now=0.;pulsed=source<0
        while j<n-1:
            gt=times[s,n+j];st=pt[epoch]if epoch<n-1 else np.inf
            pulse=pulse_time if not pulsed else np.inf
            boundary=min(gt,st,pulse);dt=boundary-now
            for z in range(states):
                if not np.isfinite(logs[z]):continue
                pairs=0
                for a in range(n+j):
                    if not live[a]:continue
                    for b in range(a+1,n+j):
                        if live[b]and pops[z,a]==pops[z,b]:pairs+=1
                logs[z]-=scale*pairs*dt
            now=boundary
            if st<=gt and st<=pulse:
                aa,bb=pc[epoch]
                for z in range(states):
                    for a in range(n+j):
                        if live[a]and(pops[z,a]==aa or pops[z,a]==bb):pops[z,a]=pp[epoch]
                epoch+=1
            elif pulse<=gt:
                eligible=np.empty(n,np.int16);k=0
                for a in range(n+j):
                    if live[a]and pops[0,a]==source:eligible[k]=a;k+=1
                base=pops[0].copy();prefix=logs[0];states=1<<k
                for z in range(states):
                    pops[z]=base;logs[z]=prefix;moved[z]=0
                    for b in range(k):
                        if z&(1<<b):pops[z,eligible[b]]=dest;moved[z]+=1
                pulsed=True
            else:
                a,b=children[s,j]
                for z in range(states):
                    if pops[z,a]!=pops[z,b]:logs[z]=-np.inf
                    else:logs[z]+=np.log(scale)
                    pops[z,n+j]=pops[z,a]
                live[a]=False;live[b]=False;live[n+j]=True;j+=1
        for basis in range(degree+1):
            maximum=-np.inf
            for z in range(states):
                weight=elevation[k,moved[z],basis]
                if weight>0 and np.isfinite(logs[z]):maximum=max(maximum,logs[z]+np.log(weight))
            if not np.isfinite(maximum):continue
            total=0.
            for z in range(states):
                weight=elevation[k,moved[z],basis]
                if weight>0 and np.isfinite(logs[z]):total+=np.exp(logs[z]+np.log(weight)-maximum)
            answer[s,basis]=maximum+np.log(total)
    return answer


def genealogy_basis_density(children,times,chart,pulse=None,*,scale=1.):
    """Genealogy x Bernstein basis, under a single contemporaneous contact."""
    cc=np.asarray(children,np.int16);tt=np.asarray(times,float);n=len(chart.ages)+1
    if cc.shape!=(len(tt),n-1,2)or tt.shape!=(len(cc),2*n-1)or scale<=0:
        raise ValueError('Matching ranked gene histories and positive coalescent scale required')
    if pulse is None:source=dest=-1;time=np.inf;degree=0
    else:
        lookup={int(m):i for i,m in enumerate(chart.masks)}
        if pulse.recipient_mask not in lookup or pulse.donor_mask not in lookup:
            raise ValueError('Population branch endpoints required')
        source,dest=lookup[pulse.recipient_mask],lookup[pulse.donor_mask];time=float(pulse.time)
        active=active_branches(chart,time)
        if source==dest or source not in active or dest not in active or time<=0 or np.any(np.isclose(chart.ages,time,atol=1e-12,rtol=0)):
            raise ValueError('Contemporaneous branches and an interior contact time required')
        degree=int(pulse.recipient_mask).bit_count()
        if degree>6:raise ValueError('Exact route summation supports at most six recipient descendants')
    elevation=np.zeros((degree+1,degree+1,degree+1))
    for k in range(degree+1):
        for moved in range(k+1):
            for j in range(moved,degree-k+moved+1):
                elevation[k,moved,j]=comb(degree-k,j-moved)/comb(degree,j)
    return _basis_density(cc,tt,chart.children,chart.ages,chart.parents,int(source),int(dest),time,float(scale),degree,elevation)


def integrate_genealogy_basis(log_emissions,log_proposal,log_basis):
    """Unnormalized importance estimate and source/basis effective counts."""
    seq=np.asarray(log_emissions,float);q=np.asarray(log_proposal,float);basis=np.asarray(log_basis,float)
    if seq.ndim!=2 or basis.ndim!=2 or seq.shape[1]!=len(q)or len(basis)!=len(q):
        raise ValueError('Source x genealogy sequence emissions and genealogy x basis densities required')
    result=[];ess=[]
    for j in range(basis.shape[1]):
        values=seq+(basis[:,j]-q)[None,:]
        total=logsumexp(values,axis=1)
        result.append(total-np.log(len(q)))
        ess.append(np.exp(2*total-logsumexp(2*values,axis=1)))
    return np.array(result).T,np.array(ess).T
