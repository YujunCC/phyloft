"""Exact timed-genealogy density for an MSC history with one shared pulse.

The hidden lineage routes at the pulse are summed, including independent
routes of multiple lineages still surviving in an ancestral population.
This permits one reusable, source-conditioned importance bank to score
different population histories without resampling a genealogy per history.
"""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


@njit(cache=True)
def _log_density(children, times, pc, pt, pp, source, dest, pulse_time, gamma, scale,maxstates):
    n=len(pt)+1;answer=np.empty(len(children))
    for s in range(len(children)):
        pops=np.full((maxstates,2*n-1),-1,np.int16)
        for i in range(n):pops[0,i]=i
        live=np.zeros(2*n-1,np.bool_);live[:n]=True
        logs=np.full(maxstates,-np.inf);logs[0]=0.;states=1
        epoch=0;j=0;now=0.;pulsed=source<0
        while j<n-1:
            gt=times[s,n+j];st=pt[epoch] if epoch<n-1 else np.inf
            pulse=pulse_time if not pulsed else np.inf
            boundary=min(gt,st,pulse);dt=boundary-now
            for z in range(states):
                if not np.isfinite(logs[z]):continue
                pairs=0
                for a in range(n+j):
                    if not live[a]:continue
                    for b in range(a+1,n+j):
                        if live[b] and pops[z,a]==pops[z,b]:pairs+=1
                logs[z]-=scale*pairs*dt
            now=boundary
            if st<=gt and st<=pulse:
                aa,bb=pc[epoch]
                for z in range(states):
                    for a in range(n+j):
                        if live[a] and (pops[z,a]==aa or pops[z,a]==bb):pops[z,a]=pp[epoch]
                epoch+=1
            elif pulse<=gt:
                # Before the sole pulse there is exactly one population route.
                eligible=np.empty(n,np.int16);k=0
                for a in range(n+j):
                    if live[a] and pops[0,a]==source:eligible[k]=a;k+=1
                base=pops[0].copy();prefix=logs[0];states=1<<k
                for z in range(states):
                    pops[z]=base;logs[z]=prefix
                    for b in range(k):
                        moved=(z&(1<<b))!=0
                        probability=gamma if moved else 1-gamma
                        if probability==0:logs[z]=-np.inf
                        else:logs[z]+=np.log(probability)
                        if moved:pops[z,eligible[b]]=dest
                pulsed=True
            else:
                a,b=children[s,j]
                for z in range(states):
                    if pops[z,a]!=pops[z,b]:logs[z]=-np.inf
                    else:logs[z]+=np.log(scale)
                    pops[z,n+j]=pops[z,a]
                live[a]=False;live[b]=False;live[n+j]=True;j+=1
        maximum=np.max(logs[:states])
        answer[s]=maximum+np.log(np.exp(logs[:states]-maximum).sum()) if np.isfinite(maximum) else -np.inf
    return answer


def genealogy_log_density(children,times,c,*,pulse=None,gamma=.5,scale=1.):
    if not 0<=gamma<=1 or scale<=0:raise ValueError('Valid inheritance probability and positive rate required')
    source,dest,age=(-1,-1,np.inf) if pulse is None else pulse
    maxstates=1 if pulse is None else 1<<int(c.masks[source]).bit_count()
    return _log_density(children,times,c.children,c.ages,c.parents,int(source),int(dest),float(age),float(gamma),float(scale),maxstates)


@lru_cache(None)
def ranked_shapes(n):
    """All ranked, labeled binary genealogies, in a deterministic order."""
    result=[]
    def visit(live,history):
        if len(live)==1:result.append(history);return
        for a in range(len(live)):
            for b in range(a+1,len(live)):
                child=(live[a],live[b]);parent=n+len(history)
                visit([v for j,v in enumerate(live) if j!=a and j!=b]+[parent],history+[child])
    visit(list(range(n)),[])
    return np.asarray(result,np.int16)


RATES=np.array([.15,.4,1.])


def reference_log_density(gaps,n):
    pairs=np.array([k*(k-1)/2 for k in range(n,1,-1)])
    return logsumexp((n-1)*np.log(RATES)[None,:]-(gaps@pairs)[:,None]*RATES[None,:],axis=1)-np.log(len(RATES))


def proposal_bank(n,power,seed,fit=None,alpha=.8):
    """Full-support mixture of a panmictic prior and fitted log-gap proposals."""
    shapes=ranked_shapes(n);u=qmc.Sobol(n+2,scramble=True,seed=seed).random_base2(power)
    count=len(u);rank=np.minimum((u[:,1]*len(shapes)).astype(int),len(shapes)-1)
    rate=RATES[np.minimum((u[:,2]*len(RATES)).astype(int),len(RATES)-1)]
    pairs=np.array([k*(k-1)/2 for k in range(n,1,-1)])
    gaps=-np.log(np.maximum(u[:,3:3+n-1],1e-15))/(rate[:,None]*pairs[None,:])
    if fit is not None:
        selected=u[:,0]<alpha
        rank[selected]=np.searchsorted(np.cumsum(fit['prob']),u[selected,1]).clip(0,len(shapes)-1)
        gaps[selected]=np.exp(fit['mean'][rank[selected]]+np.sqrt(fit['var'][rank[selected]])*ndtri(u[selected,3:3+n-1].clip(1e-12,1-1e-12)))
    ref=reference_log_density(gaps,n)
    if fit is None:logq=ref
    else:
        x=np.log(gaps);mean=fit['mean'][rank];var=fit['var'][rank]
        adaptive=np.log(fit['prob'][rank])-.5*np.sum(np.log(2*np.pi*var)+(x-mean)**2/var,axis=1)-x.sum(1)
        logq=np.logaddexp(np.log1p(-alpha)+ref,np.log(alpha)+adaptive)
    times=np.zeros((count,2*n-1));times[:,n:]=np.cumsum(gaps,axis=1)
    return shapes[rank],times,logq,rank,gaps


def fit_proposal(rank,gaps,logweights,n,shrink=4.):
    """Weighted cross-entropy fit; its density is explicitly importance-corrected."""
    size=len(ranked_shapes(n));w=np.exp(logweights-logsumexp(logweights));x=np.log(gaps)
    # Effective counts control shrinkage toward the global weighted moments.
    ess=1/(w@w);count=np.bincount(rank,weights=w,minlength=size)*ess
    m=w@x;v=np.maximum(w@(x*x)-m*m,.15)
    means=np.zeros((size,n-1));seconds=np.zeros_like(means)
    for j in range(n-1):
        means[:,j]=np.bincount(rank,weights=w*x[:,j],minlength=size)*ess
        seconds[:,j]=np.bincount(rank,weights=w*x[:,j]**2,minlength=size)*ess
    means=(means+shrink*m)/(count[:,None]+shrink)
    seconds=(seconds+shrink*(v+m*m))/(count[:,None]+shrink)
    var=np.maximum(seconds-means*means,.08)
    prob=(count+.5/size)/(count.sum()+.5)
    return dict(prob=prob,mean=means,var=var,ess=float(ess))


def mixture_bank(n,power,seed,fits,alpha=.8):
    """One bank shared by all sources; proposal is a known source-mixture."""
    if not fits:return proposal_bank(n,power,seed)
    shapes=ranked_shapes(n);u=qmc.Sobol(n+3,scramble=True,seed=seed).random_base2(power)
    rank=np.minimum((u[:,1]*len(shapes)).astype(int),len(shapes)-1)
    rate=RATES[np.minimum((u[:,2]*len(RATES)).astype(int),len(RATES)-1)]
    pairs=np.array([k*(k-1)/2 for k in range(n,1,-1)])
    gaps=-np.log(u[:,4:4+n-1].clip(1e-15,1))/(rate[:,None]*pairs[None,:])
    component=np.minimum((u[:,3]*len(fits)).astype(int),len(fits)-1)
    for j,fit in enumerate(fits):
        take=(u[:,0]<alpha)&(component==j)
        rank[take]=np.searchsorted(np.cumsum(fit['prob']),u[take,1]).clip(0,len(shapes)-1)
        gaps[take]=np.exp(fit['mean'][rank[take]]+np.sqrt(fit['var'][rank[take]])*ndtri(u[take,4:4+n-1].clip(1e-12,1-1e-12)))
    ref=reference_log_density(gaps,n);x=np.log(gaps);parts=[]
    for fit in fits:
        mean=fit['mean'][rank];var=fit['var'][rank]
        parts.append(np.log(fit['prob'][rank])-.5*np.sum(np.log(2*np.pi*var)+(x-mean)**2/var,axis=1)-x.sum(1))
    adaptive=logsumexp(parts,axis=0)-np.log(len(fits))
    logq=np.logaddexp(np.log1p(-alpha)+ref,np.log(alpha)+adaptive)
    times=np.zeros((len(u),2*n-1));times[:,n:]=np.cumsum(gaps,axis=1)
    return shapes[rank],times,logq,rank,gaps
