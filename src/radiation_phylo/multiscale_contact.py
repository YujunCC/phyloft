"""Population-resolution forests and exact dual structured-coalescent moments.

Materials remain observations. Zero-age joins express shared present demes;
positive joins express population divergence. A contact epoch is a simultaneous
row-stochastic routing operator on contemporaneous demes, independent of names.

The backward value recursion integrates every ancestral route in quadratic
state space. It avoids a separate exponential route enumeration for each pair.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
import numpy as np
from numba import njit
from .coherent_history import canonical,leaves
from .global_event_smc import GlobalChart,active_branches,Pulse


@dataclass(frozen=True)
class ContactEpoch:
    time:float
    routes:tuple  # (recipient clade mask, donor clade mask, probability)


def population_chart(tree,ages):
    tree=canonical(tree);n=len(leaves(tree));children=[];masks=[1<<i for i in range(n)]
    if n<2 or sorted(leaves(tree))!=list(range(n)):raise ValueError('At least two contiguous observation/population tips required')
    def visit(t):
        if isinstance(t,int):return t
        a,b=visit(t[0]),visit(t[1]);children.append((a,b));masks.append(masks[a]|masks[b]);return n+len(children)-1
    visit(tree);times=np.asarray(ages,float)
    if times.shape!=(n-1,) or np.any(times<0) or not np.isfinite(times).all():raise ValueError('Nonnegative postorder ages required')
    for j,pair in enumerate(children):
        if any(k>=n and times[j]<times[k-n] for k in pair):raise ValueError('Population ages must not precede their descendants')
    order=np.argsort(times,kind='stable')
    return GlobalChart(tree,np.asarray(children,np.int32)[order],times[order],np.arange(n,2*n-1,dtype=np.int32)[order],tuple(masks))


def expand_observations(c,sample_populations):
    """Exact embedding of an existing population model into observation tips."""
    mapping=np.asarray(sample_populations,int);n=len(c.ages)+1
    if mapping.ndim!=1 or len(mapping)<2 or sorted(set(mapping))!=list(range(n)):raise ValueError('Every existing population needs observations')
    heights={int(p):float(t) for p,t in zip(c.parents,c.ages)};subtrees={};age_by_mask={}
    for p in range(n):
        ids=np.flatnonzero(mapping==p);tree=int(ids[0])
        for i in ids[1:]:
            tree=canonical((tree,int(i)));age_by_mask[sum(1<<j for j in leaves(tree))]=0.
        subtrees[p]=tree
    for pair,parent in zip(c.children,c.parents):
        # Sorted times preserve postorder for simultaneous zero-age joins.
        t=canonical((subtrees[int(pair[0])],subtrees[int(pair[1])]))
        subtrees[int(parent)]=t;age_by_mask[sum(1<<j for j in leaves(t))]=heights[int(parent)]
    tree=subtrees[2*n-2];ages=[]
    def visit(t):
        if isinstance(t,int):return
        visit(t[0]);visit(t[1]);ages.append(age_by_mask[sum(1<<j for j in leaves(t))])
    visit(tree);other=population_chart(tree,ages)
    lift={mask:sum(1<<i for i,p in enumerate(mapping) if mask&(1<<p)) for mask in c.masks}
    return other,lift


def present_partition(c,tolerance=0.):
    """Present breeding-unit hypothesis, separate from taxonomic annotation."""
    n=len(c.ages)+1;active=sorted(active_branches(c,tolerance),key=lambda i:(c.masks[i]&-c.masks[i]).bit_length())
    return np.array([next(j for j,p in enumerate(active) if c.masks[p]&(1<<i)) for i in range(n)],np.int32)


def contact_epochs(pulses):
    groups={}
    for e in pulses:groups.setdefault(float(e.time),[]).append((int(e.recipient_mask),int(e.donor_mask),float(e.gamma)))
    return tuple(ContactEpoch(t,tuple(routes)) for t,routes in sorted(groups.items()))


def compile_contacts(c,epochs):
    lookup={m:i for i,m in enumerate(c.masks)};routes=[];starts=[];ends=[];times=[]
    for e in sorted(epochs,key=lambda e:e.time):
        if not np.isfinite(e.time) or e.time<=0 or e.time>=max(c.ages):raise ValueError('Contact needs a finite interior time')
        if times and e.time<=times[-1]:raise ValueError('Combine simultaneous routes into one ContactEpoch')
        if np.any(np.isclose(c.ages,e.time,rtol=0,atol=1e-12)):raise ValueError('Contact inside a population epoch required')
        active=active_branches(c,e.time);totals={};starts.append(len(routes))
        for rm,dm,gamma in e.routes:
            if rm not in lookup or dm not in lookup:raise ValueError('Contact endpoints must be population branches')
            r,d=lookup[rm],lookup[dm]
            if r==d or r not in active or d not in active or not np.isfinite(gamma) or gamma<0:raise ValueError('Invalid contemporaneous route')
            totals[r]=totals.get(r,0.)+gamma;routes.append((r,d,gamma))
        if any(v>1+1e-12 for v in totals.values()):raise ValueError('Outgoing routing mass must not exceed one')
        ends.append(len(routes));times.append(e.time)
    operations=[(float(t),0,j) for j,t in enumerate(c.ages)]+[(t,1,j) for j,t in enumerate(times)]
    operations.sort();ot=np.array([a for a,_,_ in operations]);ok=np.array([b for _,b,_ in operations],np.int32);oi=np.array([i for _,_,i in operations],np.int32)
    return np.asarray(routes,float).reshape(-1,3),np.array(starts,np.int32),np.array(ends,np.int32),ot,ok,oi


@njit(cache=True)
def _dual(pc,pp,routes,starts,ends,ot,ok,oi,scale,decay):
    n=len(pc)+1;size=2*n-1;h=np.zeros((size,size));active=np.zeros(size,np.bool_);active[-1]=True
    h[-1,-1]=1/scale if decay==0 else scale/(scale+decay)
    for op in range(len(ot)-1,-1,-1):
        j=oi[op]
        if ok[op]==0:
            a,b=pc[j];p=pp[j]
            for k in range(size):h[a,k]=h[p,k];h[b,k]=h[p,k]
            for k in range(size):h[k,a]=h[k,p];h[k,b]=h[k,p]
            h[a,a]=h[a,b]=h[b,a]=h[b,b]=h[p,p]
            active[p]=False;active[a]=True;active[b]=True
        else:
            # Two sparse multiplications implement K H K^T simultaneously;
            # donor/recipient overlap cannot cause sequential routing cascades.
            old=h.copy()
            for z in range(starts[j],ends[j]):
                r,d,g=routes[z];r=int(r);d=int(d)
                for k in range(size):h[r,k]+=g*(old[d,k]-old[r,k])
            old=h.copy()
            for z in range(starts[j],ends[j]):
                r,d,g=routes[z];r=int(r);d=int(d)
                for k in range(size):h[k,r]+=g*(old[k,d]-old[k,r])
        dt=ot[op]-(ot[op-1] if op else 0.)
        if dt==0:continue
        if decay==0:
            attenuation=np.exp(-scale*dt);addition=-np.expm1(-scale*dt)/scale
            for a in range(size):
                if not active[a]:continue
                for b in range(size):
                    if active[b]:h[a,b]=addition+attenuation*h[a,b] if a==b else dt+h[a,b]
        else:
            attenuation=np.exp(-(scale+decay)*dt);addition=scale/(scale+decay)*(-np.expm1(-(scale+decay)*dt));other=np.exp(-decay*dt)
            for a in range(size):
                if not active[a]:continue
                for b in range(size):
                    if active[b]:h[a,b]=addition+attenuation*h[a,b] if a==b else other*h[a,b]
    return h[:n,:n]


def pair_values(c,epochs=(),*,scale=1.,decay=0.,sample_populations=None):
    if scale<=0 or decay<0:raise ValueError('Positive coalescence scale and nonnegative decay required')
    value=_dual(c.children,c.parents,*compile_contacts(c,epochs),float(scale),float(decay))
    if sample_populations is not None:
        ids=np.asarray(sample_populations,int)
        if ids.ndim!=1 or np.any(ids<0) or np.any(ids>=len(value)):raise ValueError('Valid observation-to-population mapping required')
        value=value[np.ix_(ids,ids)]
    return value


def jc_pair_probabilities(c,epochs=(),*,scale=1.,mutation_rate=.01,sample_populations=None):
    if mutation_rate<=0:raise ValueError('Positive mutation rate required')
    return .75*(1-pair_values(c,epochs,scale=scale,decay=8/3*mutation_rate,sample_populations=sample_populations))


@njit(cache=True)
def _survival_same(pc,pt,pp,routes,starts,ends,ot,ok,oi,cutoff,scale):
    n=len(pc)+1;size=2*n-1;h=np.zeros((size,size));active=np.zeros(size,np.bool_)
    for i in range(n):active[i]=True
    for j in range(len(pt)):
        if pt[j]>cutoff:break
        a,b=pc[j];active[a]=False;active[b]=False;active[pp[j]]=True
    for i in range(size):
        if active[i]:h[i,i]=1.
    now=cutoff
    for op in range(len(ot)-1,-1,-1):
        if ot[op]>cutoff:continue
        dt=now-ot[op]
        for i in range(size):
            if active[i]:h[i,i]*=np.exp(-scale*dt)
        now=ot[op];j=oi[op]
        if ok[op]==0:
            a,b=pc[j];p=pp[j]
            for k in range(size):h[a,k]=h[p,k];h[b,k]=h[p,k]
            for k in range(size):h[k,a]=h[k,p];h[k,b]=h[k,p]
            h[a,a]=h[a,b]=h[b,a]=h[b,b]=h[p,p]
            active[p]=False;active[a]=True;active[b]=True
        else:
            old=h.copy()
            for z in range(starts[j],ends[j]):
                r,d,g=routes[z];r=int(r);d=int(d)
                for k in range(size):h[r,k]+=g*(old[d,k]-old[r,k])
            old=h.copy()
            for z in range(starts[j],ends[j]):
                r,d,g=routes[z];r=int(r);d=int(d)
                for k in range(size):h[k,r]+=g*(old[k,d]-old[k,r])
    for i in range(size):
        if active[i]:h[i,i]*=np.exp(-scale*now)
    return h[:n,:n]


def coalescent_kernel(c,epochs=(),*,scale=1.,sample_populations=None,breakpoints=()):
    """Nonnegative exponential density pieces, shared by all DNA lengths.

    On epoch j, f_ik(t_j+x) = coefficients[j,i,k] * scale * exp(-scale*x).
    The last epoch has an infinite tail. These pieces retain the shared
    coalescence time of an entire two-sample inherited DNA region.
    """
    if scale<=0:raise ValueError('Positive coalescence scale required')
    compiled=compile_contacts(c,epochs);times=np.unique(np.r_[0.,compiled[3],breakpoints])
    if np.any(times<0) or not np.isfinite(times).all():raise ValueError('Finite nonnegative breakpoints required')
    if not len(compiled[0]):
        n=len(c.ages)+1;divergence=np.zeros((n,n))
        for children,t in zip(c.children,c.ages):
            a=[i for i in range(n) if c.masks[children[0]]&(1<<i)];b=[i for i in range(n) if c.masks[children[1]]&(1<<i)]
            divergence[np.ix_(a,b)]=t;divergence[np.ix_(b,a)]=t
        difference=times[:,None,None]-divergence
        coefficients=np.where(difference>=0,np.exp(-scale*np.maximum(difference,0)),0.)
    else:coefficients=np.array([_survival_same(c.children,c.ages,c.parents,*compiled,float(t),float(scale)) for t in times])
    lengths=np.r_[np.diff(times),np.inf];mass=-np.expm1(-scale*lengths)
    if sample_populations is not None:
        ids=np.asarray(sample_populations,int);coefficients=coefficients[:,ids][:,:,ids]
    return dict(times=times,lengths=lengths,mass=mass,coefficients=coefficients,scale=float(scale))


@lru_cache(maxsize=24)
def _quadrature_nodes(kind,order):
    return np.polynomial.legendre.leggauss(order) if kind=='legendre' else np.polynomial.hermite.hermgauss(order)


def linked_pair_emissions(times,mass,scale,length,mutation_rate,*,count_values=None,quadrature=24,rate_sigma=0.,rate_quadrature=7):
    """Finite-sites JC69 count marginals with one genealogy per DNA region.

    Mutation rates may have a lognormal random effect shared across a region;
    rate_sigma=0 recovers fixed rates. All coalescent and rate quadrature
    weights are positive. Returned pair marginals are normalized count laws.
    """
    from scipy.special import gammaln,xlogy,xlog1py
    if int(length)!=length or length<1 or mutation_rate<=0 or rate_sigma<0:raise ValueError('Valid DNA length and rates required')
    x,w=_quadrature_nodes('legendre',quadrature);u=(x+1)/2;weights=w/2
    if rate_sigma:
        rx,rw=_quadrature_nodes('hermite',rate_quadrature)
        rates=mutation_rate*np.exp(np.sqrt(2)*rate_sigma*rx-rate_sigma**2/2);rw=rw/np.sqrt(np.pi)
    else:rates=np.array([mutation_rate]);rw=np.ones(1)
    t=np.asarray(times)[:,None]-np.log1p(-np.asarray(mass)[:,None]*u)/scale
    p=-.75*np.expm1(-8/3*rates[:,None,None]*t)
    d=np.arange(length+1) if count_values is None else np.asarray(count_values)
    comb=gammaln(length+1)-gammaln(d+1)-gammaln(length-d+1)
    pmf=np.exp(comb+xlogy(d,p[...,None])+xlog1py(length-d,-p[...,None]))
    emissions=np.einsum('r,e,rjed->jd',rw,weights,pmf,optimize=True)
    # The quadrature above integrates the conditional truncated exponential;
    # multiply by its actual epoch mass before applying pair survival weights.
    emissions*=np.asarray(mass)[:,None]
    return emissions


def linked_pair_count_probabilities(kernel,length,mutation_rate,**options):
    emissions=linked_pair_emissions(kernel['times'],kernel['mass'],kernel['scale'],length,mutation_rate,**options)
    return np.maximum(np.einsum('jab,jd->abd',kernel['coefficients'],emissions,optimize=True),0.)


def history_record(c,epochs=()):
    n=len(c.ages)+1;ages={int(p):float(t) for p,t in zip(c.parents,c.ages)}
    return dict(tree=c.tree,ages=[ages[i] for i in range(n,2*n-1)],contacts=[asdict(e) for e in epochs])


def restore_history(record):
    return population_chart(record['tree'],record['ages']),tuple(ContactEpoch(float(e['time']),tuple(tuple(r) for r in e['routes'])) for e in record.get('contacts',[]))
