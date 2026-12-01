"""Whole-matrix MSC likelihood with a pulse shared by every sampled unit.

One population history generates one timed genealogy per independent source.
All leaves and positions of a source are scored together. Pulse routing is
sampled under a reference probability and reweighted for arbitrary inheritance
weights. An ancestral pulse may affect several surviving lineages.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from numba import njit
from scipy.special import logsumexp
from scipy.stats import qmc
from .coherent_history import rooted_trees,canonical,leaves,nodes


@dataclass(frozen=True)
class PopulationChart:
    children:np.ndarray
    ages:np.ndarray
    parents:np.ndarray
    masks:np.ndarray
    tree:object


def chart(tree,ages):
    tree=canonical(tree);n=len(leaves(tree));cc=[];masks=[]
    if sorted(leaves(tree))!=list(range(n)):raise ValueError('Use contiguous leaf identifiers 0..n-1')
    def visit(t):
        if isinstance(t,int):return t,1<<t
        a,ma=visit(t[0]);b,mb=visit(t[1]);cc.append((a,b));masks.append(ma|mb);return n+len(cc)-1,ma|mb
    visit(tree);a=np.asarray(ages,float)
    if a.shape!=(n-1,) or not np.isfinite(a).all() or np.any(a<=0):raise ValueError('Positive postorder divergence ages required')
    for i,pair in enumerate(cc):
        for child in pair:
            if child>=n and a[i]<a[child-n]:raise ValueError('Parent must be at least as old as its child')
    order=np.argsort(a,kind='stable');parents=np.arange(n,2*n-1)
    return PopulationChart(np.asarray(cc,np.int16)[order],a[order],parents[order],np.r_[1<<np.arange(n),masks],tree)


def active_populations(c,age):
    n=len(c.ages)+1;active=set(range(n))
    for pair,time,parent in zip(c.children,c.ages,c.parents):
        if time>age:break
        active.difference_update(map(int,pair));active.add(int(parent))
    return sorted(active)


@njit(cache=True)
def _sample(uniforms,event_children,event_times,event_parents,source,dest,pulse_time,scale):
    n=len(event_times)+1;ns=len(uniforms);children=np.zeros((ns,n-1,2),np.int16);times=np.zeros((ns,2*n-1))
    routed=np.zeros((ns,2),np.int16)
    for s in range(ns):
        pops=np.arange(n);live=np.arange(n);k=n;epoch=0;coordinate=0;now=0.;coal=0;pulsed=source<0
        while k>1:
            while epoch<n-1 and event_times[epoch]<=now+1e-14:
                aa,bb=event_children[epoch]
                for i in range(k):
                    if pops[i]==aa or pops[i]==bb:pops[i]=event_parents[epoch]
                epoch+=1
            if not pulsed and pulse_time<=now+1e-14:
                for i in range(k):
                    if pops[i]==source:
                        move=uniforms[s,coordinate]<.5;coordinate+=1
                        routed[s,0 if move else 1]+=1
                        if move:pops[i]=dest
                pulsed=True
            boundary=event_times[epoch] if epoch<n-1 else np.inf
            if not pulsed:boundary=min(boundary,pulse_time)
            pairs=np.empty((n*(n-1)//2,2),np.int16);rate=0
            for i in range(k):
                for j in range(i+1,k):
                    if pops[i]==pops[j]:pairs[rate,0]=i;pairs[rate,1]=j;rate+=1
            if rate==0:
                if not np.isfinite(boundary):raise ArithmeticError('Population chart leaves isolated lineages')
                now=boundary;continue
            if coordinate+1>=uniforms.shape[1]:raise ArithmeticError('Insufficient integration coordinates')
            wait=-np.log(max(uniforms[s,coordinate],1e-15))/(rate*scale)
            pair=min(int(uniforms[s,coordinate+1]*rate),rate-1);coordinate+=2
            if now+wait>=boundary:now=boundary;continue
            now+=wait;a,b=pairs[pair];node=n+coal
            children[s,coal,0]=live[a];children[s,coal,1]=live[b];times[s,node]=now;live[a]=node
            for j in range(b,k-1):live[j]=live[j+1];pops[j]=pops[j+1]
            k-=1;coal+=1
    return children,times,routed


def genealogies(c,*,power=10,seed=1,pulse=None,scale=1.):
    n=len(c.ages)+1
    if power<1 or power>22 or scale<=0:raise ValueError('Positive integration power and coalescent scale required')
    source=dest=-1;time=np.inf
    if pulse is not None:
        source,dest,time=pulse
        if source==dest or source not in active_populations(c,time) or dest not in active_populations(c,time):
            raise ValueError('Pulse must join two distinct contemporaneous populations')
        if time<=0 or np.any(np.isclose(time,c.ages,rtol=0,atol=1e-12)):raise ValueError('Pulse must lie strictly inside an epoch')
    u=qmc.Sobol(6*n,scramble=True,seed=seed).random_base2(power)
    return _sample(u,c.children,c.ages,c.parents,int(source),int(dest),float(time),float(scale))


def compress_dna(dna):
    a=np.asarray(dna)
    if a.ndim!=3 or a.shape[1]<2 or not a.size or not np.isin(a,[0,1,2,3,4]).all():
        raise ValueError('Source x unit x aligned DNA; ACGT 0..3, missing=4 required')
    raw,inverse=np.unique(a.transpose(0,2,1).reshape(-1,a.shape[1]),axis=0,return_inverse=True)
    canon=[]
    for row in raw:
        mapping={};canon.append(tuple(4 if v==4 else mapping.setdefault(int(v),len(mapping)) for v in row))
    patterns,remap=np.unique(np.array(canon,np.uint8),axis=0,return_inverse=True)
    ids=remap[inverse].reshape(len(a),a.shape[-1]);n=len(patterns)
    counts=np.bincount((ids+n*np.arange(len(a))[:,None]).ravel(),minlength=len(a)*n).reshape(len(a),n)
    return patterns,counts


@njit(cache=True)
def pruning(children,times,patterns,mu):
    n=patterns.shape[1];output=np.empty((len(children),len(patterns)));v=np.empty((2*n-1,4))
    for s in range(len(children)):
        decay=np.empty((n-1,2))
        for j in range(n-1):
            for side in range(2):decay[j,side]=np.exp(-4/3*mu*(times[s,n+j]-times[s,children[s,j,side]]))
        for p in range(len(patterns)):
            for leaf in range(n):
                for state in range(4):v[leaf,state]=1. if patterns[p,leaf]==4 or patterns[p,leaf]==state else 0.
            for j in range(n-1):
                a,b=children[s,j];sa=v[a].sum()/4;sb=v[b].sum()/4;da,db=decay[j]
                for state in range(4):v[n+j,state]=(da*v[a,state]+(1-da)*sa)*(db*v[b,state]+(1-db)*sb)
            output[s,p]=max(v[2*n-2].sum()/4,1e-300)
    return output


def routing_weights(routed,gamma):
    if not 0<=gamma<=1:raise ValueError('Inheritance probability must be in [0,1]')
    r=np.asarray(routed);moved,stayed=r[:,0],r[:,1]
    if gamma==0:weights=np.where(moved==0,np.exp2(stayed),0.)
    elif gamma==1:weights=np.where(stayed==0,np.exp2(moved),0.)
    else:weights=np.exp(moved*np.log(2*gamma)+stayed*np.log(2*(1-gamma)))
    mass=float(weights.mean())
    if mass<=0:raise ArithmeticError('No importance support for inheritance probability')
    return weights/weights.sum(),dict(raw_routing_mass=mass,routing_ess=float(weights.sum()**2/(weights@weights)))


def region_scores(children,times,routed,patterns,counts,*,mutation_rates=(.01,),gammas=(.5,),views=None):
    """Each output scores complete inherited regions, then integrates genealogy.

    views selects diagnostic leaf subsets of the same global history. These
    local scores are retained separately, never multiplied in the full model.
    """
    n=patterns.shape[1];views=[tuple(range(n))] if views is None else views
    result=np.empty((len(gammas),len(mutation_rates),len(views),len(counts)));audit=[]
    weights=[]
    for gamma in gammas:
        w,a=routing_weights(routed,gamma);weights.append(w);audit.append(a)
    with np.errstate(divide='ignore'):logw=np.log(weights)
    for iv,view in enumerate(views):
        p=patterns.copy();p[:,np.setdiff1d(np.arange(n),view)]=4
        unique,inverse=np.unique(p,axis=0,return_inverse=True)
        contracted=np.zeros((len(counts),len(unique)))
        for j,col in enumerate(inverse):contracted[:,col]+=counts[:,j]
        for im,mu in enumerate(mutation_rates):
            lp=np.log(pruning(children,times,unique,float(mu)));observation=contracted@lp.T
            for ig in range(len(gammas)):result[ig,im,iv]=logsumexp(observation+logw[ig],axis=1)
    return result,audit


def event_bank(c,*,outgroup=None,fractions=(.35,.7)):
    """All ordered contemporaneous branch pairs at prespecified epoch ages."""
    n=len(c.ages)+1;events=[];lower=0.
    for upper in sorted(set(c.ages)):
        if upper>lower+1e-12:
            for fraction in fractions:
                age=lower+fraction*(upper-lower);active=active_populations(c,age)
                allowed=[p for p in active if outgroup is None or not(c.masks[p]&(1<<outgroup))]
                for a in allowed:
                    for b in allowed:
                        if a!=b:events.append(dict(source=a,dest=b,time=float(age),
                            recipient_mask=int(c.masks[a]),donor_mask=int(c.masks[b]),
                            epoch_lower=float(lower),epoch_upper=float(upper)))
        lower=upper
    return events


def topology_prior(n,outgroup=None):
    if outgroup is None:return rooted_trees(tuple(range(n)))
    if outgroup!=n-1:raise ValueError('Use last unit as the fixed outgroup')
    return tuple(canonical((t,outgroup)) for t in rooted_trees(tuple(range(n-1))))
