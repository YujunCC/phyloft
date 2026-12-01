"""Whole-source particle likelihoods for large, shared, multi-pulse histories.

Particles track live coalescent lineages and normalized JC69 partials.
Sequence-guided pair proposals have an exact target/proposal correction.
Resampling acts on complete source genealogies, never on independent sites.
"""
from dataclasses import dataclass
import numpy as np
from numba import njit
import networkx as nx
from .coherent_history import canonical,leaves
from .shared_event_history import compress_dna


@dataclass(frozen=True)
class GlobalChart:
    tree:object
    children:np.ndarray
    ages:np.ndarray
    parents:np.ndarray
    masks:tuple


@dataclass(frozen=True)
class Pulse:
    recipient_mask:int
    donor_mask:int
    time:float
    gamma:float=.5


def global_chart(tree,ages):
    tree=canonical(tree);n=len(leaves(tree));children=[];masks=[1<<i for i in range(n)]
    if sorted(leaves(tree))!=list(range(n)):raise ValueError('Contiguous population identifiers required')
    def visit(t):
        if isinstance(t,int):return t
        a,b=visit(t[0]),visit(t[1]);children.append((a,b));masks.append(masks[a]|masks[b]);return n+len(children)-1
    visit(tree);times=np.asarray(ages,float)
    if times.shape!=(n-1,) or np.any(times<=0) or not np.isfinite(times).all():raise ValueError('Positive postorder ages required')
    for j,pair in enumerate(children):
        if any(k>=n and times[j]<=times[k-n] for k in pair):raise ValueError('Parent ages must exceed child ages')
    order=np.argsort(times,kind='stable')
    return GlobalChart(tree,np.asarray(children,np.int32)[order],times[order],np.arange(n,2*n-1,dtype=np.int32)[order],tuple(masks))


def active_branches(c,time):
    active=set(range(len(c.ages)+1))
    for pair,age,parent in zip(c.children,c.ages,c.parents):
        if age>time:break
        active.difference_update(map(int,pair));active.add(int(parent))
    return active


def pulse_arrays(c,pulses):
    lookup={m:i for i,m in enumerate(c.masks)};result=[]
    for e in sorted(pulses,key=lambda e:e.time):
        if e.recipient_mask not in lookup or e.donor_mask not in lookup:raise ValueError('Pulse endpoints must be backbone branches')
        a,b=lookup[e.recipient_mask],lookup[e.donor_mask];active=active_branches(c,e.time)
        if a==b or a not in active or b not in active or e.time<=0 or not 0<=e.gamma<=1:raise ValueError('Invalid contemporaneous pulse')
        if np.any(np.isclose(c.ages,e.time,rtol=0,atol=1e-12)):raise ValueError('Pulse must be inside a population epoch')
        result.append((a,b,e.time,e.gamma))
    if len(result)>1 and np.any(np.diff([r[2] for r in result])<1e-10):raise ValueError('Use distinct pulse times')
    return np.asarray(result,float).reshape(-1,4)


def network_graph(c,pulses=()):
    """One time-compatible DAG, including consecutive events on the same branch."""
    pulse_arrays(c,pulses);n=len(c.ages)+1;age={i:0. for i in range(n)}
    age.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
    parent={int(ch):int(pa) for pair,pa in zip(c.children,c.parents) for ch in pair}
    lookup={m:i for i,m in enumerate(c.masks)};insert={i:[] for i in parent};g=nx.DiGraph()
    for i in range(2*n-1):g.add_node(i,age=age[i],leaf=i if i<n else None)
    for j,e in enumerate(sorted(pulses,key=lambda e:e.time)):
        for kind,mask in [('recipient',e.recipient_mask),('donor',e.donor_mask)]:
            node=f'{kind}.{j}';g.add_node(node,age=e.time,leaf=None,event=j,kind=kind)
            insert[lookup[mask]].append((e.time,node))
        g.add_edge(f'donor.{j}',f'recipient.{j}',kind='pulse',gamma=e.gamma,event=j)
    for child,pa in parent.items():
        chain=[pa]+[node for _,node in sorted(insert[child],reverse=True)]+[child]
        g.add_edges_from((a,b,dict(kind='descent')) for a,b in zip(chain,chain[1:]))
    if not nx.is_directed_acyclic_graph(g):raise ArithmeticError('History is not a directed acyclic graph')
    return g


def dna_distance(dna):
    n=len(dna);d=np.zeros((n,n));valid=[];unknown=[]
    for i in range(n):
        for j in range(i):
            keep=(dna[i]<4)&(dna[j]<4)
            if keep.any():
                p=float(np.mean(dna[i,keep]!=dna[j,keep]));v=-.75*np.log(max(1-4*p/3,1e-6));valid.append(v)
                d[i,j]=d[j,i]=v
            else:unknown.append((i,j))
    default=float(np.median(valid)) if valid else 0.
    for i,j in unknown:d[i,j]=d[j,i]=default
    return d


@njit(cache=True)
def _star_future(phi,birth,k,mu,time,counts,pattern_rates):
    if k==1:return 0.
    result=0.
    for s in range(len(counts)):
        logv=np.zeros(4)
        for i in range(k):
            d=np.exp(-4/3*mu*pattern_rates[s]*(time-birth[i]))
            for a in range(4):logv[a]+=np.log(max(d*phi[i,s,a]+1-d,1e-300))
        maximum=np.max(logv)
        result+=counts[s]*(maximum+np.log(np.exp(logv-maximum).sum())-np.log(4.))
    return result


@njit(cache=True)
def _particle_likelihood(pc,pt,pp,events,sample_pop,patterns,counts,distance,nparticles,seed,
        mutation_lo,mutation_hi,fixed_mu,scale,resample_threshold,pair_tilt,defensive,time_tilt,occupancy_twist,merge_proposal,completion_twist,pattern_rates):
    np.random.seed(seed);n=len(sample_pop);ns=len(patterns);m=nparticles;npop=len(pt)+1
    phi=np.empty((m,n,ns,4));present=np.empty((m,n,ns),np.bool_)
    pops=np.empty((m,n),np.int32);birth=np.zeros((m,n));sizes=np.ones((m,n))
    distances=np.empty((m,n,n));now=np.zeros(m);epoch=np.zeros(m,np.int32);pulse_index=np.zeros(m,np.int32)
    mu=np.empty(m);weights=np.full(m,-np.log(m));future=np.zeros(m);constant=0.
    local_occupancy=occupancy_twist and not completion_twist
    # Exact occupancy twist: each observed column pays its stationary root
    # probability once. Future overlap factors telescope, removing the huge
    # temporary advantage of merging well-covered subtrees earlier.
    for s in range(ns):
        observations=np.sum(patterns[s]<4)
        constant-=counts[s]*np.log(4.)*((1 if observations else 0) if local_occupancy else observations)
    flat=distance.ravel();positive=flat[flat>0];unit=np.median(positive) if len(positive) else 1.
    for p in range(m):
        mu[p]=fixed_mu if fixed_mu>=0 else np.exp(np.log(mutation_lo)+np.random.random()*np.log(mutation_hi/mutation_lo))
        pops[p]=sample_pop;distances[p]=distance
        for i in range(n):
            for s in range(ns):
                present[p,i,s]=patterns[s,i]<4
                for a in range(4):phi[p,i,s,a]=1. if patterns[s,i]==4 else (4. if patterns[s,i]==a else 0.)
        if completion_twist:
            future[p]=_star_future(phi[p],birth[p],n,mu[p],pt[-1]+1/scale,counts,pattern_rates);weights[p]+=future[p]
    maximum=np.max(weights);initial=maximum+np.log(np.exp(weights-maximum).sum());weights-=initial
    logz=constant+initial;resamples=0;miness=float(m);trace=np.empty(n-1);k=n
    for stage in range(n-1):
        for p in range(m):
            while True:
                while epoch[p]<len(pt) and pt[epoch[p]]<=now[p]+1e-13:
                    a,b=pc[epoch[p]];parent=pp[epoch[p]]
                    for i in range(k):
                        if pops[p,i]==a or pops[p,i]==b:pops[p,i]=parent
                    epoch[p]+=1
                while pulse_index[p]<len(events) and events[pulse_index[p],2]<=now[p]+1e-13:
                    a,b,_,gamma=events[pulse_index[p]]
                    for i in range(k):
                        if pops[p,i]==int(a) and np.random.random()<gamma:pops[p,i]=int(b)
                    pulse_index[p]+=1
                boundary=pt[epoch[p]] if epoch[p]<len(pt) else np.inf
                if pulse_index[p]<len(events):boundary=min(boundary,events[pulse_index[p],2])
                rate=0;minimum_distance=np.inf
                for a in range(k):
                    for b in range(a+1,k):
                        if pops[p,a]==pops[p,b]:
                            rate+=1;minimum_distance=min(minimum_distance,distances[p,a,b])
                if rate==0:
                    if not np.isfinite(boundary):raise ArithmeticError('Disconnected populations')
                    now[p]=boundary;continue
                target_rate=rate*scale
                # Constant-site conservation supplies an inexpensive waiting-time guide.
                # Censored waits at population/pulse boundaries are corrected as well.
                proposal_rate=target_rate+time_tilt*2*mu[p]*np.sum(counts*pattern_rates)
                wait=-np.log(max(np.random.random(),1e-15))/proposal_rate
                if now[p]+wait>=boundary:
                    weights[p]+=(proposal_rate-target_rate)*(boundary-now[p]);now[p]=boundary;continue
                weights[p]+=(proposal_rate-target_rate)*wait+np.log(target_rate/proposal_rate)
                pair_scores=np.full((k,k),-np.inf);maximum_score=-np.inf
                for a in range(k):
                    for b in range(a+1,k):
                        if pops[p,a]!=pops[p,b]:continue
                        value=-pair_tilt*(distances[p,a,b]-minimum_distance)/unit
                        if merge_proposal:
                            value=0.
                            for s in range(ns):
                                da=np.exp(-4/3*mu[p]*pattern_rates[s]*(now[p]+wait-birth[p,a]));db=np.exp(-4/3*mu[p]*pattern_rates[s]*(now[p]+wait-birth[p,b]))
                                z=0.
                                for state in range(4):z+=(da*phi[p,a,s,state]+1-da)*(db*phi[p,b,s,state]+1-db)/4
                                value+=counts[s]*(np.log(max(z,1e-300))-(np.log(4.) if occupancy_twist and present[p,a,s] and present[p,b,s] else 0.))
                        pair_scores[a,b]=value;maximum_score=max(maximum_score,value)
                total=0.
                for a in range(k):
                    for b in range(a+1,k):
                        if pops[p,a]==pops[p,b]:total+=np.exp(pair_scores[a,b]-maximum_score)
                now[p]+=wait;u=np.random.random();cumulative=0.;aa=-1;bb=-1;probability=0.
                for a in range(k):
                    for b in range(a+1,k):
                        if pops[p,a]==pops[p,b]:
                            q=defensive/rate+(1-defensive)*np.exp(pair_scores[a,b]-maximum_score)/total
                            cumulative+=q
                            if aa<0 and u<cumulative:aa=a;bb=b;probability=q
                if aa<0:raise ArithmeticError('Pair proposal lost normalization')
                increment=-np.log(rate*probability)
                for s in range(ns):
                    da=np.exp(-4/3*mu[p]*pattern_rates[s]*(now[p]-birth[p,aa]));db=np.exp(-4/3*mu[p]*pattern_rates[s]*(now[p]-birth[p,bb]))
                    z=0.
                    for a in range(4):
                        v=(da*phi[p,aa,s,a]+1-da)*(db*phi[p,bb,s,a]+1-db)
                        phi[p,aa,s,a]=v;z+=v/4
                    z=max(z,1e-300)
                    increment+=counts[s]*(np.log(z)-(np.log(4.) if local_occupancy and present[p,aa,s] and present[p,bb,s] else 0.))
                    present[p,aa,s]=present[p,aa,s] or present[p,bb,s]
                    for a in range(4):phi[p,aa,s,a]/=z
                weights[p]+=increment;birth[p,aa]=now[p]
                sa,sb=sizes[p,aa],sizes[p,bb]
                for i in range(k):
                    if i!=aa and i!=bb:
                        d=(sa*distances[p,aa,i]+sb*distances[p,bb,i])/(sa+sb)
                        distances[p,aa,i]=distances[p,i,aa]=d
                sizes[p,aa]=sa+sb
                if bb!=k-1:
                    phi[p,bb]=phi[p,k-1];present[p,bb]=present[p,k-1]
                    birth[p,bb]=birth[p,k-1];sizes[p,bb]=sizes[p,k-1];pops[p,bb]=pops[p,k-1]
                    for i in range(k):distances[p,bb,i]=distances[p,k-1,i]
                    for i in range(k):distances[p,i,bb]=distances[p,i,k-1]
                distances[p,aa,aa]=0.
                if completion_twist:
                    value=_star_future(phi[p],birth[p],k-1,mu[p],max(pt[-1]+1/scale,now[p]+1/scale),counts,pattern_rates)
                    weights[p]+=value-future[p];future[p]=value
                break
        k-=1;maximum=np.max(weights);total=np.exp(weights-maximum).sum();normalizer=maximum+np.log(total)
        logz+=normalizer;weights-=normalizer;w=np.exp(weights);ess=1/np.sum(w*w);trace[stage]=ess;miness=min(miness,ess)
        if stage<n-2 and ess<resample_threshold*m:
            indices=np.empty(m,np.int32);u=np.random.random()/m;j=0;cumulative=w[0]
            for p in range(m):
                while j<m-1 and cumulative<u+p/m:j+=1;cumulative+=w[j]
                indices[p]=j
            phi=phi[indices].copy();present=present[indices].copy()
            pops=pops[indices].copy();birth=birth[indices].copy();sizes=sizes[indices].copy()
            distances=distances[indices].copy();now=now[indices].copy();epoch=epoch[indices].copy()
            pulse_index=pulse_index[indices].copy();mu=mu[indices].copy();future=future[indices].copy();weights[:]=-np.log(m);resamples+=1
    return logz,miness,trace[-1],resamples,np.sum(np.exp(weights)*mu),trace


def source_likelihood(c,dna,*,pulses=(),sample_populations=None,particles=256,seed=1,
        mutation_bounds=(.0001,.1),mutation_rate=None,scale=1.,resample_threshold=.5,pair_tilt=3.,defensive=.2,time_tilt=1.,occupancy_twist=True,merge_proposal=True,completion_twist=False,site_rate_multipliers=None):
    dna=np.asarray(dna,np.uint8);n=len(dna);nunit=len(c.ages)+1
    if dna.ndim!=2 or n<2 or not np.isin(dna,[0,1,2,3,4]).all():raise ValueError('Aligned DNA required')
    mapping=np.arange(n,dtype=np.int32) if sample_populations is None else np.asarray(sample_populations,np.int32)
    if mapping.shape!=(n,) or np.any(mapping<0) or np.any(mapping>=nunit):raise ValueError('Valid sample-to-population mapping required')
    if particles<2 or scale<=0 or not 0<defensive<=1 or min(pair_tilt,time_tilt)<0 or not 0<=resample_threshold<=1:raise ValueError('Invalid particle configuration')
    lo,hi=mutation_bounds
    if not 0<lo<=hi or mutation_rate is not None and mutation_rate<0:raise ValueError('Valid mutation rates required')
    if site_rate_multipliers is None:
        patterns,counts=compress_dna(dna[None]);counts=counts[0];pattern_rates=np.ones(len(patterns))
    else:
        factors=np.asarray(site_rate_multipliers,float)
        if factors.shape!=(dna.shape[1],) or not np.isfinite(factors).all() or np.any(factors<0):raise ValueError('One nonnegative finite rate multiplier per aligned column required')
        pp=[];cc=[];rr=[]
        for factor in np.unique(factors):
            p,v=compress_dna(dna[:,factors==factor][None]);pp.append(p);cc.append(v[0]);rr.extend([factor]*len(p))
        patterns=np.concatenate(pp);counts=np.concatenate(cc);pattern_rates=np.asarray(rr,float)
    events=pulse_arrays(c,pulses)
    if np.all((dna<4).sum(0)<=1):
        mean_mu=(hi-lo)/np.log(hi/lo) if hi>lo else lo
        return dict(log_likelihood=float(-(dna<4).sum()*np.log(4)),particles=particles,seed=seed,
            minimum_ess=float(particles),final_ess=float(particles),resampling_steps=0,
            mean_mutation_rate=float(mean_mu if mutation_rate is None else mutation_rate),
            ess_trace=np.full(n-1,float(particles)),patterns=len(patterns),samples=n,populations=nunit,
            events=len(events),analytical_marginal=True)
    value,minimum,final,resamples,mean_mu,trace=_particle_likelihood(c.children,c.ages,c.parents,events,mapping,patterns,counts,
        dna_distance(dna),particles,seed,float(lo),float(hi),-1. if mutation_rate is None else float(mutation_rate),
        float(scale),float(resample_threshold),float(pair_tilt),float(defensive),float(time_tilt),bool(occupancy_twist),bool(merge_proposal),bool(completion_twist),pattern_rates)
    return dict(log_likelihood=float(value),particles=particles,seed=seed,minimum_ess=float(minimum),final_ess=float(final),
        resampling_steps=int(resamples),mean_mutation_rate=float(mean_mu),ess_trace=trace,patterns=len(patterns),
        samples=n,populations=nunit,events=len(events))
