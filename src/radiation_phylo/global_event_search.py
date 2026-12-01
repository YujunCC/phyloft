"""Bounded whole-source search for a shared, time-compatible population DAG."""
from dataclasses import asdict
from itertools import combinations
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.optimize import minimize_scalar
from .coherent_history import canonical,leaves,nodes,replace
from .global_event_smc import global_chart,dna_distance,active_branches,Pulse,source_likelihood


def unit_distances(blocks,mapping):
    mapping=np.asarray(mapping,int);k=int(mapping.max())+1;matrices=[]
    for dna in blocks:
        d=dna_distance(dna);a=np.zeros((k,k))
        for i in range(k):
            for j in range(i):
                v=float(np.mean(d[np.ix_(mapping==i,mapping==j)]));a[i,j]=a[j,i]=v
        positive=a[a>0];a/=float(np.median(positive)) if len(positive) else 1.
        matrices.append(a)
    return np.array(matrices)


def average_tree(distance):
    n=len(distance);z=linkage(squareform(distance,checks=False),method='average');trees={i:i for i in range(n)}
    for j,row in enumerate(z):trees[n+j]=canonical((trees[int(row[0])],trees[int(row[1])]))
    return trees[2*n-2]


def chart_from_distances(tree,distance,scale=1.):
    heights={};ages=[];reference=max(float(np.max(distance)),1e-6)
    for node in nodes(tree):
        if isinstance(node,int):heights[node]=0.;continue
        a,b=node;estimate=float(np.mean(distance[np.ix_(leaves(a),leaves(b))]))/reference*1.5*scale
        h=max(estimate,max(heights[a],heights[b])+.008*scale);heights[node]=h;ages.append(h)
    return global_chart(tree,ages)


def nni_neighbors(tree):
    result=set()
    for node in nodes(tree):
        if isinstance(node,int):continue
        for side in (0,1):
            child,other=node[side],node[1-side]
            if isinstance(child,int):continue
            for keep in (0,1):result.add(replace(tree,node,(child[keep],(child[1-keep],other))))
    result.discard(canonical(tree));return sorted(result,key=str)


def event_candidates(c,source_distances,*,budget=24,fractions=(.31,.69)):
    """Rank time-valid exchanges by source-specific tree-distance residuals."""
    n=len(c.ages)+1;expected=np.zeros((n,n))
    for pair,t in zip(c.children,c.ages):
        a=[i for i in range(n) if c.masks[pair[0]]&(1<<i)];b=[i for i in range(n) if c.masks[pair[1]]&(1<<i)]
        expected[np.ix_(a,b)]=t;expected[np.ix_(b,a)]=t
    mean_distance=source_distances.mean(0);factor=np.sum(expected*mean_distance)/max(np.sum(mean_distance**2),1e-12)
    residual=np.maximum(expected[None]-factor*source_distances,0).max(0)
    candidates=[];lower=0.;universe=0
    for upper in np.unique(c.ages):
        for f in fractions:
            time=float(lower+f*(upper-lower));active=sorted(active_branches(c,time));universe+=len(active)*(len(active)-1)
            for a,b in combinations(active,2):
                ia=[i for i in range(n) if c.masks[a]&(1<<i)];ib=[i for i in range(n) if c.masks[b]&(1<<i)]
                # A mean prevents a large clade winning merely by having more tips.
                rank=float(residual[np.ix_(ia,ib)].mean())
                candidates.append((rank,Pulse(c.masks[a],c.masks[b],time,.5)))
        lower=float(upper)
    candidates.sort(key=lambda r:(-r[0],r[1].recipient_mask,r[1].donor_mask,r[1].time))
    # Allocate endpoints before extra times, so one branch pair cannot consume the screen.
    selected=[];used=set()
    for rank,event in candidates:
        pair=(event.recipient_mask,event.donor_mask)
        if pair not in used:
            used.add(pair);selected.append((rank,event))
        if len(selected)>=max(1,budget//4):break
    expanded=[]
    for rank,event in selected:
        times=[e.time for r,e in candidates if e.recipient_mask==event.recipient_mask and e.donor_mask==event.donor_mask]
        # Both early and late representatives within the branches' overlap.
        for time in [min(times),max(times)]:
            for a,b in [(event.recipient_mask,event.donor_mask),(event.donor_mask,event.recipient_mask)]:
                expanded.append(dict(rank=rank,event=Pulse(a,b,time,.5)))
    return expanded[:budget],universe


def evaluate_history(c,blocks,mapping,pulses=(),*,particles=128,seed=1,scales=None,mutation_bounds=(.0001,.1),mutation_rates=None,time_tilt=1.,occupancy_twist=True,merge_proposal=True,completion_twist=False):
    scales=[1.]*len(blocks) if scales is None else scales;results=[]
    for j,(dna,rate) in enumerate(zip(blocks,scales)):
        results.append(source_likelihood(c,dna,pulses=pulses,sample_populations=mapping,particles=particles,
            seed=seed+1009*j,scale=rate,mutation_bounds=mutation_bounds,
            mutation_rate=None if mutation_rates is None else mutation_rates[j],time_tilt=time_tilt,occupancy_twist=occupancy_twist,merge_proposal=merge_proposal,completion_twist=completion_twist))
    return dict(log_likelihood=float(sum(r['log_likelihood'] for r in results)),sources=results)


def history_record(c,pulses=()):
    ages={int(parent):float(age) for parent,age in zip(c.parents,c.ages)};n=len(c.ages)+1
    return dict(tree=c.tree,ages=[ages[i] for i in range(n,2*n-1)],pulses=[asdict(e) for e in pulses])


def restore_history(record):
    return global_chart(record['tree'],record['ages']),[Pulse(**e) for e in record['pulses']]


def calibrate_mutation_rates(c,blocks,mapping,scales):
    """Pairwise MSC moments supply nuisance-rate starting values, not evidence."""
    mapping=np.asarray(mapping,int);n=len(mapping);t=np.zeros((len(c.ages)+1,)*2)
    for pair,age in zip(c.children,c.ages):
        a=[i for i in range(len(t)) if c.masks[pair[0]]&(1<<i)];b=[i for i in range(len(t)) if c.masks[pair[1]]&(1<<i)]
        t[np.ix_(a,b)]=age;t[np.ix_(b,a)]=age
    result=[]
    for dna,rate in zip(blocks,scales):
        ages=[];different=[];same=[]
        for i in range(n):
            for j in range(i):
                observed=(dna[i]<4)&(dna[j]<4)
                if observed.any():
                    nd=int(np.sum(dna[i,observed]!=dna[j,observed]));different.append(nd);same.append(int(observed.sum())-nd);ages.append(t[mapping[i],mapping[j]])
        ages=np.array(ages);different=np.array(different);same=np.array(same)
        def objective(x):
            u=np.exp(x);p=.75*(1-np.exp(-8/3*u*ages)*rate/(rate+8/3*u));p=p.clip(1e-12,1-1e-12)
            return -float(different@np.log(p)+same@np.log1p(-p))
        fit=minimize_scalar(objective,bounds=(np.log(.0001),np.log(.1)),method='bounded')
        result.append(float(np.exp(fit.x)))
    return result
