"""Connect source-specific ROEF hypotheses to an unchanged quartet objective.

Taxonomic labels are deliberately absent. Blocks control repeated observations;
identical measured sequences can share a display leaf without merging blocks.
The numeric origin used to draw an unrooted tree is not a biological outgroup.
"""
from itertools import combinations, product
import time
import numpy as np
from .coherent_history import canonical, leaves, newick
from .regional_backbone import root_on_outgroup
from .adaptive_regional import IncrementalScorer, split_masks
from .global_event_search import nni_neighbors, average_tree


def block_representatives(x, populations, minimum_bases=20):
    x=np.asarray(x);g=np.asarray(populations).astype(str)
    if x.ndim!=2 or len(g)!=len(x):raise ValueError('One block per observation required')
    chosen=[]
    for block in sorted(set(g)):
        ids=np.flatnonzero(g==block)
        # A real measured sequence, never a majority-consensus synthetic plant.
        i=max(ids,key=lambda j:(int((x[j]<4).sum()),-int(j)))
        if (x[i]<4).sum()>=minimum_bases:chosen.append(int(i))
    return np.asarray(chosen,int)


def identical_observation_groups(x):
    """Only exact equality, including the missingness pattern, is collapsed."""
    groups={}
    for i,row in enumerate(np.asarray(x,dtype=np.uint8)):
        groups.setdefault(row.tobytes(),[]).append(i)
    return list(groups.values())


def observed_distances(x):
    x=np.asarray(x);n=len(x);d=np.zeros((n,n));overlap=np.zeros((n,n),int)
    for i in range(n):
        valid=(x[i]<4)&(x<4);calls=valid.sum(1);diff=((x[i]!=x)&valid).sum(1)
        d[i]=np.divide(diff,calls,out=np.full(n,np.nan),where=calls>0);overlap[i]=calls
    finite=d[np.isfinite(d)&(d>0)];fill=float(finite.max()) if len(finite) else 1.
    d=np.nan_to_num(d,nan=fill);np.fill_diagonal(d,0)
    return d,overlap


def starting_trees(x):
    """Distances initialize search; frozen integrated likelihood selects moves."""
    from Bio.Phylo.TreeConstruction import DistanceTreeConstructor,DistanceMatrix
    d,_=observed_distances(x);n=len(x)
    phy=DistanceTreeConstructor().nj(DistanceMatrix([str(i) for i in range(n)],
        [d[i,:i+1].tolist() for i in range(n)]))
    phy.root_with_outgroup(next(c for c in phy.get_terminals() if c.name==str(n-1)))
    def visit(c):
        if c.is_terminal():return int(c.name)
        children=[visit(v) for v in c.clades]
        while len(children)>2:children=[canonical((children[0],children[1])),*children[2:]]
        return canonical(tuple(children))
    return list(dict.fromkeys([visit(phy.root),root_on_outgroup(average_tree(d),n-1)]))


def nni_search(evidence, starts, rounds=32, progress=None):
    """Memory-bounded empirical adapter to the frozen exact scoring kernel.

    Keeps the frozen score and all NNI moves, with a stated search budget.
    It does not claim the NNI/SPR benchmark's search coverage at larger n.
    """
    t0=time.perf_counter();scorer=IncrementalScorer(evidence);finals=[];trace=[]
    for si,start in enumerate(starts):
        tree=root_on_outgroup(canonical(start),evidence.outgroup)
        initial=float(scorer.score_many([tree])[0]);value=initial
        for step in range(rounds):
            candidates=list(dict.fromkeys(root_on_outgroup(t,evidence.outgroup)
                for t in nni_neighbors(tree)))
            scorer.score_many(candidates,base=tree)
            best=max([tree,*candidates],key=lambda t:(scorer.cache[t],str(t)))
            gain=scorer.cache[best]-value
            if gain<=1e-8:break
            tree=best;value=scorer.cache[tree]
            if progress:progress(dict(start=si,round=step+1,score=value,gain=gain))
        finals.append(tree);trace.append(dict(start=si,initial_score=initial,score=value,
            rounds=step+1,stopped='local_convergence' if gain<=1e-8 else 'round_budget'))
    best=max(scorer.cache[t] for t in finals)
    ties=sorted((t for t,v in scorer.cache.items() if abs(v-best)<1e-7),key=str)
    elite=sorted(scorer.cache,key=lambda t:(-scorer.cache[t],str(t)))[:8]
    return dict(tree=ties[0],ties=ties[:128],tie_count=len(ties),elite_trees=elite,
        score=best,trace=trace,evaluated=len(scorer.cache),seconds=time.perf_counter()-t0,
        search='two-start full NNI neighborhoods; frozen exact incremental scoring',
        rounds_budget=rounds,root_interpretation='arbitrary drawing origin; root integrated out locally')


def boundary_panels(members, n, *, budget=24, seed=601):
    """Spread witnesses across inside and outside blocks without using names."""
    members=sorted(set(map(int,members)));outside=sorted(set(range(n))-set(members))
    if len(members)<2 or len(outside)<2:return np.empty((0,4),int),np.empty(0,int)
    rng=np.random.default_rng(seed);pool=set()
    count=len(members)*(len(members)-1)//2*len(outside)*(len(outside)-1)//2
    if count<=budget*12:
        pool={tuple(sorted(a+b)) for a in combinations(members,2) for b in combinations(outside,2)}
    else:
        for _ in range(budget*16):
            pool.add(tuple(sorted([*rng.choice(members,2,False),*rng.choice(outside,2,False)])))
    pool=sorted(pool);occupancy=np.zeros(n,int);selected=[]
    for _ in range(min(budget,len(pool))):
        j=min(range(len(pool)),key=lambda j:(sum(occupancy[list(pool[j])]),pool[j]))
        q=pool.pop(j);selected.append(q);occupancy[list(q)]+=1
    codes=[];inside=set(members)
    for q in selected:
        k=[i for i,v in enumerate(q) if v in inside]
        codes.append(0 if k in ([0,1],[2,3]) else 1 if k in ([0,2],[1,3]) else 2)
    return np.array(selected,int),np.array(codes,int)


def boundary_summary(values, target_codes, *, threshold=np.log(3.)):
    """A profile of comparison contexts, not independent-trial significance."""
    v=np.asarray(values,float);codes=np.asarray(target_codes,int)
    if not len(v):return dict(panels=0,support=0,oppose=0,weak=0,median_margin=None)
    alternative=v.copy();alternative[np.arange(len(v)),codes]=-np.inf
    margin=v[np.arange(len(v)),codes]-alternative.max(1)
    return dict(panels=len(v),support=int((margin>=threshold).sum()),
        oppose=int((margin<=-threshold).sum()),weak=int((abs(margin)<threshold).sum()),
        median_margin=float(np.median(margin)),min_margin=float(margin.min()),
        max_margin=float(margin.max()),margins=margin.tolist(),
        threshold=float(threshold),interpretation='comparison contexts; log integrated evidence gap, not posterior or independent replicates')


def expanded_splits(tree, groups, block_ids):
    """Unrooted splits expanded to provenance blocks; never split identical rows."""
    allblocks=set(block_ids);records=[]
    for mask in split_masks(canonical(tree)):
        side={block_ids[j] for i,g in enumerate(groups) if mask&(1<<i) for j in g}
        other=allblocks-side
        if (len(side),sorted(side))>(len(other),sorted(other)):side=other
        records.append(dict(blocks=sorted(side),opposite=sorted(allblocks-side)))
    return records


def split_key(side, universe):
    a=frozenset(side)&frozenset(universe);b=frozenset(universe)-a
    if min(len(a),len(b))<2:return None
    return min(tuple(sorted(a)),tuple(sorted(b)),key=lambda v:(len(v),v))


def matching_splits(records, other_records, universe):
    bank={split_key(v['blocks'],universe) for v in other_records};bank.discard(None)
    return [split_key(v['blocks'],universe) in bank if split_key(v['blocks'],universe) else None for v in records]
