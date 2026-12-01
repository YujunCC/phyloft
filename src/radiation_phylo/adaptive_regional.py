"""Exact local-score updates and topology-discriminating quartet completion.

The observation model is unchanged. Added panels distinguish competing trees
and witness the four incident subtrees of poorly covered internal edges.
Neither taxonomic names nor simulated histories enter panel selection.
"""
from itertools import combinations, product
from functools import lru_cache
import math
import time

import numpy as np
from numba import njit

from .coherent_history import canonical, leaves
from .regional_backbone import QuartetEvidence, root_on_outgroup, topology_neighbors


@lru_cache(maxsize=180000)
def split_masks(tree):
    """Internal unrooted splits as arbitrary-width Python bit sets."""
    n=len(leaves(tree));masks=[]
    def visit(t):
        if isinstance(t,int):return 1<<t
        mask=visit(t[0])|visit(t[1])
        if 1<mask.bit_count()<n-1:masks.append(mask)
        return mask
    total=visit(tree)
    result=tuple(sorted({min(m,total^m) for m in masks}))
    if len(result)!=n-3:raise ValueError('Resolved binary tree required')
    return result


def encoded_splits(trees,n):
    words=(n+63)//64
    result=np.zeros((len(trees),n-3,words),np.uint64)
    for i,t in enumerate(trees):
        for j,m in enumerate(split_masks(t)):
            for w in range(words):result[i,j,w]=(m>>(64*w))&((1<<64)-1)
    return result


@njit(cache=True)
def _code(splits,q):
    for k in range(len(splits)):
        a=(splits[k,q[0]//64]>>np.uint64(q[0]%64))&np.uint64(1)
        b=(splits[k,q[1]//64]>>np.uint64(q[1]%64))&np.uint64(1)
        c=(splits[k,q[2]//64]>>np.uint64(q[2]%64))&np.uint64(1)
        d=(splits[k,q[3]//64]>>np.uint64(q[3]%64))&np.uint64(1)
        if a+b+c+d==2:return 0 if a==b else 1 if a==c else 2
    return -1


@njit(cache=True)
def code_vectors(splits,quartets):
    result=np.empty((len(splits),len(quartets)),np.int8)
    for i in range(len(splits)):
        for j in range(len(quartets)):result[i,j]=_code(splits[i],quartets[j])
    return result


@njit(cache=True)
def full_scores(splits,quartets,values):
    result=np.zeros(len(splits))
    for i in range(len(splits)):
        for j in range(len(quartets)):
            code=_code(splits[i],quartets[j])
            if code<0:raise ValueError('Unresolved quartet')
            result[i]+=values[j,code]
    return result


@njit(cache=True)
def delta_scores(added,counts,quartets,values,base_codes,base_score):
    """A changed quartet must be resolved by a newly added split.

    Shared splits resolve the same relationship in both trees. Testing only
    new splits therefore gives the exact objective difference for NNI or SPR.
    """
    result=np.full(len(added),base_score)
    for i in range(len(added)):
        for j in range(len(quartets)):
            code=_code(added[i,:counts[i]],quartets[j])
            if code>=0 and code!=base_codes[j]:
                result[i]+=values[j,code]-values[j,base_codes[j]]
    return result


class IncrementalScorer:
    def __init__(self,evidence):
        self.evidence=evidence;self.cache={};self.full_evaluations=0;self.delta_evaluations=0

    def score_many(self,trees,base=None):
        fresh=list(dict.fromkeys(t for t in trees if t not in self.cache))
        if fresh:
            e=self.evidence
            if base is None:
                values=full_scores(encoded_splits(fresh,e.n),e.quartets,e.centered)
                self.full_evaluations+=len(fresh)
            else:
                self.score_many([base]);base_masks=set(split_masks(base))
                differences=[tuple(m for m in split_masks(t) if m not in base_masks) for t in fresh]
                counts=np.array(list(map(len,differences)),np.int64)
                added=np.zeros((len(fresh),max(counts.max(),1),(e.n+63)//64),np.uint64)
                for i,masks in enumerate(differences):
                    for j,m in enumerate(masks):
                        for w in range(added.shape[2]):added[i,j,w]=(m>>(64*w))&((1<<64)-1)
                codes=code_vectors(encoded_splits([base],e.n),e.quartets)[0]
                values=delta_scores(added,counts,e.quartets,e.centered,codes,self.cache[base])
                self.delta_evaluations+=len(fresh)
            self.cache.update(zip(fresh,map(float,values)))
        return np.array([self.cache[t] for t in trees])

    def append(self,quartets,log_evidence):
        """Update every cached tree using only newly computed local evidence."""
        e=self.evidence;quartets=np.asarray(quartets,int);log_evidence=np.asarray(log_evidence,float)
        combined=QuartetEvidence(e.n,np.concatenate((e.quartets,quartets)),
            np.concatenate((e.log_evidence,log_evidence)),e.outgroup)
        centered=log_evidence-log_evidence.max(axis=1,keepdims=True)
        trees=list(self.cache)
        for start in range(0,len(trees),256):
            batch=trees[start:start+256]
            extra=full_scores(encoded_splits(batch,e.n),quartets,centered)
            for t,v in zip(batch,extra):self.cache[t]+=float(v)
        self.evidence=combined


@lru_cache(maxsize=180000)
def _minimum(tree):
    return tree if isinstance(tree,int) else min(_minimum(tree[0]),_minimum(tree[1]))


def _join(a,b):
    return (a,b) if _minimum(a)<_minimum(b) else (b,a)


def _replace(tree,target,value):
    if tree==target:return value
    if isinstance(tree,int):return tree
    a=_replace(tree[0],target,value);b=_replace(tree[1],target,value)
    return tree if a is tree[0] and b is tree[1] else _join(a,b)


@lru_cache(maxsize=64)
def fast_neighbors(tree,outgroup):
    """Identical NNI/SPR candidates, sharing pruned trees and canonical subtrees."""
    tree=root_on_outgroup(tree,outgroup);ingroup=next(c for c in tree if c!=outgroup)
    records=[]
    def visit(t,path):
        if isinstance(t,int):mask=1<<t
        else:mask=visit(t[0],path+(0,))|visit(t[1],path+(1,))
        records.append((t,mask,path));return mask
    visit(ingroup,())
    result=set()
    # NNI moves involving the ingroup root are included by recipient regrafts.
    # Keep the explicit NNI set so this is exactly the previous search space.
    from .global_event_search import nni_neighbors
    result.update(nni_neighbors(ingroup))
    for recipient,mask,path in records:
        if not path:continue
        ancestors=[];current=ingroup
        for side in path:ancestors.append((current,side));current=current[side]
        reduced=ancestors[-1][0][1-ancestors[-1][1]]
        for parent,side in reversed(ancestors[:-1]):reduced=_join(reduced,parent[1-side])
        for donor,donor_mask,_ in records:
            if not mask&donor_mask:
                result.add(_replace(reduced,donor,_join(recipient,donor)))
    result.discard(ingroup)
    return tuple(sorted((_join(outgroup,t) for t in result),key=str))


def search(evidence,starts,*,scorer=None,rounds=32,progress=None):
    """Same NNI/SPR objective as the original bridge, with exact delta scores."""
    start_time=time.perf_counter();scorer=IncrementalScorer(evidence) if scorer is None else scorer
    if scorer.evidence is not evidence:raise ValueError('Scorer and evidence must describe the same panel')
    starts=list(dict.fromkeys(root_on_outgroup(t,evidence.outgroup) for t in starts))
    if not starts or rounds<1:raise ValueError('Starting trees and positive round budget required')
    if any(sorted(leaves(t))!=list(range(evidence.n)) for t in starts):raise ValueError('All tips must occur once')
    scorer.score_many(starts);traces=[];finals=[]
    for index,tree in enumerate(starts):
        value=scorer.cache[tree];trace=[]
        for step in range(rounds):
            proposed=fast_neighbors(tree,evidence.outgroup)
            scorer.score_many(proposed,base=tree)
            winner=max([tree,*proposed],key=lambda t:(scorer.cache[t],str(t)))
            gain=scorer.cache[winner]-value
            trace.append(dict(round=step+1,neighbors=len(proposed),gain=gain))
            if gain<=1e-8:break
            tree=winner;value=scorer.cache[tree]
        finals.append(tree);traces.append(dict(start=index,score=value,trace=trace,
            stopped='local_convergence' if trace[-1]['gain']<=1e-8 else 'round_budget'))
        if progress:progress(index+1,len(starts),value)
    best_value=max(scorer.cache[t] for t in finals)
    tied=sorted([t for t,s in scorer.cache.items() if abs(s-best_value)<=1e-7],key=str)
    # Retain diverse high-scoring alternatives for panel selection; the scores
    # are composite evidence, with no posterior-probability interpretation.
    elites=sorted(scorer.cache,key=lambda t:(-scorer.cache[t],str(t)))[:24]
    return dict(tree=tied[0],ties=tied,score=best_value,starts=len(starts),
        evaluated=len(scorer.cache),trace=traces,seconds=time.perf_counter()-start_time,
        full_evaluations=scorer.full_evaluations,delta_evaluations=scorer.delta_evaluations,
        elite_trees=elites,objective='sum of integrated linked-region quartet log evidences',
        search='multi-start NNI/SPR with exact changed-split score updates'),scorer


def edge_groups(tree):
    """Four disjoint adjacent subtrees for every internal unrooted edge."""
    adjacency={};counter=[-1]
    def build(t):
        if isinstance(t,int):adjacency.setdefault(t,[]);return t
        children=[build(v) for v in t];node=counter[0];counter[0]-=1;adjacency[node]=children
        for c in children:adjacency[c].append(node)
        return node
    root=build(canonical(tree));a,b=adjacency.pop(root)
    adjacency[a].remove(root);adjacency[b].remove(root);adjacency[a].append(b);adjacency[b].append(a)
    def component(v,parent):
        if v>=0:return (v,)
        return tuple(sorted(i for c in adjacency[v] if c!=parent for i in component(c,v)))
    result=[]
    for u in sorted(adjacency):
        if u>=0:continue
        for v in sorted(adjacency[u]):
            if v>=0 or u>=v:continue
            groups=[component(x,u) for x in adjacency[u] if x!=v]
            groups += [component(x,v) for x in adjacency[v] if x!=u]
            result.append(tuple(sorted(groups)))
    return sorted(result)


def select_completion(evidence,trees,*,budget=96,seed=611061,edge_replicates=3):
    """Cover unresolved tree comparisons and the neighborhoods of internal edges."""
    trees=list(dict.fromkeys(canonical(t) for t in trees))[:24]
    if not trees or budget<1:raise ValueError('Competing trees and positive budget required')
    existing=set(map(tuple,evidence.quartets));rng=np.random.default_rng(seed);pool=set()
    # Build a bounded pool from actual edge neighborhoods rather than scanning
    # O(n^4) quartets. Include several witnesses for rare singleton components.
    all_groups=[edge_groups(t) for t in trees[:8]];focal=all_groups[0]
    for groups in all_groups:
        for edge in groups:
            size=math.prod(map(len,edge))
            if size<=12:
                pool.update(tuple(sorted(q)) for q in product(*edge))
            else:
                for _ in range(12):pool.add(tuple(sorted(int(rng.choice(g)) for g in edge)))
    pool=sorted(pool-existing)
    if not pool:return np.empty((0,4),int),dict(added=0,reason='all_edge_witnesses_observed')
    candidates=np.array(pool,int)
    codes=code_vectors(encoded_splits(trees,evidence.n),candidates)
    pairs=list(combinations(range(len(trees)),2))
    discord=np.array([codes[a]!=codes[b] for a,b in pairs],bool).T if pairs else np.zeros((len(pool),0),bool)
    witness=np.zeros((len(pool),len(focal)),bool);existing_count=[]
    for j,groups in enumerate(focal):
        membership={v:i for i,g in enumerate(groups) for v in g}
        witness[:,j]=np.array([len({membership[int(v)] for v in q})==4 for q in candidates])
        existing_count.append(sum(len({membership[int(v)] for v in q})==4 for q in evidence.quartets))
    deficit=np.maximum(edge_replicates-np.array(existing_count),0)
    uncovered=np.ones(len(pairs),bool);chosen=[];available=np.ones(len(pool),bool)
    # Resolve competing topologies first, while preserving direct edge witnesses.
    for _ in range(min(budget,len(pool))):
        pair_gain=discord[:,uncovered].sum(1) if uncovered.any() else np.zeros(len(pool))
        edge_gain=witness[:,deficit>0].sum(1) if np.any(deficit>0) else np.zeros(len(pool))
        gain=pair_gain+edge_gain
        gain[~available]=-1
        if gain.max()<=0:break
        best=int(np.argmax(gain));chosen.append(best);available[best]=False
        uncovered &= ~discord[best];deficit=np.maximum(deficit-witness[best],0)
    # Further replicate informative comparisons rather than repeatedly choosing
    # panels about one large clade. Replicate counts reduce redundant choices.
    pair_counts=discord[chosen].sum(0) if chosen else np.zeros(len(pairs))
    occupancy=np.bincount(candidates[chosen].ravel(),minlength=evidence.n) if chosen else np.zeros(evidence.n)
    while len(chosen)<min(budget,len(pool)):
        gain=(discord/(1+pair_counts)[None,:]).sum(1) if pairs else np.zeros(len(pool))
        gain += .01/(1+occupancy[candidates].sum(1))
        gain[~available]=-1
        best=int(np.argmax(gain));chosen.append(best);available[best]=False
        pair_counts+=discord[best]
        occupancy[candidates[best]]+=1
    q=candidates[chosen]
    return q,dict(added=len(q),pool=len(pool),competing_trees=len(trees),tree_pairs=len(pairs),
        distinguishable_pairs=int(np.any(discord,axis=0).sum()) if pairs else 0,
        distinguished_pairs=int(np.any(discord[chosen],axis=0).sum()) if pairs else 0,
        edge_witnesses_before=existing_count,edge_deficit_after=deficit.tolist(),
        selection='competing-topology pair coverage and incident-subtree edge witnesses')
