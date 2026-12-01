"""Whole-study topology search using linked-region quartet evidence.

Local evidence contains three integrated sequence likelihoods per quartet.
Distances and pair-model trees provide starts; only the region evidence accepts
topology changes. No global candidate-tree enumeration or shared age fit is used.
"""
from dataclasses import dataclass
from itertools import combinations
import time

import numpy as np

from .coherent_history import canonical, leaves, nodes
from .global_event_search import average_tree, nni_neighbors
from .population_contact_topology import prune_graft


def root_on_outgroup(tree, outgroup):
    """Represent an unrooted binary topology with a specified outgroup edge."""
    tree = canonical(tree)
    if outgroup not in leaves(tree):
        raise ValueError('Outgroup must be an observed tip')
    adjacency = {}; counter = [-1]

    def visit(t):
        if isinstance(t, int):
            adjacency.setdefault(t, [])
            return t
        children = [visit(c) for c in t]
        v = counter[0]; counter[0] -= 1
        adjacency[v] = children
        for c in children:
            adjacency[c].append(v)
        return v

    root = visit(tree)
    a, b = adjacency.pop(root)
    adjacency[a].remove(root); adjacency[b].remove(root)
    adjacency[a].append(b); adjacency[b].append(a)

    def descend(v, parent):
        if v >= 0:
            return v
        return canonical(tuple(descend(c, v) for c in adjacency[v] if c != parent))

    return canonical((outgroup, descend(adjacency[outgroup][0], outgroup)))


def restriction_codes(tree, quartets, n=None):
    """Resolve quartet topology by integer four-point distances; root invariant."""
    quartets = np.asarray(quartets, dtype=int)
    tip_ids = leaves(tree); n = max(tip_ids)+1 if n is None else n
    distance = np.zeros((n, n), dtype=np.int32)
    # Each edge contributes one if and only if it separates a pair.
    all_tips = set(tip_ids)
    for node in nodes(tree)[:-1]:
        side = set(leaves(node)); other = all_tips-side
        if side and other:
            left = np.array(sorted(side)); right = np.array(sorted(other))
            distance[np.ix_(left, right)] += 1
            distance[np.ix_(right, left)] += 1
    a, b, c, d = quartets.T
    sums = np.stack((distance[a,b]+distance[c,d], distance[a,c]+distance[b,d],
                     distance[a,d]+distance[b,c]), axis=1)
    codes = sums.argmin(axis=1).astype(np.int8)
    if np.any((sums == sums.min(1)[:,None]).sum(1) != 1):
        raise ValueError('All supplied quartets must be resolved by the tree')
    return codes


@dataclass
class QuartetEvidence:
    n: int
    quartets: np.ndarray
    log_evidence: np.ndarray
    outgroup: int

    def __post_init__(self):
        self.quartets = np.asarray(self.quartets, dtype=int)
        self.log_evidence = np.asarray(self.log_evidence, dtype=float)
        if (self.n < 4 or self.quartets.ndim != 2 or self.quartets.shape[1] != 4
                or self.log_evidence.shape != (len(self.quartets), 3)
                or not np.isfinite(self.log_evidence).all()
                or np.any(np.diff(self.quartets,axis=1) <= 0)
                or self.quartets.min() < 0 or self.quartets.max() >= self.n
                or len(set(map(tuple,self.quartets))) != len(self.quartets)
                or not 0 <= self.outgroup < self.n):
            raise ValueError('Distinct sorted quartets and three finite evidences required')
        if set(self.quartets.ravel()) != set(range(self.n)):
            raise ValueError('Quartet panel must cover every observed tip')
        # Subtracting a topology-independent constant improves numerical ties.
        self.centered = self.log_evidence-self.log_evidence.max(axis=1,keepdims=True)

    def score(self, tree):
        if sorted(leaves(tree)) != list(range(self.n)):
            raise ValueError('One complete tree must contain every observed tip exactly once')
        code = restriction_codes(tree,self.quartets,self.n)
        return float(self.centered[np.arange(len(code)),code].sum())


def topology_neighbors(tree, outgroup, *, spr=True):
    """NNI and subtree regrafts on the ingroup; no restriction on global n."""
    tree = root_on_outgroup(tree,outgroup)
    ingroup = next(c for c in tree if c != outgroup)
    found = set(nni_neighbors(ingroup))
    if spr:
        masks = [sum(1 << i for i in leaves(c)) for c in nodes(ingroup)]
        for a in masks:
            for b in masks:
                if not a & b:
                    found.add(prune_graft(ingroup,a,b))
    return sorted({canonical((outgroup,t)) for t in found if t != ingroup},key=str)


def search_backbone(evidence, starts, *, rounds=20, spr=True, progress=None):
    """Multi-start monotone topology search, using integrated evidence to accept."""
    start_time = time.perf_counter(); cache = {}; traces = []; finals = []
    starts = list(dict.fromkeys(root_on_outgroup(t,evidence.outgroup) for t in starts))
    if not starts:
        raise ValueError('At least one complete starting tree required')

    def score(t):
        if t not in cache:
            cache[t] = evidence.score(t)
        return cache[t]

    for index, tree in enumerate(starts):
        value = score(tree); trace = []
        for step in range(rounds):
            proposed = topology_neighbors(tree,evidence.outgroup,spr=spr)
            winner = max([tree,*proposed],key=lambda t:(score(t),str(t)))
            gain = score(winner)-value
            trace.append(dict(round=step+1,neighbors=len(proposed),gain=gain))
            if gain <= 1e-8:
                break
            tree = winner; value = score(tree)
        traces.append(dict(start=index,score=value,trace=trace,
                           stopped='local_convergence' if trace[-1]['gain']<=1e-8 else 'round_budget'))
        finals.append(tree)
        if progress:
            progress(index+1,len(starts),value)
    best_value = max(score(t) for t in finals)
    tied = sorted({t for t,s in cache.items() if abs(s-best_value)<=1e-7},key=str)
    return dict(tree=tied[0],ties=tied,score=best_value,starts=len(starts),
                evaluated=len(cache),trace=traces,seconds=time.perf_counter()-start_time,
                objective='sum of integrated linked-region quartet log evidences',
                search='multi-start NNI and subtree regraft; no global enumeration')


def distance_starts(matrices, *, max_sources=3):
    matrices = np.asarray(matrices,dtype=float)
    chosen = np.linspace(0,len(matrices)-1,min(len(matrices),max_sources),dtype=int)
    return [average_tree(matrices.mean(0)),*(average_tree(matrices[i]) for i in chosen)]


def select_quartets(n, *, budget=256, outgroup=None, seed=61106):
    """Sequence- and taxonomy-independent panels with complete tip coverage."""
    if n < 4 or budget < (n+3)//4:
        raise ValueError('Budget must permit coverage of every tip')
    outgroup = n-1 if outgroup is None else int(outgroup)
    if not 0 <= outgroup < n:
        raise ValueError('Outgroup must be an observed tip')
    # Small panels are exact local coverage, never global tree enumeration.
    import math
    if math.comb(n,4) <= budget:
        return np.array(list(combinations(range(n),4)),dtype=int)
    rng = np.random.default_rng(seed); selected = set()
    order = rng.permutation(n)
    for i in range(0,n,4):
        q = list(map(int,order[i:i+4]))
        if len(q)<4:
            q += list(map(int,rng.choice([v for v in range(n) if v not in q],4-len(q),replace=False)))
        selected.add(tuple(sorted(q)))
    # Half anchored, half unrestricted; no fitted groups determine the panel.
    target = max(len(selected),budget//2)
    ingroup = [i for i in range(n) if i!=outgroup]
    target = min(target,len(selected)+math.comb(n-1,3))
    while len(selected)<target:
        selected.add(tuple(sorted([outgroup,*map(int,rng.choice(ingroup,3,replace=False))])))
    while len(selected)<budget:
        selected.add(tuple(sorted(map(int,rng.choice(n,4,replace=False)))))
    return np.array(sorted(selected),dtype=int)
