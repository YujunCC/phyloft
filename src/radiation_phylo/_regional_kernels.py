"""Frozen regional likelihood kernels extracted for independent installation.

Numerical functions originate in the 2026-11-06 frozen research implementation.
Only imports, unused research runners and cache-source hashing were adapted.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.special import roots_laguerre, logsumexp
from numpy.polynomial.legendre import leggauss
from .migration_field import partial_patterns as pp
from .migration_field.fourier_quartet import probabilities
PERMUTATIONS = ((0, 1, 2, 3), (0, 2, 1, 3), (1, 2, 0, 3))
AGES = (.02, .10, .22, .40, .64, .90)
ROOT_AGES = (.8, 2., 5.)
MUTATION_FACTORS = (.65, 1., 1.55)

@dataclass(frozen=True)
class Config:
    terminal: tuple = (.15, .6, 2.)
    internal: tuple = (0., .15, .6, 2.4)
    outer: tuple = (.6, 2.4)
    mutation_multipliers: tuple = (.5, 1., 2.)
    rate_multipliers: tuple = (.25, 1., 4.)
    rate_weights: tuple = (.2, .6, .2)
    genealogies: int = 256
    seed: int = 831101

def mean_difference(counts):
    c = np.asarray(counts).sum(0)
    p = pp.PATTERNS_WITH_MISSING
    differences = []
    for a, b in combinations(range(4), 2):
        called = (p[:, a] < 4) & (p[:, b] < 4)
        n = c[called].sum()
        if n:
            observed = c[called & (p[:, a] != p[:, b])].sum() / n
            differences.append(-.75 * np.log(max(1 - observed / .75, 1e-5)))
    return float(np.mean(differences)) if differences else 0.

def support(terminal, internal, outer, order=4, coalescence_rates=(1.,1.)):
    x,w=leggauss(order);x=(x+1)/2;w=w/2
    tail,tw=roots_laguerre(order)
    boundaries=(terminal+internal,terminal+internal+outer,np.inf)
    groups=(3,7,15)
    pieces=[]

    def visit(epoch,live,masks,children,times,weight,current):
        if len(live)==1:
            pieces.append((np.broadcast_to(np.array(children),(len(weight),3,2)).copy(),times,weight))
            return
        group=groups[epoch]
        pairs=[(a,b) for a,b in combinations(range(len(live)),2)
               if masks[a]&group==masks[a] and masks[b]&group==masks[b]]
        pair_count=len(pairs)
        rate=pair_count*(coalescence_rates[epoch] if epoch<2 else 1.)
        if not pair_count:
            if epoch==2:raise ArithmeticError('Unmerged ancestral lineages')
            visit(epoch+1,live,masks,children,times,weight,np.full(len(weight),boundaries[epoch]))
            return
        if epoch<2:
            width=np.maximum(boundaries[epoch]-current,0.)
            no_event=np.exp(-rate*width)
            visit(epoch+1,live,masks,children,times,weight*no_event,
                  np.full(len(weight),boundaries[epoch]))
            event=-np.expm1(-rate*width)
            if not np.any(event>0):return
            t=current[:,None]-np.log1p(-event[:,None]*x[None])/rate
            weights=weight[:,None]*event[:,None]*w[None]/pair_count
        else:
            t=current[:,None]+tail[None]/rate
            weights=np.broadcast_to(weight[:,None]*tw[None]/pair_count,t.shape)
        expanded=np.repeat(times,order,axis=0)
        node=4+len(children);expanded[:,node]=t.ravel()
        for a,b in pairs:
            rest=[j for j in range(len(live)) if j not in (a,b)]
            visit(epoch,[node]+[live[j] for j in rest],
                  [masks[a]|masks[b]]+[masks[j] for j in rest],
                  children+[[live[a],live[b]]],expanded,weights.ravel(),t.ravel())

    visit(0,[0,1,2,3],[1,2,4,8],[],np.zeros((1,7)),np.ones(1),np.array([terminal]))
    children=np.concatenate([p[0] for p in pieces])
    times=np.concatenate([p[1] for p in pieces]);weights=np.concatenate([p[2] for p in pieces])
    positive=weights>0;children,times,weights=children[positive],times[positive],weights[positive]
    if not np.isclose(weights.sum(),1.,atol=1e-12):raise ArithmeticError('Cubature lost genealogy mass')
    return children,times,weights

def balanced_support(a, b, root, order=3):
    """Exact path enumeration for ((A,B),(C,D)), including unequal pair ages."""
    if min(a, b) < 0 or root < max(a, b):
        raise ValueError('Ordered nonnegative divergence ages required')
    x, w = leggauss(order)
    x, w = (x+1)/2, w/2
    tail, tw = roots_laguerre(order)
    first, second = (3, 12) if a <= b else (12, 3)
    boundaries = (max(a, b), root, np.inf)
    groups = ((first,), (first, second), (15,))
    pieces = []

    def visit(epoch, live, masks, children, times, weight, current):
        if len(live) == 1:
            pieces.append((np.broadcast_to(np.array(children), (len(weight), 3, 2)).copy(), times, weight))
            return
        pairs = [(i, j) for i, j in combinations(range(len(live)), 2)
                 if any((masks[i] | masks[j]) & g == masks[i] | masks[j] for g in groups[epoch])]
        rate = len(pairs)
        if not rate:
            visit(epoch+1, live, masks, children, times, weight,
                  np.full(len(weight), boundaries[epoch]))
            return
        if epoch < 2:
            width = np.maximum(boundaries[epoch]-current, 0.)
            survival = np.exp(-rate*width)
            visit(epoch+1, live, masks, children, times, weight*survival,
                  np.full(len(weight), boundaries[epoch]))
            event = -np.expm1(-rate*width)
            if not np.any(event > 0):
                return
            t = current[:, None]-np.log1p(-event[:, None]*x[None])/rate
            weights = weight[:, None]*event[:, None]*w[None]/rate
        else:
            t = current[:, None]+tail[None]/rate
            weights = np.broadcast_to(weight[:, None]*tw[None]/rate, t.shape)
        expanded = np.repeat(times, order, axis=0)
        node = 4+len(children)
        expanded[:, node] = t.ravel()
        for i, j in pairs:
            rest = [v for v in range(len(live)) if v not in (i, j)]
            visit(epoch, [node]+[live[v] for v in rest], [masks[i] | masks[j]]+[masks[v] for v in rest],
                  children+[[live[i], live[j]]], expanded, weights.ravel(), t.ravel())

    visit(0, [0, 1, 2, 3], [1, 2, 4, 8], [], np.zeros((1, 7)), np.ones(1), np.array([min(a, b)]))
    children = np.concatenate([p[0] for p in pieces])
    times = np.concatenate([p[1] for p in pieces])
    weights = np.concatenate([p[2] for p in pieces])
    keep = weights > 0
    if not np.isclose(weights.sum(), 1., atol=1e-12):
        raise ArithmeticError('Balanced genealogy mass lost')
    return children[keep], times[keep], weights[keep]

def root_permutations():
    rows, indices = [], []
    for out in range(4):
        ingroup = [i for i in range(4) if i != out]
        for pair in combinations(ingroup, 2):
            other = next(i for i in ingroup if i not in pair)
            same = set(pair)
            code = 0 if same in ({0, 1}, {2, 3}) else 1 if same in ({0, 2}, {1, 3}) else 2
            rows.append((*pair, other, out))
            indices.append((out, code))
    for code, perm in enumerate(PERMUTATIONS):
        rows.append(perm)
        indices.append((4, code))
    return rows, indices

class InternalLibrary:
    def __init__(self, order=3):
        config = Config()
        self.factors = config.mutation_multipliers
        self.ladder, self.balanced = [], []
        for a in config.terminal:
            for gap in config.internal:
                for outer in config.outer:
                    b, root = a+gap, a+gap+outer
                    self.ladder.append((support(a, gap, outer, order), 2*(a+2*b+3*root+6)/6))
        for a in config.terminal:
            for b in config.terminal:
                for gap in config.internal:
                    root = max(a, b)+gap
                    self.balanced.append((balanced_support(a, b, root, order), 2*(a+b+4*root+6)/6))
        self.permutations, self.index = root_permutations()

    def evidence(self, counts):
        d = max(mean_difference(counts), 1e-7)
        permuted = np.stack([pp.permute_counts(counts, p) for p in self.permutations])
        result = np.empty((5, 3))
        for group, library, ids in [('ladder', self.ladder, np.arange(12)),
                                    ('balanced', self.balanced, np.arange(12, 15))]:
            array = permuted[ids]
            unique, inv = np.unique(array.reshape(-1, 52), axis=0, return_inverse=True)
            scores = []
            for (children, times, weights), expected in library:
                for factor in self.factors:
                    p = probabilities(children, times, d/expected*factor)
                    lp = np.log(np.maximum(p@pp.MARGINAL_MAP.T, 1e-300))
                    ll = logsumexp(unique@lp.T+np.log(weights)[None], axis=1)
                    scores.append(ll[inv].reshape(array.shape[:-1]).sum(1))
            integrated = logsumexp(scores, axis=0)-np.log(len(scores))
            for index, value in zip(ids, integrated):
                result[self.index[index]] = value
        return result

def outgroup_distance(counts):
    """JC-corrected mean outgroup distance; uses supplied calibration loci only."""
    c = np.asarray(counts).sum(axis=tuple(range(np.asarray(counts).ndim-1)))
    p = pp.PATTERNS_WITH_MISSING
    values = []
    for i in range(3):
        called = (p[:, i] < 4) & (p[:, 3] < 4)
        total = c[called].sum()
        if total:
            f = c[called & (p[:, i] != p[:, 3])].sum()/total
            values.append(-.75*np.log(max(1-f/.75, 1e-5)))
    return max(float(np.mean(values)), 1e-7) if values else 1e-7

class CoherentLibrary:
    def __init__(self, ages=AGES, roots=ROOT_AGES, factors=MUTATION_FACTORS,
                 order=3, cache=None):
        self.ages = np.array(ages)
        self.roots = np.array(roots)
        self.factors = np.array(factors)
        self.order = order
        self.supports = {}
        signature = sha256((str((ages, roots, order))+
                           Path(__file__).read_text(encoding='utf8')).encode()).hexdigest()[:20]
        self.signature = signature
        for r, root in enumerate(roots):
            for i, a in enumerate(ages):
                for j in range(i, len(ages)):
                    h = (root*a, root*(ages[j]-a), root*(1-ages[j]))
                    path = Path(cache)/signature/f'{r}_{i}_{j}.npz' if cache else None
                    if path and path.exists():
                        with np.load(path, allow_pickle=False) as z:
                            c, t, w = z['children'], z['times'], z['weights']
                    else:
                        c, t, w = support(*h, order=order)
                        if path:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(path, children=c, times=t, weights=w)
                    self.supports[r, i, j] = (c, t, w)

    def fields(self, counts, calibration_ids=None, subsets=None, calibration_distance=None):
        """Return (root*mu, local quartet, pair age, triple age, topology) fields."""
        counts = np.asarray(counts, float)
        if counts.ndim != 3 or counts.shape[-1] != 52:
            raise ValueError('Expected quartet x locus x 52 partial counts')
        cal = np.arange(counts.shape[1]) if calibration_ids is None else np.array(calibration_ids)
        selections = [np.arange(counts.shape[1])] if subsets is None else [np.array(s, int) for s in subsets]
        distance = outgroup_distance(counts[:, cal]) if calibration_distance is None else float(calibration_distance)
        if not np.isfinite(distance) or distance<=0:
            raise ValueError('Positive finite outgroup calibration distance required')
        permuted = np.stack([pp.permute_counts(counts.reshape(-1, 52), p).reshape(counts.shape)
                             for p in PERMUTATIONS])
        unique, inverse = np.unique(permuted.reshape(-1, 52), axis=0, return_inverse=True)
        size = len(self.ages)
        result = np.full((len(selections), len(self.roots)*len(self.factors), len(counts), size, size, 3), -np.inf)
        for (r, i, j), (children, times, weights) in self.supports.items():
            for f, factor in enumerate(self.factors):
                # Expected outgroup pair coalescence age is root+1. The same
                # mutation scale applies to every overlapping local history.
                mu = distance/(2*(self.roots[r]+1))*factor
                p = probabilities(children, times, mu)
                lp = np.log(np.maximum(p@pp.MARGINAL_MAP.T, 1e-300))
                e = logsumexp(unique@lp.T+np.log(weights)[None], axis=1)
                by_locus = e[inverse].reshape(permuted.shape[:-1])
                for s, ids in enumerate(selections):
                    result[s, r*len(self.factors)+f, :, i, j] = by_locus[:, :, ids].sum(2).T
        return result[0] if subsets is None else result, dict(outgroup_distance=distance, unique_count_vectors=len(unique),
                            library=self.signature, cubature_order=self.order)
