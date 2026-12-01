"""Use every quartet, including balanced internal radiation relationships.

The outgroup-anchored model observes 20 of 35 quartets. Here the remaining 15
quartets receive a linked MSC likelihood with their own unknown rooting and
geometry. Global candidates can induce the rooting, or it can be marginalized.
"""
from pathlib import Path
from itertools import combinations
from io import StringIO
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import sys
import time
import numpy as np
from scipy.special import roots_laguerre, logsumexp
from numpy.polynomial.legendre import leggauss
from threadpoolctl import threadpool_limits
from Bio import Phylo

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import prepare_bank, rooted_chart, score_candidates
from quadrature import support
from model import Config, mean_difference, PERMUTATIONS
from study import dump
from gene_coupling import locus_profiles, soft_msc_evidence
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.migration_field.fourier_quartet import probabilities
from radiation_phylo.robust_backbone import gene_tree_masks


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


def rooted_restrictions(bank):
    internal = [i for i, q in enumerate(bank.quartets) if 6 not in q]
    kinds = np.empty((len(bank.topologies), len(internal)), np.int8)
    for t, edges in enumerate(bank.edges):
        masks, _ = rooted_chart(edges)
        for j, qi in enumerate(internal):
            q = bank.quartets[qi]
            mask = sum(1 << int(i) for i in q)
            root = next(int(m) for m in masks if int(m) & mask == mask)
            children = [int(m) for m in masks if int(m) != root and int(m) & root == int(m)]
            direct = [m for m in children if not any(m != b and m & b == m for b in children)]
            direct += [1 << i for i in range(6) if root & (1 << i) and not any(m & (1 << i) for m in direct)]
            sizes = [(int(m & mask).bit_count(), m & mask) for m in direct if m & mask]
            if sorted(s for s, _ in sizes) == [2, 2]:
                kinds[t, j] = 4
            elif sorted(s for s, _ in sizes) == [1, 3]:
                tip = next(m for s, m in sizes if s == 1)
                kinds[t, j] = next(i for i, v in enumerate(q) if tip == 1 << int(v))
            else:
                raise ArithmeticError('Induced quartet root is not binary')
    return np.array(internal), kinds


def one(folder, order=3):
    threadpool_limits(1)
    folder = Path(folder)
    dest = folder/'complete_quartets'
    if (dest/'result.json').exists():
        return json.loads((dest/'result.json').read_text())
    start = time.perf_counter()
    dest.mkdir(exist_ok=True)
    bank, _, _, _ = prepare_bank(cache=folder.parents[1]/'cache')
    internal, kinds = rooted_restrictions(bank)
    restrictions = bank.topologies[:, internal]
    with np.load(folder/'input.npz', allow_pickle=False) as z:
        chars = z['chars']
    counts = np.stack([pp.pattern_counts(chars[:, q]) for q in bank.quartets[internal]])
    cache = dest/'evidence.npz'
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            evidence, soft_extra = z['evidence'], z['soft_extra']
    else:
        library = InternalLibrary(order)
        evidence = np.array([library.evidence(c) for c in counts])
        ll, meta = locus_profiles(counts)
        soft_extra = soft_msc_evidence(np.exp(ll-logsumexp(ll, axis=2, keepdims=True)))
        np.savez_compressed(cache, evidence=evidence, soft_extra=soft_extra)
        dump(dest/'profile_metadata.json', meta)
    choose = np.arange(len(internal))[None, :]
    rooted_extra = evidence[choose, kinds, restrictions].sum(1)
    unrooted_extra = (logsumexp(evidence, axis=1)-np.log(5))[choose, restrictions].sum(1)
    with np.load(folder/'candidate_scores.npz', allow_pickle=False) as z:
        base = z['independent_local']*20
        soft_base = z['profile_soft_MSC']
    values = dict(anchored_only=base, all_quartets_rooted=base+rooted_extra,
                  all_quartets_root_averaged=base+unrooted_extra,
                  all_quartets_rooted_half=base+.5*rooted_extra,
                  soft_MSC_anchored=soft_base,
                  soft_MSC_all_quartets=soft_base+soft_extra[choose, restrictions].sum(1))
    labels = [f'P{i}' for i in range(7)]
    reference = json.loads((folder/'result.json').read_text())
    masks = gene_tree_masks(Phylo.read(StringIO(reference['truth_tree']), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    result = dict(scenario=reference['scenario'], replicate=reference['replicate'], seed=reference['seed'],
        scores={m: score_candidates(v, truth, bank, labels) for m, v in values.items()},
        seconds=time.perf_counter()-start,
        mechanism='All 35 quartets; additional internal quartets integrate balanced or ladder MSC geometry')
    dump(dest/'result.json', result)
    np.savez_compressed(dest/'candidate_scores.npz', **values)
    print(folder.name, {m: round(s['branch_accuracy'], 3) for m, s in result['scores'].items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='development')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--limit', type=int, default=9999)
    args = p.parse_args()
    folders = [f for f in sorted((ROOT/args.out/args.phase).glob('*.[0-9][0-9][0-9]'))
               if int(f.name.split('.')[-1]) < args.limit and (f/'result.json').exists()]
    dump(ROOT/args.out/args.phase/'complete_quartets_protocol.json', dict(**vars(args),
        design='Add all15 internal quartets to20 anchored quartets; same underlying DNA and all945 global trees',
        comparisons='Candidate-induced rooting using the specified outgroup, root-marginalized geometry, half weight; strong soft-MSC gets same extra15 quartets'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(one, f) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    dump(ROOT/args.out/args.phase/'complete_quartets_summary.json', dict(cases=rows))


if __name__ == '__main__':
    main()
