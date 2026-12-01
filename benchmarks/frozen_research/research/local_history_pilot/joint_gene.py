"""Joint latent gene-tree model with MSC-constrained maximum-entropy priors.

This is a different coupling from projecting gene supports then aggregating.
Each region integrates one compatible gene topology conditional on a candidate
species tree. The gene-tree prior exactly matches all MSC quartet marginals;
unconstrained higher-order dependence follows maximum entropy.
"""
from pathlib import Path
from math import factorial
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
import argparse
import json
import sys
import time
import numpy as np
import networkx as nx
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from Bio import Phylo

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from coherent import prepare_bank, score_candidates
from gene_coupling import locus_profiles, soft_msc_evidence
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.robust_backbone import gene_tree_masks

LENGTHS = (0., .03, .1, .3, .8, 2.4)


def feature_map(bank):
    return np.eye(3)[bank.topologies].reshape(len(bank.topologies), -1)


def path_lengths(bank, tree):
    return np.array([sum(sum(bool(int(m) & (1 << int(i))) for i in q) == 2 for m in bank.splits[tree])
                     for q in bank.quartets])


def kingman_reference(bank):
    """Exact unrooted topology law of a single ancestral Kingman population.

    Sum the labeled rooted-history probability over every edge rooting.
    Rooted topology law: 2^(n-1)/n! times product_v 1/(descendants(v)-1).
    """
    probabilities = []
    for edges in bank.edges:
        adj = {}
        for a, b in edges:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))

        def visit(v, parent):
            if v >= 0:
                return 1, 1.
            children = [visit(c, v) for c in adj[v] if c != parent]
            size = sum(n for n, _ in children)
            return size, np.prod([p for _, p in children])/(size-1)

        probability = 0.
        for a, b in edges:
            _, pa = visit(int(a), int(b))
            _, pb = visit(int(b), int(a))
            probability += pa*pb/(bank.n-1)
        probabilities.append(probability*2**(bank.n-1)/factorial(bank.n))
    probabilities = np.array(probabilities)
    if not np.isclose(probabilities.sum(), 1., atol=1e-12):
        raise ArithmeticError('Kingman reference lost topology mass')
    return probabilities


def match_msc_prior(bank, tree, length, reference=None, zero_edge=None):
    features = feature_map(bank)
    restricted = features.reshape(len(features), -1, 3)[:, :, :2].reshape(len(features), -1)
    distances = path_lengths(bank, tree)
    if zero_edge is not None:
        mask = int(bank.splits[tree, zero_edge])
        distances -= np.array([sum(bool(mask & (1 << int(i))) for i in q) == 2 for q in bank.quartets])
    other = np.exp(-distances*length)/3
    target = np.repeat(other[:, None], 3, axis=1)
    target[np.arange(len(other)), bank.topologies[tree]] = 1-2*other
    desired = target[:, :2].ravel()
    reference = np.full(len(features), 1/len(features)) if reference is None else np.asarray(reference)
    log_reference = np.log(reference)

    def objective(theta):
        value = restricted@theta+log_reference
        normalizer = logsumexp(value)
        mass = np.exp(value-normalizer)
        return normalizer-desired@theta, mass@restricted-desired

    fit = minimize(objective, np.zeros(len(desired)), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=2000, ftol=1e-14, gtol=2e-10, maxls=50))
    theta = np.zeros((len(other), 3))
    theta[:, :2] = fit.x.reshape(-1, 2)
    theta = theta.ravel()
    mass = softmax(features@theta+log_reference)
    error = float(np.max(np.abs((mass@features).reshape(-1, 3)-target)))
    if error > 2e-6:
        raise ArithmeticError(f'Maximum entropy MSC matching failed: {error}')
    return theta, dict(converged=bool(fit.success), iterations=fit.nit, maximum_marginal_error=error)


def graph(edges):
    g = nx.Graph()
    g.add_edges_from((int(a), int(b)) for a, b in edges)
    nx.set_node_attributes(g, {v: v >= 0 for v in g}, 'leaf')
    return g


def template_maps(bank):
    templates, mappings = [], []
    for t, edges in enumerate(bank.edges):
        target = graph(edges)
        for which, temp in enumerate(templates):
            matcher = nx.algorithms.isomorphism.GraphMatcher(graph(bank.edges[temp]), target,
                        node_match=lambda a, b: a['leaf'] == b['leaf'])
            if matcher.is_isomorphic():
                mapping = matcher.mapping
                break
        else:
            which = len(templates)
            templates.append(t)
            mapping = {v: v for v in target}
        qindex = {tuple(q): i for i, q in enumerate(bank.quartets)}
        remap = np.empty(len(bank.quartets)*3, int)
        for qi, q in enumerate(bank.quartets):
            transformed = [mapping[int(i)] for i in q]
            sq = tuple(sorted(transformed))
            for code in range(3):
                side = {transformed[0], transformed[code+1]}
                membership = [v in side for v in sq]
                target_code = 0 if membership[0] == membership[1] else 1 if membership[0] == membership[2] else 2
                remap[3*qi+code] = 3*qindex[sq]+target_code
        mappings.append((which, remap))
    return templates, mappings


def build_prior(cache, reference='kingman', collapse_one=False):
    cache = Path(cache)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return z['prior']
    bank, _, _, _ = prepare_bank()
    features = feature_map(bank)
    measure = kingman_reference(bank) if reference == 'kingman' else np.full(len(features), 1/len(features))
    templates, mappings = template_maps(bank)
    templates_theta, diagnostics = [], []
    families = [None, 0, 1, 2, 3] if collapse_one else [None]
    for tree in templates:
        by_length = []
        for length in LENGTHS:
            for zero_edge in families:
                theta, meta = match_msc_prior(bank, tree, length, measure, zero_edge)
                by_length.append(theta)
                diagnostics.append(dict(template=tree, length=length, collapsed_edge=zero_edge, **meta))
        templates_theta.append(by_length)
    templates_theta = np.array(templates_theta)
    prior = []
    for h in range(len(LENGTHS)*len(families)):
        theta = np.zeros((len(bank.topologies), len(bank.quartets)*3))
        for tree, (which, remap) in enumerate(mappings):
            theta[tree, remap] = templates_theta[which, h]
        prior.append(softmax(theta@features.T+np.log(measure)[None], axis=1))
    prior = np.array(prior)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, prior=prior)
    dump(cache.with_suffix('.json'), dict(templates=templates, diagnostics=diagnostics,
         prior_shape=prior.shape, minimum_probability=float(prior.min()), maximum_normalization_error=float(np.max(np.abs(prior.sum(2)-1))),
         reference=reference, collapse_one=collapse_one,
         model='Minimum KL from reference over coherent gene topologies, matching exact MSC quartet marginals; optional shared unresolved internal edge'))
    return prior


def infer(ll, bank, prior, strengths=(.05, .2, 1.)):
    indicator = feature_map(bank)
    centered = ll-ll.max(2, keepdims=True)
    raw = centered.reshape(len(ll), -1)@indicator.T
    baseline = soft_msc_evidence(softmax(ll, axis=2))
    choose = np.arange(len(bank.quartets))[None]
    values = dict(soft_MSC_all=baseline[choose, bank.topologies].sum(1))
    for strength in strengths:
        score = raw*strength
        score -= score.max(1, keepdims=True)
        observation = np.exp(score)
        by_length = []
        for probabilities in prior:
            likelihood = np.maximum(probabilities@observation.T, 1e-300)
            by_length.append(np.log(likelihood).sum(1))
        values[f'joint_gene_{strength:g}'] = logsumexp(by_length, axis=0)-np.log(len(prior))
    return values


def one(folder, cache, strengths, reference='kingman', collapse_one=False):
    threadpool_limits(1)
    folder = Path(folder)
    name = 'joint_gene' if reference == 'uniform' else 'joint_gene_kingman'
    dest = folder/(name+'_collapsed' if collapse_one else name)
    dest.mkdir(exist_ok=True)
    start = time.perf_counter()
    bank, _, _, _ = prepare_bank(cache=folder.parents[1]/'cache')
    path = dest/'profiles.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            ll = z['ll']
    else:
        with np.load(folder/'input.npz', allow_pickle=False) as z:
            chars = z['chars']
        counts = np.stack([pp.pattern_counts(chars[:, q]) for q in bank.quartets])
        ll, meta = locus_profiles(counts)
        np.savez_compressed(path, ll=ll)
        dump(dest/'profile_metadata.json', meta)
    prior = build_prior(cache, reference, collapse_one)
    values = infer(ll, bank, prior, strengths)
    labels = [f'P{i}' for i in range(7)]
    base = json.loads((folder/'result.json').read_text())
    masks = gene_tree_masks(Phylo.read(StringIO(base['truth_tree']), 'newick'), labels)
    truth = int(np.flatnonzero(((masks[None] & (1 << bank.topologies)) > 0).all(1))[0])
    result = dict(scenario=base['scenario'], replicate=base['replicate'], seed=base['seed'],
        scores={m: score_candidates(v, truth, bank, labels) for m, v in values.items()}, seconds=time.perf_counter()-start)
    dump(dest/'result.json', result)
    np.savez_compressed(dest/'scores.npz', **values)
    print(folder.name, {m: round(s['branch_accuracy'], 3) for m, s in result['scores'].items()},
          'seconds', round(result['seconds'], 1), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/coherent_history_2026-10-31')
    p.add_argument('--phase', default='development')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--strengths', nargs='+', type=float, default=[.05, .2, 1.])
    p.add_argument('--reference', choices=['kingman', 'uniform'], default='kingman')
    p.add_argument('--collapse-one', action='store_true')
    a = p.parse_args()
    threadpool_limits(1)
    stem = 'joint_gene_prior' if a.reference == 'uniform' else 'joint_gene_prior_kingman'
    cache = ROOT/a.out/(stem+('_collapsed' if a.collapse_one else '')+'.npz')
    build_prior(cache, a.reference, a.collapse_one)
    folders = [f for f in sorted((ROOT/a.out/a.phase).glob('*.[0-9][0-9][0-9]')) if (f/'result.json').exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(one, f, cache, tuple(a.strengths), a.reference, a.collapse_one) for f in folders]
        rows = [j.result() for j in as_completed(jobs)]
    stem = 'joint_gene' if a.reference == 'uniform' else 'joint_gene_kingman'
    dump(ROOT/a.out/a.phase/(stem+('_collapsed' if a.collapse_one else '')+'_summary.json'), dict(cases=rows))


if __name__ == '__main__':
    main()
