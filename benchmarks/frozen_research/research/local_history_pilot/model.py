"""Linked local histories with integrated, unknown demographic geometry.

Research prototype. The four tips comprise three ingroup samples and an
explicit outgroup (last tip). Sequence likelihood uses the existing JC69
pruning kernel and exact marginalization of missing calls. Nuisance quantities
are in coalescent/mutation units; absolute Ne, years and mutation rates are not
separately identified. No species names or simulator parameters enter fitting.
"""
from dataclasses import dataclass, asdict
from itertools import permutations, combinations
from pathlib import Path
import hashlib
import json
import numpy as np
import msprime
from scipy.special import logsumexp, softmax
from radiation_phylo.migration_field.fourier_quartet import probabilities
from radiation_phylo.migration_field import partial_patterns as pp

PERMUTATIONS = ((0, 1, 2, 3), (0, 2, 1, 3), (1, 2, 0, 3))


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


def demography(terminal, internal, outer):
    d = msprime.Demography()
    for p in ('A', 'B', 'C', 'O', 'AB', 'ABC', 'ROOT'):
        d.add_population(name=p, initial_size=.5)
    d.add_population_split(time=terminal, derived=['A', 'B'], ancestral='AB')
    d.add_population_split(time=terminal + internal, derived=['AB', 'C'], ancestral='ABC')
    d.add_population_split(time=terminal + internal + outer,
                           derived=['ABC', 'O'], ancestral='ROOT')
    return d


def tree_arrays(d, number, seed):
    children, times = [], []
    for ts in msprime.sim_ancestry(
        samples=[msprime.SampleSet(1, p, ploidy=1) for p in ('A', 'B', 'C', 'O')],
        demography=d, sequence_length=1, recombination_rate=0,
        num_replicates=number, random_seed=seed):
        tree = ts.first()
        internal = sorted((u for u in tree.nodes() if not tree.is_leaf(u)), key=tree.time)
        mapping = {i: i for i in range(4)}
        cc, tt = [], [0.] * 4
        for j, u in enumerate(internal):
            cc.append([mapping[v] for v in tree.children(u)])
            tt.append(tree.time(u)); mapping[u] = 4 + j
        children.append(cc); times.append(tt)
    return np.array(children), np.array(times)


def full_columns(q):
    from radiation_phylo.migration_field.full_quartet import PATTERNS
    index = {tuple(p): i for i, p in enumerate(PATTERNS)}
    def canonical(row):
        found = {}
        return tuple(found.setdefault(int(v), len(found)) for v in row)
    return np.array([index[canonical(row[list(q)])] for row in PATTERNS])


class Library:
    def __init__(self, config=Config(), cache=None):
        self.config = config
        signature = hashlib.sha256((json.dumps(asdict(config), sort_keys=True)
                    + Path(__file__).read_text(encoding='utf8')).encode()).hexdigest()
        path = Path(cache) / (signature[:20] + '.npz') if cache else None
        self.geometries = [(a, g, o) for a in config.terminal
                           for g in config.internal for o in config.outer]
        if path and path.exists():
            with np.load(path, allow_pickle=False) as z:
                self.children, self.times = z['children'], z['times']
        else:
            rows = [tree_arrays(demography(*h), config.genealogies,
                               config.seed + i * 107) for i, h in enumerate(self.geometries)]
            self.children = np.array([r[0] for r in rows])
            self.times = np.array([r[1] for r in rows])
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, children=self.children, times=self.times)
        self.signature = signature

    def emissions(self, counts, calibration_ids, rate_heterogeneity=False):
        """Return nuisance x locus x relationship log probabilities.

        Only calibration/training loci set the mutation grid. All loci are then
        scored on exactly this grid. Each locus shares one latent genealogy.
        """
        counts = np.asarray(counts, float)
        d = mean_difference(counts[np.asarray(calibration_ids)])
        permuted = [pp.permute_counts(counts, q) for q in PERMUTATIONS]
        linked, sitewise, coordinates = [], [], []
        from radiation_phylo.migration_field.full_quartet import PATTERNS
        for h, (children, times) in zip(self.geometries, zip(self.children, self.times)):
            # Average path length estimates the mutation grid's natural unit.
            # Node heights are simulator-independent integration nodes.
            masks = np.zeros((len(times), 7), np.uint8); masks[:, :4] = [1, 2, 4, 8]
            total = np.zeros(len(times))
            ii = np.arange(len(times))
            for j in range(3):
                left, right = children[:, j, 0], children[:, j, 1]
                x, y = masks[ii, left], masks[ii, right]
                nx = np.array([int(v).bit_count() for v in x])
                ny = np.array([int(v).bit_count() for v in y])
                total += 2 * nx * ny * times[:, j + 4]
                masks[:, j + 4] = x | y
            scale = max(d, 1e-7) / max(float(total.mean() / 6), 1e-9)
            autos = list(permutations(range(3))) if h[1] == 0 else [(0, 1, 2), (1, 0, 2)]
            for factor in self.config.mutation_multipliers:
                linked_rate, mean_rate = [], []
                rates = self.config.rate_multipliers if rate_heterogeneity else (1.,)
                weights = np.array(self.config.rate_weights) if rate_heterogeneity else np.ones(1)
                if len(rates)!=len(weights) or not np.isclose(weights.sum(),1):
                    raise ValueError('Normalized rate integration weights required')
                for rate in rates:
                    p = probabilities(children, times, scale * factor * rate)
                    p = np.concatenate([p[:, full_columns((*q, 3))] for q in autos])
                    assert np.allclose(p.sum(1), 1., atol=1e-10)
                    partial = np.maximum(p @ pp.MARGINAL_MAP.T, 1e-300)
                    lp = np.log(partial)
                    linked_rate.append(np.stack([logsumexp(c @ lp.T, axis=1) - np.log(len(p))
                                                 for c in permuted], axis=-1))
                    mean_rate.append(partial.mean(0))
                linked.append(logsumexp(np.array(linked_rate)+np.log(weights)[:,None,None],axis=0))
                mean_partial=np.einsum('r,rk->k',weights,np.array(mean_rate))
                sitewise.append(np.stack([c @ np.log(mean_partial) for c in permuted], axis=-1))
                coordinates.append((*h, scale * factor))
        return np.array(linked), np.array(sitewise), np.array(coordinates)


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


def pure_posterior(emissions, ids=None):
    e = np.asarray(emissions)
    if ids is not None: e = e[:, ids]
    score = e.sum(1)
    return softmax(logsumexp(score, axis=0) - np.log(len(e)))


def mixture_bank(emissions):
    """A bounded two-history alternative; not a directed migration graph."""
    columns, components = [], []
    for a, b in combinations(range(3), 2):
        for fraction in (.1, .25, .5, .75, .9):
            columns.append(np.logaddexp(emissions[:, :, a] + np.log(fraction),
                                        emissions[:, :, b] + np.log1p(-fraction)))
            weight = np.zeros(3); weight[a] = fraction; weight[b] = 1-fraction
            components.append(weight)
    return np.stack(columns, axis=-1), np.array(components)


def posterior_predictive(emissions, train, test):
    score = emissions[:, train].sum(1).ravel()
    weight = score - logsumexp(score)
    future = emissions[:, test].transpose(1, 0, 2).reshape(len(test), -1)
    return logsumexp(future + weight[None], axis=1)


def infer(emissions, train, test, decision_se=2.):
    e = np.asarray(emissions)
    if e.ndim != 3 or e.shape[-1] != 3 or not np.isfinite(e).all():
        raise ValueError('Finite geometry x region x three relationship emissions required')
    alternative, components = mixture_bank(e)
    pure_pred = posterior_predictive(e, train, test)
    mix_pred = posterior_predictive(alternative, train, test)
    delta = mix_pred - pure_pred
    se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else float('inf')
    selected = bool(delta.mean() > decision_se * se)
    weight = softmax(alternative.sum(1).ravel()).reshape(e.shape[0], -1)
    mixture = weight.sum(0) @ components
    pure = pure_posterior(e)
    return dict(pure_support=pure.tolist(), mixture_mass=mixture.tolist(),
                selected_support=(mixture if selected else pure).tolist(),
                mixture_selected=selected, predictive_delta=delta.tolist(),
                predictive_delta_mean=float(delta.mean()), predictive_delta_se=se,
                uncertainty='model-conditional topology weight; simulation calibration evaluated separately')


def join_rate_models(homogeneous, heterogeneous):
    """One dataset-level prior over rate regimes; rates vary within each locus."""
    a,b=np.asarray(homogeneous),np.asarray(heterogeneous)
    if a.shape!=b.shape:raise ValueError('Matching nuisance libraries required')
    return np.concatenate([a,b],axis=0)


def distance_support(counts, per_region=False):
    p = pp.PATTERNS_WITH_MISSING
    c = np.asarray(counts) if per_region else np.asarray(counts).sum(0, keepdims=True)
    distance = np.zeros((len(c), 4, 4))
    for a, b in combinations(range(4), 2):
        called = (p[:, a] < 4) & (p[:, b] < 4)
        n = c[:, called].sum(1)
        d = c[:, called & (p[:, a] != p[:, b])].sum(1) / np.maximum(n, 1)
        distance[:, a, b] = distance[:, b, a] = -.75*np.log(np.maximum(1-d/.75, 1e-5))
    s = np.array([distance[:, 0, 1]+distance[:, 2, 3],
                  distance[:, 0, 2]+distance[:, 1, 3],
                  distance[:, 1, 2]+distance[:, 0, 3]]).T
    tied = np.isclose(s, s.min(1, keepdims=True), rtol=0, atol=1e-10)
    return (tied/tied.sum(1, keepdims=True)).mean(0)
