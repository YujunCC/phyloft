"""Direct site-marginal fitting with globally shared parental divergence times.

The search is a screened numerical search, not an exhaustive confidence-set
procedure. A terminal lineage chooses between two attachments to ONE timed
backbone. Mixing weights are profiled by concavity, without a gamma grid.
Whole genomic blocks, never individual quartet pseudo-observations, are the
units used to evaluate predictive uncertainty.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .msc_site_kernel import _site_probabilities, _f81_site_probabilities, f81_cluster_emission


def leaves(tree):
    return (tree,) if isinstance(tree, (int, np.integer)) else leaves(tree[0]) + leaves(tree[1])


def canonical(tree):
    if isinstance(tree, (int, np.integer)):
        return int(tree)
    a, b = canonical(tree[0]), canonical(tree[1])
    return (a, b) if min(leaves(a)) < min(leaves(b)) else (b, a)


def nodes(tree):
    if isinstance(tree, (int, np.integer)):
        return [int(tree)]
    return nodes(tree[0]) + nodes(tree[1]) + [tree]


def replace(tree, target, value):
    if tree == target:
        return canonical(value)
    if isinstance(tree, (int, np.integer)):
        return int(tree)
    return canonical((replace(tree[0], target, value), replace(tree[1], target, value)))


@lru_cache(maxsize=16)
def rooted_trees(labels):
    labels = tuple(labels)
    if len(labels) == 1:
        return (labels[0],)
    last = labels[-1]
    result = []
    for base in rooted_trees(labels[:-1]):
        for node in nodes(base):
            result.append(replace(base, node, (node, last)))
    return tuple(result)


def clades(tree, include_root=False):
    total = len(leaves(tree))
    return {frozenset(leaves(v)) for v in nodes(tree)
            if 1 < len(leaves(v)) < total + int(include_root)}


def newick(tree, labels=None):
    if isinstance(tree, (int, np.integer)):
        return str(labels[tree] if labels else tree)
    return '(' + newick(tree[0], labels) + ',' + newick(tree[1], labels) + ')'


def _age_matrix(tree, gaps, n):
    ages = np.zeros((n, n))
    heights = {}
    cursor = 0
    for node in nodes(tree):
        if isinstance(node, int):
            heights[node] = 0.
        else:
            a, b = node
            t = max(heights[a], heights[b]) + np.exp(gaps[cursor])
            cursor += 1
            heights[node] = t
            for i in leaves(a):
                for j in leaves(b):
                    ages[i, j] = ages[j, i] = t
    return ages, heights


def _starting_gaps(tree, target):
    heights, gaps = {}, []
    for node in nodes(tree):
        if isinstance(node, int):
            heights[node] = 0.
        else:
            a, b = node
            values = [target[i, j] for i in leaves(a) for j in leaves(b)]
            lower = max(heights[a], heights[b])
            t = max(float(np.mean(values)), lower + .02)
            gaps.append(np.log(t - lower))
            heights[node] = t
    return np.array(gaps)


def _insert_ages(base, heights, ages, recipient, edge, coordinate):
    result = ages.copy()
    if edge == base:
        height = heights[base] + np.exp(coordinate)
    else:
        parent = next(v for v in nodes(base) if isinstance(v, tuple) and edge in v)
        height = heights[edge] + expit(coordinate) * (heights[parent] - heights[edge])
    inside = set(leaves(edge))
    representative = min(inside)
    for j in leaves(base):
        t = height if j in inside else ages[representative, j]
        result[recipient, j] = result[j, recipient] = t
    return result


def _insertion_start(base, heights, edge, recipient, target):
    desired = float(np.median([target[recipient, j] for j in leaves(edge)]))
    if edge == base:
        return np.log(max(.02, desired - heights[base]))
    parent = next(v for v in nodes(base) if isinstance(v, tuple) and edge in v)
    fraction = (desired - heights[edge]) / (heights[parent] - heights[edge])
    return float(logit(np.clip(fraction, .1, .9)))


@lru_cache(maxsize=32)
def _emission(frequencies):
    return f81_cluster_emission(frequencies)


def _rate_probabilities(ages, mu, quartets, sigma, frequencies=None, terminal_lengths=None):
    def kernel(rate):
        if frequencies is None and terminal_lengths is None:
            return _site_probabilities(ages, quartets, mu * rate)
        pi = np.array([.25]*4 if frequencies is None else frequencies)
        extra = np.zeros(len(ages)) if terminal_lengths is None else terminal_lengths
        return _f81_site_probabilities(ages, quartets, mu * rate, float(1-pi@pi), _emission(tuple(pi)), extra * rate)
    if sigma <= 0:
        return kernel(1.)
    rates = np.exp(sigma * np.array([-np.sqrt(3.), 0., np.sqrt(3.)]) - .5 * sigma ** 2)
    weights = np.array([1/6, 2/3, 1/6])
    rates /= weights @ rates
    total = np.zeros((len(quartets), 15))
    for rate, weight in zip(rates, weights):
        total += weight * kernel(rate)
    return total


def profile_mixing_weight(counts, p0, p1):
    """Exact one-dimensional concave profile, including both zero-event ends."""
    a = np.maximum(p0, 1e-15)
    b = np.maximum(p1, 1e-15)
    delta = b - a
    if np.sum(counts * delta / a) <= 0:
        return 0., a
    if np.sum(counts * delta / b) >= 0:
        return 1., b
    lo, hi = 0., 1.
    for _ in range(32):
        mid = (lo + hi) / 2
        if np.sum(counts * delta / (a + mid * delta)) > 0:
            lo = mid
        else:
            hi = mid
    gamma = (lo + hi) / 2
    return gamma, a + gamma * delta


@dataclass
class HistoryFit:
    tree: object
    base: object
    recipient: int | None
    edges: tuple
    parameters: np.ndarray
    gamma: float
    probabilities: np.ndarray
    loss: float
    success: bool
    iterations: int
    evaluations: int
    seconds: float
    rate_sigma: float
    frequencies: tuple | None = None
    terminal_lengths: np.ndarray | None = None

    @property
    def parents(self):
        if self.recipient is None:
            return (self.tree,)
        return tuple(replace(self.base, edge, (edge, self.recipient)) for edge in self.edges)

    def record(self, labels=None):
        return dict(parents=[newick(t, labels) + ';' for t in self.parents],
                    recipient=None if self.recipient is None else (labels[self.recipient] if labels else self.recipient),
                    gamma=float(self.gamma), loss=float(self.loss), converged=bool(self.success),
                    iterations=self.iterations, evaluations=self.evaluations, seconds=self.seconds,
                    rate_sigma=self.rate_sigma, parameters=self.parameters.tolist(),
                    stationary_frequencies=self.frequencies,
                    extra_terminal_lengths=None if self.terminal_lengths is None else self.terminal_lengths.tolist())


def empirical_pair_ages(counts, n, quartets, mu=.01, frequencies=None):
    # Pair marginals from 15-class counts; no gene-tree point estimates.
    from .coalescent import PATTERNS
    different = np.zeros((n, n))
    called = np.zeros((n, n))
    for qi, q in enumerate(quartets):
        for a, b in combinations(range(4), 2):
            i, j = q[a], q[b]
            different[i, j] += counts[qi, PATTERNS[:, a] != PATTERNS[:, b]].sum()
            called[i, j] += counts[qi].sum()
    proportion = np.divide(different, called, out=np.zeros_like(different), where=called > 0)
    h = .75 if frequencies is None else 1-np.sum(np.asarray(frequencies)**2)
    transformed = -h/(2*mu) * np.log(np.maximum(1 - proportion/h, 1e-5))
    transformed -= h/(2*mu) * np.log1p(2*mu/h)
    transformed = np.maximum(transformed, .02)
    result = np.triu(transformed, 1)
    result += result.T
    np.fill_diagonal(result, 0.)
    return result


def fit_tree(counts, tree, n, quartets, initial_mu=.01, rate_sigma=0., maxiter=120, initial=None,
             frequencies=None, terminal_nuisance=False):
    target = empirical_pair_ages(counts, n, quartets, initial_mu, frequencies)
    x = np.r_[_starting_gaps(tree, target), np.log(initial_mu)] if initial is None else np.array(initial)
    if terminal_nuisance and len(x) == n:
        x = np.r_[x, np.full(n, .001)]
    scale = counts.sum()
    calls = 0
    def objective(v):
        nonlocal calls
        calls += 1
        ages, _ = _age_matrix(tree, v[:n-1], n)
        probs = _rate_probabilities(ages, np.exp(v[n-1]), quartets, rate_sigma, frequencies,
                                    v[n:] if terminal_nuisance else None)
        return -float(np.sum(counts * np.log(np.maximum(probs, 1e-15))) / scale)
    started = time.perf_counter()
    opt = minimize(objective, x, method='L-BFGS-B', bounds=[(-7., 3.)] * (n-1) + [(-8., -1.)] + ([(0., .15)]*n if terminal_nuisance else []),
                   options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 2e-8, 'maxls': 25})
    ages, _ = _age_matrix(tree, opt.x[:n-1], n)
    extra = opt.x[n:] if terminal_nuisance else None
    p = _rate_probabilities(ages, np.exp(opt.x[n-1]), quartets, rate_sigma, frequencies, extra)
    return HistoryFit(tree, None, None, (), opt.x, 0., p, float(opt.fun),
                      opt.success, int(opt.nit), calls, time.perf_counter()-started, rate_sigma,
                      None if frequencies is None else tuple(map(float, frequencies)), extra)


def fit_network(counts, base, recipient, edges, n, quartets, initial_mu=.01,
                rate_sigma=0., maxiter=160, initial=None, frequencies=None, terminal_nuisance=False):
    target = empirical_pair_ages(counts, n, quartets, initial_mu, frequencies)
    gaps = _starting_gaps(base, target)
    ages, heights = _age_matrix(base, gaps, n)
    coords = [_insertion_start(base, heights, edge, recipient, target) for edge in edges]
    x = np.r_[gaps, coords, np.log(initial_mu)] if initial is None else np.array(initial)
    if terminal_nuisance and len(x) == n+1:
        x = np.r_[x, np.full(n, .001)]
    scale, calls = counts.sum(), 0
    def evaluate(v):
        baseages, times = _age_matrix(base, v[:n-2], n)
        mu = np.exp(v[n])
        parents = [_insert_ages(base, times, baseages, recipient, e, v[n-2+k]) for k, e in enumerate(edges)]
        p0, p1 = [_rate_probabilities(a, mu, quartets, rate_sigma, frequencies,
                                    v[n+1:] if terminal_nuisance else None) for a in parents]
        return profile_mixing_weight(counts, p0, p1)
    def objective(v):
        nonlocal calls
        calls += 1
        _, p = evaluate(v)
        return -float(np.sum(counts * np.log(np.maximum(p, 1e-15))) / scale)
    started = time.perf_counter()
    opt = minimize(objective, x, method='L-BFGS-B',
                   bounds=[(-7., 3.)] * (n-2) + [(-6., 3.), (-6., 3.), (-8., -1.)] + ([(0., .15)]*n if terminal_nuisance else []),
                   options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 2e-8, 'maxls': 25})
    gamma, p = evaluate(opt.x)
    return HistoryFit(None, base, recipient, edges, opt.x, gamma, p, float(opt.fun),
                      opt.success, int(opt.nit), calls, time.perf_counter()-started, rate_sigma,
                      None if frequencies is None else tuple(map(float, frequencies)),
                      opt.x[n+1:] if terminal_nuisance else None)


def discover_histories(counts, n, *, tree_keep=6, network_keep=12, pair_screen=180,
                       rate_sigma=0., maxiter=130, recipients=None, frequencies=None, terminal_nuisance=False):
    """Screen ALL rooted base/attachment pairs, then optimize a finite shortlist.

    Screening uses empirical pair marginals, then exact joint-site scores.
    It can miss the globally best history. Search counts and failures are saved.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (len(list(combinations(range(n), 4))), 15) or np.any(counts < 0) or not np.isfinite(counts).all() or counts.sum() == 0:
        raise ValueError('Nonempty quartet by 15 category counts required')
    if n < 4 or n > 6:
        raise ValueError('Current exhaustive screening supports four to six tips')
    quartets = np.array(list(combinations(range(n), 4)), dtype=np.int64)
    mu = .01
    target = empirical_pair_ages(counts, n, quartets, mu, frequencies)
    started = time.perf_counter()
    # Joint-site, fixed-initialization screen of the entire rooted tree bank.
    tree_screen = []
    for tree in rooted_trees(tuple(range(n))):
        gaps = _starting_gaps(tree, target)
        ages, _ = _age_matrix(tree, gaps, n)
        p = _rate_probabilities(ages, mu, quartets, rate_sigma, frequencies)
        score = -np.sum(counts * np.log(np.maximum(p, 1e-15))) / counts.sum()
        tree_screen.append((float(score), tree))
    tree_screen.sort(key=lambda x: x[0])
    trees = [fit_tree(counts, t, n, quartets, rate_sigma=rate_sigma, maxiter=maxiter,
                      frequencies=frequencies, terminal_nuisance=terminal_nuisance) for _, t in tree_screen[:tree_keep]]
    trees.sort(key=lambda f: f.loss)
    mu = float(np.exp(trees[0].parameters[n-1]))
    target = empirical_pair_ages(counts, n, quartets, mu, frequencies)
    h = .75 if frequencies is None else 1-np.sum(np.asarray(frequencies)**2)
    left, right = np.triu_indices(n, 1)
    observed = h*(1-np.exp(-2*mu*target[left, right]/h)/(1+2*mu/h))
    network_screen = []
    total = 0
    for recipient in (range(n) if recipients is None else recipients):
        for base in rooted_trees(tuple(i for i in range(n) if i != recipient)):
            gaps = _starting_gaps(base, target)
            ages, heights = _age_matrix(base, gaps, n)
            edge_list = nodes(base)
            parent_matrices, coordinates, pair_probs = [], [], []
            for edge in edge_list:
                coordinate = _insertion_start(base, heights, edge, recipient, target)
                local = _insert_ages(base, heights, ages, recipient, edge, coordinate)
                parent_matrices.append(local)
                coordinates.append(coordinate)
                pair_probs.append(h*(1-np.exp(-2*mu*local[left, right]/h)/(1+2*mu/h)))
            pair_probs = np.array(pair_probs)
            for a, b in combinations(range(len(edge_list)), 2):
                delta = pair_probs[b]-pair_probs[a]
                denominator = np.sum(delta**2 / np.maximum(observed*(1-observed), 1e-5))
                gamma = np.clip(np.sum((observed-pair_probs[a])*delta / np.maximum(observed*(1-observed), 1e-5)) / max(denominator, 1e-20), 0., 1.)
                pred = pair_probs[a] + gamma*delta
                score = -np.sum(observed*np.log(np.maximum(pred, 1e-12)) + (1-observed)*np.log(np.maximum(1-pred, 1e-12)))
                initial = np.r_[gaps, coordinates[a], coordinates[b], np.log(mu)]
                network_screen.append((float(score), base, recipient, (edge_list[a], edge_list[b]), initial, parent_matrices[a], parent_matrices[b]))
                total += 1
    network_screen.sort(key=lambda x: x[0])
    joint_screen = []
    for _, base, r, edges, initial, a, b in network_screen[:pair_screen]:
        p0, p1 = [_rate_probabilities(m, mu, quartets, rate_sigma, frequencies) for m in (a, b)]
        _, p = profile_mixing_weight(counts, p0, p1)
        loss = -np.sum(counts*np.log(np.maximum(p, 1e-15))) / counts.sum()
        joint_screen.append((float(loss), base, r, edges, initial))
    joint_screen.sort(key=lambda x: x[0])
    # Ensure recipient diversity in the optimization shortlist. This is a fixed
    # search rule, independent of known simulation truth or species labels.
    selected = joint_screen[:network_keep]
    for r in (range(n) if recipients is None else recipients):
        candidate = next((v for v in joint_screen if v[2] == r), None)
        if candidate is not None and not any(v[1:4] == candidate[1:4] for v in selected):
            selected.append(candidate)
    networks = [fit_network(counts, b, r, e, n, quartets, initial_mu=mu,
                            rate_sigma=rate_sigma, maxiter=maxiter, initial=x,
                            frequencies=frequencies, terminal_nuisance=terminal_nuisance)
                for _, b, r, e, x in selected]
    networks.sort(key=lambda f: f.loss)
    return dict(trees=trees, networks=networks, quartets=quartets,
                rooted_trees_screened=len(tree_screen), network_encodings_screened=total,
                pair_shortlist=min(pair_screen, len(network_screen)),
                optimized_networks=len(selected), seconds=time.perf_counter()-started,
                scope='Screened JC69/F81 site-composite fit, constant Ne and one terminal pulse; shared backbone times; optional terminal substitution nuisance; no global optimum or confidence-set guarantee.')


def block_scores(locus_counts, probabilities):
    """Mean marginal log score per called site, averaging available quartets."""
    c = np.asarray(locus_counts, dtype=float)
    called = c.sum(axis=-1)
    terms = np.sum(c*np.log(np.maximum(probabilities, 1e-15)), axis=-1)
    terms = np.divide(terms, called, out=np.zeros_like(terms), where=called > 0)
    return terms.sum(axis=-1) / np.maximum(np.sum(called > 0, axis=-1), 1)


def normalized_training_counts(locus_counts):
    c = np.asarray(locus_counts, dtype=float)
    return np.sum(np.divide(c, c.sum(axis=-1, keepdims=True), out=np.zeros_like(c),
                            where=c.sum(axis=-1, keepdims=True) > 0), axis=0)


def grouped_predictive_comparison(locus_counts, tree, network, groups, seed=91023, replicates=4000):
    """Whole-group bootstrap for held-out predictive scores; not an event p-value."""
    delta = block_scores(locus_counts, network.probabilities) - block_scores(locus_counts, tree.probabilities)
    groups = np.asarray(groups)
    if len(groups) != len(delta):
        raise ValueError('One genomic group per locus required')
    unique = np.unique(groups)
    means = np.array([delta[groups == g].mean() for g in unique])
    rng = np.random.default_rng(seed)
    draws = means[rng.integers(0, len(means), (replicates, len(means)))].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975]) if len(means) > 1 else (np.nan, np.nan)
    return dict(heldout_groups=len(means), heldout_loci=len(delta), mean_group_gain=float(means.mean()),
                bootstrap_lower=float(lo), bootstrap_upper=float(hi), group_gains=dict(zip(map(str, unique), map(float, means))),
                interpretation='Conditional predictive comparison of two training-fitted models; block-bootstrap interval, not a calibrated historical-event confidence interval.')


def predictive_model_envelope(locus_counts, fits, groups, seed=91024, replicates=3000):
    """Simultaneous block-bootstrap comparison of a fixed training shortlist.

    Retain every fitted model not beaten by another beyond a max-studentized
    paired-score threshold. This is a PREDICTIVE envelope over the searched,
    training-fitted models. It is not a historical confidence set: nuisance
    fits, search incompleteness and model misspecification remain outside it.
    """
    if len(fits) < 2:
        raise ValueError('At least two training-fitted models required')
    groups = np.asarray(groups)
    scores = np.stack([block_scores(locus_counts, f.probabilities) for f in fits], axis=1)
    if len(groups) != len(scores):
        raise ValueError('One group per held-out locus required')
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError('At least three held-out groups required for this diagnostic')
    means = np.array([scores[groups == g].mean(axis=0) for g in unique])
    overall = means.mean(axis=0)
    pair = means[:, :, None]-means[:, None, :]
    se = pair.std(axis=0, ddof=1)/np.sqrt(len(unique))
    active = se > 1e-12
    rng = np.random.default_rng(seed)
    bootstrap = means[rng.integers(0, len(unique), (replicates, len(unique)))].mean(axis=1)
    centered = bootstrap-overall
    all_differences = centered[:, :, None]-centered[:, None, :]
    standardized = np.divide(abs(all_differences), se[None], out=np.zeros_like(all_differences), where=active[None])
    cutoff = float(np.quantile(standardized.max(axis=(1, 2)), .95))
    advantage = overall[:, None]-overall[None, :]
    # row j outperforms column i; retain i if no searched j wins simultaneously.
    beaten = np.any(advantage > cutoff*se+1e-12, axis=0)
    retained = np.flatnonzero(~beaten)
    population = lambda f: getattr(f, 'recipient_node', None) is not None
    terminal_recipient = lambda f: getattr(f, 'recipient', None)
    return dict(retained_indices=retained.tolist(), candidate_models=len(fits),
                retained_models=len(retained), retained_trees=sum(
                    not population(fits[i]) and terminal_recipient(fits[i]) is None for i in retained),
                retained_recipients=sorted({int(terminal_recipient(fits[i])) for i in retained
                    if not population(fits[i]) and terminal_recipient(fits[i]) is not None}),
                retained_population_pulses=sum(population(fits[i]) for i in retained),
                retained_population_recipients=sorted({tuple(sorted(leaves(fits[i].recipient_node)))
                    for i in retained if population(fits[i])}),
                best_predictive_index=int(np.argmax(overall)), max_studentized_cutoff=cutoff,
                mean_scores=overall.tolist(), heldout_groups=len(unique),
                interpretation='Approximate simultaneous predictive envelope conditional on the searched, training-fitted shortlist; not 95% historical coverage or posterior model probabilities.')
