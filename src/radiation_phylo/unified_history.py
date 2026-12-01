"""Experimental joint relation/history inference over complete inherited sources.

One population graph generates the latent genealogy of each source. Relations
are posterior expectations of those same genealogies, rather than an independently
selected partition. A categorical ROEF-family guide proposes graph changes; the
sequence-conditioned historical posterior updates that guide. Only the original
sequence likelihood accepts changes. Frozen ROEF-DR affinities can be supplied by
a training-only guide factory; the default dictionary guide is explicitly distinct
from ROEF-DR. The current search covers four to six terminal sampling units and
zero/one pulse. It never silently subsamples a larger study.
"""
from dataclasses import dataclass, asdict, replace
import time
import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.special import comb, logsumexp, ndtri
from scipy.stats import qmc
from .coherent_history import canonical, rooted_trees, leaves, nodes
from .joint_rate_likelihood import JointRateLikelihood
from .linked_sequence_batch import PopulationPulse, population_parent, profile_polynomial
from .correlated_introgression import profile_routing, routing_weights
from .inheritance_moments import profile_exchangeable
from .global_source_coupling import fit_dictionary
from .partitioned_contact import (PartitionedCountData, PartitionedPairObjective,
                                  fit_partitioned_tree, divergence_times)
from .population_contact_fit import PairCountData, starting_chart, select_regions
from .multiscale_contact import population_chart, history_record, restore_history
from .shared_event_history import event_bank
from .shared_event_graph import history_graph, equivalent
from .history_set import predictive_history_set, summarize_population_contacts
from .genealogy_moments import genealogy_basis_density
from .shared_event_density import proposal_bank, reference_log_density
from .shared_event_history import genealogies
from .joint_rate_likelihood import pruning_rate_vector

METHOD_VERSION = '0.1.0-experimental'


@dataclass
class SourceBatch:
    """Independent sources sharing markers, coalescence scale and rate class.

    partitions: marker -> independent source x material x position. Linked
    plastid fragments belong to different markers of ONE source, not different
    source rows. Source identifiers must be unique across all batches.
    """
    name: str
    partitions: tuple
    source_ids: tuple
    clock: str = 'default'
    scale: float = 1.
    relative_rates: tuple | None = None

    def __post_init__(self):
        arrays = tuple(np.asarray(a) for a in self.partitions)
        if not arrays or any(a.ndim != 3 or not a.size or not np.isin(a, range(5)).all() for a in arrays):
            raise ValueError('Nonempty source x material x position DNA arrays, ACGT=0..3, missing=4 required')
        shape = arrays[0].shape[:2]
        if any(a.shape[:2] != shape for a in arrays) or len(self.source_ids) != shape[0]:
            raise ValueError('Markers must share source/material rows and one identifier per source')
        if not self.name or not self.clock or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('Named batch/rate class and positive coalescence scale required')
        rr = np.ones(len(arrays)) if self.relative_rates is None else np.asarray(self.relative_rates, float)
        if rr.shape != (len(arrays),) or not np.isfinite(rr).all() or np.any(rr <= 0):
            raise ValueError('One positive relative mutation rate per marker required')
        self.partitions = tuple(a.astype(np.uint8, copy=False) for a in arrays)
        self.source_ids = tuple(map(str, self.source_ids))
        self.relative_rates = tuple(map(float, rr))


@dataclass(frozen=True)
class UnifiedConfig:
    mode: str = 'one_way'  # distance, one_way, feedback; identical scorer
    seed: int = 370103
    proposal_budget: int = 32
    refinement_count: int = 3
    refinement_sweeps: int = 1
    power: int = 11
    evaluation_power: int = 15
    posterior_power: int = 13
    exploration_fraction: float = .25
    split: str = 'auto'  # regions, conditional_sites
    few_source_penalty: float = 2.
    posterior_replicates: int = 2
    feedback_kind: str = 'latent'  # latent genealogy or lossy pair summary


def validate_batches(batches):
    batches = tuple(batches)
    if not batches:
        raise ValueError('At least one inherited source required')
    n = batches[0].partitions[0].shape[1]
    if any(b.partitions[0].shape[1] != n for b in batches):
        raise ValueError('Identical material rows/order required in all batches')
    ids = [s for b in batches for s in b.source_ids]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated inherited source: put linked fragments in markers of one SourceBatch')
    if len({b.name for b in batches}) != len(batches):
        raise ValueError('Unique batch names required')
    return batches, n, ids


def split_sources(batches, config):
    """No split creates new independent histories from linked positions."""
    rng = np.random.default_rng(config.seed)
    by_class = {}
    for b in batches:
        by_class[b.clock] = by_class.get(b.clock, 0) + len(b.source_ids)
    mode = config.split
    if mode == 'auto':
        mode = 'regions' if min(by_class.values()) >= 12 and all(len(b.source_ids) >= 4 for b in batches) else 'conditional_sites'
    if mode not in ('regions', 'conditional_sites'):
        raise ValueError('Unknown data split')
    parts = [[], [], []]; audit = []
    for b in batches:
        if mode == 'regions':
            size = len(b.source_ids)
            if size < 4:
                raise ValueError('Region split requires at least four sources in every batch')
            order = rng.permutation(size); a = size // 2; z = 3 * size // 4
            indices = [np.sort(order[:a]), np.sort(order[a:z]), np.sort(order[z:])]
            for target, ix in zip(parts, indices):
                target.append(replace(b, partitions=tuple(x[ix] for x in b.partitions),
                                      source_ids=tuple(b.source_ids[i] for i in ix)))
            audit.append(dict(batch=b.name, source_indices=[i.tolist() for i in indices]))
        else:
            marker_indices = []
            arrays = [[], [], []]
            for x in b.partitions:
                m = x.shape[2]
                if m < 4:
                    raise ValueError('Conditional position split needs at least four positions per marker')
                order = rng.permutation(m); a = m // 2; z = 3 * m // 4
                ix = [np.sort(order[:a]), np.sort(order[a:z]), np.sort(order[z:])]
                marker_indices.append([v.tolist() for v in ix])
                for target, cols in zip(arrays, ix):
                    masked = np.full_like(x, 4); masked[:, :, cols] = x[:, :, cols]
                    target.append(masked)
            for target, arr in zip(parts, arrays):
                target.append(replace(b, partitions=tuple(arr)))
            audit.append(dict(batch=b.name, marker_position_indices=marker_indices))
    return tuple(tuple(p) for p in parts), dict(mode=mode, batches=audit,
        independence='Original inherited source IDs; linked positions never counted as replicates')


def combine_observations(first, second):
    out = []
    for a, b in zip(first, second):
        if a.source_ids != b.source_ids or len(a.partitions) != len(b.partitions):
            raise ValueError('Matching sources required for conditional position prediction')
        merged = []
        for x, y in zip(a.partitions, b.partitions):
            if x.shape != y.shape or np.any((x < 4) & (y < 4)):
                raise ValueError('Disjoint observed positions required')
            merged.append(np.where(x < 4, x, y))
        out.append(replace(a, partitions=tuple(merged)))
    return tuple(out)


class HistoryEngine:
    """Joint rate/genealogy likelihood, with explicit independent-source rows."""
    def __init__(self, batches, *, power, seeds):
        self.batches, self.materials, self.source_ids = validate_batches(batches)
        self.classes = tuple(sorted({b.clock for b in batches}))
        self.class_index = {c: i for i, c in enumerate(self.classes)}
        self.offsets = np.r_[0, np.cumsum([len(b.source_ids) for b in batches])]
        self.regions = int(self.offsets[-1])
        self.engines = [[JointRateLikelihood(b.partitions, scale=b.scale,
            relative_rates=b.relative_rates, power=power, seed=s,
            anchor_endpoints=True) for s in seeds] for b in batches]
        self.evaluations = 0

    def coefficients(self, chart, pulse, mu, sigma):
        out = []
        for b, engines in zip(self.batches, self.engines):
            k = self.class_index[b.clock]
            values = [e.tree_scores(chart, mu[k], sigma[k])[:, None] if pulse is None else
                      e.source_polynomial(chart, mu[k], sigma[k], pulse)[0] for e in engines]
            out.append(logsumexp(values, axis=0) - np.log(len(engines)))
        self.evaluations += 1
        result = np.concatenate(out)
        if not np.isfinite(result).all():
            raise ArithmeticError('Nonfinite complete-source likelihood coefficients')
        return result

    def score(self, chart, pulse, fit):
        co = self.coefficients(chart, pulse, fit['mu'], fit['sigma'])
        with np.errstate(divide='ignore'):
            lw = np.log(fit['weights'])
        return logsumexp(co + lw, axis=1)

    def fit_point(self, chart, pulse, mu, sigma, family='heterogeneous'):
        co = self.coefficients(chart, pulse, mu, sigma)
        degree = co.shape[1] - 1
        if degree == 0:
            gamma = rho = 0.; weights = np.ones(1); values = co[:, 0]
        elif degree <= 2:
            gamma, rho, values = profile_routing(co, heterogeneous=family == 'heterogeneous')
            weights = routing_weights(degree, gamma, rho)
        elif family == 'homogeneous':
            gamma, values = profile_polynomial(co); rho = 0.
            weights = routing_weights(degree, gamma)
        else:
            result = profile_exchangeable(co, tolerance=1e-6)
            gamma, rho, values, weights = (result[k] for k in ('mean', 'correlation', 'source_scores', 'weights'))
        return dict(mu=np.asarray(mu).copy(), sigma=np.asarray(sigma).copy(),
            gamma=float(gamma), rho=float(rho), weights=weights, source_scores=values,
            score=float(values.sum()), model='tree' if pulse is None else family,
            rho_identifiable=degree >= 2)


def fit_clock(engine, chart, pulse, initial, family, *, iterations=16):
    best = engine.fit_point(chart, pulse, initial['mu'], initial['sigma'], family)
    # With few sources a separate rate-variance parameter is unsupported.
    counts = np.array([sum(len(b.source_ids) for b in engine.batches if b.clock == c)
                       for c in engine.classes])
    active = np.flatnonzero(counts >= 8)
    k = len(engine.classes)
    def loss(x):
        nonlocal best
        sigma = np.zeros(k); sigma[active] = x[k:]
        row = engine.fit_point(chart, pulse, np.exp(x[:k]), sigma, family)
        if row['score'] > best['score']:
            best = row
        return -row['score'] / engine.regions
    start = np.r_[np.log(best['mu']), best['sigma'][active]]
    bounds = [(np.log(.00005), np.log(.3))] * k + [(0., 1.4)] * len(active)
    # Start variance away from zero, where a sigma derivative vanishes.
    if len(active):
        loss(np.r_[start[:k], np.maximum(start[k:], .4)])
    minimize(loss, start, bounds=bounds, method='L-BFGS-B',
        options=dict(maxiter=iterations, ftol=1e-8, gtol=2e-4, maxls=10, eps=2e-4))
    return best


def pulse_interval(chart, pulse):
    n = len(chart.ages) + 1
    ages = {i: 0. for i in range(n)}
    ages.update({int(p): float(t) for p, t in zip(chart.parents, chart.ages)})
    parent = {int(ch): int(p) for cc, p in zip(chart.children, chart.parents) for ch in cc}
    lookup = {int(m): i for i, m in enumerate(chart.masks)}
    ends = [lookup[pulse.recipient_mask], lookup[pulse.donor_mask]]
    return max(ages[i] for i in ends), min(ages[parent[i]] for i in ends)


def relative_pulse(chart, pulse, fraction):
    if pulse is None:
        return None
    lo, hi = pulse_interval(chart, pulse)
    if hi - lo < 1e-6:
        return None
    t = lo + fraction * (hi - lo)
    if np.any(np.isclose(chart.ages, t, atol=1e-10, rtol=0)):
        t += 1e-7
    return replace(pulse, time=float(t))


def refine(engine, chart, pulse, initial, family, sweeps):
    best_c, best_p = chart, pulse
    best = fit_clock(engine, chart, pulse, initial, family)
    trace = [best['score']]; n = engine.materials
    fraction = None if pulse is None else (pulse.time - pulse_interval(chart, pulse)[0]) / np.ptp(pulse_interval(chart, pulse))
    for _ in range(sweeps):
        previous = best['score']
        for node in range(n, 2 * n - 1):
            ages = {int(p): float(t) for p, t in zip(best_c.parents, best_c.ages)}
            children = {int(p): tuple(map(int, cc)) for p, cc in zip(best_c.parents, best_c.children)}
            parents = {ch: p for p, cc in children.items() for ch in cc}
            lo = max(ages.get(ch, 0.) for ch in children[node]) + 1e-6
            hi = ages[parents[node]] - 1e-6 if node in parents else min(12., max(1.8 * ages[node], ages[node] + .5))
            if hi - lo <= 1e-5:
                continue
            template, old_p, mu, sigma = best_c, best_p, best['mu'], best['sigma']
            def loss(t):
                nonlocal best_c, best_p, best
                a = dict(ages); a[node] = float(t)
                c = population_chart(template.tree, [a[i] for i in range(n, 2 * n - 1)])
                p = relative_pulse(c, old_p, fraction)
                if old_p is not None and p is None:
                    return np.inf
                row = engine.fit_point(c, p, mu, sigma, family)
                if row['score'] > best['score']:
                    best_c, best_p, best = c, p, row
                return -row['score']
            for t in (lo, hi, (lo + hi) / 2):
                loss(t)
            minimize_scalar(loss, bounds=(lo, hi), method='bounded', options=dict(maxiter=7, xatol=.005))
        if best_p is not None:
            c, template, mu, sigma = best_c, best_p, best['mu'], best['sigma']
            def contact_loss(f):
                nonlocal best_p, best, fraction
                p = relative_pulse(c, template, float(f))
                row = engine.fit_point(c, p, mu, sigma, family)
                if row['score'] > best['score']:
                    best_p, best, fraction = p, row, float(f)
                return -row['score']
            for f in (.1, .5, .9):
                contact_loss(f)
            minimize_scalar(contact_loss, bounds=(.001, .999), method='bounded', options=dict(maxiter=7, xatol=.005))
        best = fit_clock(engine, best_c, best_p, best, family)
        trace.append(best['score'])
        if best['score'] - previous < .02:
            break
    return best_c, best_p, dict(best, objective_trace=trace)


def make_record(chart, pulse, fit):
    if pulse is not None and (fit['gamma'] <= 1e-7 or fit['gamma'] >= 1 - 1e-7):
        if fit['gamma'] > .5:
            chart = population_parent(chart, pulse.recipient_mask, pulse.donor_mask, pulse.time)
        pulse = None
        fit = dict(fit, gamma=0., rho=0., weights=np.ones(1), model='tree', rho_identifiable=False)
    degree = len(fit['weights'])-1
    complexity = 0 if pulse is None else degree if fit['model'] == 'heterogeneous' and fit['rho'] > 1e-6 else 1
    return dict(history=history_record(chart, ()), event=None if pulse is None else asdict(pulse),
                fit=fit, complexity=complexity)


@njit(cache=True)
def genealogy_relations(children, times):
    """exp(-gene MRCA age), a common identifiable relation functional."""
    size = len(children); n = children.shape[1] + 1
    result = np.zeros((size, n, n))
    for s in range(size):
        masks = np.zeros(2 * n - 1, np.int64)
        for i in range(n):
            masks[i] = 1 << i; result[s, i, i] = 1.
        for j in range(n - 1):
            a, b = children[s, j]; masks[n + j] = masks[a] | masks[b]
            value = np.exp(-times[s, n + j])
            for i in range(n):
                if masks[a] & (1 << i):
                    for k in range(n):
                        if masks[b] & (1 << k):
                            result[s, i, k] = value; result[s, k, i] = value
    return result


def _basis_posterior(engine, chart, pulse, mu, sigma):
    """Basis likelihoods and conditional gene relations match the score exactly."""
    degree = 0 if pulse is None else int(pulse.recipient_mask).bit_count()
    scores = []; posterior = []; prior = []; ess = []
    if pulse is not None:
        em, route = engine._joint_emissions(chart, mu, sigma, pulse)
        cc, tt = engine._joint_support(chart, pulse)[:2]
        relation = genealogy_relations(cc, tt).reshape(len(cc), -1)
    for j in range(degree + 1):
        if degree == 0 or j == 0 or j == degree:
            c = chart if j == 0 else population_parent(chart, pulse.recipient_mask, pulse.donor_mask, pulse.time)
            emission, _ = engine._joint_emissions(c, mu, sigma)
            cc, tt = engine._joint_support(c)[:2]
            rel = genealogy_relations(cc, tt).reshape(len(cc), -1)
            lw = np.full(len(cc), -np.log(len(cc)))
        else:
            emission = em; rel = relation
            moved, stayed = route.T; k = moved + stayed
            w = np.exp2(k.astype(float)) * comb(degree-k, j-moved) / comb(degree, j)
            if w.sum() <= 0:
                raise ArithmeticError('Increase QMC power for route coverage')
            with np.errstate(divide='ignore'):
                lw = np.log(w) - np.log(w.sum())
        joint = emission + lw
        norm = logsumexp(joint, axis=1)
        weights = np.exp(joint - norm[:, None])
        scores.append(norm); posterior.append(weights @ rel)
        prior.append(np.exp(lw) @ rel)
        ess.append(1. / (weights * weights).sum(1))
    return np.array(scores).T, np.stack(posterior, axis=1), np.array(prior), np.array(ess).T


def posterior_relations(engine, record):
    """All reported source relations are views of the fitted historical model."""
    chart, _ = restore_history(record['history'])
    pulse = None if record['event'] is None else PopulationPulse(**record['event'])
    fit = record['fit']; all_scores = []; all_post = []; all_prior = []; all_ess = []; all_routes = []
    with np.errstate(divide='ignore'):
        lw = np.log(fit['weights'])
    for b, engines in zip(engine.batches, engine.engines):
        k = engine.class_index[b.clock]
        results = [_basis_posterior(e, chart, pulse, fit['mu'][k], fit['sigma'][k]) for e in engines]
        component = np.concatenate([r[0] + lw - np.log(len(engines)) for r in results], axis=1)
        norm = logsumexp(component, axis=1)
        responsibility = np.exp(component - norm[:, None])
        post = np.concatenate([r[1] for r in results], axis=1)
        all_post.append(np.einsum('rb,rbk->rk', responsibility, post))
        all_prior.append(np.mean([fit['weights'] @ r[2] for r in results], axis=0))
        # Mixture effective count computed from component conditional ESS.
        effective = np.concatenate([r[3] for r in results], axis=1)
        all_ess.append(1. / np.sum(responsibility**2 / effective, axis=1))
        routes = sum(responsibility[:, i*len(lw):(i+1)*len(lw)] for i in range(len(engines)))
        all_routes.append(routes); all_scores.append(norm)
    n = engine.materials
    prior = np.concatenate([np.repeat(p[None], len(b.source_ids), axis=0) for p, b in zip(all_prior, engine.batches)])
    return dict(source_ids=engine.source_ids, source_scores=np.concatenate(all_scores),
        posterior=np.concatenate(all_post).reshape(-1, n, n), prior=prior.reshape(-1, n, n),
        routing_basis_posterior=np.concatenate(all_routes), effective_genealogies=np.concatenate(all_ess),
        functional='E[exp(-gene MRCA age) | source DNA, fitted common population history]')


def dictionary_relations(batches, seed):
    """Existing categorical source dictionary; not the frozen ROEF-DR model."""
    relations = []
    for b in batches:
        for i in range(len(b.source_ids)):
            dna = np.concatenate([p[i] for p in b.partitions], axis=1)
            # A source dictionary uses an exactly diagonal transition, whose
            # zero off-diagonals legitimately have log probability -infinity.
            with np.errstate(divide='ignore'):
                dictionary = fit_dictionary(dna, units=min(3, len(dna)-2), tau=2., starts=2,
                                            seed=seed, max_iter=60)
            p = dictionary.evidence(dna)['posterior']
            # Exclude the common background component from grouping evidence.
            a = p[:, 1:] @ p[:, 1:].T
            if p.shape[1] == 1:
                a = np.zeros((len(p), len(p)))
            np.fill_diagonal(a, 1.); relations.append(a)
    return np.array(relations)


def normalize_relations(a, outgroup):
    """Center each row within ingroup; removes common rate/coverage offsets."""
    a = np.asarray(a, float).copy(); n = a.shape[-1]
    included = np.ones((n, n), bool); np.fill_diagonal(included, False)
    included[outgroup] = False; included[:, outgroup] = False
    values = a[..., included]
    mean = values.mean(-1); sd = np.maximum(values.std(-1), 1e-8)
    a = (a - mean[..., None, None]) / sd[..., None, None]
    a[..., ~included] = 0.
    return a


def proposal_ranking(pool, observed, n, outgroup):
    target = normalize_relations(observed, outgroup)
    cache = {}; scores = []
    for chart, pulse, initial in pool:
        key = (str(chart.tree), tuple(chart.ages))
        if key not in cache:
            base = normalize_relations(np.exp(-divergence_times(chart)), outgroup)
            residual = target - base[None]
            # A source-specific attraction may be diluted in concatenated DNA.
            cache[key] = np.maximum(residual, 0).mean(0) + .25 * residual.std(0)
        moved = population_parent(chart, pulse.recipient_mask, pulse.donor_mask, pulse.time)
        delta = np.exp(-divergence_times(moved)) - np.exp(-divergence_times(chart))
        delta[outgroup] = 0.; delta[:, outgroup] = 0.; np.fill_diagonal(delta, 0.)
        norm = np.linalg.norm(delta)
        scores.append(float(np.sum(cache[key] * delta) / max(norm, 1e-12)))
    return np.array(scores)


def latent_proposal_ranking(pool, engine, incumbent, *, power, seed):
    """History-conditioned source E step, retaining full ranked gene histories.

    A stratified mixture of the current parental trees and a full-support
    reference supplies a reusable importance bank. Exact population-history
    densities reweight the same bank for every structural proposal. This is
    only a proposal calculation; accepted objectives still use the independent
    forward joint-rate integrator. Self-normalizing each positive basis keeps
    the approximate sequence model normalized, including with missing DNA.
    """
    n = engine.materials; chart, _ = restore_history(incumbent['history'])
    parents = [chart]
    if incumbent['event'] is not None:
        p = PopulationPulse(**incumbent['event'])
        parents.append(population_parent(chart, p.recipient_mask, p.donor_mask, p.time))
    fitrow = incumbent['fit']; banks = []
    for b, forward in zip(engine.batches, engine.engines):
        # Reference has positive density on every ranked binary genealogy.
        cc, tt, _, _, gaps = proposal_bank(n, power, seed)
        all_cc = [cc]; all_tt = [tt]
        for i, parent in enumerate(parents):
            pc, pt, _ = genealogies(parent, power=power, seed=seed+101+i*313, scale=b.scale)
            all_cc.append(pc); all_tt.append(pt)
        cc = np.concatenate(all_cc); tt = np.concatenate(all_tt)
        gaps = np.diff(np.column_stack([np.zeros(len(tt)), tt[:, n:]]), axis=1)
        proposal = [reference_log_density(gaps, n)]
        proposal.extend(genealogy_basis_density(cc, tt, p, scale=b.scale)[:, 0] for p in parents)
        logq = logsumexp(proposal, axis=0)-np.log(len(proposal))
        u = qmc.Sobol(1, scramble=True, seed=seed+701).random_base2(int(np.log2(len(all_cc[0]))))[:, 0]
        z = np.tile(ndtri(u.clip(1e-15, 1-1e-15)), len(all_cc))
        k = engine.class_index[b.clock]
        rates = fitrow['mu'][k]*np.exp(fitrow['sigma'][k]*z-fitrow['sigma'][k]**2/2)
        emission = np.zeros((len(b.source_ids), len(cc)))
        for relative, (patterns, counts) in zip(b.relative_rates, forward[0].compressed):
            lp = np.log(pruning_rate_vector(cc, tt, patterns, rates*relative, np.full(4, .25)))
            emission += counts @ lp.T
        banks.append((b, cc, tt, logq, emission))
    result = []; minimum_ess = []; unsupported = 0
    for c, p, initial in pool:
        coefficients = []; supports = []
        for b, cc, tt, logq, emission in banks:
            basis = genealogy_basis_density(cc, tt, c, p, scale=b.scale)
            ratios = basis-logq[:, None]
            masses = logsumexp(ratios, axis=0)
            if not np.isfinite(masses).all():
                break
            co = logsumexp(emission[:, :, None]+ratios[None], axis=1)-masses
            coefficients.append(co)
            supports.append(np.exp(2*masses-logsumexp(2*ratios, axis=0)))
        if len(coefficients) != len(banks):
            result.append(-np.inf); minimum_ess.append(0.); unsupported += 1; continue
        co = np.concatenate(coefficients); degree = co.shape[1]-1
        if degree <= 2:
            _, _, values = profile_routing(co, heterogeneous=degree == 2)
        else:
            values = profile_exchangeable(co, tolerance=1e-4, maxiter=40)['source_scores']
        result.append(float(values.sum())); minimum_ess.append(float(np.min(supports)))
    return np.array(result), dict(kind='full_latent_genealogy_feedback', power=power,
        samples_per_batch=(1+len(parents))*2**power, unsupported_candidates=unsupported,
        median_minimum_prior_basis_ess=float(np.median(minimum_ess)),
        role='Training-only candidate proposals; final acceptance uses forward sequence likelihood')


def choose_proposals(pool, scores, count, excluded, rng, fraction):
    available = [i for i in range(len(pool)) if i not in excluded]
    ranked = sorted(available, key=lambda i: (-scores[i], i))
    take = min(count, len(available)); exploit = take - max(1, int(np.ceil(take * fraction)))
    chosen = []; structures = set()
    for i in ranked:
        c, p, _ = pool[i]; key = (str(c.tree), p.recipient_mask, p.donor_mask)
        if key in structures:
            continue
        chosen.append(i); structures.add(key)
        if len(chosen) >= exploit:
            break
    if exploit <= 0:
        chosen = []
    unused = [i for i in available if i not in chosen]
    if len(chosen) < take:
        chosen.extend(rng.choice(unused, take-len(chosen), replace=False).tolist())
    return chosen


def distinct_candidates(records, limit):
    out = []; graphs = []
    for row in sorted(records, key=lambda r: -r['fit']['score']):
        c, _ = restore_history(row['history']); g = history_graph(c.tree, row['event'])
        if any(equivalent(g, old) and row['fit']['model'] == other['fit']['model']
               for old, other in zip(graphs, out)):
            continue
        out.append(row); graphs.append(g)
        if len(out) >= limit:
            break
    return out


def build_scaffolds(batches, engine, outgroup):
    blocks = [np.concatenate([p[i] for p in b.partitions], axis=1)
              for b in batches for i in range(len(b.source_ids))]
    pair_keys = tuple(sorted({(b.clock, b.scale) for b in batches}))
    pair_index = {key: i for i, key in enumerate(pair_keys)}
    families = [pair_index[b.clock, b.scale] for b in batches for _ in b.source_ids]
    # Pair fitting is used only to initialize geometry. The complete-source
    # score subsequently decides which structures survive.
    scales = [key[1] for key in pair_keys]
    pdata = PairCountData.from_blocks(blocks, families=families, scales=scales)
    counts = PartitionedCountData.from_partitions([[x] for x in blocks],
        source_scales=[b.scale for b in batches for _ in b.source_ids],
        rate_groups=[(f,) for f in families])
    objective = PartitionedPairObjective(counts, np.arange(engine.materials), quadrature=32, rate_quadrature=7)
    result = []
    ingroup = tuple(i for i in range(engine.materials) if i != outgroup)
    for tree in (canonical((t, outgroup)) for t in rooted_trees(ingroup)):
        c, mu = starting_chart(pdata, np.arange(engine.materials), tree)
        fit = fit_partitioned_tree(objective, c, mu, maxiter=70, fit_sigma=engine.regions >= 12)
        # Separate zero-length starting splits so all branch intervals exist.
        ages = {}; n = engine.materials
        old = {int(p): float(t) for p, t in zip(fit['chart'].parents, fit['chart'].ages)}
        for j, t in enumerate(v for v in nodes(tree) if not isinstance(v, int)):
            ages[t] = max(old[n+j], max(ages.get(ch, 0.) for ch in t) + .0001)
        c = population_chart(tree, [ages[t] for t in nodes(tree) if not isinstance(t, int)])
        weights = np.bincount(families, minlength=len(pair_keys))
        rates = []; sigmas = []; counts_by_class = []
        for clock in engine.classes:
            ids = [j for j, key in enumerate(pair_keys) if key[0] == clock]
            w = weights[ids]
            rates.append(float(np.exp(np.average(np.log(np.asarray(fit['rates'])[ids]), weights=w))))
            sigmas.append(float(np.average(np.asarray(fit['sigmas'])[ids], weights=w)))
            counts_by_class.append(int(w.sum()))
        sigma = np.array(sigmas); counts_by_class = np.array(counts_by_class)
        sigma[counts_by_class < 8] = 0.
        row = engine.fit_point(c, None, np.asarray(rates), sigma)
        result.append((c, row))
    return result


def fit(batches, *, material_ids=None, outgroup=None, config=None, guide_factory=None, progress=None):
    """One entry, one common graph, posterior source relations and contact set.

    guide_factory(training_batches) may return a finite source x material x
    material affinity array. It must fit only those training observations.
    Fitted parameters/candidates are frozen before opening validation/test.
    """
    config = UnifiedConfig() if config is None else config
    batches, n, source_ids = validate_batches(batches)
    if not 4 <= n <= 6:
        raise ValueError('Experimental whole-history search supports 4..6 terminal units; larger studies are not subsampled')
    if config.mode not in ('distance', 'one_way', 'feedback'):
        raise ValueError('Unknown search mode')
    if config.feedback_kind not in ('latent', 'pair') or config.posterior_replicates < 1:
        raise ValueError('Known feedback kind and positive posterior replicate count required')
    if config.proposal_budget < 4 or config.refinement_count < 1 or not 0 < config.exploration_fraction <= 1:
        raise ValueError('Positive search budgets and exploration fraction in (0,1] required')
    if not 1 <= config.power <= config.evaluation_power <= 20 or not 1 <= config.posterior_power <= 20:
        raise ValueError('Valid QMC powers required')
    outgroup = n-1 if outgroup is None else int(outgroup)
    if not 0 <= outgroup < n:
        raise ValueError('Valid outgroup index required')
    labels = list(map(str, range(n))) if material_ids is None else list(map(str, material_ids))
    if len(labels) != n or len(set(labels)) != n:
        raise ValueError('Unique identifiers for every material required')
    started = time.perf_counter(); rng = np.random.default_rng(config.seed)
    (training, validation, testing), split = split_sources(batches, config)
    train = HistoryEngine(training, power=config.power, seeds=[config.seed+11])
    if progress:
        progress('Fitting DNA-only population-tree proposals')
    scaffolds = build_scaffolds(training, train, outgroup)
    records = [make_record(c, None, f) for c, f in scaffolds]
    best_tree = max(records, key=lambda r: r['fit']['score'])
    if config.mode == 'distance':
        observed = []
        for b in training:
            for i in range(len(b.source_ids)):
                dna = np.concatenate([p[i] for p in b.partitions], axis=1)
                valid = (dna[:, None] < 4) & (dna[None] < 4)
                d = ((dna[:, None] != dna[None]) & valid).sum(-1) / np.maximum(valid.sum(-1), 1)
                observed.append(-d)
        guide = np.mean(normalize_relations(np.array(observed), outgroup), axis=0)[None]
        guide_name = 'pooled_pair_distance'
    elif guide_factory is None:
        guide = dictionary_relations(training, config.seed)
        guide_name = 'categorical_source_dictionary (not frozen ROEF-DR)'
    else:
        guide = np.asarray(guide_factory(training), float)
        if guide.ndim != 3 or guide.shape[1:] != (n, n) or not np.isfinite(guide).all():
            raise ValueError('Training-only guide must return source x material x material affinities')
        guide_name = 'supplied_training_only_factory'
    pool = []
    for c, initial in scaffolds:
        age0 = {int(p): float(t) for p, t in zip(c.parents, c.ages)}
        root = 2*n-2; ingroup_mask = ((1 << n)-1) ^ (1 << outgroup)
        ingroup_node = next(i for i, m in enumerate(c.masks) if m == ingroup_mask)
        for stretch in (1., 2.5):
            ages = dict(age0); ages[ingroup_node] *= stretch
            ages[root] = max(ages[root], ages[ingroup_node] + .05)
            chart = population_chart(c.tree, [ages[i] for i in range(n, 2*n-1)])
            for e in event_bank(chart, outgroup=outgroup, fractions=(.2, .5, .8)):
                if e['epoch_upper']-e['epoch_lower'] < 1e-6:
                    continue
                pulse = PopulationPulse(e['recipient_mask'], e['donor_mask'], e['time'])
                pool.append((chart, pulse, initial))
    scores = proposal_ranking(pool, guide, n, outgroup)
    excluded = set(); trace = []; feedback = None
    rounds = 2
    for iteration in range(rounds):
        count = config.proposal_budget//2 if iteration == 0 else config.proposal_budget-len(excluded)
        indices = choose_proposals(pool, scores, count, excluded, rng, config.exploration_fraction)
        for i in indices:
            c, pulse, initial = pool[i]
            for family in ('homogeneous', 'heterogeneous'):
                # Degree one cannot distinguish the two families.
                if family == 'heterogeneous' and pulse.recipient_mask.bit_count() == 1:
                    continue
                row = train.fit_point(c, pulse, initial['mu'], initial['sigma'], family)
                records.append(make_record(c, pulse, row))
        excluded.update(indices)
        best = max(records, key=lambda r: r['fit']['score'])
        item = dict(round=iteration+1, proposals=indices, best_training_score=best['fit']['score'],
                    best_event=best['event'], feedback_used=iteration > 0 and config.mode == 'feedback')
        if config.mode == 'feedback' and iteration == 0:
            post_engine = HistoryEngine(training, power=config.posterior_power, seeds=[config.seed+31])
            feedback = posterior_relations(post_engine, best)
            # Joint E step: source relations conditioned on the incumbent
            # history become the next guide, retaining original exploration.
            if config.feedback_kind == 'latent':
                scores, latent_audit = latent_proposal_ranking(pool, train, best,
                    power=min(config.posterior_power, 11), seed=config.seed+73)
                item['latent_feedback'] = latent_audit
            else:
                updated = feedback['posterior']
                scores = proposal_ranking(pool, updated, n, outgroup)
            item['feedback_ess_median'] = float(np.median(feedback['effective_genealogies']))
        trace.append(item)
        if progress:
            progress(f'History/source update {iteration+1}/{rounds}: {len(excluded)} contacts evaluated')
    # Refine a common budget of distinct training-selected graph/model classes.
    event_records = distinct_candidates([r for r in records if r['event'] is not None], config.refinement_count)
    selected_tree = max([r for r in records if r['event'] is None], key=lambda r: r['fit']['score'])
    refinements = [selected_tree] + event_records
    for i, r in enumerate(refinements):
        c, _ = restore_history(r['history']); pulse = None if r['event'] is None else PopulationPulse(**r['event'])
        c, pulse, row = refine(train, c, pulse, r['fit'], r['fit']['model'], config.refinement_sweeps)
        records.append(make_record(c, pulse, row))
        if progress:
            progress(f'Joint geometry/clock refinement {i+1}/{len(refinements)}')
    # Training-only pruning before validation; retain a variety of trees as
    # well as networks. Posterior-set coverage is conditional on this search.
    trees = distinct_candidates([r for r in records if r['event'] is None], 3)
    events = distinct_candidates([r for r in records if r['event'] is not None], 5)
    candidates = trees + events
    seeds = [config.seed+101, config.seed+307]
    if split['mode'] == 'regions':
        val_engine = HistoryEngine(validation, power=config.evaluation_power, seeds=seeds)
        test_engine = HistoryEngine(testing, power=config.evaluation_power, seeds=[s+1009 for s in seeds])
        def prediction(row, target):
            c, _ = restore_history(row['history']); p = None if row['event'] is None else PopulationPulse(**row['event'])
            return target.score(c, p, row['fit'])
        val = np.array([prediction(r, val_engine) for r in candidates])
        chosen, selection = select_regions(val, [r['complexity'] for r in candidates])
        predicted = prediction(candidates[chosen], test_engine)
        if val.shape[1] >= 4:
            pset = predictive_history_set(val.T, seed=config.seed+401, replicates=1000)
            resolution = summarize_population_contacts(candidates, pset['retained'])
        else:
            pset = None
            resolution = dict(contact_presence='insufficient_validation_sources',
                common_backbone_clades=[], contact=None, independent_validation_sources=val.shape[1])
        conditional = False
    else:
        # p(D_val | D_train,H) and p(D_test | D_train,D_val,H), integrating
        # the SAME genealogy/rate across conditioning and predicted positions.
        train_val = combine_observations(training, validation)
        full = combine_observations(train_val, testing)
        engines = [HistoryEngine(b, power=config.evaluation_power, seeds=seeds) for b in (training, train_val, full)]
        def scores_at(row, engine):
            c, _ = restore_history(row['history']); p = None if row['event'] is None else PopulationPulse(**row['event'])
            return engine.score(c, p, row['fit'])
        val = np.array([scores_at(r, engines[1])-scores_at(r, engines[0]) for r in candidates])
        penalized = val.sum(1)-config.few_source_penalty*np.array([r['complexity'] for r in candidates])
        chosen = int(np.argmax(penalized))
        selection = dict(rule='conditional_predictive_complexity', complexity_penalty=config.few_source_penalty,
                         penalized_scores=penalized, independent_sources=len(source_ids))
        predicted = scores_at(candidates[chosen], engines[2])-scores_at(candidates[chosen], engines[1])
        pset = None
        resolution = dict(contact_presence='few_sources_unresolved', common_backbone_clades=[], contact=None)
        conditional = True
    # A final E step creates the source map from the selected history.
    full_engine = HistoryEngine(batches, power=max(config.posterior_power, config.evaluation_power),
                               seeds=[config.seed+601+i*211 for i in range(config.posterior_replicates)])
    post = posterior_relations(full_engine, candidates[chosen])
    return dict(method='Unified relation/history prototype', version=METHOD_VERSION, config=asdict(config),
        material_ids=labels, source_ids=source_ids, outgroup=outgroup, split=split,
        selected=chosen, candidates=candidates, selection=selection, validation_scores=val,
        test_scores=predicted, test_conditioning='previous positions of same sources' if conditional else 'new independent sources',
        predictive_set=pset, resolution=resolution, source_relations=post, search_trace=trace,
        guide=dict(kind=guide_name, relation_matrices=guide, role='proposal only; no extra likelihood term'),
        search=dict(proposals_scored=len(excluded), proposal_pool=len(pool),
                    full_source_evaluations=train.evaluations, full_target_materials=n,
                    scope='All input terminal units, 0/1 pulse, finite searched graph set; no inferred population reassignment'),
        seconds=time.perf_counter()-started)


def fit_paired_panel(discovery, confirmation, target_indices, *, material_ids=None,
                     outgroup=None, config=None, progress=None):
    """One call trains actual ROEF-DR and fits a declared small target history.

    The reference cohort may exceed the historical target capacity. The user
    explicitly supplies target_indices; no material is silently dropped. All
    reference training uses the same position masks as the target's historical
    training split. Reference affinities retain their predictive meaning and
    are distinguished from posterior relations of the target history.
    """
    from .dual_residual import fit as fit_dr, validate_pair
    from .roef_history import predictive_affinity
    cfg = UnifiedConfig() if config is None else config
    x, y = validate_pair(discovery, confirmation)
    ix = np.asarray(target_indices)
    if ix.ndim != 1 or not 4 <= len(ix) <= 6 or not np.issubdtype(ix.dtype, np.integer):
        raise ValueError('Declare 4..6 integer target indices for the local historical panel')
    if len(set(ix)) != len(ix) or np.any(ix < 0) or np.any(ix >= len(x)):
        raise ValueError('Distinct valid historical target indices required')
    if cfg.split == 'regions' or cfg.mode == 'distance':
        raise ValueError('Paired-reference ROEF guide requires conditional positions and one_way/feedback mode')
    labels = list(map(str, range(len(x)))) if material_ids is None else list(map(str, material_ids))
    if len(labels) != len(x) or len(set(labels)) != len(labels):
        raise ValueError('Unique identifiers for every reference material required')
    reference = (SourceBatch('plastid', (x[None],), ('plastid',), clock='plastid'),
                 SourceBatch('ITS', (y[None],), ('ITS',), clock='ITS'))
    (train_reference, _, _), _ = split_sources(reference, cfg)
    xt, yt = (b.partitions[0][0] for b in train_reference)
    paired = (xt < 4).any(1) & (yt < 4).any(1)
    if paired.sum() < 18:
        raise ValueError('Actual ROEF-DR requires at least 18 paired reference materials with training observations')
    panel = tuple(replace(b, partitions=tuple(p[:, ix] for p in b.partitions)) for b in reference)
    learned = {}
    def factory(training):
        if not np.array_equal(training[0].partitions[0][0], xt[ix]) or not np.array_equal(training[1].partitions[0][0], yt[ix]):
            raise ArithmeticError('Reference/target training masks do not match')
        aff = []; summaries = []
        for name, a, b in [('cp_to_ITS', xt, yt), ('ITS_to_cp', yt, xt)]:
            callback = None if progress is None else lambda msg, name=name: progress(f'ROEF-DR {name}: {msg}')
            model = fit_dr(a[paired], b[paired], progress=callback)
            aff.append(predictive_affinity(model, a, b))
            summaries.append(dict(direction=name, training_materials=int(paired.sum()), weights=model.weights))
        learned.update(reference_predictive_affinities=np.array(aff), model_summaries=summaries)
        return np.array([a[np.ix_(ix, ix)] for a in aff])
    result = fit(panel, material_ids=[labels[i] for i in ix], outgroup=outgroup,
                 config=cfg, guide_factory=factory, progress=progress)
    result['guide']['kind'] = 'frozen_ROEF-DR_bidirectional_training_only'
    result['reference'] = dict(material_ids=labels, historical_target_indices=ix,
        training_materials=int(paired.sum()), **learned,
        scope='Reference predictive relations cover the cohort; common historical graph covers the explicitly declared target panel')
    return result
