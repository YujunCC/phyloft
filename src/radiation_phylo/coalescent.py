"""A small, explicit sequence-integrated coalescent/pulse likelihood prototype.

One sampled haploid lineage per population, known diploid Ne/times/mutation rate,
no intralocus recombination, JC69, and one prespecified C -> B pulse. With this
sampling, the pulse likelihood is exactly a mixture of two displayed MSC trees.
This is not a general network search, a model of ITS, or a Haworthia demographic fit.
"""
from __future__ import annotations

from itertools import product

from numba import njit
import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc
from threadpoolctl import threadpool_limits


def canonical_pattern(states):
    labels = {}
    return tuple(labels.setdefault(int(x), len(labels)) for x in states)


PATTERNS = np.array(sorted({canonical_pattern(x) for x in product(range(4), repeat=4)}), dtype=np.int8)
PATTERN_LOOKUP = {tuple(x): i for i, x in enumerate(PATTERNS)}
MULTIPLICITIES = np.array([np.prod(np.arange(4, 4-len(set(x)), -1)) for x in PATTERNS], dtype=float)
TWO_TWO_INDICES = [PATTERN_LOOKUP[x] for x in [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)]]
PERMUTATIONS = np.array([(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)], dtype=np.int8)


@njit(cache=True)
def sample_genealogies(uniforms, first_pair, t_first, t_ingroup, t_outgroup, Ne):
    """Exact constant-Ne 4-lineage MSC using inverse transforms of uniforms.

    A scrambled Sobol sequence supplies quasi-Monte Carlo points; no fitted
    topology or branch-length proposal is used. Coalescence rate per pair 1/2Ne.
    """
    m = len(uniforms)
    topologies = np.empty(m, dtype=np.int8)
    lengths = np.zeros((m, 5))
    tmrcas = np.zeros((m, 6))
    for draw in range(m):
        bits = np.array([1, 2, 4, 8], dtype=np.int64)
        pop = np.array([0, 1, 2, 3], dtype=np.int64)
        n, cursor = 4, 0
        times = np.zeros((4, 4))
        pop[first_pair[0]] = 4
        pop[first_pair[1]] = 4
        time = t_first
        for stage in range(3):
            limit = t_ingroup if stage == 0 else t_outgroup if stage == 1 else 1e100
            while n > 1:
                pairs = np.empty((6, 2), dtype=np.int64)
                number = 0
                for a in range(n):
                    for b in range(a+1, n):
                        if pop[a] == pop[b]:
                            pairs[number, 0], pairs[number, 1] = a, b
                            number += 1
                if number == 0:
                    break
                wait = -np.log(max(uniforms[draw, cursor], 1e-15)) * (2*Ne) / number
                cursor += 1
                if time + wait >= limit:
                    break
                time += wait
                chosen = min(int(uniforms[draw, cursor] * number), number-1)
                cursor += 1
                a, b = pairs[chosen]
                for i in range(4):
                    for j in range(i+1, 4):
                        if ((bits[a] & (1 << i)) and (bits[b] & (1 << j))) or ((bits[b] & (1 << i)) and (bits[a] & (1 << j))):
                            times[i, j] = times[j, i] = time
                bits[a] |= bits[b]
                bits[b], pop[b] = bits[n-1], pop[n-1]
                n -= 1
            time = limit
            if stage == 0:
                for i in range(n):
                    if pop[i] != 3:
                        pop[i] = 5
            elif stage == 1:
                for i in range(n):
                    pop[i] = 6
        sums = np.array([times[0, 1]+times[2, 3], times[0, 2]+times[1, 3], times[0, 3]+times[1, 2]])
        topology = np.argmin(sums)
        topologies[draw] = topology
        a, b, c, d = PERMUTATIONS[topology]
        distances = 2*times
        lengths[draw, 0] = (distances[a, b]+distances[a, c]-distances[b, c])/2
        lengths[draw, 1] = (distances[a, b]+distances[b, c]-distances[a, c])/2
        lengths[draw, 2] = (distances[c, d]+distances[a, c]-distances[a, d])/2
        lengths[draw, 3] = (distances[c, d]+distances[a, d]-distances[a, c])/2
        lengths[draw, 4] = (distances[a, c]+distances[b, d]-distances[a, b]-distances[c, d])/2
        tmrcas[draw] = np.array([times[0, 1], times[0, 2], times[0, 3], times[1, 2], times[1, 3], times[2, 3]])
    return topologies, np.maximum(lengths, 0.), tmrcas


def genealogy_pool(power=14, seed=20261022, transferred=False, Ne=10000.):
    uniforms = qmc.Sobol(16, scramble=True, seed=seed).random_base2(power)
    return sample_genealogies(uniforms, np.array([1, 2] if transferred else [0, 1]),
                               1000. if transferred else 2000., 4000., 80000., Ne)


@njit(cache=True)
def pattern_probabilities(topologies, lengths, mutation_rate):
    """Probability of each of the 15 JC69-symmetric site categories."""
    result = np.zeros((len(topologies), 15))
    for draw in range(len(topologies)):
        transition = np.empty((5, 4, 4))
        for edge in range(5):
            decay = np.exp(-4*mutation_rate*lengths[draw, edge]/3)
            for i in range(4):
                for j in range(4):
                    transition[edge, i, j] = (1-decay)/4 + (decay if i == j else 0.)
        permutation = PERMUTATIONS[topologies[draw]]
        for pattern in range(15):
            a, b, c, d = PATTERNS[pattern][permutation]
            probability = 0.
            for i in range(4):
                left = .25*transition[0, i, a]*transition[1, i, b]
                for j in range(4):
                    probability += left*transition[4, i, j]*transition[2, j, c]*transition[3, j, d]
            result[draw, pattern] = probability*MULTIPLICITIES[pattern]
    return result


def integrated_loglik(counts: np.ndarray, probabilities: np.ndarray, chunk=128):
    """Integrate once per genealogy/locus, not once per nucleotide site.

    Returns log evidence and a weight-concentration ESS diagnostic. Sobol ESS
    is not a standard error; independent scrambles check integration accuracy.
    Repeated count vectors are scored once as a computational optimization.
    """
    counts = np.asarray(counts)
    unique, inverse = np.unique(counts, axis=0, return_inverse=True)
    logp = np.log(np.maximum(probabilities, 1e-300)).T.copy()
    log_evidence, ess = np.empty(len(unique)), np.empty(len(unique))
    with threadpool_limits(limits=4):
        for start in range(0, len(unique), chunk):
            scores = unique[start:start+chunk].astype(float) @ logp
            first = logsumexp(scores, axis=1)
            second = logsumexp(2*scores, axis=1)
            log_evidence[start:start+chunk] = first - np.log(len(probabilities))
            ess[start:start+chunk] = np.exp(2*first-second)
    return log_evidence[inverse], ess[inverse]


def fit_pulse(log0, log1):
    """Concave maximum likelihood in gamma for a fixed pulse candidate.

    Input shape (replicates, loci); a root search avoids a coarse gamma grid.
    No parameter posterior or universal likelihood-ratio cutoff is implied.
    """
    log0, log1 = np.atleast_2d(log0), np.atleast_2d(log1)
    offset = np.maximum(log0, log1)
    a, b = np.exp(log0-offset), np.exp(log1-offset)
    delta = b-a
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for _ in range(40):
        mid = (lo+hi)/2
        derivative = np.sum(delta/np.maximum(a+mid[:, None]*delta, 1e-300), axis=1)
        lo = np.where(derivative > 0, mid, lo)
        hi = np.where(derivative <= 0, mid, hi)
    gamma = (lo+hi)/2
    gamma[np.sum(delta/np.maximum(a, 1e-300), axis=1) <= 0] = 0
    gamma[np.sum(delta/np.maximum(b, 1e-300), axis=1) >= 0] = 1
    best = np.sum(offset + np.log(np.maximum(a+gamma[:, None]*delta, 1e-300)), axis=1)
    lr = np.maximum(0, 2*(best-np.sum(log0, axis=1)))
    # A completely flat likelihood identifies no gamma. Avoid a boundary value
    # manufactured solely by the optimizer's tie-breaking convention.
    gamma[np.all(delta == 0, axis=1)] = np.nan
    return gamma, lr


def sequence_counts(tree_sequence, mutation_rate, seed, fragments=(409,)):
    """Independent simulator observation adapter; returns category counts."""
    import msprime
    mutated = msprime.sim_mutations(tree_sequence, rate=mutation_rate, random_seed=seed, model=msprime.JC69())
    output = np.zeros((len(fragments), 15), dtype=np.int32)
    output[:, 0] = fragments
    boundaries = np.cumsum(fragments)
    for variant in mutated.variants():
        index = min(int(np.searchsorted(boundaries, variant.site.position, side="right")), len(fragments)-1)
        code = PATTERN_LOOKUP[canonical_pattern(variant.genotypes)]
        output[index, 0] -= 1
        output[index, code] += 1
    return output
