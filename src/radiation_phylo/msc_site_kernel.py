"""Exact JC69 / constant-Ne MSC site marginals by a partition process.

This integrates a SINGLE site's random genealogy, not a whole locus likelihood.
Quartets and sites within a locus may be dependent. Statistical comparisons must
therefore retain genomic blocks. Times are in 2Ne generations, mu in mutations
per site per 2Ne generations. Neither absolute dates nor Ne are identified.
"""
from itertools import combinations, permutations, product

import numpy as np
from numba import njit

from .coalescent import PATTERNS, MULTIPLICITIES, canonical_pattern


def _partitions(items):
    if not items:
        yield ()
        return
    first, *rest = items
    for p in _partitions(rest):
        yield tuple(sorted((first,) + p))
        for j in range(len(p)):
            yield tuple(sorted(p[:j] + (p[j] | first,) + p[j + 1:]))


PARTITIONS = sorted(set(_partitions([1, 2, 4, 8])), key=lambda p: (len(p), p))
_INDEX = {p: i for i, p in enumerate(PARTITIONS)}
_START = _INDEX[(1, 2, 4, 8)]
_TARGET = np.full((15, 6), -1, np.int64)
_UNION = np.zeros((15, 6), np.int64)
_MERGES = np.zeros(15, np.int64)
for _s, _p in enumerate(PARTITIONS):
    for _j, (_a, _b) in enumerate(combinations(range(len(_p)), 2)):
        _u = _p[_a] | _p[_b]
        _new = tuple(sorted([v for k, v in enumerate(_p) if k not in (_a, _b)] + [_u]))
        _TARGET[_s, _j], _UNION[_s, _j] = _INDEX[_new], _u
        _MERGES[_s] += 1


def _character_orbit(characters):
    # A JC automorphism permutes the three nonzero Klein-group characters.
    return min(tuple(0 if x == 0 else p[x - 1] for x in characters)
               for p in permutations((1, 2, 3)))


_CHARS = [c for c in product(range(4), repeat=4) if c[0] ^ c[1] ^ c[2] ^ c[3] == 0]
CHARACTERS = np.array(sorted({_character_orbit(c) for c in _CHARS}), dtype=np.int64)
_CHAR_INDEX = {tuple(c): i for i, c in enumerate(CHARACTERS)}
_KILL_COUNTS = np.zeros((15, 15), float)
for _h, _c in enumerate(CHARACTERS):
    for _s, _p in enumerate(PARTITIONS):
        for _block in _p:
            _xor = 0
            for _i in range(4):
                if _block & (1 << _i):
                    _xor ^= int(_c[_i])
            _KILL_COUNTS[_h, _s] += _xor != 0

_TRANSFORM = np.zeros((15, 15), float)
for _p, _states in enumerate(PATTERNS):
    for _c in _CHARS:
        _parity = sum((int(a) & int(b)).bit_count() for a, b in zip(_states, _c)) % 2
        _TRANSFORM[_p, _CHAR_INDEX[_character_orbit(_c)]] += (-1.) ** _parity
_TRANSFORM *= MULTIPLICITIES[:, None] / 256.


@njit(cache=True)
def _root_expectation(rho):
    values = np.ones((15, 15))
    # States are ordered by increasing lineage count; every merge points back.
    for s in range(1, 15):
        for h in range(15):
            total = 0.
            for j in range(_MERGES[s]):
                total += values[h, _TARGET[s, j]]
            values[h, s] = total / (_MERGES[s] + rho * _KILL_COUNTS[h, s])
    return values


@njit(cache=True)
def _propagate(distribution, duration, allowed, rho):
    """Positive uniformization of the substochastic Feynman--Kac generator."""
    if duration <= 0:
        return distribution
    rate = 6. + 4. * rho
    steps = max(1, int(np.ceil(rate * duration / 12.)))
    z = rate * duration / steps
    for piece in range(steps):
        term = distribution.copy()
        weight = np.exp(-z)
        accum = weight * term
        for k in range(1, 160):
            nxt = np.zeros_like(term)
            for s in range(15):
                number = 0
                for j in range(_MERGES[s]):
                    if allowed[_UNION[s, j]]:
                        number += 1
                        target = _TARGET[s, j]
                        for h in range(15):
                            nxt[h, target] += term[h, s] / rate
                for h in range(15):
                    nxt[h, s] += term[h, s] * (1. - (number + rho * _KILL_COUNTS[h, s]) / rate)
            term = nxt
            weight *= z / k
            accum += weight * term
            if k > z and weight < 2e-16:
                break
        distribution = accum
    return distribution


@njit(cache=True)
def _quartet_fourier(ages, mu):
    # ages[i,j] is the species MRCA time, not a sampled gene MRCA.
    pairages = np.array([ages[0, 1], ages[0, 2], ages[0, 3], ages[1, 2], ages[1, 3], ages[2, 3]])
    times = np.sort(pairages)
    distribution = np.zeros((15, 15))
    distribution[:, _START] = 1.
    previous = 0.
    allowed = np.zeros(16, np.bool_)
    rho = 4. * mu / 3.
    for time in times:
        if time > previous:
            distribution = _propagate(distribution, time - previous, allowed, rho)
            previous = time
        for subset in range(1, 16):
            good = True
            for a in range(4):
                if subset & (1 << a):
                    for b in range(a + 1, 4):
                        if subset & (1 << b) and ages[a, b] > time + 1e-12:
                            good = False
            allowed[subset] = good
    ancestral = _root_expectation(rho)
    return np.sum(distribution * ancestral, axis=1)


@njit(cache=True)
def _site_probabilities(ages, quartets, mu):
    result = np.zeros((len(quartets), 15))
    for qi in range(len(quartets)):
        local = np.zeros((4, 4))
        for a in range(4):
            for b in range(4):
                local[a, b] = ages[quartets[qi, a], quartets[qi, b]]
        f = _quartet_fourier(local, mu)
        for p in range(15):
            for h in range(15):
                result[qi, p] += _TRANSFORM[p, h] * f[h]
    return result


def msc_site_probabilities(ages, mu, quartets=None):
    """Return exact 15-class probabilities for each marginal gene quartet.

    A symmetric ultrametric species-MRCA matrix is required. The mathematical
    model assumes a common, constant coalescence rate in every population.
    """
    ages = np.asarray(ages, dtype=float)
    if (ages.ndim != 2 or ages.shape[0] != ages.shape[1] or len(ages) < 4
            or not np.isfinite(ages).all() or np.any(ages < 0)
            or not np.allclose(ages, ages.T) or np.any(np.diag(ages) != 0)
            or not np.isfinite(mu) or mu <= 0):
        raise ValueError('A nonnegative symmetric species-age matrix and positive mu are required')
    # Check the strong ultrametric inequality, not only the matrix dimensions.
    for k in range(len(ages)):
        if np.any(ages > np.maximum(ages[:, k, None], ages[None, k, :]) + 1e-10):
            raise ValueError('Species MRCA ages must be ultrametric')
    quartets = np.array(list(combinations(range(len(ages)), 4)) if quartets is None else quartets, dtype=np.int64)
    if (quartets.ndim != 2 or quartets.shape[1] != 4 or np.any(quartets < 0)
            or np.any(quartets >= len(ages)) or np.any(np.diff(quartets, axis=1) <= 0)):
        raise ValueError('Quartets must contain four increasing valid indices')
    return _site_probabilities(np.ascontiguousarray(ages), quartets, float(mu))


_CATEGORY_LOOKUP = np.zeros(256, np.int64)
for _i, _state in enumerate(product(range(4), repeat=4)):
    _CATEGORY_LOOKUP[_i] = next(j for j, p in enumerate(PATTERNS) if tuple(p) == canonical_pattern(_state))


@njit(cache=True)
def _category_counts(chars, quartets):
    counts = np.zeros((len(quartets), 15), np.int64)
    for qi in range(len(quartets)):
        for site in range(chars.shape[1]):
            a, b, c, d = chars[quartets[qi, 0], site], chars[quartets[qi, 1], site], chars[quartets[qi, 2], site], chars[quartets[qi, 3], site]
            if a < 4 and b < 4 and c < 4 and d < 4:
                counts[qi, _CATEGORY_LOOKUP[64 * a + 16 * b + 4 * c + d]] += 1
    return counts


def site_category_counts(encoded, quartets=None):
    """Keep invariant and singleton patterns; ambiguous quartet sites are omitted."""
    chars = np.asarray(encoded)
    if chars.ndim != 2 or len(chars) < 4 or np.any(chars < 0) or np.any(chars > 4):
        raise ValueError('Taxon by site encoding 0..4 required')
    q = np.array(list(combinations(range(len(chars)), 4)) if quartets is None else quartets, dtype=np.int64)
    return _category_counts(np.ascontiguousarray(chars, dtype=np.uint8), q)


# A second, independent representation also permits unequal base frequencies.
# A mutation in F81 resets an ancestral allele to pi. Retain both active
# ancestral blocks and finalized reset blocks: sum_partition 2^|partition|=94.
_CLUSTER_STATES = sorted([(p, active) for p in PARTITIONS for active in range(1 << len(p))],
                         key=lambda v: (v[1].bit_count(), v[0], v[1]))
_CLUSTER_INDEX = {s:i for i,s in enumerate(_CLUSTER_STATES)}
_CLUSTER_START = _CLUSTER_INDEX[((1, 2, 4, 8), 15)]
_CM_TARGET = np.full((94, 6), -1, np.int64)
_CM_UNION = np.zeros((94, 6), np.int64)
_CM_COUNT = np.zeros(94, np.int64)
_CR_TARGET = np.full((94, 4), -1, np.int64)
_CA_COUNT = np.zeros(94, np.int64)
_FINAL = np.full(94, -1, np.int64)
for _s, (_p, _active) in enumerate(_CLUSTER_STATES):
    _inds = [i for i in range(len(_p)) if _active & (1 << i)]
    _CA_COUNT[_s] = len(_inds)
    if not _inds:
        _FINAL[_s] = _INDEX[_p]
    for _k, _i in enumerate(_inds):
        _CR_TARGET[_s, _k] = _CLUSTER_INDEX[(_p, _active ^ (1 << _i))]
    for _k, (_i, _j) in enumerate(combinations(_inds, 2)):
        _u = _p[_i] | _p[_j]
        _newp = tuple(sorted([v for i,v in enumerate(_p) if i not in (_i, _j)] + [_u]))
        _new_active_blocks = {_p[i] for i in _inds if i not in (_i, _j)} | {_u}
        _new_active = sum(1 << i for i,v in enumerate(_newp) if v in _new_active_blocks)
        _CM_TARGET[_s, _k] = _CLUSTER_INDEX[(_newp, _new_active)]
        _CM_UNION[_s, _k] = _u
        _CM_COUNT[_s] += 1


def f81_cluster_emission(frequencies):
    """Map reset-ancestry partitions to the 15 observed equality classes."""
    pi = np.asarray(frequencies, dtype=float)
    if pi.shape != (4,) or np.any(pi <= 0) or not np.isfinite(pi).all() or not np.isclose(pi.sum(), 1.):
        raise ValueError('Four positive stationary base frequencies summing to one required')
    result = np.zeros((15, 15))
    for d, partition in enumerate(PARTITIONS):
        for c, pattern in enumerate(PATTERNS):
            counts = np.zeros(int(max(pattern)) + 1, int)
            valid = True
            for block in partition:
                states = {int(pattern[i]) for i in range(4) if block & (1 << i)}
                if len(states) != 1:
                    valid = False
                    break
                counts[next(iter(states))] += 1
            if valid:
                for colors in permutations(range(4), len(counts)):
                    result[d, c] += np.prod(pi[list(colors)] ** counts)
    return result


@njit(cache=True)
def _cluster_root(rho):
    result = np.zeros((94, 15))
    for s in range(94):
        if _CA_COUNT[s] == 0:
            result[s, _FINAL[s]] = 1.
        else:
            for j in range(_CM_COUNT[s]):
                result[s] += result[_CM_TARGET[s, j]]
            for j in range(_CA_COUNT[s]):
                result[s] += rho * result[_CR_TARGET[s, j]]
            result[s] /= _CM_COUNT[s] + rho * _CA_COUNT[s]
    return result


@njit(cache=True)
def _cluster_propagate(distribution, duration, allowed, rho):
    if duration <= 0:
        return distribution
    rate = 6. + 4. * rho
    steps = max(1, int(np.ceil(rate * duration / 12.)))
    z = rate * duration / steps
    for piece in range(steps):
        term = distribution.copy()
        weight = np.exp(-z)
        accum = weight * term
        for k in range(1, 160):
            nxt = np.zeros(94)
            for s in range(94):
                number = 0
                for j in range(_CM_COUNT[s]):
                    if allowed[_CM_UNION[s, j]]:
                        number += 1
                        nxt[_CM_TARGET[s, j]] += term[s] / rate
                for j in range(_CA_COUNT[s]):
                    nxt[_CR_TARGET[s, j]] += term[s] * rho / rate
                nxt[s] += term[s] * (1. - (number + rho * _CA_COUNT[s]) / rate)
            term = nxt
            weight *= z / k
            accum += weight * term
            if k > z and weight < 2e-16:
                break
        distribution = accum
    return distribution


@njit(cache=True)
def _f81_site_probabilities(ages, quartets, mu, heterozygosity, emission, terminal_lengths):
    rho = mu / heterozygosity
    ancestral = _cluster_root(rho)
    result = np.zeros((len(quartets), 15))
    for qi in range(len(quartets)):
        q = quartets[qi]
        pairages = np.array([ages[q[0], q[1]], ages[q[0], q[2]], ages[q[0], q[3]],
                            ages[q[1], q[2]], ages[q[1], q[3]], ages[q[2], q[3]]])
        times = np.sort(pairages)
        distribution = np.zeros(94)
        # Optional additional, tree-independent terminal substitutions. These
        # are nuisance lengths, not extra coalescent time or exchange weights.
        for active in range(16):
            probability = 1.
            for i in range(4):
                no_reset = np.exp(-terminal_lengths[q[i]] / heterozygosity)
                probability *= no_reset if active & (1 << i) else 1-no_reset
            # The all-singleton state with this active subset is precomputed
            # below, outside Numba's state dictionary restrictions.
            distribution[_INITIAL_CLUSTER_STATES[active]] = probability
        previous = 0.
        allowed = np.zeros(16, np.bool_)
        for t in times:
            if t > previous:
                distribution = _cluster_propagate(distribution, t-previous, allowed, rho)
                previous = t
            for subset in range(1, 16):
                good = True
                for a in range(4):
                    if subset & (1 << a):
                        for b in range(a+1, 4):
                            if subset & (1 << b) and ages[q[a], q[b]] > t+1e-12:
                                good = False
                allowed[subset] = good
        reset_partition = distribution @ ancestral
        result[qi] = reset_partition @ emission
    return result


_INITIAL_CLUSTER_STATES = np.array([_CLUSTER_INDEX[((1, 2, 4, 8), active)] for active in range(16)], np.int64)


def f81_msc_site_probabilities(ages, mu, frequencies, quartets=None, terminal_lengths=None):
    """Exact F81/MSC single-site marginals, including nucleotide bias.

    The 94-state reset/coalescent propagator is deterministic. As with the JC
    version, its use in a product over dependent sites is composite likelihood.
    """
    # Reuse the validated age/quartet interface. The JC values themselves are
    # deliberately not used in the F81 calculation.
    ages = np.asarray(ages, dtype=float)
    q = np.array(list(combinations(range(len(ages)), 4)) if quartets is None else quartets, np.int64)
    msc_site_probabilities(ages, mu, q)
    pi = np.asarray(frequencies, dtype=float)
    emission = f81_cluster_emission(pi)
    extra = np.zeros(len(ages)) if terminal_lengths is None else np.asarray(terminal_lengths, dtype=float)
    if extra.shape != (len(ages),) or np.any(extra < 0) or not np.isfinite(extra).all():
        raise ValueError('One nonnegative terminal substitution length per tip required')
    return _f81_site_probabilities(ages, q, float(mu), float(1-pi@pi), emission, extra)
