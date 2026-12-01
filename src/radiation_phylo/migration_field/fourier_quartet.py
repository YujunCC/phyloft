"""Compact JC69 quartet probabilities, with pruning at cancellation limits.

The 64 Fourier characters fall into 15 exchangeability classes. This is an
algebraic evaluation of the existing observation model, not a new model.
"""
from itertools import combinations, product
import numpy as np
from .full_quartet import PATTERNS, MULTIPLICITY, probabilities as pruning

PAIRS = tuple(combinations(range(4), 2))
TRIPLES = tuple(combinations(range(4), 3))
SPLITS = ((0, 5), (1, 4), (2, 3))


def _coefficients():
    coef = np.zeros((15, 15))
    for first in product(range(4), repeat=3):
        h = (*first, first[0] ^ first[1] ^ first[2])
        active = tuple(i for i, v in enumerate(h) if v)
        if not active:
            group = 0
        elif len(active) == 2:
            group = 1 + PAIRS.index(active)
        elif len(active) == 3:
            group = 7 + TRIPLES.index(active)
        elif len(set(h)) == 1:
            group = 11
        else:
            matching = tuple(i for i in range(1, 4) if h[i] == h[0])
            group = 12 + matching[0] - 1
        sign = np.ones(15)
        for i in range(4):
            bits = np.bitwise_and(PATTERNS[:, i], h[i])
            sign *= 1 - 2 * ((bits & 1) ^ ((bits >> 1) & 1))
        coef[group] += sign * MULTIPLICITY / 256
    return coef


COEFFICIENTS = _coefficients()


def probabilities(children, times, mu):
    """Evaluate the same 15 pattern probabilities for contemporaneous tips."""
    children = np.asarray(children, int)
    times = np.asarray(times, float)
    n = len(times)
    if children.shape != (n, 3, 2) or times.shape != (n, 7):
        raise ValueError('Expected ordered four-tip trees')
    if not np.isfinite(times).all() or np.any(times < 0) or not np.isfinite(mu) or mu <= 0:
        raise ValueError('Finite nonnegative node times and positive mutation rate required')
    if np.any(times[:, :4] != 0):
        return pruning(children, times, mu)
    ids = np.arange(n)
    masks = np.zeros((n, 7), np.uint8)
    masks[:, :4] = [1, 2, 4, 8]
    distances = np.zeros((n, 6))
    for j in range(3):
        node = j + 4
        left, right = children[:, j, 0], children[:, j, 1]
        if np.any(children[:, j] >= node) or np.any(children[:, j] < 0):
            raise ValueError('Children must precede parents')
        if np.any(times[:, node, None] < times[ids[:, None], children[:, j]]):
            raise ValueError('Negative branch length')
        a, b = masks[ids, left], masks[ids, right]
        masks[:, node] = a | b
        for p, (u, v) in enumerate(PAIRS):
            cross = (((a >> u) & 1) & ((b >> v) & 1)) | (((b >> u) & 1) & ((a >> v) & 1))
            distances[:, p] += cross * 2 * times[:, node]
    paired = np.column_stack([distances[:, a] + distances[:, b] for a, b in SPLITS])
    pendant = paired.min(1)
    lengths = np.zeros((n, 15))
    lengths[:, 1:7] = distances
    for j, tri in enumerate(TRIPLES):
        lengths[:, 7+j] = sum(distances[:, PAIRS.index(pair)] for pair in combinations(tri, 2)) / 2
    lengths[:, 11] = pendant
    lengths[:, 12:15] = (pendant[:, None] + paired) / 2
    result = np.exp(-4 * mu / 3 * lengths) @ COEFFICIENTS
    # Very short trees can lose relative accuracy through Fourier cancellation.
    fragile = np.min(result, axis=1) < 1e-13
    if np.any(fragile):
        result[fragile] = pruning(children[fragile], times[fragile], mu)
    return np.maximum(result, 1e-300)
