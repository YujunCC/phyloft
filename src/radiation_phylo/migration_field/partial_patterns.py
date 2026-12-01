"""52 JC69 equality patterns with observed missingness retained.

Each missingness mask has a normalized marginal distribution. Counts from
different masks can share a genealogy; missing states are summed out exactly.
"""
from itertools import product
import numpy as np
from .full_quartet import PATTERNS, MULTIPLICITY


def canonical(row):
    seen = {}
    return tuple(4 if int(v) == 4 else seen.setdefault(int(v), len(seen)) for v in row)


KEYS = sorted({canonical(r) for r in product(range(5), repeat=4)})
INDEX = {p: i for i, p in enumerate(KEYS)}
PATTERNS_WITH_MISSING = np.array(KEYS, np.uint8)
LOOKUP = np.array([INDEX[canonical(r)] for r in product(range(5), repeat=4)], int)


def _marginal_map():
    matrix = np.zeros((52, 15))
    full_index = {tuple(p): j for j, p in enumerate(PATTERNS)}
    for row in product(range(4), repeat=4):
        j = full_index[canonical(row)]
        for mask in range(16):
            partial = [row[k] if (mask >> k) & 1 else 4 for k in range(4)]
            matrix[INDEX[canonical(partial)], j] += 1/MULTIPLICITY[j]
    return matrix


MARGINAL_MAP = _marginal_map()
OBSERVED_COUNT = (PATTERNS_WITH_MISSING < 4).sum(1)
VARIABLE = np.array([len(set(p)-{4}) > 1 for p in KEYS])


def pattern_counts(chars):
    a = np.asarray(chars)
    if a.ndim != 3 or a.shape[1] != 4 or np.any(a < 0) or np.any(a > 4) or np.any(a != np.floor(a)):
        raise ValueError('Region x four tips x positions, ACGT=0..3 and missing=4 required')
    code = sum(a[:, j].astype(int)*5**(3-j) for j in range(4))
    label = LOOKUP[code]
    return np.bincount((label+52*np.arange(len(a))[:, None]).ravel(), minlength=52*len(a)).reshape(len(a), 52)


def permute_counts(counts, permutation):
    p = tuple(permutation)
    if sorted(p) != list(range(4)):
        raise ValueError('Four-tip permutation required')
    remap = np.array([INDEX[canonical(row[list(p)])] for row in PATTERNS_WITH_MISSING])
    out = np.empty_like(counts)
    out[:, remap] = counts
    return out
