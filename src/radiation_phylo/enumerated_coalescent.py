"""Sum discrete coalescent choices; QMC integrates only waiting times.

For a small observation panel every ranked sequence of coalescent pairs and
every pulse routing is enumerated. At each rank the total competing hazard is
integrated across population boundaries, then the selected pair contributes
its conditional probability 1 / number_of_available_pairs. This is a weighted
quadrature of the same MSC, without random pair or routing coordinates.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
from numba import njit
from scipy.stats import qmc
from .shared_event_history import active_populations


@lru_cache(maxsize=5)
def ranked_choices(n):
    rows = [()]
    for k in range(n, 1, -1):
        rows = [row + (pair,) for row in rows for pair in combinations(range(k), 2)]
    return np.array(rows, np.int16)


@njit(cache=True)
def _enumerate(u, choices, ec, et, ep, source, dest, pulse_time, degree, scale):
    n = len(et) + 1
    routes = 1 << degree
    total = len(u) * len(choices) * routes
    cc = np.zeros((total, n-1, 2), np.int16)
    tt = np.zeros((total, 2*n-1))
    rr = np.zeros((total, 2), np.int16)
    ww = np.zeros(total)
    cursor = 0
    for s in range(len(u)):
        for path in choices:
            for route in range(routes):
                pops = np.arange(n)
                live = np.arange(n)
                epoch = 0
                now = 0.
                pulsed = source < 0
                weight = 1. / routes
                for rank in range(n-1):
                    k = n-rank
                    residual = -np.log(max(u[s, rank], 1e-15))
                    while True:
                        while epoch < n-1 and et[epoch] <= now+1e-14:
                            a, b = ec[epoch]
                            for i in range(k):
                                if pops[i] == a or pops[i] == b:
                                    pops[i] = ep[epoch]
                            epoch += 1
                        if not pulsed and pulse_time <= now+1e-14:
                            routed = 0
                            for i in range(k):
                                if pops[i] == source:
                                    move = (route >> routed) & 1
                                    rr[cursor, 0 if move else 1] += 1
                                    routed += 1
                                    if move:
                                        pops[i] = dest
                            pulsed = True
                        boundary = et[epoch] if epoch < n-1 else np.inf
                        if not pulsed:
                            boundary = min(boundary, pulse_time)
                        pairs = 0
                        for i in range(k):
                            for j in range(i+1, k):
                                if pops[i] == pops[j]:
                                    pairs += 1
                        if pairs == 0:
                            now = boundary
                            continue
                        interval_hazard = pairs*scale*(boundary-now)
                        if residual >= interval_hazard:
                            residual -= interval_hazard
                            now = boundary
                            continue
                        now += residual/(pairs*scale)
                        a, b = path[rank]
                        if pops[a] != pops[b]:
                            weight = 0.
                        else:
                            weight /= pairs
                        break
                    if weight == 0:
                        break
                    node = n+rank
                    cc[cursor, rank, 0] = live[a]
                    cc[cursor, rank, 1] = live[b]
                    tt[cursor, node] = now
                    live[a] = node
                    for j in range(b, k-1):
                        live[j] = live[j+1]
                        pops[j] = pops[j+1]
                ww[cursor] = weight
                cursor += 1
    keep = ww > 0
    return cc[keep], tt[keep], rr[keep], ww[keep]


def enumerated_genealogies(chart, *, power=7, seed=1, pulse=None, scale=1.):
    """Normalized positive quadrature, plus the pre-normalization mass audit.

    Cost grows factorially with panel size: deliberately limited to 2..6
    observations. ``power`` controls 2**power waiting-time points per ranked
    coalescent path, rather than the total number of genealogies.
    """
    n = len(chart.ages)+1
    if not 2 <= n <= 6 or not 1 <= power <= 16 or scale <= 0:
        raise ValueError('Use 2..6 observations, power 1..16 and positive scale')
    source = dest = -1
    time = np.inf
    degree = 0
    if pulse is not None:
        source, dest, time = pulse
        active = active_populations(chart, time)
        if source == dest or source not in active or dest not in active:
            raise ValueError('Two contemporaneous pulse endpoints required')
        if time <= 0 or np.any(np.isclose(time, chart.ages, atol=1e-12, rtol=0)):
            raise ValueError('Interior positive pulse time required')
        degree = int(chart.masks[source]).bit_count()
    u = qmc.Sobol(n-1, scramble=True, seed=seed).random_base2(power)
    cc, tt, rr, w = _enumerate(u, ranked_choices(n), chart.children,
                              chart.ages, chart.parents, source, dest, time, degree, scale)
    mass = float(w.sum()/len(u))
    return cc, tt, rr, w/w.sum(), dict(raw_mass=mass, points=len(u),
              ranked_paths=len(ranked_choices(n)), emitted_genealogies=len(w),
              routing_patterns=1 << degree)
