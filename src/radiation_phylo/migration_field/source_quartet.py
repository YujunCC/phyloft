"""Linked-source quartet evidence for sparse marker panels.

All fragments in one inherited source share a topology. Their pooled JC69
profile likelihood supplies conditional sequence support, not independent
gene-history replicates. Three unrooted relationships are evaluated.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from .fourier_quartet import COEFFICIENTS, PAIRS, TRIPLES
from .full_quartet import probabilities as pruning, pattern_counts
from .geometry_search import PERMUTATIONS, permute_counts
from . import partial_patterns


def _length_map():
    # Four pendant edges and the internal edge of the 01|23 unrooted tree.
    dist = np.zeros((6, 5))
    for j, (a, b) in enumerate(PAIRS):
        dist[j, a] = dist[j, b] = 1
        dist[j, 4] = int((a < 2) != (b < 2))
    m = np.zeros((15, 5))
    m[1:7] = dist
    for j, tri in enumerate(TRIPLES):
        m[7+j] = sum(dist[PAIRS.index((tri[a], tri[b]))] for a, b in ((0, 1), (0, 2), (1, 2)))/2
    m[11, :4] = 1
    m[12:15, :4] = 1
    m[13:15, 4] = 1
    return m


LENGTH_MAP = _length_map()


def edge_probabilities(log_edges, gradient=False):
    edges = np.exp(log_edges)
    ex = np.exp(-4/3*(LENGTH_MAP @ edges))
    p = ex @ COEFFICIENTS
    if p.min() < 1e-13:
        # Root the unrooted internal edge at its midpoint; heterochronous
        # computational leaves simply encode unequal pendant lengths.
        root = max(edges[:4])+edges[4]+1
        t = np.r_[root-edges[4]/2-edges[:4], root-edges[4]/2, root-edges[4]/2, root]
        p = pruning(np.array([[[0, 1], [2, 3], [4, 5]]]), t[None], 1.)[0]
    p = np.maximum(p, 1e-300)
    if not gradient:
        return p
    dp = (-4/3*ex[:, None]*LENGTH_MAP*edges[None]).T @ COEFFICIENTS
    return p, dp


def fit_source_relationship(counts):
    counts = np.asarray(counts, float)
    if counts.shape not in ((15,), (52,)) or np.any(counts < 0) or not np.isfinite(counts).all() or counts.sum() < 1:
        raise ValueError('One source must supply fifteen complete or 52 partial pattern counts')
    partial = len(counts) == 52
    mapper = partial_patterns.MARGINAL_MAP if partial else np.eye(15)
    rows = []
    for t, permutation in enumerate(PERMUTATIONS):
        c = (partial_patterns.permute_counts if partial else permute_counts)(counts[None], permutation)[0]
        variability = max(1e-5, float(c[partial_patterns.VARIABLE].sum()/c.sum()) if partial else 1-c[0]/c.sum())
        starts = [np.log(np.r_[np.full(4, variability/4), variability/8]),
                  np.log(np.r_[np.full(4, variability/3), 1e-6])]
        def objective(x):
            p, dp = edge_probabilities(x, True)
            observed = np.maximum(mapper @ p, 1e-300)
            return -float(c @ np.log(observed)), -(dp @ mapper.T @ (c/observed))
        trials = [minimize(objective, s, jac=True, method='L-BFGS-B',
                           bounds=[(np.log(1e-7), np.log(2.))]*5,
                           options=dict(maxiter=150, ftol=1e-11, gtol=1e-5)) for s in starts]
        best = min(trials, key=lambda r: r.fun)
        # Unresolved quartets can have flat, weakly identified edge directions.
        # Prefer a converged solution within numerical likelihood precision,
        # and retry without gradients when the line search alone failed.
        converged=[r for r in trials if r.success and r.fun<=best.fun+1e-6]
        if not converged:
            retry=minimize(lambda e:objective(e)[0],best.x,method='Powell',
                bounds=[(np.log(1e-7),np.log(2.))]*5,
                options=dict(maxiter=1000,xtol=1e-8,ftol=1e-11))
            trials.append(retry)
            best=min(trials,key=lambda r:r.fun)
            converged=[r for r in trials if r.success and r.fun<=best.fun+1e-6]
        if converged:best=min(converged,key=lambda r:r.fun)
        rows.append(dict(topology=t, permutation=list(permutation), log_likelihood=-float(best.fun),
                         edges=np.exp(best.x).tolist(), converged=bool(best.success)))
    ll = np.array([r['log_likelihood'] for r in rows])
    # Relative profile support: all three candidates have the same dimension.
    weights = softmax(ll-ll.max())
    for r, w in zip(rows, weights):
        r['relative_support'] = float(w)
        r['delta_log_likelihood'] = float(ll.max()-r['log_likelihood'])
    return dict(sites=int(counts.sum()), variable_sites=int(counts[partial_patterns.VARIABLE].sum()) if partial else int(counts[1:].sum()),
                candidates=rows, support=weights.tolist(),
                best_topology=int(np.argmax(ll)) if ll.max()-ll.min() > 1e-6 else None,
                compatible_topologies=np.flatnonzero(ll.max()-ll <= 2.).tolist(),
                support_interpretation='relative conditional sequence profile support within this linked source')


def analyze_sources(sources, taxa):
    if len(taxa) != 4 or len(set(taxa)) != 4 or not sources:
        raise ValueError('Four distinct labels and at least one inherited source required')
    output = {}
    for name, dna in sources.items():
        a = np.asarray(dna)
        if a.ndim != 2 or a.shape[0] != 4:
            raise ValueError('A source is a four-material aligned sequence matrix')
        keep = (a < 4).sum(0) >= 2
        if not np.any(keep):
            output[name] = dict(sites=0, variable_sites=0, status='no jointly called sites',
                                support=[1/3]*3, best_topology=None, candidates=[],
                                compatible_topologies=[0, 1, 2])
        else:
            output[name] = fit_source_relationship(partial_patterns.pattern_counts(a[:, keep][None])[0])
        output[name]['joint_called_sites'] = int((a < 4).all(0).sum())
        output[name]['partial_called_sites'] = int(keep.sum()-output[name]['joint_called_sites'])
        output[name]['missingness_handling'] = 'exact marginalization within the shared source genealogy'
    usable = [v for v in output.values() if v['sites'] > 0]
    # One vote per inherited source. Confident discordance remains visible.
    support = np.mean([v['support'] for v in usable], axis=0) if usable else np.full(3, 1/3)
    topologies = [[list(np.array(taxa)[list(p[:2])]), list(np.array(taxa)[list(p[2:])])] for p in PERMUTATIONS]
    return dict(mode='linked-source relationships', taxa=list(taxa), inherited_source_groups=len(sources),
                observed_sources=len(usable),
                topology_labels=topologies, sources=output, source_balanced_support=support.tolist(),
                dominant_source_topologies=[v['best_topology'] for v in usable],
                relationship_scope='unrooted four-material splits, with separate source genealogies',
                historical_resolution='source relationships; direction and timing require independent nuclear regions')
