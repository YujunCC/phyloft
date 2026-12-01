"""Unlabelled, missing-aware sparse categorical contrast components.

Each factor is a foreground sample set and a few categorical site profiles.
Factors may overlap; they are diagnostic contrasts, not admixture fractions.
The objective is a sum of Dirichlet-integrated two-profile vs one-profile
log Bayes factors. The scan is calibrated by rerunning the whole discovery
procedure under column permutations. Input contains no taxonomic labels.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln, expit


@dataclass
class Component:
    members: np.ndarray
    known: np.ndarray
    sites: np.ndarray
    gains: np.ndarray
    foreground: np.ndarray
    background: np.ndarray
    prior: float
    score: float

    def predict(self, x, budget=4, minimum_calls=2):
        """Return log evidence and call counts, using at most budget sites.

        Scores are conditional independence working scores, not calibrated
        evolutionary posterior probabilities. Missing states contribute zero.
        """
        sites = self.sites[:budget]
        a = np.asarray(x)[:, sites]
        valid = a < 4
        safe = np.minimum(a, 3)
        j = np.arange(len(sites))[None, :]
        ratios = np.log(self.foreground[:budget][j, safe]) - np.log(self.background[:budget][j, safe])
        llr = np.sum(np.where(valid, ratios, 0.), axis=1)
        calls = valid.sum(axis=1)
        decision = np.where(calls >= minimum_calls, np.where(llr >= np.log(9), 1,
                           np.where(llr <= -np.log(9), 0, -1)), -1)
        return llr, calls, decision


def _integrated(counts, alpha=.5):
    return (gammaln(4*alpha) - gammaln(counts.sum(axis=-1)+4*alpha)
            + (gammaln(counts+alpha)-gammaln(alpha)).sum(axis=-1))


def _profiles(x, membership, minimum_count=2, known=None):
    """Integrated categorical evidence, with explicit called foreground/background."""
    onehot = np.stack([x == b for b in range(4)], axis=-1)
    known = np.ones(len(x),bool) if known is None else known
    fg = onehot[membership & known].sum(axis=0).astype(float)
    bg = onehot[~membership & known].sum(axis=0).astype(float)
    nf, nb = fg.sum(axis=1), bg.sum(axis=1)
    gain = _integrated(fg) + _integrated(bg) - _integrated(fg+bg)
    p = (fg+.5)/(nf[:, None]+2.)
    q = (bg+.5)/(nb[:, None]+2.)
    delta = (p-q).max(axis=1)
    # A site needs actual observations on both sides; unknown is never a state.
    gain[(nf < minimum_count) | (nb < minimum_count) | (delta < .35)] = -np.inf
    return gain, p, q


def fingerprint(x, membership, max_sites=8, minimum_gain=0., known=None):
    membership = np.asarray(membership, bool)
    known = np.ones(len(x),bool) if known is None else np.asarray(known,bool)
    membership = membership & known
    if membership.sum() < 2 or (~membership & known).sum() < 2:
        return None
    gains, p, q = _profiles(x, membership, known=known)
    sites = np.flatnonzero(gains > minimum_gain)
    sites = sites[np.argsort(-gains[sites], kind='stable')][:max_sites]
    if len(sites) < 2:
        return None
    return Component(membership.copy(), known.copy(), sites, gains[sites], p[sites], q[sites],
                     float(membership.mean()), float(gains[sites].sum()))


def discover(x, *, max_sites=8, max_components=30, refine=True):
    """Scan state-carrier hyperedges, then refine sparse categorical biclusters.

    No sample label, population label, tree or prespecified K is accepted.
    At least two observed foreground and background samples are required.
    Same-membership/complement seeds are deduplicated before optimization.
    """
    x = np.asarray(x, np.uint8)
    if x.ndim != 2 or np.any(x > 4):
        raise ValueError('Expected sample x site matrix: ACGT=0..3, missing=4')
    n = len(x)
    if n < 4:
        return []
    counts = np.stack([(x == b).sum(axis=0) for b in range(4)], axis=-1)
    active = np.flatnonzero((counts >= 2).sum(axis=1) >= 2)
    # Restrict expensive profiles to informative columns, but preserve original
    # coordinates in the returned components.
    xa = x[:, active]
    seeds = {}
    for j in range(len(active)):
        called = xa[:, j] < 4
        for state in range(4):
            mem = xa[:, j] == state
            if 2 <= mem.sum() <= called.sum()/2 and (called & ~mem).sum() >= 2:
                key = (np.packbits(mem).tobytes(), np.packbits(called).tobytes())
                seeds.setdefault(key, (mem,called))
    candidates = []
    for mem,called in seeds.values():
        model = fingerprint(xa, mem, max_sites, known=called)
        if model is None:
            continue
        if refine:
            model = refine_component(xa, model, max_sites)
            if model is None:
                continue
        model.sites = active[model.sites]
        candidates.append(model)
    candidates.sort(key=lambda c: (-c.score, tuple(np.flatnonzero(c.members))))
    result = []
    for c in candidates:
        if any((c.members & d.members).sum()/max(1, (c.members | d.members).sum()) >= .8
               for d in result):
            continue
        result.append(c)
        if len(result) >= max_components:
            break
    return result


def refine_component(x, model, max_sites=8):
    """Three-way hard updates; uncertain rows never enter the background.

    Reject nonconverged candidates rather than returning unsupported members.
    This bounded heuristic is included in every null and resampling run.
    """
    for _ in range(8):
        _,_,decision = model.predict(x,max_sites,2)
        membership = decision == 1
        known = decision != -1
        if membership.sum() > len(x)/2:
            return None
        if np.array_equal(membership,model.members) and np.array_equal(known,model.known):
            return model
        model = fingerprint(x,membership,max_sites,known=known)
        if model is None:
            return None
    return None


def permutation_calibration(x, components, *, strata=None, permutations=99, seed=1,
                            max_sites=8, max_components=30, finder=None):
    """Empirical maximum-scan calibration, conditional on masks and strata.

    Every null dataset undergoes the same candidate scan and refinement.
    Conditional null: within-stratum, each site's called bases exchangeable
    across rows, with no cross-site sample association. It tests reproducible
    sequence contrasts, not monophyly or species independence.
    """
    rng = np.random.default_rng(seed)
    finder = discover if finder is None else finder
    strata = np.zeros(len(x), int) if strata is None else np.asarray(strata)
    blocks = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    pools = [(j, ids[x[ids, j] < 4]) for j in range(x.shape[1]) for ids in blocks]
    pools = [(j, ids) for j, ids in pools if len(ids) >= 2 and len(np.unique(x[ids, j])) > 1]
    maxima = []
    for _ in range(permutations):
        shuffled = np.array(x, copy=True)
        for j, ids in pools:
            shuffled[ids, j] = rng.permutation(x[ids, j])
        null = finder(shuffled, max_sites=max_sites, max_components=max_components)
        maxima.append(max((c.score for c in null), default=0.))
    maxima = np.asarray(maxima)
    p = [(1+np.count_nonzero(maxima >= c.score))/(permutations+1) for c in components]
    return np.asarray(p), maxima


def resampling_stability(x, components, *, replicates=50, seed=2, row_fraction=.8,
                        site_fraction=.8, max_sites=8, finder=None):
    """Rediscover after deleting rows and columns; match on common rows only."""
    rng = np.random.default_rng(seed)
    finder = discover if finder is None else finder
    hits = np.zeros(len(components)); eligible = np.zeros(len(components))
    similarities = [[] for _ in components]
    for _ in range(replicates):
        rows = np.sort(rng.choice(len(x), max(4, int(len(x)*row_fraction)), replace=False))
        cols = np.sort(rng.choice(x.shape[1], max(2, int(x.shape[1]*site_fraction)), replace=False))
        found = finder(x[np.ix_(rows, cols)], max_sites=max_sites)
        for k, original in enumerate(components):
            mem = original.members[rows]
            if mem.sum() < 2 or (~mem).sum() < 2:
                continue
            eligible[k] += 1
            best = max(((mem & c.members).sum()/max(1, (mem | c.members).sum())
                        for c in found), default=0.)
            hits[k] += best >= .75
            similarities[k].append(best)
    return [{'eligible': int(e), 'frequency': float(h/e) if e else None,
             'mean_jaccard': float(np.mean(s)) if s else None}
            for h, e, s in zip(hits, eligible, similarities)]


def pairwise_distances(x):
    valid = (x < 4).astype(float)
    overlap = valid @ valid.T
    same = sum((x == b).astype(float) @ (x == b).astype(float).T for b in range(4))
    distance = np.divide(overlap-same, overlap, out=np.full_like(overlap, np.nan), where=overlap > 0)
    if np.any(~np.isfinite(distance)):
        finite = distance[np.isfinite(distance)]
        distance[~np.isfinite(distance)] = finite.max() if len(finite) else 1.
    np.fill_diagonal(distance, 0.)
    return distance


def distance_components(x, max_components=12, max_sites=8):
    """Global p-distance/average-linkage baseline; K by training silhouette."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    if len(x) < 5:
        return []
    d = pairwise_distances(x)
    best, best_labels = -np.inf, None
    for k in range(2, min(max_components, len(x)//2)+1):
        labels = AgglomerativeClustering(n_clusters=k, metric='precomputed', linkage='average').fit_predict(d)
        score = silhouette_score(d, labels, metric='precomputed')
        if score > best:
            best, best_labels = score, labels
    components = []
    for k in np.unique(best_labels):
        mem = best_labels == k
        if mem.sum() > len(x)/2:
            continue
        component = fingerprint(x, mem, max_sites)
        if component is not None:
            components.append(component)
    return sorted(components, key=lambda c: -c.score)


def distance_hierarchy_components(x, max_components=30, max_sites=8):
    """All eligible average-linkage clades, with the SAME sparse profiler.

    Unlike a single K cut, this competitive baseline can find nested small
    units at every distance scale. Difference from discover is candidate
    generation only; scoring, signature budget and validation are shared.
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    n = len(x)
    if n < 4:
        return []
    tree = linkage(squareform(pairwise_distances(x), checks=False), method='average')
    # Invariant columns have nonpositive integrated two-profile gain and can
    # never enter fingerprint(). Pruning them preserves scores and speeds up
    # the repeated null scans, especially with long conserved sequences.
    counts = np.stack([(x==b).sum(axis=0) for b in range(4)],axis=-1)
    active = np.flatnonzero((counts>0).sum(axis=1)>1)
    xa = x[:,active]
    sets = [np.array([i]) for i in range(n)]
    result = []
    for a,b,_,_ in tree:
        indices = np.r_[sets[int(a)], sets[int(b)]]
        sets.append(indices)
        if 2 <= len(indices) <= n/2:
            membership = np.zeros(n, bool); membership[indices] = True
            c = fingerprint(xa, membership, max_sites)
            if c is not None:
                c = refine_component(xa,c,max_sites)
            if c is not None:
                c.sites = active[c.sites]
                result.append(c)
    result.sort(key=lambda c: (-c.score, tuple(np.flatnonzero(c.members))))
    keep = []
    for c in result:
        if not any((c.members & d.members).sum()/max(1,(c.members | d.members).sum()) >= .8 for d in keep):
            keep.append(c)
        if len(keep) >= max_components:
            break
    return keep
