"""Sparse categorical panels anchored to within-source reference geometry.

The panel objective preserves the discovery geometry as well as optional
cross-source geometry. It never consumes a taxonomy or a query material.
The residual is a training compression error, not a biological confidence.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls
from .locus_units import observations
from .reference_transport import categorical_kernel


def _pair_features(x, sites):
    o = observations(np.asarray(x)[:, sites])
    count = o.sum(0)
    q = count/np.maximum(1., count.sum(-1))[:, None]
    u = o-o.sum(-1)[..., None]*q[None]
    i, j = np.triu_indices(len(x), 1)
    return np.einsum('pmb,pmb->mp', u[i], u[j], optimize=True), q


@dataclass
class RelationalPanel:
    sites: np.ndarray
    weights: np.ndarray
    frequencies: np.ndarray
    residual_history: list
    eligible_sites: int
    cross_fraction: float

    def affinity(self, reference, query):
        return categorical_kernel(reference, query, self.sites, self.weights,
                                  self.frequencies)

    def transport_tuple(self):
        return self.sites, self.weights, self.residual_history


def fit_relational_panel(x, reliable, *, y=None, cross_fraction=0., budget=32):
    """Nonnegative sparse approximation to balanced normalized pair geometry.

    Only reliable polymorphic X columns are eligible. With cross_fraction=0,
    Y is never read. Otherwise, the target is (1-a) K_X/||K_X|| + a K_Y/||K_Y||.
    K_X is the average centered categorical site kernel on eligible sites.
    All norms and objectives exclude self-pairs. Missing states have zero
    centered features. Each pursuit step refits nonnegative weights jointly.
    """
    x = np.asarray(x)
    reliable = np.asarray(reliable, bool)
    if x.ndim != 2 or len(x) < 2 or reliable.shape != (x.shape[1],):
        raise ValueError('A material-by-site array and one reliability flag per site required')
    if int(budget) != budget or budget < 0 or not 0 <= cross_fraction <= 1:
        raise ValueError('Nonnegative integer budget and cross_fraction in [0,1] required')
    if cross_fraction and (y is None or np.asarray(y).ndim != 2 or len(y) != len(x)):
        raise ValueError('Paired training confirmation required for a cross-source target')
    count = observations(x).sum(0)
    eligible = np.flatnonzero(reliable & ((count > 0).sum(-1) > 1))
    if not len(eligible) or not budget:
        return RelationalPanel(np.empty(0, int), np.empty(0), np.empty((0, 4)),
                               [], len(eligible), float(cross_fraction))
    features, q = _pair_features(x, eligible)
    norm = np.linalg.norm(features, axis=1)
    design = features/np.maximum(norm, 1e-12)[:, None]
    within = features.mean(0)
    within /= max(np.linalg.norm(within), 1e-12)
    target = within.copy()
    if cross_fraction:
        cy = observations(y).sum(0)
        sy = np.flatnonzero((cy > 0).sum(-1) > 1)
        fy, _ = _pair_features(y, sy)
        cross = fy.sum(0)
        cross /= max(np.linalg.norm(cross), 1e-12)
        target = (1-cross_fraction)*within + cross_fraction*cross
    residual = target.copy()
    selected = []
    weights = np.empty(0)
    history = [float(np.linalg.norm(residual))]
    for _ in range(min(int(budget), len(eligible))):
        score = design@residual
        score[selected] = -np.inf
        best = int(np.argmax(score))
        if score[best] <= 1e-12:
            break
        selected.append(best)
        weights, _ = nnls(design[selected].T, target, maxiter=5000)
        residual = target-weights@design[selected]
        history.append(float(np.linalg.norm(residual)))
    chosen = np.asarray(selected, int)
    keep = weights > 1e-10
    chosen = chosen[keep]
    return RelationalPanel(eligible[chosen], weights[keep]/np.maximum(norm[chosen], 1e-12),
                           q[chosen], history, len(eligible), float(cross_fraction))
