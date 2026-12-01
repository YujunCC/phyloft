"""Sparse cross-source reference transport without taxonomic labels.

Local categorical kernels are selected by nonnegative kernel matching, then
combined with the existing ROEF contrast geometry. A normalized donor mixture
predicts an entire target sequence. All selection and fitting are training-only.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import logsumexp, softmax
from .locus_units import observations
from .calibrated_source_ensemble import evidence_channels
from .source_affinity import contrast_affinity


def select_transport_panel(x, y, budget=32):
    """Nonnegative matching pursuit of centered target categorical similarity.

    Missing bases have zero centered feature. No target grouping is constructed.
    The complete procedure must be repeated inside every material fold.
    """
    ox, oy = observations(x), observations(y)
    cx, cy = ox.sum(0), oy.sum(0)
    active = np.flatnonzero((cx > 0).sum(1) > 1)
    if not len(active) or budget == 0:
        return np.empty(0, int), np.empty(0), []
    qx = cx[active]/np.maximum(1., cx[active].sum(1))[:, None]
    ux = ox[:, active]-ox[:, active].sum(-1)[:, :, None]*qx[None]
    kernels = np.einsum('nmb,rmb->mnr', ux, ux, optimize=True).reshape(len(active), -1)
    norm = np.linalg.norm(kernels, axis=1)
    kernels /= np.maximum(norm, 1e-12)[:, None]
    qy = cy/np.maximum(1., cy.sum(1))[:, None]
    uy = oy-oy.sum(-1)[:, :, None]*qy[None]
    target = np.einsum('nmb,rmb->nr', uy, uy, optimize=True)
    target /= max(np.linalg.norm(target), 1e-12)
    # Diagonal self similarity cannot distinguish transferable from singleton
    # signals. It is removed from the sparse panel selection criterion.
    mask = ~np.eye(len(x), dtype=bool).ravel()
    kernels[:, ~mask] = 0.
    target = target.ravel(); target[~mask] = 0.
    residual = target.copy(); selected = []; history = []; weights = np.empty(0)
    for _ in range(min(budget, len(active))):
        score = kernels@residual
        score[selected] = -np.inf
        best = int(np.argmax(score))
        if score[best] <= 1e-10:
            break
        selected.append(best)
        weights, _ = nnls(kernels[selected].T, target)
        residual = target-weights@kernels[selected]
        history.append(float(np.linalg.norm(residual)))
    keep = weights > 1e-10
    chosen = np.asarray(selected, int)[keep]
    return active[chosen], weights[keep]/np.maximum(norm[chosen], 1e-12), history


def categorical_kernel(reference, query, sites, weights, frequencies):
    if not len(sites):
        return np.zeros((len(query), len(reference)))
    r, q = observations(reference[:, sites]), observations(query[:, sites])
    r -= r.sum(-1)[:, :, None]*frequencies[None]
    q -= q.sum(-1)[:, :, None]*frequencies[None]
    return np.einsum('imb,jmb,m->ij', q, r, weights, optimize=True)


def donor_log_ratios(training, test=None, tau=2., smoothing=None):
    """Each reference emits its Dirichlet-shrunk target profile; LOO if test=None."""
    total = observations(training).sum(0)
    sites = np.flatnonzero((total > 0).sum(-1) > 1)
    ref = observations(np.asarray(training)[:, sites]); total = ref.sum(0)
    query = ref if test is None else observations(np.asarray(test)[:, sites])
    graph = np.eye(len(training)) if smoothing is None else np.asarray(smoothing)
    if graph.shape != (len(training), len(training)) or np.any(graph < 0):
        raise ValueError('Nonnegative reference-by-reference smoothing matrix required')
    aggregated = np.einsum('rs,smb->rmb', graph, ref, optimize=True)
    result = []
    for i, row in enumerate(query):
        counts = total-row if test is None else total
        pool = counts+.01; pool /= pool.sum(-1)[:, None]
        local = aggregated-graph[:, i, None, None]*row[None] if test is None else aggregated
        local = np.maximum(local, 0.)
        profiles = (local+tau*pool[None])/(local.sum(-1)[:, :, None]+tau)
        ratio = np.log(profiles)-np.log(pool[None])
        ratio[:, (counts > 0).sum(-1) < 2] = 0.
        result.append(np.einsum('mb,rmb->r', row, ratio, optimize=True))
    return np.asarray(result)


def _transport_objective(parameters, kernels, target_ratios, exclusion, penalty=.01):
    logits = np.einsum('h,irh->ir', parameters[1:], kernels, optimize=True)
    logits = np.c_[np.full(len(logits), parameters[0]), logits-np.log(kernels.shape[1])]
    logits[:, 1:][exclusion] = -np.inf
    target = np.c_[np.zeros(len(target_ratios)), target_ratios]
    gain = logsumexp(logits+target, axis=1)-logsumexp(logits, axis=1)
    derivative = softmax(logits, axis=1)-softmax(logits+target, axis=1)
    grad = np.r_[derivative[:, 0].mean(),
        np.einsum('ir,irh->h', derivative[:, 1:], kernels, optimize=True)/len(kernels)]
    offset = parameters.copy(); offset[0] -= np.log(.25)
    return float(-gain.mean()+penalty*np.sum(offset**2)), grad+2*penalty*offset


def _original_affinity(original, query=None):
    models = original.models
    if not models:
        return np.zeros((len(original.confirmation) if query is None else len(query),
                         len(original.confirmation)))
    fitted = original.ensembles['adaptive']
    members = np.stack([m.members for m in models], axis=1)
    prior = (members.sum(0)+.5)/(len(members)+1)
    evidence = evidence_channels(models, fitted.reliable, original.panels['adaptive'], query)
    from scipy.special import expit
    gate = expit(np.log(prior)-np.log1p(-prior)+evidence@fitted.temperature)
    return contrast_affinity(members, gate, fitted.weights[1:], prior)[0]


@dataclass
class ReferenceTransport:
    discovery: np.ndarray
    confirmation: np.ndarray
    sites: np.ndarray
    site_weights: np.ndarray
    frequencies: np.ndarray
    reliable: np.ndarray
    scales: np.ndarray
    parameters: np.ndarray
    tau: float
    smoothing: np.ndarray
    original: object
    optimization: dict
    panel_history: list

    def kernels(self, query=None):
        q = self.discovery if query is None else np.asarray(query)
        channels = []
        for mask in [self.reliable[self.sites], ~self.reliable[self.sites]]:
            channels.append(categorical_kernel(self.discovery, q, self.sites[mask],
                self.site_weights[mask], self.frequencies[mask]))
        channels.append(_original_affinity(self.original, query) if self.original is not None
                        else np.zeros((len(q), len(self.discovery))))
        return np.stack(channels, axis=-1)/self.scales[None, None]

    def predict(self, discovery, confirmation):
        kernels = self.kernels(discovery)
        logits = np.einsum('h,irh->ir', self.parameters[1:], kernels, optimize=True)
        logits = np.c_[np.full(len(discovery), self.parameters[0]), logits-np.log(len(self.discovery))]
        target = np.c_[np.zeros(len(discovery)), donor_log_ratios(self.confirmation, confirmation, self.tau, self.smoothing)]
        log_weights = logits-logsumexp(logits, axis=1)[:, None]
        gain = logsumexp(log_weights+target, axis=1)
        blind_logits = np.zeros_like(logits); blind_logits[:, 0] = self.parameters[0]
        blind_logits[:, 1:] -= np.log(len(self.discovery))
        blind = logsumexp(blind_logits+target, axis=1)-logsumexp(blind_logits, axis=1)
        reference = softmax(logits[:, 1:], axis=1)
        known = np.ptp(logits[:, 1:], axis=1) > 1e-10
        return {'gain': gain, 'blind_gain': blind, 'transfer_gain': gain-blind,
                'reference_weights': reference, 'known': known}


def fit_reference_transport(x, y, reliable, *, original=None, budget=32, sparse=True, smooth=False, panel=None):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y) or len(x) < 4:
        raise ValueError('At least four paired independent reference materials required')
    if panel is not None:
        sites, weights, history = panel
        sites, weights = np.asarray(sites), np.asarray(weights)
    elif sparse:
        sites, weights, history = select_transport_panel(x, y, budget)
    else:
        count = observations(x).sum(0)
        sites = np.flatnonzero((count > 0).sum(1) > 1)
        weights, history = np.ones(len(sites)), []
    counts = observations(x[:, sites]).sum(0)
    frequencies = counts/np.maximum(1., counts.sum(1))[:, None]
    model = ReferenceTransport(x.copy(), y.copy(), sites, weights, frequencies,
        np.asarray(reliable, bool), np.ones(3), np.zeros(4), 2., np.eye(len(x)), original, {}, history)
    kernels = model.kernels()
    offdiag = ~np.eye(len(x), dtype=bool)
    scales = np.std(kernels[offdiag], axis=0)
    scales[scales < 1e-8] = 1.
    model.scales = scales
    kernels /= scales[None, None]
    similarity = kernels[:, :, 0].copy()
    if not np.any(similarity):
        similarity = kernels[:, :, 1].copy()
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1, kind='stable')[:, :min(3, len(x)-1)]
    neighbor = np.zeros((len(x), len(x)))
    neighbor[np.arange(len(x))[:, None], nearest] = softmax(2.*np.take_along_axis(similarity, nearest, axis=1), axis=1)
    trials = []; best_value = np.inf
    for strength in ([0., 2., 8.] if smooth else [0.]):
        graph = np.eye(len(x))+strength*neighbor
        for tau in [.5, 2., 8., 32.]:
            ratios = donor_log_ratios(y, tau=tau, smoothing=graph)
            for initial in [np.array([np.log(.25), 0., 0., 0.]),
                            np.array([np.log(.25), .5, .5, .5])]:
                fit = minimize(_transport_objective, initial,
                    args=(kernels, ratios, ~offdiag), jac=True, method='L-BFGS-B',
                    bounds=[(-5., 5.)]+[(0., 16.)]*3,
                    options={'maxiter': 200, 'ftol': 1e-11, 'gtol': 1e-7})
                trials.append({'tau': tau, 'strength': strength, 'success': bool(fit.success), 'objective': float(fit.fun)})
                if fit.success and fit.fun < best_value:
                    best_value = float(fit.fun); model.parameters = fit.x; model.tau = tau
                    model.smoothing = graph
    if not np.isfinite(best_value):
        raise RuntimeError('Reference transport fitting failed at every starting point')
    model.optimization = {'success': True, 'objective': best_value, 'trials': trials,
                          'penalty': .01, 'sparse': sparse, 'smooth': smooth,
                          'smoothing_strength': float(model.smoothing.sum(1).mean()-1.)}
    return model
