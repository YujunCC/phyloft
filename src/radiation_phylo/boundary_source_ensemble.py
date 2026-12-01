"""Marginalize uncertain unit boundaries before learning source weights.

Families are complete-linkage clusters of discovery-only membership sets.
The conditional density of a family is the *arithmetic* mean of its unique
boundary predictors. This is a proper mixture, with one fitted weight per
family. Neither taxonomy nor confirmation DNA defines a family.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.spatial.distance import squareform

from .calibrated_source_ensemble import _profiles, _candidate_ratios, evidence_channels
from .source_ensemble import stack_predictors


def boundary_families(models, minimum_jaccard=.75):
    """Deduplicate boundaries and avoid single-linkage chaining.

    Exact duplicate memberships receive no extra prior mass. Complementary
    representations of the same split are also equivalent. Sorting canonical
    sets makes tie handling independent of dictionary order.
    """
    if not .5 <= minimum_jaccard <= 1.:
        raise ValueError('minimum_jaccard must lie in [.5, 1]')
    unique = {}
    for k, model in enumerate(models):
        m = np.asarray(model.members, bool)
        p, q = np.packbits(m).tobytes(), np.packbits(~m).tobytes()
        flip = m.sum() > (~m).sum() or (m.sum() == (~m).sum() and q < p)
        canonical = ~m if flip else m
        unique.setdefault(np.packbits(canonical).tobytes(), (k, canonical, flip))
    values = [unique[key] for key in sorted(unique)]
    if not values:
        return [], []
    members = np.stack([v[1] for v in values])
    intersection = members.astype(int) @ members.astype(int).T
    union = members.sum(1)[:, None] + members.sum(1)[None] - intersection
    distance = 1. - intersection / np.maximum(union, 1)
    np.fill_diagonal(distance, 0.)
    labels = (np.ones(1, int) if len(values) == 1 else
              fcluster(linkage(squareform(distance, checks=False), method='complete'),
                       1. - minimum_jaccard + 1e-12, criterion='distance'))
    groups, descriptions = [], []
    for label in sorted(set(labels), key=lambda lab: tuple(np.flatnonzero(labels == lab))):
        ids = np.flatnonzero(labels == label)
        groups.append(np.array([values[i][0] for i in ids], int))
        local = members[ids]
        descriptions.append({'core': local.all(0), 'envelope': local.any(0),
                             'membership': local.mean(0),
                             'flipped': np.array([values[i][2] for i in ids], bool),
                             'minimum_jaccard': float(1.-distance[np.ix_(ids, ids)].max())})
    return groups, descriptions


def marginalize_boundaries(candidate, derivative, groups):
    rows = len(candidate)
    values = np.empty((rows, len(groups)))
    gradient = np.empty((rows, len(groups), 2))
    for k, ids in enumerate(groups):
        local = candidate[:, ids]
        normalizer = logsumexp(local, axis=1)
        values[:, k] = normalizer - np.log(len(ids))
        responsibility = np.exp(local-normalizer[:, None])
        gradient[:, k] = np.sum(responsibility[:, :, None]*derivative[:, ids], axis=1)
    return values, gradient


def _family_objective(parameters, fg, bg, evidence, prior, groups,
                      penalty=.01, calibration_penalty=.02):
    weights, temperature = parameters[:-2], parameters[-2:]
    candidates, derivatives = _candidate_ratios(fg, bg, evidence, prior, temperature)
    values, gradient = marginalize_boundaries(candidates, derivatives, groups)
    values = np.c_[np.zeros(len(fg)), values]
    density = logsumexp(values+np.log(np.maximum(weights, 1e-300))[None], axis=1)
    objective = (-density.mean()+penalty*np.sum(weights**2)
                 +calibration_penalty*np.sum((temperature-1.)**2))
    ratio = np.exp(np.minimum(values-density[:, None], 700))
    dw = -ratio.mean(0)+2*penalty*weights
    responsibility = ratio[:, 1:]*weights[None, 1:]
    dt = -np.mean(np.sum(responsibility[:, :, None]*gradient, axis=1), axis=0)
    dt += 2*calibration_penalty*(temperature-1.)
    return float(objective), np.r_[dw, dt]


@dataclass
class BoundarySourceEnsemble:
    weights: np.ndarray
    temperature: np.ndarray
    reliable: np.ndarray
    groups: list
    descriptions: list
    optimization: dict

    def predict(self, models, panels, confirmation_train, confirmation_test, discovery_test):
        n = len(discovery_test)
        if not self.groups:
            return {'gain': np.zeros(n), 'membership': np.empty((n, 0)),
                    'family_log_ratios': np.empty((n, 0))}
        fg, bg = _profiles(confirmation_train, models, confirmation_test)
        evidence = evidence_channels(models, self.reliable, panels, discovery_test)
        prior = np.array([(m.members.sum()+.5)/(len(m.members)+1) for m in models])
        prior = np.log(prior)-np.log1p(-prior)
        candidate, derivative = _candidate_ratios(fg, bg, evidence, prior, self.temperature)
        values, _ = marginalize_boundaries(candidate, derivative, self.groups)
        density = logsumexp(np.c_[np.zeros(n), values]
                            +np.log(np.maximum(self.weights, 1e-300))[None], axis=1)
        gate = expit(prior+evidence@self.temperature)
        memberships = []
        for ids, description in zip(self.groups, self.descriptions):
            aligned = np.where(description['flipped'][None], 1.-gate[:, ids], gate[:, ids])
            memberships.append(aligned.mean(1))
        return {'gain': density, 'membership': np.stack(memberships, axis=1),
                'family_log_ratios': values}

    def without_family(self, family, **prediction_arguments):
        """Frozen-model ablation; no re-fitting or causal interpretation."""
        result = self.predict(**prediction_arguments)
        keep = np.arange(len(self.weights)) != family+1
        weights = self.weights[keep]
        if weights.sum() <= 1e-14:
            return np.zeros(len(result['gain']))
        values = np.c_[np.zeros(len(result['gain'])), result['family_log_ratios']][:, keep]
        return logsumexp(values+np.log(np.maximum(weights/weights.sum(), 1e-300))[None], axis=1)


def fit_boundary_source(confirmation, models, reliable, panels=None, *,
                        minimum_jaccard=.75, penalty=.01, calibration_penalty=.02,
                        calibrate=True):
    reliable = np.asarray(reliable, bool)
    groups, descriptions = boundary_families(models, minimum_jaccard)
    if not groups:
        return BoundarySourceEnsemble(np.ones(1), np.ones(2), reliable, [], [],
                                      {'success': True, 'objective': 0., 'starts': []})
    fg, bg = _profiles(confirmation, models)
    evidence = evidence_channels(models, reliable, panels)
    mem = np.stack([m.members for m in models])
    prior = (mem.sum(1)[None]-mem.T+.5)/len(confirmation)
    prior = np.log(prior)-np.log1p(-prior)
    initial, derivative = _candidate_ratios(fg, bg, evidence, prior, np.ones(2))
    values, _ = marginalize_boundaries(initial, derivative, groups)
    weights, opt = stack_predictors(values, penalty=penalty)
    args = (fg, bg, evidence, prior, groups, penalty, calibration_penalty)
    best = np.r_[weights, 1., 1.]
    best_value = _family_objective(best, *args)[0]
    trials = []
    if calibrate:
        for temperature in [(1., 1.), (1., .25), (.25, .25), (1., 0.)]:
            raw, derivative = _candidate_ratios(fg, bg, evidence, prior, np.array(temperature))
            values, _ = marginalize_boundaries(raw, derivative, groups)
            initial_w, _ = stack_predictors(values, penalty=penalty)
            fit = minimize(_family_objective, np.r_[initial_w, temperature], args=args, jac=True,
                method='SLSQP', bounds=[(1e-10, 1.)]*len(weights)+[(0., 1.)]*2,
                constraints=[{'type': 'eq', 'fun': lambda p: p[:-2].sum()-1.,
                              'jac': lambda p: np.r_[np.ones(len(p)-2), 0., 0.]}],
                options={'maxiter': 400, 'ftol': 1e-10})
            trials.append({'success': bool(fit.success), 'objective': float(fit.fun),
                           'message': str(fit.message)})
            if fit.success and fit.fun < best_value:
                best, best_value = fit.x, float(fit.fun)
    return BoundarySourceEnsemble(best[:-2]/best[:-2].sum(), best[-2:], reliable,
        groups, descriptions, {'success': bool(opt['success']), 'objective': best_value,
                              'starts': trials, 'minimum_jaccard': minimum_jaccard,
                              'original_candidates': len(models),
                              'unique_boundaries': sum(map(len, groups))})
