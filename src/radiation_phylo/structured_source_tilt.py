"""Exact exponential tilting of a structured DNA background by shared gates.

A sequence-level mixture retains confirmation-side correlations. Overlapping
discovery gates shift categorical log-probabilities jointly, with an exact
mixture/product normalizer. Missing target positions are marginalized, rather
than filled or silently dropped from the normalizer.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from .locus_units import observations
from .compositional_source_ensemble import centered_gates, _contrast_profiles


def structured_baseline(training, models, boundary, *, leave_one_out):
    counts = observations(training).sum(0)
    sites = np.flatnonzero((counts > 0).sum(1) > 1)
    obs = observations(np.asarray(training)[:, sites])
    total = obs.sum(0)
    mem = np.stack([m.members for m in models])
    fg = np.einsum('cn,nmb->cmb', mem.astype(float), obs, optimize=True)
    bg = total[None]-fg
    ids = np.concatenate(boundary.groups)
    mass = np.concatenate([np.repeat(boundary.weights[k+1]/len(group), len(group))
                           for k, group in enumerate(boundary.groups)])
    bases, weights, pools = [], [], []
    for i in range(len(training) if leave_one_out else 1):
        f = fg-mem[:, i, None, None]*obs[i, None] if leave_one_out else fg
        b = bg-(~mem[:, i, None, None])*obs[i, None] if leave_one_out else bg
        count = total-obs[i] if leave_one_out else total
        pool = count+.01
        pool /= pool.sum(-1)[:, None]
        p = (f+2.*pool[None])/(f.sum(-1)[:, :, None]+2.)
        q = (b+2.*pool[None])/(b.sum(-1)[:, :, None]+2.)
        tied = (count > 0).sum(-1) < 2
        p[:, tied] = pool[tied]
        q[:, tied] = pool[tied]
        prior = ((mem.sum(1)-mem[:, i]+.5)/len(training) if leave_one_out else
                 (mem.sum(1)+.5)/(len(training)+1))
        w = np.r_[boundary.weights[0], mass*prior[ids], mass*(1.-prior[ids])]
        w = np.maximum(w, 1e-300)
        w /= w.sum()
        bases.append(np.log(np.concatenate([pool[None], p[ids], q[ids]], axis=0)))
        weights.append(np.log(w))
        pools.append(np.log(pool))
    return sites, np.asarray(bases), np.asarray(weights), np.asarray(pools)


def tilted_log_density(offset, log_base, log_weights, observed, *, derivative=False):
    tilted = log_base+offset[:, None]
    normalizer = logsumexp(tilted, axis=-1)
    called = observed.sum(-1)
    prior = log_weights+normalizer.sum(-1)
    # All unobserved positions are integrated over their four possible bases.
    observed_terms = np.einsum('nmb,nkmb->nkm', observed, tilted, optimize=True)
    posterior = log_weights+(observed_terms+(1.-called)[:, None]*normalizer).sum(-1)
    log_density = logsumexp(posterior, axis=1)-logsumexp(prior, axis=1)
    if not derivative:
        return log_density
    conditional = np.exp(tilted-normalizer[:, :, :, None])
    unconditional = np.einsum('nk,nkmb->nmb', softmax(prior, axis=1), conditional, optimize=True)
    after_observation = np.einsum('nk,nkmb->nmb', softmax(posterior, axis=1), conditional, optimize=True)
    after_observation = observed+(1.-called)[:, :, None]*after_observation
    return log_density, unconditional-after_observation


def _tilt_objective(weights, design, base, mixing, observed, pool, penalty):
    offset = np.einsum('g,ngmb->nmb', weights, design, optimize=True)
    density, derivative = tilted_log_density(offset, base, mixing, observed, derivative=True)
    pooled = np.sum(observed*pool, axis=(1, 2))
    value = -np.mean(density-pooled)+penalty*np.sum(weights**2)
    gradient = np.einsum('nmb,ngmb->g', derivative, design, optimize=True)/len(observed)
    return float(value), gradient+2*penalty*weights


@dataclass
class StructuredSourceTilt:
    weights: np.ndarray
    temperature: np.ndarray
    reliable: np.ndarray
    groups: list
    descriptions: list
    sites: np.ndarray
    profiles: np.ndarray
    log_base: np.ndarray
    log_weights: np.ndarray
    log_pool: np.ndarray
    optimization: dict

    def predict(self, models, panels, confirmation_test, discovery_test):
        n = len(discovery_test)
        gates = centered_gates(models, panels, self.reliable, self.temperature,
                                self.groups, self.descriptions, discovery_test)
        if not len(self.weights) or not len(self.sites):
            return {'gain': np.zeros(n), 'blind_gain': np.zeros(n),
                    'transfer_gain': np.zeros(n), 'gates': gates}
        offset = np.einsum('ng,g,gmb->nmb', gates, self.weights, self.profiles, optimize=True)
        obs = observations(np.asarray(confirmation_test)[:, self.sites])
        density = tilted_log_density(offset, self.log_base, self.log_weights, obs)
        blind_density = tilted_log_density(np.zeros_like(offset), self.log_base, self.log_weights, obs)
        pooled = np.sum(obs*self.log_pool, axis=(1, 2))
        return {'gain': density-pooled, 'blind_gain': blind_density-pooled,
                'transfer_gain': density-blind_density, 'gates': gates}


def fit_structured_tilt(confirmation, models, reliable, panels, boundary, *, penalty=.1):
    groups, descriptions = boundary.groups, boundary.descriptions
    if not groups:
        return StructuredSourceTilt(np.empty(0), boundary.temperature.copy(), np.asarray(reliable),
            [], [], np.empty(0, int), np.empty((0, 0, 4)), np.empty((1, 1, 0, 4)),
            np.zeros((1, 1)), np.empty((1, 0, 4)),
            {'success': True, 'objective': 0., 'penalty': penalty})
    sites, profiles, _ = _contrast_profiles(confirmation, models, groups, descriptions, leave_one_out=True)
    gates = centered_gates(models, panels, reliable, boundary.temperature, groups, descriptions)
    design = gates[:, :, None, None]*profiles
    _, base, mixing, pools = structured_baseline(confirmation, models, boundary, leave_one_out=True)
    obs = observations(np.asarray(confirmation)[:, sites])
    args = (design, base, mixing, obs, pools, penalty)
    best = np.zeros(len(groups))
    value = _tilt_objective(best, *args)[0]
    trials = []
    if len(sites):
        for initial in [np.zeros(len(groups)), np.full(len(groups), .2)]:
            fit = minimize(_tilt_objective, initial, args=args, jac=True, method='L-BFGS-B',
                bounds=[(0., 1.)]*len(groups), options={'maxiter': 250, 'ftol': 1e-11, 'gtol': 1e-7})
            trials.append({'success': bool(fit.success), 'objective': float(fit.fun),
                           'message': str(fit.message), 'iterations': int(fit.nit)})
            if fit.success and fit.fun < value:
                best, value = fit.x, float(fit.fun)
    _, final, _ = _contrast_profiles(confirmation, models, groups, descriptions, leave_one_out=False)
    sites, base, mixing, pool = structured_baseline(confirmation, models, boundary, leave_one_out=False)
    return StructuredSourceTilt(best, boundary.temperature.copy(), np.asarray(reliable, bool),
        groups, descriptions, sites, final[0], base, mixing, pool,
        {'success': all(t['success'] for t in trials), 'objective': value, 'starts': trials,
         'penalty': penalty, 'missing_target': 'exact marginalization'})
