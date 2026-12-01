"""Normalized joint prediction from several overlapping genetic contrasts.

The pooled categorical profile is shifted by centered discovery gates and
confirmation-side contrast profiles. All gates can contribute at a position.
For fixed gates/profiles the nonnegative coefficients have a convex objective.
Unknown discovery DNA yields exactly the pooled confirmation distribution.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .locus_units import observations
from .calibrated_source_ensemble import evidence_channels


def centered_gates(models, panels, reliable, temperature, groups, descriptions, test=None):
    n = len(models[0].members) if test is None and models else (len(test) if test is not None else 0)
    if not models:
        return np.empty((n, 0))
    evidence = evidence_channels(models, reliable, panels, test)
    mem = np.stack([m.members for m in models])
    prior = ((mem.sum(1)[None]-mem.T+.5)/len(mem[0]) if test is None else
             np.broadcast_to((mem.sum(1)+.5)/(len(mem[0])+1), (n, len(models))))
    gate = expit(np.log(prior)-np.log1p(-prior)+evidence@temperature)-prior
    # Make the zero-information identity exact, including floating point.
    gate[np.all(evidence == 0., axis=-1)] = 0.
    return np.stack([np.mean(gate[:, ids]*np.where(d['flipped'], -1., 1.)[None], axis=1)
                     for ids, d in zip(groups, descriptions)], axis=1)


def _contrast_profiles(training, models, groups, descriptions, *, leave_one_out, tau=2.):
    counts = observations(training).sum(0)
    sites = np.flatnonzero((counts > 0).sum(1) > 1)
    obs = observations(np.asarray(training)[:, sites])
    total = obs.sum(0)
    mem = np.stack([m.members for m in models])
    foreground = np.einsum('cn,nmb->cmb', mem.astype(float), obs, optimize=True)
    background = total[None]-foreground
    profiles, pools = [], []
    for i in range(len(training) if leave_one_out else 1):
        f = foreground-mem[:, i, None, None]*obs[i, None] if leave_one_out else foreground
        b = background-(~mem[:, i, None, None])*obs[i, None] if leave_one_out else background
        count = total-obs[i] if leave_one_out else total
        pool = count+.01
        pool /= pool.sum(-1)[:, None]
        p = (f+tau*pool[None])/(f.sum(-1)[:, :, None]+tau)
        q = (b+tau*pool[None])/(b.sum(-1)[:, :, None]+tau)
        contrast = np.log(p)-np.log(q)
        contrast[:, (count > 0).sum(-1) < 2] = 0.
        profiles.append(np.stack([np.mean(contrast[ids]*np.where(d['flipped'], -1., 1.)[:, None, None], axis=0)
                                  for ids, d in zip(groups, descriptions)]))
        pools.append(np.log(pool))
    return sites, np.asarray(profiles), np.asarray(pools)


def _composition_objective(weights, design, log_pool, observed, penalty):
    logits = log_pool+np.einsum('g,ngmb->nmb', weights, design, optimize=True)
    log_probability = logits-logsumexp(logits, axis=-1)[:, :, None]
    score = np.sum(observed*(log_probability-log_pool), axis=(1, 2))
    loss = -score.mean()+penalty*np.sum(weights**2)
    residual = np.exp(log_probability)*observed.sum(-1)[:, :, None]-observed
    gradient = np.einsum('nmb,ngmb->g', residual, design, optimize=True)/len(observed)
    gradient += 2*penalty*weights
    return float(loss), gradient


@dataclass
class CompositionalSourceEnsemble:
    weights: np.ndarray
    temperature: np.ndarray
    reliable: np.ndarray
    groups: list
    descriptions: list
    sites: np.ndarray
    profiles: np.ndarray
    log_pool: np.ndarray
    optimization: dict

    def predict(self, models, panels, confirmation_test, discovery_test):
        n = len(discovery_test)
        gates = centered_gates(models, panels, self.reliable, self.temperature,
                                self.groups, self.descriptions, discovery_test)
        if not len(self.weights) or not len(self.sites):
            return {'gain': np.zeros(n), 'transfer_gain': np.zeros(n),
                    'gates': gates, 'membership': np.empty((n, len(self.weights)))}
        logits = self.log_pool[None]+np.einsum('ng,g,gmb->nmb', gates, self.weights,
                                               self.profiles, optimize=True)
        log_probability = logits-logsumexp(logits, axis=-1)[:, :, None]
        obs = observations(np.asarray(confirmation_test)[:, self.sites])
        gain = np.sum(obs*(log_probability-self.log_pool[None]), axis=(1, 2))
        # Every distribution is evaluated relative to the very same pool;
        # absent discovery has no intercept or confirmation-only mixture.
        gain[np.all(gates == 0., axis=1)] = 0.
        return {'gain': gain, 'transfer_gain': gain, 'gates': gates,
                'log_probability': log_probability}


def fit_compositional_source(confirmation, models, reliable, panels, boundary_model,
                             *, penalty=.1):
    groups, descriptions = boundary_model.groups, boundary_model.descriptions
    if not groups:
        return CompositionalSourceEnsemble(np.empty(0), boundary_model.temperature.copy(),
            np.asarray(reliable, bool), [], [], np.empty(0, int), np.empty((0, 0, 4)),
            np.empty((0, 4)), {'success': True, 'objective': 0., 'penalty': penalty})
    sites, profiles, pools = _contrast_profiles(confirmation, models, groups, descriptions, leave_one_out=True)
    gates = centered_gates(models, panels, reliable, boundary_model.temperature, groups, descriptions)
    design = gates[:, :, None, None]*profiles
    obs = observations(np.asarray(confirmation)[:, sites])
    if len(sites):
        fitted = minimize(_composition_objective, np.zeros(len(groups)),
            args=(design, pools, obs, penalty), jac=True, method='L-BFGS-B',
            bounds=[(0., 1.)]*len(groups), options={'maxiter': 400, 'ftol': 1e-12, 'gtol': 1e-7})
        weights = fitted.x
        opt = {'success': bool(fitted.success), 'objective': float(fitted.fun),
               'message': str(fitted.message), 'iterations': int(fitted.nit), 'penalty': penalty}
    else:
        weights = np.zeros(len(groups))
        opt = {'success': True, 'objective': 0., 'penalty': penalty}
    sites, final, pool = _contrast_profiles(confirmation, models, groups, descriptions, leave_one_out=False)
    return CompositionalSourceEnsemble(weights, boundary_model.temperature.copy(),
        np.asarray(reliable, bool), groups, descriptions, sites, final[0], pool[0], opt)
