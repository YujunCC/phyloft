"""DNA-trained calibration of reliable and fragile discovery evidence.

The two evidence channels share two global temperatures across all candidate
units. Their targets are observed confirmation DNA, never taxon names. Each
unit remains a proper foreground/background conditional distribution.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .locus_units import observations
from .source_ensemble import stack_predictors


def _profiles(training, models, test=None, tau=2.):
    """LOO or held-out confirmation log densities relative to pooled DNA."""
    training = np.asarray(training)
    n, c = len(training), len(models)
    count = observations(training).sum(axis=0)
    sites = np.flatnonzero((count > 0).sum(axis=1) > 1)
    if not c or not len(sites):
        rows = n if test is None else len(test)
        return np.zeros((rows, c)), np.zeros((rows, c))
    o = observations(training[:, sites])
    total = o.sum(axis=0)
    mem = np.stack([m.members for m in models])
    fg = np.einsum('cn,nmb->cmb', mem.astype(float), o, optimize=True)
    bg = total[None] - fg
    if test is None:
        forward, backward = [], []
        for i in range(n):
            f = fg - mem[:, i, None, None] * o[i, None]
            g = bg - (~mem[:, i, None, None]) * o[i, None]
            pool = total - o[i] + .01
            pool /= pool.sum(axis=-1)[:, None]
            p = (f + tau * pool[None]) / (f.sum(axis=-1)[:, :, None] + tau)
            q = (g + tau * pool[None]) / (g.sum(axis=-1)[:, :, None] + tau)
            a = np.sum(o[i, None] * (np.log(p) - np.log(pool[None])), axis=-1)
            b = np.sum(o[i, None] * (np.log(q) - np.log(pool[None])), axis=-1)
            tied = ((total - o[i]) > 0).sum(axis=-1) < 2
            a[:, tied] = 0.
            b[:, tied] = 0.
            forward.append(a.sum(axis=-1))
            backward.append(b.sum(axis=-1))
        return np.asarray(forward), np.asarray(backward)
    pool = total + .01
    pool /= pool.sum(axis=-1)[:, None]
    p = (fg + tau * pool[None]) / (fg.sum(axis=-1)[:, :, None] + tau)
    q = (bg + tau * pool[None]) / (bg.sum(axis=-1)[:, :, None] + tau)
    obs = observations(np.asarray(test)[:, sites])
    return (np.einsum('nmb,cmb->nc', obs, np.log(p) - np.log(pool[None]), optimize=True),
            np.einsum('nmb,cmb->nc', obs, np.log(q) - np.log(pool[None]), optimize=True))


def evidence_channels(models, reliable, panels=None, test=None):
    """Two raw log evidence channels; missing observations contribute zero."""
    rows = len(models[0].members) if test is None and models else (len(test) if test is not None else 0)
    result = np.zeros((rows, len(models), 2))
    for k, model in enumerate(models):
        choose = np.ones(len(model.sites), bool) if panels is None else np.isin(model.sites, panels[k])
        ratio = model.loo_site_ratio if test is None else np.einsum(
            'nmb,mb->nm', observations(np.asarray(test)[:, model.sites]),
            np.log(model.foreground) - np.log(model.background), optimize=True)
        safe = np.asarray(reliable, bool)[model.sites]
        for h, mask in enumerate([safe, ~safe]):
            result[:, k, h] = ratio[:, choose & mask].sum(axis=1)
    return result


def _candidate_ratios(fg, bg, evidence, prior_logit, temperature):
    gate = prior_logit + evidence @ temperature
    values = np.logaddexp(-np.logaddexp(0., -gate) + fg,
                          -np.logaddexp(0., gate) + bg)
    derivative = ((expit(gate + fg - bg) - expit(gate))[:, :, None] * evidence)
    return values, derivative


def _joint_objective(parameters, fg, bg, evidence, prior, penalty, calibration_penalty):
    w, temperature = parameters[:-2], parameters[-2:]
    candidate, derivative = _candidate_ratios(fg, bg, evidence, prior, temperature)
    a = np.c_[np.zeros(len(fg)), candidate]
    log_density = logsumexp(a + np.log(np.maximum(w, 1e-300))[None], axis=1)
    value = (-log_density.mean() + penalty * np.sum(w * w)
             + calibration_penalty * np.sum((temperature - 1.) ** 2))
    likelihood_ratio = np.exp(np.minimum(a - log_density[:, None], 700))
    dw = -likelihood_ratio.mean(axis=0) + 2 * penalty * w
    responsibility = likelihood_ratio[:, 1:] * w[None, 1:]
    dt = -np.mean(np.sum(responsibility[:, :, None] * derivative, axis=1), axis=0)
    dt += 2 * calibration_penalty * (temperature - 1.)
    return float(value), np.r_[dw, dt]


@dataclass
class CalibratedSourceEnsemble:
    weights: np.ndarray
    temperature: np.ndarray
    reliable: np.ndarray
    optimization: dict

    def predict(self, models, panels, confirmation_train, confirmation_test, discovery_test):
        if not models:
            return np.zeros(len(discovery_test)), np.empty((len(discovery_test), 0))
        fg, bg = _profiles(confirmation_train, models, confirmation_test)
        evidence = evidence_channels(models, self.reliable, panels, discovery_test)
        prior = np.array([(m.members.sum() + .5) / (len(m.members) + 1) for m in models])
        prior = np.log(prior) - np.log1p(-prior)
        values, _ = _candidate_ratios(fg, bg, evidence, prior, self.temperature)
        log_density = logsumexp(np.c_[np.zeros(len(fg)), values]
                                + np.log(np.maximum(self.weights, 1e-300))[None], axis=1)
        membership = expit(prior + evidence @ self.temperature)
        return log_density, membership


def fit_calibrated_source(confirmation, models, reliable, panels=None, *,
                          penalty=.01, calibration_penalty=.02, calibrate=True):
    """Fit global evidence reliability from delete-one-row confirmation DNA.

    The candidate dictionary and panels use discovery DNA only. All models
    must use the same training rows. Outer material holdout remains necessary
    because discovery itself may have selected a candidate using that row.
    """
    reliable = np.asarray(reliable, bool)
    if not models:
        return CalibratedSourceEnsemble(np.ones(1), np.ones(2), reliable,
                                        {'success': True, 'objective': 0., 'starts': []})
    fg, bg = _profiles(confirmation, models)
    evidence = evidence_channels(models, reliable, panels)
    mem = np.stack([m.members for m in models])
    prior = (mem.sum(axis=1)[None] - mem.T + .5) / len(confirmation)
    prior = np.log(prior) - np.log1p(-prior)
    initial, _ = _candidate_ratios(fg, bg, evidence, prior, np.ones(2))
    weights, opt = stack_predictors(initial, penalty=penalty)
    if not calibrate:
        return CalibratedSourceEnsemble(weights, np.ones(2), reliable, opt)
    args = (fg, bg, evidence, prior, penalty, calibration_penalty)
    best = np.r_[weights, 1., 1.]
    best_value = _joint_objective(best, *args)[0]
    trials = []
    for temperature in [(1., 1.), (1., .25), (.25, .25), (1., 0.)]:
        values, _ = _candidate_ratios(fg, bg, evidence, prior, np.array(temperature))
        w, _ = stack_predictors(values, penalty=penalty)
        fit = minimize(_joint_objective, np.r_[w, temperature], args=args, jac=True,
                       method='SLSQP', bounds=[(1e-10, 1.)] * len(weights) + [(0., 1.)] * 2,
                       constraints=[{'type': 'eq', 'fun': lambda p: p[:-2].sum() - 1.,
                                     'jac': lambda p: np.r_[np.ones(len(p) - 2), 0., 0.]}],
                       options={'maxiter': 400, 'ftol': 1e-10})
        trials.append({'success': bool(fit.success), 'objective': float(fit.fun),
                       'message': str(fit.message), 'temperature': fit.x[-2:].tolist()})
        if fit.success and fit.fun < best_value:
            best, best_value = fit.x, float(fit.fun)
    w = best[:-2] / best[:-2].sum()
    return CalibratedSourceEnsemble(w, best[-2:], reliable,
        {'success': bool(opt['success']), 'objective': best_value, 'starts': trials,
         'calibration_penalty': calibration_penalty, 'weight_penalty': penalty})
