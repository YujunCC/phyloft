"""Sparse continuous-time migration fields for rapid radiations.

The v27 episode model has one exchange intensity on one interval.  This
module replaces that interval by a small piecewise-constant field.  The
field is integrated directly over the coalescent process, so the method does
not estimate a gene tree for each short region first.

Times are represented as fractions of the interval between a local split and
the radiation root. Each field segment has non-negative cumulative backward
lineage-migration hazard in both directions. A sparse/fused penalty is supplied by
``FieldObjective`` and is deliberately kept outside the exact marginal
likelihood kernel.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from .contraction import contract
from .episode import (
    BOUNDS_BASE,
    generator,
    merger_maps,
    probabilities,
    counts_from_chars,
    legendre,
    tail_rule,
)
from .semigroup import propagate


def _field_epochs(model):
    """Build piecewise CTMC epochs from a validated field episode."""
    m = model.validate()
    boundaries = np.asarray(m.breaks, dtype=float)
    epochs = []
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if hi <= lo:
            continue
        duration = hi - lo
        epochs.append(
            (
                float(lo),
                float(hi),
                generator(2, m.rate_a, m.rate_b,
                          m.eta_ab[i] / duration, m.eta_ba[i] / duration),
                generator(3, m.rate_a, m.rate_b,
                          m.eta_ab[i] / duration, m.eta_ba[i] / duration),
            )
        )
    return epochs


@dataclass
class FieldEpisode:
    root: float
    split: float
    mu: float
    rate_a: float
    rate_b: float
    breaks: np.ndarray
    eta_ab: np.ndarray
    eta_ba: np.ndarray

    def validate(self):
        self.breaks = np.asarray(self.breaks, dtype=float)
        self.eta_ab = np.asarray(self.eta_ab, dtype=float)
        self.eta_ba = np.asarray(self.eta_ba, dtype=float)
        if not (np.isfinite([self.root, self.split, self.mu, self.rate_a,
                            self.rate_b]).all() and
                0 < self.split < self.root and self.mu > 0 and
                self.rate_a > 0 and self.rate_b > 0):
            raise ValueError("Positive scales and ordered split/root required")
        if (self.breaks.ndim != 1 or self.eta_ab.ndim != 1 or
                self.eta_ba.ndim != 1 or len(self.breaks) < 2 or
                len(self.eta_ab) != len(self.breaks) - 1 or
                len(self.eta_ba) != len(self.breaks) - 1 or
                not np.all(np.isfinite(self.breaks)) or
                not np.all(np.isfinite(self.eta_ab)) or
                not np.all(np.isfinite(self.eta_ba)) or
                np.any(np.diff(self.breaks) <= 0) or
                self.breaks[0] < self.split - 1e-10 or
                self.breaks[-1] > self.root + 1e-10 or
                np.min(self.eta_ab) < 0 or np.min(self.eta_ba) < 0):
            raise ValueError("Invalid ordered non-negative migration field")
        return self


def support_field(model, order=12, root_order=6):
    """Return a positive quadrature support for a piecewise migration field.

    The implementation is the same coalescent marginalization used by v25,
    with one CTMC generator per field segment.  The returned support arrays
    have stable pair/time sparsity, which makes the likelihood differentiable
    by finite differences in the demographic geometry.
    """
    m = model.validate()
    gx, gw = legendre(order)
    rx, rw = tail_rule(root_order)
    J = merger_maps(m.rate_a, m.rate_b)
    kill = np.array([m.rate_a, 0., 0., m.rate_b])
    q0 = [generator(k, m.rate_a, m.rate_b, 0., 0.) for k in (2, 3)]
    epochs = _field_epochs(m)
    if not epochs:
        epochs = [(m.split, m.root, *q0)]
    elif epochs[0][0] > m.split + 1e-12:
        epochs.insert(0, (m.split, epochs[0][0], *q0))
    if epochs[-1][1] < m.root - 1e-12:
        epochs.append((epochs[-1][1], m.root, *q0))

    parts = []

    def finish(pair, first, second, weight):
        second, weight = np.broadcast_arrays(second, weight)
        first = np.broadcast_to(first, second.shape)
        parts.append((np.full(second.size, pair, int), first.ravel(),
                      second.ravel(), weight.ravel()))

    v3 = np.zeros(8)
    v3[4] = 1.
    for i, (start, end, q2, q3) in enumerate(epochs):
        dt = (end - start) * gx
        t1 = start + dt
        first_rows = np.einsum("i,nij->nj", v3, propagate(q3, dt))
        rem = end - t1
        d2 = rem[:, None] * gx
        ts = t1[:, None] + d2
        within = propagate(q2, d2)
        remaining = propagate(q2, rem)
        later_operators = []
        for later, stop, r2, r3 in epochs[i + 1:]:
            delta = (stop - later) * gx
            later_operators.append((later, stop, delta,
                                    propagate(r2, delta),
                                    propagate(r2, stop - later)))
        for pair in range(3):
            row = first_rows @ J[pair]
            mass = np.einsum("ni,nqij,j->nq", row, within, kill)
            weight = ((end - start) * gw[:, None] * rem[:, None] *
                      gw[None, :] * mass)
            finish(pair, t1[:, None], ts, weight)
            row = np.einsum("ni,nij->nj", row, remaining)
            for later, stop, delta, op, full in later_operators:
                mass = np.einsum("ni,qij,j->nq", row, op, kill)
                weight = ((end - start) * gw[:, None] *
                          (stop - later) * gw[None, :] * mass)
                finish(pair, t1[:, None], later + delta[None, :], weight)
                row = row @ full
            weight = ((end - start) * gw[:, None] *
                      row.sum(axis=1)[:, None] * rw[None, :])
            finish(pair, t1[:, None], m.root + rx[None, :], weight)
        v3 = v3 @ propagate(q3, end - start)
    for pair in range(3):
        first = m.root + rx / 3
        finish(pair, first[:, None], first[:, None] + rx[None, :],
               v3.sum() / 3 * rw[:, None] * rw[None, :])

    arrays = tuple(np.concatenate([p[j] for p in parts]) for j in range(4))
    if arrays[-1].min() < -2e-13:
        raise ArithmeticError("Negative CTMC/quadrature weight")
    keep = arrays[-1] > 0
    return tuple(v[keep] for v in arrays)


def decode_field(x, segments, direction=None):
    """Decode local parameters into a field episode.

    ``x`` is ``[logT, split/T, logmu, logra, logrb,
    internal_break_fractions..., log_eta_ab..., log_eta_ba...]``.
    If direction is 0/1 only the corresponding field is retained, which gives
    the same conditional direction comparison used in v27.  ``None`` keeps
    both directions active.
    """
    x = np.asarray(x, dtype=float)
    k = int(segments)
    if k < 1 or k != segments or direction not in (None, 0, 1):
        raise ValueError("Positive integer segments and direction None/0/1 required")
    expected = 5 + max(0, k - 1) + 2 * k
    if x.shape != (expected,):
        raise ValueError(f"Expected {expected} field parameters, got {x.shape}")
    root = float(np.exp(x[0]))
    split = root * float(x[1])
    width = root - split
    internal = x[5:5 + k - 1]
    fractions = np.r_[0., internal, 1.]
    breaks = split + width * fractions
    eta = np.exp(x[5 + k - 1:])
    eta_ab, eta_ba = eta[:k], eta[k:]
    if direction == 0:
        eta_ba = np.zeros(k)
    elif direction == 1:
        eta_ab = np.zeros(k)
    return FieldEpisode(root, split, np.exp(x[2]), np.exp(x[3]),
                       np.exp(x[4]), breaks, eta_ab, eta_ba)


class FieldLikelihood:
    """Regional pattern likelihood integrated by positive quadrature."""
    def __init__(self, counts, segments=3, order=12, root_order=6):
        c = np.asarray(counts)
        if (c.ndim != 2 or c.shape[1] != 5 or not np.isfinite(c).all() or
                np.any(c < 0) or np.any(c != np.floor(c)) or
                np.any(c.sum(1) < 1)):
            raise ValueError("Region x five nonnegative JC counts required")
        if segments < 1:
            raise ValueError("At least one field segment required")
        self.counts = c
        self.segments = int(segments)
        self.order = int(order)
        self.root_order = int(root_order)
        self.values, self.inverse, self.multiplicity = np.unique(
            c, axis=0, return_inverse=True, return_counts=True)
        self.constants = (gammaln(self.values.sum(1) + 1) -
                          gammaln(self.values + 1).sum(1))
        self.calls = 0

    def decode(self, x, direction=None):
        return decode_field(x, self.segments, direction)

    def evaluate(self, x, direction=None, individual=False):
        pair, first, root, weight = support_field(
            self.decode(x, direction), self.order,
            self.root_order)
        logp = np.log(probabilities(pair, first, root,
                                    np.exp(np.asarray(x)[2])))
        scores, _, _ = contract(self.values, self.multiplicity, logp,
                                np.log(weight), self.constants, False)
        self.calls += 1
        result = scores[self.inverse]
        return result if individual else float(result.mean())

    def value_gradient(self, x, direction=None, step=1e-5):
        x = np.asarray(x, dtype=float)
        model = self.decode(x, direction)
        pair, first, root, weight = support_field(model, self.order,
                                                  self.root_order)
        dfirst = np.empty((len(weight), len(x)))
        droot = np.empty_like(dfirst)
        dweight = np.empty_like(dfirst)
        for j in range(len(x)):
            if j == 2:
                dfirst[:, j] = 0.
                droot[:, j] = 0.
                dweight[:, j] = 0.
                continue
            h = step * max(1., abs(x[j]))
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            plus = support_field(self.decode(xp, direction),
                                 self.order, self.root_order)
            minus = support_field(self.decode(xm, direction),
                                  self.order, self.root_order)
            if not (np.array_equal(pair, plus[0]) and
                    np.array_equal(pair, minus[0])):
                raise ArithmeticError("Field support sparsity changed")
            dfirst[:, j] = (plus[1] - minus[1]) / (2 * h)
            droot[:, j] = (plus[2] - minus[2]) / (2 * h)
            dweight[:, j] = (plus[3] - minus[3]) / (2 * h)
        prob = probabilities(pair, first, root, model.mu)
        logs, posterior, expected = contract(
            self.values, self.multiplicity, np.log(prob), np.log(weight),
            self.constants, True)
        total = logs @ self.multiplicity
        mu = model.mu
        qa = np.exp(-8 / 3 * mu * first)
        qb = np.exp(-8 / 3 * mu * root)
        qc = np.exp(-4 / 3 * mu * (first + 2 * root))
        ga = qa[:, None] * np.column_stack([
            np.full(len(first), -8 / 3 * mu), np.zeros(len(first)),
            -8 / 3 * mu * first])
        gb = qb[:, None] * np.column_stack([
            np.zeros(len(first)), np.full(len(first), -8 / 3 * mu),
            -8 / 3 * mu * root])
        gc = qc[:, None] * np.column_stack([
            np.full(len(first), -4 / 3 * mu),
            np.full(len(first), -8 / 3 * mu),
            -4 / 3 * mu * (first + 2 * root)])
        gall = 3 / 16 * (ga + 2 * gb) + 3 / 8 * gc
        gequal = np.broadcast_to((.75 * gb)[:, None, :],
                                 (len(first), 3, 3)).copy()
        gequal[np.arange(len(first)), pair] = .75 * ga
        gp = np.concatenate([
            gall[:, None, :], gequal - gall[:, None, :],
            (-gequal.sum(1) + 2 * gall)[:, None, :]], axis=1)
        score = np.einsum("nk,nkj->nj", expected / prob, gp)
        gradient = posterior @ (dweight / weight[:, None])
        gradient += score[:, 0] @ dfirst + score[:, 1] @ droot
        # x[2] is log(mu), so d mu / d log(mu) = mu is already included
        # in the analytic derivative above.
        gradient[2] += score[:, 2].sum()
        self.calls += 1
        return float(total / len(self.counts)), gradient / len(self.counts)


def field_bounds(segments):
    k = int(segments)
    # Fixed ordered bins make optimization stable; the intervals themselves
    # remain free through the internal fractions.
    bounds = list(BOUNDS_BASE) + [(.02, .98)] * max(0, k - 1)
    bounds += [(np.log(1e-5), np.log(5.))] * (2 * k)
    return bounds


def field_initial(segments, position=0):
    k = int(segments)
    x = [np.log(.7), .2, np.log(.012), 0., 0.]
    x += np.linspace(.25, .75, k - 1).tolist()
    # Two separated, directional weak pulses are a useful non-degenerate
    # starting point; the optimizer can close either direction independently.
    eta_ab = np.full(k, np.log(.03))
    eta_ba = np.full(k, np.log(.01))
    if position:
        eta_ab[:] = np.log(.12)
        eta_ba[:] = np.log(.005)
    return np.r_[x, eta_ab, eta_ba]


class FieldObjective:
    """Penalized field objective with sparse and fused regularization."""
    def __init__(self, likelihood, lam_sparse=0., lam_fused=0.):
        self.likelihood = likelihood
        self.lam_sparse = float(lam_sparse)
        self.lam_fused = float(lam_fused)
        if min(self.lam_sparse, self.lam_fused) < 0:
            raise ValueError("Penalties must be non-negative")

    def value_gradient(self, x, direction=None):
        value, gradient = self.likelihood.value_gradient(x, direction)
        penalty, pg = self.penalty(x, direction)
        return value - penalty, gradient - pg

    def penalty(self, x, direction=None):
        x = np.asarray(x, dtype=float)
        k = self.likelihood.segments
        start = 5 + k - 1
        def scalar(v):
            m = self.likelihood.decode(v, direction)
            eta = np.array([m.eta_ab, m.eta_ba])
            # Compare rates in radiation-time units, including unequal bins.
            rates = eta / (np.diff(m.breaks) / m.root)
            delta = np.diff(rates, axis=1)
            tv = np.sum(np.sqrt(delta * delta + 1e-8) - 1e-4)
            return self.lam_sparse * eta.sum() + self.lam_fused * tv
        penalty = float(scalar(x))
        gradient = np.zeros(len(x))
        if self.lam_sparse or self.lam_fused:
            for j in range(len(x)):
                h = 1e-6 * max(1., abs(x[j]))
                a, b = x.copy(), x.copy()
                a[j] += h
                b[j] -= h
                gradient[j] = (scalar(a) - scalar(b)) / (2*h)
        return penalty, gradient

    def report(self, x):
        k = self.likelihood.segments
        start = 5 + k - 1
        eta = np.exp(np.asarray(x)[start:])
        return dict(segments=k, eta_ab=eta[:k].tolist(),
                    eta_ba=eta[k:].tolist(),
                    active_ab=int(np.sum(eta[:k] > .01)),
                    active_ba=int(np.sum(eta[k:] > .01)),
                    sparse_lambda=self.lam_sparse,
                    fused_lambda=self.lam_fused)


def fit_field(likelihood, direction=None, lam_sparse=0., lam_fused=0.,
              maxiter=90, starts=None):
    """Fit a field, retaining all optimization and penalty diagnostics."""
    began = time.perf_counter()
    if starts is None:
        starts = [field_initial(likelihood.segments, p)
                  for p in range(2)]
    constraints = []
    k = likelihood.segments
    for j in range(k - 2):
        # x[5+j] <= x[5+j+1] is encoded as x[next]-x[current] >= .01.
        constraints.append(dict(
            type="ineq",
            fun=lambda x, j=j: x[5 + j + 1] - x[5 + j] - .01,
        ))
    model = FieldObjective(likelihood, lam_sparse, lam_fused)
    trials = []
    for initial in starts:
        result = minimize(
            lambda x: tuple(-v for v in model.value_gradient(x, direction)),
            np.asarray(initial, dtype=float), jac=True, method="SLSQP",
            bounds=field_bounds(k), constraints=constraints,
            options=dict(maxiter=maxiter, ftol=1e-8),
        )
        trials.append(dict(parameters=result.x.tolist(),
                           loss=float(result.fun),
                           success=bool(result.success),
                           message=str(result.message),
                           iterations=int(result.nit),
                           evaluations=int(result.nfev)))
    best = min(trials, key=lambda row: row["loss"])
    fitted = np.asarray(best["parameters"])
    return dict(segments=k, direction=direction,
                lam_sparse=lam_sparse, lam_fused=lam_fused,
                parameters=fitted.tolist(),
                objective=float(-best["loss"]),
                train_loglik=float(likelihood.evaluate(fitted, direction)),
                report=model.report(fitted), trials=trials,
                seconds=time.perf_counter() - began,
                calls=likelihood.calls)


__all__ = ["FieldEpisode", "FieldLikelihood", "FieldObjective",
           "decode_field", "support_field", "field_bounds",
           "field_initial", "fit_field"]
