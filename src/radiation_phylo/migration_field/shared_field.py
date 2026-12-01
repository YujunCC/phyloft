"""Reciprocal regional marginals coupled by one bidirectional migration field.

Global vector: six demographic coordinates, K+1 absolute break times / T,
then K log cumulative intensities for each *backward-time* direction.
Four overlapping triplet views contribute a regional composite likelihood;
they are never counted as four independent replicates.
"""
import time
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from .field import FieldEpisode, FieldLikelihood
from .episode import BOUNDS_BASE
from .shared_episode import reciprocal_counts


class WindowFieldLikelihood(FieldLikelihood):
    def __init__(self, counts, segments=3, order=12, root_order=6, mask=None):
        super().__init__(counts, segments, order, root_order)
        self.mask = np.ones((2, segments), bool) if mask is None else np.asarray(mask, bool)
        if self.mask.shape != (2, segments):
            raise ValueError("Mask must be 2 x segments")

    def decode(self, x, direction=None):
        x = np.asarray(x)
        k = self.segments
        if x.shape != (6 + 3*k,):
            raise ValueError("Invalid window-field vector")
        T = np.exp(x[0])
        s = T*x[1]
        breaks = s + (T-s)*x[5:6+k]
        eta = np.exp(x[6+k:]).reshape(2, k)*self.mask
        if direction is not None:
            eta[1-direction] = 0.
        return FieldEpisode(T, s, np.exp(x[2]), np.exp(x[3]), np.exp(x[4]),
                            breaks, eta[0], eta[1])


def local_field_vector(x, segments, side, jacobian=False):
    x = np.asarray(x, float)
    k = segments
    s = x[1+side]
    times = x[6:7+k]
    indices = np.r_[np.arange(7+k, 7+2*k), np.arange(7+2*k, 7+3*k)]
    if side:
        indices = indices.reshape(2, k)[::-1].ravel()
    v = np.r_[x[0], s, x[3], x[4+side], x[5-side],
              (times-s)/(1-s), x[indices]]
    if not jacobian:
        return v
    J = np.zeros((len(v), len(x)))
    J[0, 0] = J[1, 1+side] = J[2, 3] = 1.
    J[3, 4+side] = J[4, 5-side] = 1.
    for j, t in enumerate(times):
        J[5+j, 6+j] = 1/(1-s)
        J[5+j, 1+side] = (t-1)/(1-s)**2
    J[np.arange(6+k, 6+3*k), indices] = 1.
    return v, J


class SharedFieldLikelihood:
    def __init__(self, counts_a, counts_b, segments=3, order=12, root_order=6, mask=None):
        if len(counts_a) != len(counts_b) or len(counts_a) % 2:
            raise ValueError("Paired reciprocal views required")
        self.segments = int(segments)
        self.regions = len(counts_a)//2
        self.mask = np.ones((2, segments), bool) if mask is None else np.asarray(mask, bool)
        self.local = [WindowFieldLikelihood(c, segments, order, root_order,
                      self.mask if side == 0 else self.mask[::-1])
                      for side, c in enumerate((counts_a, counts_b))]
        self.calls = 0

    def evaluate(self, x, individual=False):
        rows = [l.evaluate(local_field_vector(x, self.segments, side), individual=True)
                .reshape(2, self.regions).mean(0)
                for side, l in enumerate(self.local)]
        scores = np.mean(rows, axis=0)
        self.calls += 1
        return scores if individual else float(scores.mean())

    def value_gradient(self, x):
        values, gradient = [], np.zeros(len(x))
        for side, l in enumerate(self.local):
            v, J = local_field_vector(x, self.segments, side, True)
            value, g = l.value_gradient(v)
            values.append(value)
            gradient += g@J/2
        self.calls += 1
        return float(np.mean(values)), gradient


def initial(segments=3, level=.15):
    return np.r_[np.log(.7), .12, .2, np.log(.012), 0., 0.,
                 np.linspace(.25, .94, segments+1),
                 np.full(2*segments, np.log(level))]


def bounds(segments):
    return [BOUNDS_BASE[0], (.02, .85), (.02, .85), *BOUNDS_BASE[2:],
            *[(.025, .998)]*(segments+1),
            *[(np.log(1e-5), np.log(5.))]*(2*segments)]


def constraints(segments):
    size = 7+3*segments
    C = np.zeros((segments+2, size))
    C[0, 6] = C[1, 6] = 1.
    C[0, 1] = C[1, 2] = -1.
    for j in range(segments):
        C[2+j, 7+j] = 1.
        C[2+j, 6+j] = -1.
    return C, np.r_[.004, .004, np.full(segments, .01)]


def penalty(x, segments, mask, sparse=0., fused=0.):
    """Integrated L1 intensity + smooth TV of normalized migration rates."""
    x = np.asarray(x)
    k = segments
    start = 7+k
    eta = np.exp(x[start:]).reshape(2, k)*mask
    width = np.diff(x[6:7+k])
    rates = eta/width
    delta = np.diff(rates, axis=1)
    norm = np.sqrt(delta*delta+1e-8)
    value = sparse*eta.sum()+fused*np.sum(norm-1e-4)
    gr = np.zeros_like(eta)
    gr[:, :-1] -= fused*delta/norm
    gr[:, 1:] += fused*delta/norm
    gradient = np.zeros_like(x)
    gradient[start:] = ((sparse+gr/width)*eta).ravel()
    gw = -np.sum(gr*eta, axis=0)/width**2
    gradient[6:6+k] -= gw
    gradient[7:7+k] += gw
    return float(value), gradient


def describe(x, segments, mask):
    x = np.asarray(x)
    eta = np.exp(x[7+segments:]).reshape(2, segments)*mask
    T = np.exp(x[0])
    return dict(root=float(T), split_a=float(T*x[1]), split_b=float(T*x[2]),
                mu=float(np.exp(x[3])), rate_a=float(np.exp(x[4])), rate_b=float(np.exp(x[5])),
                breaks=(T*x[6:7+segments]).tolist(), eta_ab=eta[0].tolist(),
                eta_ba=eta[1].tolist(), direction_convention="backward-time lineage movement",
                forward_contribution="eta_ab: B contributes to A; eta_ba: A contributes to B",
                exact_zero=int(np.count_nonzero(~mask)),
                active_ab=int(np.sum(eta[0] > .05)), active_ba=int(np.sum(eta[1] > .05)))


def fit_shared_field(likelihood, sparse=0., fused=0., maxiter=90, starts=None,
                     fixed=None):
    """Train with fixed-coordinate support for grid/clock/active-set ablations."""
    began = time.perf_counter()
    k = likelihood.segments
    starts = [initial(k, level) for level in (.08, .5)] if starts is None else starts
    fixed = {} if fixed is None else dict(fixed)
    for j, on in enumerate(likelihood.mask.ravel()):
        if not on:
            fixed[7+k+j] = np.log(1e-5)
    free = np.array([j for j in range(7+3*k) if j not in fixed], int)
    C, b = constraints(k)
    trials = []
    for source in starts:
        template = np.asarray(source, float).copy()
        for j, value in fixed.items():
            template[j] = value
        def expand(z):
            v = template.copy()
            v[free] = z
            return v
        def objective(z):
            x = expand(z)
            v, g = likelihood.value_gradient(x)
            p, pg = penalty(x, k, likelihood.mask, sparse, fused)
            return p-v, (pg-g)[free]
        if not len(free):
            value = likelihood.evaluate(template)
            p, _ = penalty(template, k, likelihood.mask, sparse, fused)
            trials.append(dict(parameters=template.tolist(), loss=p-value,
                               success=True, message="All coordinates fixed",
                               iterations=0, evaluations=1,
                               feasible=bool(np.all(C@template >= b-1e-7))))
            continue
        bound = np.asarray(bounds(k))[free]
        constant = C@template-C[:, free]@template[free]
        con = LinearConstraint(C[:, free], b-constant, np.inf)
        result = minimize(objective, template[free], jac=True, method="SLSQP",
                          bounds=bound, constraints=[con],
                          options=dict(maxiter=maxiter, ftol=1e-8))
        x = expand(result.x)
        trials.append(dict(parameters=x.tolist(), loss=float(result.fun),
                           success=bool(result.success), message=str(result.message),
                           iterations=int(result.nit), evaluations=int(result.nfev),
                           feasible=bool(np.all(C@x >= b-1e-7))))
    feasible = [r for r in trials if r["feasible"] and np.isfinite(r["loss"])]
    if not feasible:
        raise RuntimeError("No feasible field fit")
    best = min(feasible, key=lambda r:r["loss"])
    return dict(**best, segments=k, mask=likelihood.mask.tolist(),
                sparse=float(sparse), fused=float(fused), fixed={str(j):v for j,v in fixed.items()},
                train_loglik=likelihood.evaluate(best["parameters"]),
                model=describe(best["parameters"], k, likelihood.mask), trials=trials,
                seconds=time.perf_counter()-began, calls=likelihood.calls)
