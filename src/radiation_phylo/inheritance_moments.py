"""Likelihood profiling over exchangeable locus-specific inheritance laws.

Conditional on a locus probability Q, extant lineages at one contact route
independently. We estimate the observable Bernstein moments E[B_d(Q)] rather
than impose a beta law on Q. A degree-d observation identifies at most d
moments, regardless of the number of genomic regions. A finite support is a
quadrature representation of those moments, not inferred genomic categories.

The conditional problem is concave on the convex hull of the Bernstein
curve. Polynomial separation gives an explicit global objective gap. This is
a standard mixture-likelihood optimization principle applied to route-stratified
whole-locus coalescent emissions; it does not assert novelty of NPMLE itself.
"""
from math import comb
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import minimize, brentq
from .shared_event_polynomial import bernstein
from .linked_sequence_batch import profile_mixture, profile_polynomial
from .correlated_introgression import routing_weights, clock_weights_gradient


def bernstein_support(gradient):
    """Maximum of a Bernstein polynomial on [0,1], including every real mode."""
    g = np.asarray(gradient, float)
    degree = len(g)-1
    if g.ndim!=1 or not np.isfinite(g).all()or not 0<=degree<=6:
        raise ValueError('Polynomial separation supports finite degrees 0..6')
    polynomial = Polynomial([0.])
    for j, value in enumerate(g):
        polynomial += value*comb(degree, j)*Polynomial([0., 1.])**j*Polynomial([1., -1.])**(degree-j)
    candidates = [0., 1.]
    if degree > 1:
        candidates += [float(r.real) for r in polynomial.deriv().roots()
                       if abs(r.imag) < 1e-8 and 0. < r.real < 1.]
    # Evaluate in the original positive basis to avoid power-basis cancellation.
    values = bernstein(degree, candidates)@g if degree else np.full(2, g[0])
    k = int(np.argmax(values))
    return candidates[k], float(values[k])


def _normalized(log_coefficients):
    c = np.asarray(log_coefficients, float)
    if c.ndim != 2 or not len(c) or not np.isfinite(c).all():
        raise ValueError('Finite independent-source x positive-routing-basis log densities required')
    shift = c.max(1)
    return np.exp(c-shift[:, None]), shift


def valid_moments(weights, tolerance=1e-9):
    """Truncated Hausdorff moment test for a probability law on [0,1]."""
    w = np.asarray(weights, float); degree = len(w)-1
    if w.ndim != 1 or degree < 0 or not np.isfinite(w).all()or np.any(w < -tolerance) or not np.isclose(w.sum(), 1., atol=tolerance,rtol=0.):
        return False
    moment = [sum(w[j]*comb(j, k)/comb(degree, k) for j in range(k, degree+1))
              for k in range(degree+1)]
    if degree == 0: return True
    order = degree//2
    if degree % 2:
        matrices = [np.array([[moment[i+j+1] for j in range(order+1)] for i in range(order+1)]),
                    np.array([[moment[i+j]-moment[i+j+1] for j in range(order+1)] for i in range(order+1)])]
    else:
        matrices = [np.array([[moment[i+j] for j in range(order+1)] for i in range(order+1)]),
                    np.array([[moment[i+j+1]-moment[i+j+2] for j in range(order)] for i in range(order)])]
    return all(np.linalg.eigvalsh(m).min() >= -tolerance for m in matrices)


def profile_exchangeable(log_coefficients, *, tolerance=1e-7, maxiter=100,
                         initial_weights=None):
    """Profile all mixing laws with a certified conditional likelihood gap.

    ``objective_gap`` bounds the remaining *total* log-likelihood improvement
    for this fixed set of emissions. Numerical coalescent/clock integration
    errors are separate. No scientific claim is attached to support locations.
    """
    c, shift = _normalized(log_coefficients)
    degree = c.shape[1]-1
    n = len(c)
    if initial_weights is not None and not valid_moments(initial_weights):
        raise ValueError('Incumbent must be moments of a probability distribution on [0,1]')
    if degree == 0:
        return dict(weights=np.ones(1), source_scores=shift+np.log(c[:, 0]),
                    objective_gap=0., iterations=0, mean=0., correlation=0., identifiable_moments=0)
    if degree == 1:
        gamma, values = profile_mixture(np.log(c[:, 0])+shift, np.log(c[:, 1])+shift)
        return dict(weights=np.array([1.-gamma, gamma]), source_scores=values,
                    objective_gap=0., iterations=0, mean=gamma, correlation=0., identifiable_moments=1)
    if degree == 2:
        return _profile_quadratic(c, shift, tolerance, maxiter, initial_weights)

    gamma, _ = profile_polynomial(log_coefficients)
    support = list(np.unique([0., .25, .5, .75, 1., gamma]))
    mass = np.zeros(len(support)); mass[support.index(gamma)] = 1.
    current_weights = bernstein(degree, support).T@mass
    if initial_weights is not None:
        initial_weights = np.asarray(initial_weights, float)
        # A supplied feasible moment vector can be an extra corrective vertex.
        if initial_weights.shape != (degree+1,) or np.any(initial_weights < 0) or not np.isclose(initial_weights.sum(), 1.,rtol=0.,atol=1e-9):
            raise ValueError('Normalized nonnegative incumbent moments required')
        vertices = np.column_stack([bernstein(degree, support).T, initial_weights])
        mass = np.r_[np.zeros(len(support)), 1.]
    else:
        vertices = bernstein(degree, support).T
    gap = np.inf
    for iteration in range(maxiter):
        emitted = c@vertices
        def loss(x):
            density = np.maximum(emitted@x, 1e-300)
            return -np.log(density).sum()/n, -(emitted/density[:, None]).mean(0)
        fit = minimize(loss, mass, jac=True, method='SLSQP', bounds=[(0., 1.)]*len(mass),
                       constraints=dict(type='eq', fun=lambda x: x.sum()-1., jac=lambda x: np.ones_like(x)),
                       options=dict(maxiter=200, ftol=1e-13))
        candidate = np.maximum(fit.x, 0.); candidate /= candidate.sum()
        if loss(candidate)[0] <= loss(mass)[0]: mass = candidate
        current_weights = vertices@mass
        density = np.maximum(c@current_weights, 1e-300)
        gradient = (c/density[:, None]).sum(0)
        q, maximum = bernstein_support(gradient)
        gap = max(0., maximum-float(gradient@current_weights))
        if gap <= tolerance: break
        new_vertex = bernstein(degree, [q])[0]
        # Exact one-dimensional concave correction also handles SLSQP stalls.
        other = c@new_vertex; delta = other-density
        def derivative(step): return float(np.sum(delta/np.maximum(density+step*delta, 1e-300)))
        step = 1. if derivative(1.) >= 0 else float(brentq(derivative, 0., 1., xtol=1e-12))
        mass *= 1.-step
        vertices = np.column_stack([vertices, new_vertex]); mass = np.r_[mass, step]
        keep = mass > 1e-11
        # Retain a zero-weight endpoint if a correction took the full step.
        vertices = vertices[:, keep]; mass = mass[keep]; mass /= mass.sum()
    current_weights = vertices@mass
    density = np.maximum(c@current_weights, 1e-300)
    gradient = (c/density[:, None]).sum(0)
    gap = max(0., bernstein_support(gradient)[1]-float(gradient@current_weights))
    gamma = float(np.arange(degree+1)@current_weights/degree)
    second = float((np.arange(degree+1)*(np.arange(degree+1)-1))@current_weights/(degree*(degree-1)))
    rho = float(np.clip((second-gamma*gamma)/max(gamma*(1-gamma), 1e-16), 0., 1.))
    return dict(weights=current_weights, source_scores=shift+np.log(density), objective_gap=gap,
                iterations=iteration+1, mean=gamma, correlation=rho, identifiable_moments=degree)


def _profile_quadratic(c, shift, tolerance, maxiter, initial_weights):
    """Two moments: gamma^2 <= E[Q^2] <= gamma is a convex region."""
    n = len(c)
    first = 2.*(c[:, 1]-c[:, 0])
    second = c[:, 0]-2.*c[:, 1]+c[:, 2]
    def to_weights(x):
        gamma, moment = x
        return np.array([1.-2.*gamma+moment, 2.*(gamma-moment), moment])
    def feasible(x):
        gamma = float(np.clip(x[0], 0., 1.))
        return np.array([gamma, np.clip(x[1], gamma*gamma, gamma)])
    def loss(x):
        density = np.maximum(c@to_weights(x), 1e-300)
        gradient = np.array([(first/density).mean(), (second/density).mean()])
        return -np.log(density).mean(), -gradient
    x = np.array([.5, .375])
    if initial_weights is not None:
        w = np.asarray(initial_weights, float)
        x = feasible([w[2]+w[1]/2., w[2]])
    constraints = [dict(type='ineq', fun=lambda y: y[1]-y[0]*y[0],
                        jac=lambda y: np.array([-2.*y[0], 1.])),
                   dict(type='ineq', fun=lambda y: y[0]-y[1],
                        jac=lambda y: np.array([1., -1.]))]
    fit = minimize(loss, x, jac=True, method='SLSQP', bounds=[(0., 1.)]*2,
                   constraints=constraints, options=dict(maxiter=maxiter, ftol=1e-14))
    candidate = feasible(fit.x)
    if loss(candidate)[0] <= loss(x)[0]: x = candidate
    gap = np.inf
    for iteration in range(maxiter):
        weights = to_weights(x); density = np.maximum(c@weights, 1e-300)
        gradient = (c/density[:, None]).sum(0)
        q, support = bernstein_support(gradient)
        gap = max(0., support-float(gradient@weights))
        if gap <= tolerance: break
        target = np.array([q, q*q]); other = c@to_weights(target); delta = other-density
        def derivative(step): return float(np.sum(delta/np.maximum(density+step*delta, 1e-300)))
        step = 1. if derivative(1.) >= 0 else float(brentq(derivative, 0., 1., xtol=1e-12))
        x = feasible(x+step*(target-x))
        # Reoptimizing two moment coordinates avoids slow boundary zigzags.
        fit = minimize(loss, x, jac=True, method='SLSQP', bounds=[(0., 1.)]*2,
                       constraints=constraints, options=dict(maxiter=40, ftol=1e-14))
        candidate = feasible(fit.x)
        if loss(candidate)[0] <= loss(x)[0]: x = candidate
    weights = to_weights(x); gamma = float(x[0])
    density = np.maximum(c@weights, 1e-300); gradient = (c/density[:, None]).sum(0)
    gap = max(0., bernstein_support(gradient)[1]-float(gradient@weights))
    rho = float(np.clip((x[1]-gamma*gamma)/max(gamma*(1.-gamma), 1e-16), 0., 1.))
    return dict(weights=weights, source_scores=shift+np.log(np.maximum(c@weights, 1e-300)),
                objective_gap=gap, iterations=iteration+1, mean=gamma, correlation=rho,
                identifiable_moments=2)


def profile_beta(log_coefficients):
    """Estimate a beta/Dirichlet inheritance law; keep its homogeneous boundary."""
    c, shift = _normalized(log_coefficients); degree = c.shape[1]-1
    if degree == 0: return dict(weights=np.ones(1), source_scores=shift, gamma=0., rho=0.)
    gamma, values = profile_polynomial(log_coefficients)
    best = dict(weights=routing_weights(degree, gamma), source_scores=values, gamma=gamma, rho=0.)
    def loss(x):
        nonlocal best
        weights = routing_weights(degree, float(x[0]), float(x[1]))
        values = shift+np.log(np.maximum(c@weights, 1e-300))
        if values.sum() > best['source_scores'].sum():
            best = dict(weights=weights, source_scores=values, gamma=float(x[0]), rho=float(x[1]))
        return -float((values-shift).mean())
    for g in sorted(set([.2, gamma, .8])):
        for rho in [.15, .7, 1.]:
            minimize(loss, [g, rho], method='L-BFGS-B', bounds=[(0., 1.), (0., 1.)],
                     options=dict(maxiter=90, ftol=1e-12, gtol=1e-7))
    return best


class ExchangeableClock:
    """Alternating profile likelihood for a shared clock and routing moments."""
    def __init__(self, log_coefficients, grid):
        c = np.asarray(log_coefficients, float); self.grid = np.asarray(grid, float)
        if c.ndim != 3 or c.shape[2] != len(self.grid) or not np.isfinite(c).all():
            raise ValueError('Finite source x routing basis x log-rate grid required')
        self.shift = c.max(axis=(1, 2)); self.c = np.exp(c-self.shift[:, None, None])
        self.degree = c.shape[1]-1

    def evaluate(self, logmu, sigma, weights):
        rate, dm, ds = clock_weights_gradient(self.grid, logmu, sigma)
        emission = self.c@rate; density = np.maximum(emission@weights, 1e-300)
        gradient = np.column_stack([(self.c@dm)@weights, (self.c@ds)@weights])/density[:, None]
        return self.shift+np.log(density), gradient

    def fit(self, model='free', *, initial_mu=.018, initial_sigma=.4, incumbent=None, sweeps=5):
        if model not in ('tree', 'homogeneous', 'beta', 'free'): raise ValueError(model)
        best = None; traces = []
        def route(x):
            rate = clock_weights_gradient(self.grid, *x)[0]
            logc = self.shift[:, None]+np.log(np.maximum(self.c@rate, 1e-300))
            if model == 'tree':
                w = np.zeros(self.degree+1); w[0] = 1.; result = dict(weights=w)
            elif model == 'homogeneous':
                g, _ = profile_polynomial(logc) if self.degree else (0., None)
                result = dict(weights=bernstein(self.degree, [g])[0] if self.degree else np.ones(1))
            elif model == 'beta': result = profile_beta(logc)
            else: result = profile_exchangeable(logc)
            values, _ = self.evaluate(*x, result['weights'])
            return dict(mu=float(np.exp(x[0])), sigma=float(x[1]), weights=result['weights'],
                        source_scores=values, score=float(values.sum()),
                        objective_gap=result.get('objective_gap'), model=model)
        starts = [(np.log(initial_mu), sd) for sd in sorted(set([0., initial_sigma, .8]))]
        if incumbent is not None:
            starts.insert(0, (np.log(incumbent['mu']), incumbent['sigma']))
        for start in starts:
            x = np.array(start, float); row = route(x)
            if best is None or row['score'] > best['score']: best = row
            trace = [row['score']]
            for _ in range(sweeps):
                old = row['score']; weights = row['weights']
                def loss(y):
                    values, gradient = self.evaluate(*y, weights)
                    return -values.mean(), -gradient.mean(0)
                fit = minimize(loss, x, jac=True, method='L-BFGS-B',
                               bounds=[(np.log(.00005), np.log(.15)), (0., 1.4)],
                               options=dict(maxiter=100, ftol=1e-13, gtol=1e-8))
                if loss(fit.x)[0] <= loss(x)[0]: x = fit.x
                row = route(x)
                if row['score'] > best['score']: best = row
                trace.append(row['score'])
                if row['score']-old < 1e-5: break
            traces.append(trace)
        return dict(best, traces=traces, degree=self.degree)


class ProfiledMomentClock(ExchangeableClock):
    """Two clock coordinates; convex inheritance moments are profiled inside.

    The envelope gradient differentiates only the clock at its optimized
    routing moments. This removes route/clock coordinate alternation and the
    gamma/rho valley while retaining the same degree-two probability model.
    The conditional routing gap is reported separately from the nonconvex
    outer clock optimization.
    """
    def fit(self, model='free', *, initial_mu=.018, initial_sigma=.4, incumbent=None, sweeps=None):
        if model not in ('tree','homogeneous','free'):raise ValueError(model)
        best=None;fits=[];last_weights=None
        def loss(x):
            nonlocal best,last_weights
            rate,dm,ds=clock_weights_gradient(self.grid,*x)
            emission=np.maximum(self.c@rate,1e-300)
            logc=self.shift[:,None]+np.log(emission)
            if model=='tree':
                weights=np.zeros(self.degree+1);weights[0]=1.;gap=0.
            elif model=='homogeneous':
                gamma,_=profile_polynomial(logc)
                weights=bernstein(self.degree,[gamma])[0];gap=None
            else:
                route=profile_exchangeable(logc,initial_weights=last_weights,tolerance=1e-6)
                weights=route['weights'];gap=route['objective_gap']
            last_weights=weights
            density=np.maximum(emission@weights,1e-300)
            scores=self.shift+np.log(density)
            gradient=np.column_stack([(self.c@dm)@weights,(self.c@ds)@weights])/density[:,None]
            score=float(scores.sum())
            if best is None or score>best['score']:
                best=dict(mu=float(np.exp(x[0])),sigma=float(x[1]),weights=weights,
                    source_scores=scores,score=score,objective_gap=gap,model=model)
            return -float(np.log(density).mean()),-gradient.mean(0)
        starts=[(np.log(initial_mu),sd)for sd in sorted(set([0.,initial_sigma,.8,1.2]))]
        if incumbent is not None:starts.insert(0,(np.log(incumbent['mu']),incumbent['sigma']))
        for start in starts:
            last_weights=None
            fit=minimize(loss,start,jac=True,method='L-BFGS-B',
                 bounds=[(np.log(.00005),np.log(.15)),(0.,1.4)],
                 options=dict(maxiter=100,ftol=1e-12,gtol=1e-7,maxls=25))
            fits.append(dict(score=-float(fit.fun),success=bool(fit.success),calls=int(fit.nfev)))
        return dict(best,starts=fits,degree=self.degree)
