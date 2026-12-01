"""Batched, complete-locus MSC likelihood with rate heterogeneity and contact.

Genealogies are integrated once per candidate population history and reused
across independently inherited loci. Sites inside a locus stay on one gene
tree, including when linked marker partitions have different mutation rates.
The rate random effect is integrated outside the complete-locus emissions.
"""
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar, brentq
from scipy.special import roots_hermitenorm,comb
from .shared_event_polynomial import bernstein
from .global_event_smc import active_branches
from .shared_event_history import genealogies, pruning, compress_dna
from .coherent_history import canonical, leaves, nodes, replace
from .multiscale_contact import population_chart


def terminal_parent(chart, recipient, donor, time):
    """Exact moved-parent tree for a pulse affecting one terminal lineage.

    There is one observation per terminal population. The pulse precedes the
    first population merge at both endpoints. Conditional on moving, every
    source genealogy has the same distribution under this parental tree.
    """
    n = len(chart.ages) + 1
    if not (0 <= recipient < n and 0 <= donor < n) or recipient == donor:
        raise ValueError('Two distinct terminal endpoints required')
    ages = {int(p): float(t) for p, t in zip(chart.parents, chart.ages)}
    parents = {int(ch): int(p) for p, pair in zip(chart.parents, chart.children) for ch in pair}
    if not np.isfinite(time) or not 0 < time < min(ages[parents[recipient]], ages[parents[donor]]):
        raise ValueError('Pulse must precede the first merge of both terminals')
    old_age = {chart.masks[p]: age for p, age in ages.items()}

    def prune(tree):
        if tree == recipient:
            return None
        if isinstance(tree, int):
            return tree
        a, b = map(prune, tree)
        return b if a is None else a if b is None else canonical((a, b))

    tree = replace(prune(chart.tree), donor, canonical((recipient, donor)))
    # Removing the recipient may suppress one old split. Each remaining split
    # inherits the age of its original MRCA, even if its leaf mask changed.
    original = []
    for p, age in ages.items():
        original.append((chart.masks[p], age))
    times = []
    for t in nodes(tree):
        if isinstance(t, int):
            continue
        mask = sum(1 << i for i in leaves(t))
        if mask == (1 << recipient) | (1 << donor):
            times.append(float(time))
            continue
        mask_without_recipient = mask & ~(1 << recipient)
        # Recipient now follows donor; remove its former membership before
        # looking up the earliest old ancestral population of this clade.
        matching = [a for m, a in original if m & mask_without_recipient == mask_without_recipient]
        times.append(min(matching))
    return population_chart(canonical(tree), times)


def population_parent(chart, recipient_mask, donor_mask, time):
    """All-moved parental tree for a pulse on contemporaneous population clades."""
    lookup = {int(m): i for i, m in enumerate(chart.masks)}
    if recipient_mask not in lookup or donor_mask not in lookup:
        raise ValueError('Endpoints must be population clades')
    r, d = lookup[recipient_mask], lookup[donor_mask]
    active = active_branches(chart, time)
    if r == d or r not in active or d not in active or time <= 0 or np.any(np.isclose(chart.ages, time, atol=1e-12, rtol=0)):
        raise ValueError('Distinct contemporaneous branches and an interior time required')
    def mask(t):
        return sum(1 << i for i in leaves(t))
    recipient = next(t for t in nodes(chart.tree) if mask(t) == recipient_mask)
    donor = next(t for t in nodes(chart.tree) if mask(t) == donor_mask)
    def prune(t):
        if t == recipient:
            return None
        if isinstance(t, int):
            return t
        a, b = map(prune, t)
        return b if a is None else a if b is None else canonical((a, b))
    tree = replace(prune(chart.tree), donor, canonical((recipient, donor)))
    old = {int(chart.masks[p]): float(t) for p, t in zip(chart.parents, chart.ages)}
    times = []
    for t in nodes(tree):
        if isinstance(t, int):
            continue
        m = mask(t)
        if m == recipient_mask | donor_mask:
            times.append(float(time))
        elif m & recipient_mask == m:
            times.append(old[m])
        else:
            remaining = m & ~recipient_mask
            times.append(min(age for original, age in old.items() if original & remaining == remaining))
    return population_chart(tree, times)


def profile_mixture(first, second):
    """Concave, exact shared-gamma optimization from two source log densities."""
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.ndim != 1 or first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Matching finite source scores required')
    shift = np.maximum(first, second)
    a, b = np.exp(first-shift), np.exp(second-shift)
    delta = b-a

    def derivative(g):
        return float(np.sum(delta/np.maximum(a+g*delta, 1e-300)))

    if derivative(0.) <= 0:
        gamma = 0.
    elif derivative(1.) >= 0:
        gamma = 1.
    else:
        gamma = float(brentq(derivative, 0., 1., xtol=1e-10))
    return gamma, shift + np.log(np.maximum(a+gamma*delta, 1e-300))


@dataclass(frozen=True)
class TerminalPulse:
    recipient: int
    donor: int
    time: float
    gamma: float = .5


@dataclass(frozen=True)
class PopulationPulse:
    recipient_mask: int
    donor_mask: int
    time: float
    gamma: float = .5


def profile_polynomial(log_coefficients):
    """Globally screen a positive routing polynomial, then refine its modes."""
    coefficients=np.asarray(log_coefficients,float)
    degree=coefficients.shape[1]-1
    def values(g):
        with np.errstate(divide='ignore'):
            basis=np.log(bernstein(degree,[g])[0])
        return logsumexp(coefficients+basis[None,:],axis=1)
    grid=np.linspace(0.,1.,17)
    scores=np.array([values(g).sum()for g in grid]);best=int(scores.argmax())
    candidates=[(float(grid[best]),values(grid[best]))]
    for j in range(1,len(grid)-1):
        if scores[j]>=scores[j-1]and scores[j]>=scores[j+1]:
            fit=minimize_scalar(lambda g:-values(g).sum(),method='bounded',bounds=(grid[j-1],grid[j+1]),options=dict(xatol=1e-8))
            candidates.append((float(fit.x),values(fit.x)))
    return max(candidates,key=lambda item:item[1].sum())


class BatchedLinkedLikelihood:
    """Positive QMC integration, batch reuse and one rate effect per source.

    ``partitions`` is marker -> source x material x aligned position. Missing
    marker observations use state 4. All markers of a source share one G.
    Independent sources must have the same coalescent scale and mutation-rate
    class in one batch; different classes can be evaluated in separate batches.
    """
    def __init__(self, partitions, *, relative_rates=None, scale=1., power=10,
                 seed=41003, rate_order=7, integration='qmc',frequencies=None,cache_scores=True,anchor_endpoints=False):
        self.partitions = tuple(np.asarray(a, np.uint8) for a in partitions)
        if not self.partitions or any(a.ndim != 3 for a in self.partitions):
            raise ValueError('Marker x (source, material, position) arrays required')
        shape = self.partitions[0].shape[:2]
        if shape[0] < 1 or shape[1] < 2 or any(a.shape[:2] != shape or not np.isin(a, [0,1,2,3,4]).all() for a in self.partitions):
            raise ValueError('Matching sources and materials, encoded as ACGT=0..3 or missing=4 required')
        rr = np.ones(len(self.partitions)) if relative_rates is None else np.asarray(relative_rates, float)
        if rr.shape != (len(self.partitions),) or not np.isfinite(rr).all() or np.any(rr <= 0):
            raise ValueError('Positive finite relative marker rates required')
        if not 1 <= power <= 20 or not np.isfinite(scale) or scale <= 0 or rate_order < 1:
            raise ValueError('Valid QMC power, scale and rate quadrature order required')
        self.relative_rates = rr
        if integration not in ('qmc', 'enumerated'):
            raise ValueError('Unknown genealogy integration method')
        self.integration = integration
        self.anchor_endpoints=bool(anchor_endpoints)
        self.integration_audit = {}
        self.scale, self.power, self.seed, self.rate_order = float(scale), int(power), int(seed), int(rate_order)
        self.regions, self.materials = shape
        if frequencies is None:
            self.frequencies=None
            self.compressed=tuple(compress_dna(a) for a in self.partitions)
        else:
            from .linked_emission import compress_composition
            pi=np.asarray(frequencies,float)
            if pi.shape==(4,):pi=np.tile(pi,(len(self.partitions),1))
            if pi.shape!=(len(self.partitions),4) or not np.isfinite(pi).all() or np.any(pi<=0) or not np.allclose(pi.sum(1),1.):
                raise ValueError('One positive normalized ACGT frequency vector per marker required')
            self.frequencies=pi
            self.compressed=tuple(compress_composition(a,p) for a,p in zip(self.partitions,pi))
        self.cache = OrderedDict()
        self.cache_scores=bool(cache_scores)
        self.score_cache=OrderedDict()
        self.polynomial_cache=OrderedDict()
        self.cache_hits=0
        self.calls = 0

    def _tree_support(self, chart):
        if len(chart.ages)+1 != self.materials:
            raise ValueError('One sampled lineage per terminal population required')
        ages = {int(p): float(t) for p,t in zip(chart.parents,chart.ages)}
        key = str(chart.tree), tuple(ages[p] for p in sorted(ages))
        if key not in self.cache:
            if self.integration == 'enumerated':
                from .enumerated_coalescent import enumerated_genealogies
                cc, tt, _, weights, audit = enumerated_genealogies(chart, power=self.power, seed=self.seed, scale=self.scale)
                self.integration_audit[key] = audit
            else:
                cc, tt = genealogies(chart, power=self.power, seed=self.seed, scale=self.scale)[:2]
                weights = np.full(len(cc), 1./len(cc))
            self.cache[key] = cc, tt, weights
            if len(self.cache) > 64:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def _genealogies(self, chart):
        return self._tree_support(chart)[:2]

    def _pruning(self,cc,tt,patterns,mu,marker):
        if self.frequencies is None:return pruning(cc,tt,patterns,mu)
        from .linked_emission import pruning_f81
        return pruning_f81(cc,tt,patterns,mu,self.frequencies[marker])

    def tree_scores(self, chart, mu, sigma=0.):
        if not np.isfinite(mu) or mu <= 0 or not np.isfinite(sigma) or sigma < 0:
            raise ValueError('Positive mutation rate and nonnegative log-rate deviation required')
        ages={int(p):float(t) for p,t in zip(chart.parents,chart.ages)}
        score_key=(str(chart.tree),tuple(ages[p] for p in sorted(ages)),float(mu),float(sigma))
        if self.cache_scores and score_key in self.score_cache:
            self.cache_hits+=1
            self.score_cache.move_to_end(score_key)
            return self.score_cache[score_key].copy()
        cc, tt, genealogy_weights = self._tree_support(chart)
        if sigma == 0:
            multipliers, weights = np.ones(1), np.ones(1)
        else:
            xx, weights = roots_hermitenorm(self.rate_order)
            multipliers = np.exp(sigma*xx - sigma*sigma/2)
            weights = weights/np.sqrt(2*np.pi)
        scores = []
        for multiplier in multipliers:
            emitted = np.zeros((self.regions,len(cc)))
            for marker,(rate,(patterns,counts)) in enumerate(zip(self.relative_rates,self.compressed)):
                lp = np.log(self._pruning(cc,tt,patterns,float(mu*rate*multiplier),marker))
                emitted += counts @ lp.T
            scores.append(logsumexp(emitted+np.log(genealogy_weights)[None,:],axis=1))
        self.calls += 1
        result=logsumexp(np.asarray(scores)+np.log(weights)[:,None],axis=0)
        if self.cache_scores:
            self.score_cache[score_key]=result.copy()
            if len(self.score_cache)>256:self.score_cache.popitem(last=False)
        return result

    def scores(self, chart, mu, sigma=0., pulse=None):
        if isinstance(pulse,PopulationPulse):
            coefficients,_=self.source_polynomial(chart,mu,sigma,pulse)
            with np.errstate(divide='ignore'):
                basis=np.log(bernstein(coefficients.shape[1]-1,[pulse.gamma])[0])
            return logsumexp(coefficients+basis[None,:],axis=1)
        first = self.tree_scores(chart,mu,sigma)
        if pulse is None or pulse.gamma == 0:
            return first
        if not 0 <= pulse.gamma <= 1:
            raise ValueError('Pulse probability outside [0,1]')
        other = terminal_parent(chart,pulse.recipient,pulse.donor,pulse.time)
        second = self.tree_scores(other,mu,sigma)
        if pulse.gamma == 1:
            return second
        return np.logaddexp(np.log1p(-pulse.gamma)+first,np.log(pulse.gamma)+second)

    def source_polynomial(self,chart,mu,sigma,pulse):
        """Route-stratified, normalized positive Bernstein source densities.

        Surviving ancestral lineages route independently. Degree elevation
        maps every sampled route count to a common positive basis. Normalize
        each basis density, retaining exact DNA normalization at finite QMC
        size. Report raw basis masses to audit integration approximation.
        """
        lookup={int(mask):i for i,mask in enumerate(chart.masks)}
        if pulse.recipient_mask not in lookup or pulse.donor_mask not in lookup:
            raise ValueError('Contact endpoints must be population branches')
        r,d=lookup[pulse.recipient_mask],lookup[pulse.donor_mask]
        active=active_branches(chart,pulse.time)
        if r==d or r not in active or d not in active or pulse.time<=0 or np.any(np.isclose(chart.ages,pulse.time,atol=1e-12,rtol=0)):
            raise ValueError('Contemporaneous branches and an interior contact time required')
        ages={int(p):float(t)for p,t in zip(chart.parents,chart.ages)}
        key=(str(chart.tree),tuple(ages[p]for p in sorted(ages)),pulse.recipient_mask,pulse.donor_mask,float(pulse.time))
        coefficient_key=key+(float(mu),float(sigma))
        if self.cache_scores and coefficient_key in self.polynomial_cache:
            self.cache_hits+=1
            self.polynomial_cache.move_to_end(coefficient_key)
            coefficients,audit=self.polynomial_cache[coefficient_key]
            return coefficients.copy(),audit
        if key not in self.cache:
            if self.integration == 'enumerated':
                from .enumerated_coalescent import enumerated_genealogies
                self.cache[key]=enumerated_genealogies(chart,power=self.power,seed=self.seed,scale=self.scale,pulse=(r,d,pulse.time))
            else:
                cc,tt,routed=genealogies(chart,power=self.power,seed=self.seed,scale=self.scale,pulse=(r,d,pulse.time))
                self.cache[key]=(cc,tt,routed,np.full(len(cc),1./len(cc)),{})
            if len(self.cache)>64:self.cache.popitem(last=False)
        cc,tt,routed,genealogy_weights,integration_audit=self.cache[key]
        if sigma==0:multipliers,weights=np.ones(1),np.ones(1)
        else:
            x,weights=roots_hermitenorm(self.rate_order);weights=weights/np.sqrt(2*np.pi)
            multipliers=np.exp(sigma*x-sigma*sigma/2)
        log_emission=None
        for mult,rate_weight in zip(multipliers,weights):
            item=np.zeros((self.regions,len(cc)))
            for marker,(rate,(patterns,counts))in enumerate(zip(self.relative_rates,self.compressed)):
                item+=counts@np.log(self._pruning(cc,tt,patterns,float(mu*mult*rate),marker)).T
            item+=np.log(rate_weight)
            log_emission=item if log_emission is None else np.logaddexp(log_emission,item)
        degree=int(pulse.recipient_mask).bit_count();coefficients=[];masses=[]
        moved,stayed=routed.T;k=moved+stayed
        for j in range(degree+1):
            weight=np.exp2(k.astype(float))*comb(degree-k,j-moved)/comb(degree,j)
            weight*=genealogy_weights
            mass=float(weight.sum());masses.append(mass)
            if mass<=0:raise ArithmeticError('Insufficient routing support; increase QMC power')
            with np.errstate(divide='ignore'):logweight=np.log(weight)
            coefficients.append(logsumexp(log_emission+logweight[None,:],axis=1)-np.log(weight.sum()))
        self.calls+=1
        coefficients=np.array(coefficients).T
        if self.anchor_endpoints:
            coefficients[:,0]=self.tree_scores(chart,mu,sigma)
            moved_parent=population_parent(chart,pulse.recipient_mask,pulse.donor_mask,pulse.time)
            coefficients[:,-1]=self.tree_scores(moved_parent,mu,sigma)
        audit=dict(raw_basis_mass=masses,maximum_mass_error=float(np.max(np.abs(np.array(masses)-1.))),integration=integration_audit,
                   endpoints_anchored=self.anchor_endpoints)
        if self.cache_scores:
            self.polynomial_cache[coefficient_key]=(coefficients.copy(),audit)
            if len(self.polynomial_cache)>128:self.polynomial_cache.popitem(last=False)
        return coefficients,audit

    def profile(self,chart,mu,sigma,pulse=None):
        if pulse is None:
            values=self.tree_scores(chart,mu,sigma);return 0.,values
        if isinstance(pulse,PopulationPulse):
            coefficients,_=self.source_polynomial(chart,mu,sigma,pulse)
            return profile_polynomial(coefficients)
        a=self.tree_scores(chart,mu,sigma)
        b=self.tree_scores(terminal_parent(chart,pulse.recipient,pulse.donor,pulse.time),mu,sigma)
        return profile_mixture(a,b)


def fit_clock(engine, chart, initial_mu, *, pulse=None, initial_sigma=0., max_sweeps=2,
              mu_bounds=(.00005,.15), sigma_bounds=(0.,1.4)):
    """Profile the shared mean clock and locus-rate dispersion under joint DNA."""
    mu, sigma = float(initial_mu),float(initial_sigma)
    best = None
    trace = []

    def evaluate(rate, deviation):
        nonlocal best
        gamma,scores=engine.profile(chart,rate,deviation,pulse)
        result = dict(mu=float(rate),sigma=float(deviation),gamma=gamma,
                      source_scores=scores,score=float(scores.sum()))
        if best is None or result['score'] > best['score']:
            best = result
        return -result['score']

    evaluate(mu,sigma)
    for sweep in range(max_sweeps):
        minimize_scalar(lambda x:evaluate(np.exp(x),sigma),method='bounded',
                        bounds=tuple(np.log(mu_bounds)),options=dict(xatol=.015,maxiter=18))
        mu=best['mu']
        minimize_scalar(lambda x:evaluate(mu,np.sqrt(max(x,0.))),method='bounded',
                        bounds=(sigma_bounds[0]**2,sigma_bounds[1]**2),options=dict(xatol=.015,maxiter=14))
        evaluate(mu,0.)
        mu,sigma=best['mu'],best['sigma']
        trace.append(dict(sweep=sweep,mu=mu,sigma=sigma,score=best['score']))
    return dict(best,trace=trace)
