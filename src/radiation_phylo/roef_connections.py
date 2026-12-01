"""Population-balanced, source-specific reference connections and local queries.

Each genetic source retains its own reference hypotheses.  Queries can select
diagnostic columns adaptively using only previously observed query bases.
The reference distribution is a categorical working model, not ancestry
fractions. Taxonomic names are never accepted by the fitting API.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax, xlogy


def validate_dna(x):
    a = np.asarray(x)
    if a.ndim != 2 or not np.isin(a, [0, 1, 2, 3, 4]).all():
        raise ValueError('DNA must be a matrix: ACGT=0..3, missing=4')
    return a.astype(np.uint8, copy=False)


@dataclass
class ConnectionModel:
    reference: np.ndarray
    populations: np.ndarray
    sites: np.ndarray
    pool: np.ndarray
    emissions: np.ndarray
    prior: np.ndarray
    error: float

    def query(self, dna, *, budget=32, adaptive=True, exclude_populations=None):
        """Source-local signatures, evidence and reference weights.

        The observation mask is known in advance, but an unselected query
        nucleotide is not read by the site-selection function. Exclusion
        removes every reference from the held-out population. Missing
        reference calls emit the population-weighted background distribution.
        """
        x = validate_dna(dna)
        if x.shape[1] != self.reference.shape[1]:
            raise ValueError('Keep training alignment coordinates')
        if budget is not None and (int(budget) != budget or budget < 0):
            raise ValueError('Budget must be a nonnegative integer or None')
        excluded = [None] * len(x) if exclude_populations is None else list(exclude_populations)
        if len(excluded) != len(x):
            raise ValueError('One exclusion population per query required')
        n, m = len(self.reference), len(self.sites)
        posterior = np.zeros((len(x), n));evidence = np.full((len(x), n), np.nan)
        overlap = np.zeros((len(x), n), int);panels=[];traces=[];resolved=[]
        entropy = -xlogy(self.emissions, self.emissions).sum(-1)
        logp = np.log(self.emissions)
        for qi, row in enumerate(x):
            available = row[self.sites] < 4
            permitted = np.ones(n, bool) if excluded[qi] is None else self.populations != str(excluded[qi])
            shared = ((self.reference[:, self.sites] < 4) & available[None]).sum(1)
            permitted &= shared >= 2
            prior = self.prior * permitted
            if prior.sum() == 0 or not m or budget == 0:
                panels.append([]);traces.append([]);resolved.append(False);continue
            prior /= prior.sum()
            logits = np.full(n, -np.inf);logits[permitted] = np.log(prior[permitted])
            weights = prior.copy();used = np.zeros(m, bool);selected=[];trace=[]
            scores = np.zeros(n);calls = np.zeros(n, int)
            count = int(available.sum()) if budget is None else min(int(budget), int(available.sum()))
            if budget is None:
                js = np.flatnonzero(available)
                bases = row[self.sites[js]]
                scores = (logp[:, js, bases] - np.log(self.pool[js, bases])[None]).sum(1)
                logits += scores
                posterior[qi] = softmax(logits)
                evidence[qi] = np.where(permitted, scores, np.nan)
                overlap[qi] = shared
                panels.append(self.sites[js].tolist());traces.append([]);resolved.append(bool(len(js)))
                continue
            if not adaptive:
                marginal = np.einsum('r,rjb->jb', prior, self.emissions, optimize=True)
                fixed_ig = -xlogy(marginal, marginal).sum(-1) - prior @ entropy
            for step in range(count):
                if adaptive:
                    marginal = np.einsum('r,rjb->jb', weights, self.emissions, optimize=True)
                    gain = -xlogy(marginal, marginal).sum(-1) - weights @ entropy
                else:
                    gain = fixed_ig.copy()
                gain[used | ~available] = -np.inf
                j = int(np.argmax(gain));base = int(row[self.sites[j]])
                used[j] = True;selected.append(int(self.sites[j]))
                increment = logp[:, j, base] - np.log(self.pool[j, base])
                scores += increment;calls += self.reference[:, self.sites[j]] < 4
                logits += increment;weights = softmax(logits)
                trace.append(dict(column_0based=int(self.sites[j]),base='ACGT'[base],
                                  information_gain=float(max(0., gain[j]))))
            evidence[qi] = np.where(permitted, scores, np.nan)
            posterior[qi] = weights;overlap[qi] = calls
            panels.append(selected);traces.append(trace);resolved.append(bool(selected))
        return dict(weights=posterior,log_evidence=evidence,overlap=overlap,
                    sites=panels,traces=traces,known=np.array(resolved,bool))


def fit_connections(dna, *, populations=None, reliable=None, error=.8):
    """Fit only DNA and provenance; every population contributes total mass 1.

    `error` is background shrinkage in a reference-copy working distribution.
    It is not a mutation or migration rate. The .8 research default was
    chosen on the explicitly recorded development cases, before confirmation.
    """
    x = validate_dna(dna)
    if len(x) < 2 or not 0 < error < 1:
        raise ValueError('Need at least two references and 0 < error < 1')
    groups = np.arange(len(x)).astype(str) if populations is None else np.asarray(populations).astype(str)
    if groups.shape != (len(x),):
        raise ValueError('One population identity per material required')
    _, inverse, size = np.unique(groups, return_inverse=True, return_counts=True)
    mass = 1. / size[inverse]
    counts = np.stack([mass @ (x == b) for b in range(4)], axis=-1)
    mask = np.ones(x.shape[1],bool) if reliable is None else np.asarray(reliable,bool)
    if mask.shape != (x.shape[1],):
        raise ValueError('One reliability flag per alignment column required')
    sites = np.flatnonzero(mask & ((counts > 0).sum(-1) > 1))
    c = counts[sites];pool = (c+.5)/(c.sum(-1,keepdims=True)+2.)
    p = np.broadcast_to(pool,(len(x), *pool.shape)).copy()
    called = x[:, sites] < 4;p[called] *= error
    i,j = np.nonzero(called);p[i,j,x[:, sites][called]] += 1-error
    return ConnectionModel(x.copy(),groups.copy(),sites,pool,p,mass/mass.sum(),float(error))


def population_connections(model, result):
    """Aggregate reference hypotheses without merging their DNA observations."""
    labels = np.unique(model.populations)
    w = np.column_stack([result['weights'][:, model.populations == p].sum(1) for p in labels])
    return labels, w


def save_connections(path, model):
    np.savez_compressed(path,reference=model.reference,populations=model.populations,
        sites=model.sites,pool=model.pool,emissions=model.emissions,prior=model.prior,error=model.error)


def load_connections(path):
    with np.load(path,allow_pickle=False) as z:
        return ConnectionModel(z['reference'],z['populations'],z['sites'],z['pool'],
                               z['emissions'],z['prior'],float(z['error']))
