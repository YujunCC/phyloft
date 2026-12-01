"""Orientation-invariant similarity in discovered genetic-contrast coordinates."""
import numpy as np


def contrast_affinity(reference_membership, query_membership, weights, prior):
    reference = np.asarray(reference_membership, float)
    query = np.asarray(query_membership, float)
    weights = np.asarray(weights, float)
    prior = np.asarray(prior, float)
    if reference.ndim != 2 or query.ndim != 2 or reference.shape[1] != query.shape[1]:
        raise ValueError('Reference and query need the same genetic contrast columns')
    if weights.shape != (reference.shape[1],) or prior.shape != weights.shape or np.any(weights < 0):
        raise ValueError('Provide a nonnegative weight and prior per contrast')
    a = (reference-prior[None])*np.sqrt(weights)[None]
    b = (query-prior[None])*np.sqrt(weights)[None]
    if weights.sum() <= 1e-8:
        return np.zeros((len(query), len(reference))), np.zeros(len(query), bool)
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    denominator = bn[:, None]*an[None]
    score = np.divide(b@a.T, denominator, out=np.zeros_like(denominator), where=denominator > 1e-12)
    return np.clip(score, -1., 1.), bn > 1e-12


def family_priors(models, family):
    priors = []
    for group, d in zip(family.groups, family.descriptions):
        p = np.array([(models[i].members.sum()+.5)/(len(models[i].members)+1) for i in group])
        priors.append(float(np.mean(np.where(d['flipped'], 1.-p, p))))
    return np.asarray(priors)
