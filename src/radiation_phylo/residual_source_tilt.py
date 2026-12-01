"""Source-predicted residuals tilt a linked baseline with exact normalization.

The residual target is observed nucleotide minus the complete baseline's
self-excluded marginal, rather than nucleotide minus a pooled background.
Unobserved source features yield an exactly zero correction.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .signed_source import fit_signed_profile
from .locus_units import observations


@dataclass
class ResidualSourceTilt:
    signed: object
    sites: np.ndarray
    coefficients: np.ndarray
    regularization: float
    balanced: bool

    def offset(self,x,mixture,strength=1.):
        assert np.array_equal(self.sites,mixture.sites)
        delta=np.einsum('ir,rmb->imb',self.signed.kernel(x),self.coefficients,optimize=True)
        # Stabilized Fisher-score step; clip predeclared log odds, independent of
        # observed query target. This keeps rare states from receiving huge tilts.
        return strength*np.clip(delta/(mixture.marginal()+.05),-3.,3.)

    def predict(self,x,y,mixture,strength=1.):
        offset=self.offset(x,mixture,strength)
        obs=observations(np.asarray(y)[:,self.sites])
        logits=np.log(mixture.probabilities)+offset[:,None]
        z=logsumexp(logits,axis=-1)
        # Missing targets integrate over the tilted distribution. Their normal-
        # izers contribute to both numerator and denominator, preserving linkage.
        observed=np.einsum('nmb,nkmb->nkm',obs,logits,optimize=True)
        post=mixture.log_weights+(observed+(1-obs.sum(-1))[:,None]*z).sum(-1)
        prior=mixture.log_weights+z.sum(-1)
        density=logsumexp(post,axis=1)-logsumexp(prior,axis=1)
        background=np.einsum('nmb,nmb->n',obs,np.log(mixture.pool),optimize=True)
        gain=density-background
        empty=np.all(x==4,axis=1)
        if empty.any():gain[empty]=mixture.predict(y)[empty]
        return gain


def fit_residual_tilt(x,y,loo_mixture,*,regularization=1.,balanced=False,reliable=None):
    profile=fit_signed_profile(x,y,regularization=regularization,balanced=balanced,reliable=reliable)
    assert np.array_equal(profile.active_target,loo_mixture.sites)
    marginal=loo_mixture.marginal();observed=observations(np.asarray(y)[:,profile.active_target])
    kernel=profile.kernel(x);coefficients=np.zeros_like(profile.coefficients)
    called=observed.sum(-1)>0;groups={}
    for j in range(len(profile.active_target)):groups.setdefault(np.packbits(called[:,j]).tobytes(),[]).append(j)
    for columns in groups.values():
        idx=np.flatnonzero(called[:,columns[0]])
        response=(observed-marginal)[idx][:,columns].reshape(len(idx),-1)
        fitted=np.linalg.solve(kernel[np.ix_(idx,idx)]+regularization*np.eye(len(idx)),response)
        coefficients[np.ix_(idx,columns,np.arange(4))]=fitted.reshape(len(idx),len(columns),4)
    return ResidualSourceTilt(profile,profile.active_target,coefficients,float(regularization),bool(balanced))
