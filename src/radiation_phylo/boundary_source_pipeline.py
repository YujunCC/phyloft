"""Training-only selection of boundary marginalization, with matched ROEF 1.1."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

from .replicated_source_pipeline import fit_source_strategies, STRATEGIES
from .boundary_source_ensemble import fit_boundary_source
from .compositional_source_ensemble import fit_compositional_source
from .structured_source_tilt import fit_structured_tilt
from .source_ensemble import stack_predictors

BOUNDARY_STRATEGIES = STRATEGIES + ('family', 'composition', 'structured')


@dataclass
class BoundaryStrategies:
    original: object
    family: object
    composition: object
    structured: object

    def predict(self, discovery, confirmation):
        conditional, blind, membership = self.original.predict(discovery, confirmation)
        args = {'models': self.original.models, 'panels': self.original.panels['adaptive'],
                'confirmation_train': self.original.confirmation,
                'confirmation_test': confirmation}
        result = self.family.predict(discovery_test=discovery, **args)
        unseen = self.family.predict(discovery_test=np.full_like(discovery, 4), **args)
        membership['family'] = result['membership']
        composed = self.composition.predict(self.original.models, self.original.panels['adaptive'],
                                             confirmation, discovery)
        membership['composition'] = composed['gates']
        structured = self.structured.predict(self.original.models, self.original.panels['adaptive'],
                                              confirmation, discovery)
        membership['structured'] = structured['gates']
        return (np.c_[conditional, result['gain'], composed['gain'], structured['gain']],
                np.c_[blind, unseen['gain'], np.zeros(len(discovery)), structured['blind_gain']], membership)


def fit_boundary_strategies(discovery, confirmation, reliable, max_sites=32):
    original = fit_source_strategies(discovery, confirmation, reliable, max_sites)
    family = fit_boundary_source(confirmation, original.models, reliable,
                                 original.panels['adaptive'])
    composition = fit_compositional_source(confirmation, original.models, reliable,
                                           original.panels['adaptive'], family)
    structured = fit_structured_tilt(confirmation, original.models, reliable,
                                     original.panels['adaptive'], family)
    return BoundaryStrategies(original, family, composition, structured)


@dataclass
class CrossfitBoundarySource:
    fitted: BoundaryStrategies
    weights: np.ndarray
    baseline_weights: np.ndarray
    inner_log_ratios: np.ndarray
    optimization: dict
    inner_folds: list

    def predict(self, discovery, confirmation):
        conditional, blind, membership = self.fitted.predict(discovery, confirmation)
        def aggregate(values, weights):
            return logsumexp(np.c_[np.zeros(len(values)), values]
                             +np.log(np.maximum(weights, 1e-300))[None], axis=1)
        gain, unseen = aggregate(conditional, self.weights), aggregate(blind, self.weights)
        old_gain = aggregate(conditional[:, :len(STRATEGIES)], self.baseline_weights)
        old_blind = aggregate(blind[:, :len(STRATEGIES)], self.baseline_weights)
        return {'gain': gain, 'blind_gain': unseen, 'transfer_gain': gain-unseen,
                'baseline_gain': old_gain, 'baseline_blind_gain': old_blind,
                'baseline_transfer_gain': old_gain-old_blind,
                'strategy_gains': conditional, 'strategy_blind_gains': blind,
                'membership': membership}


def fit_crossfit_boundary(discovery, confirmation, reliability_factory, *,
                          seed=129030, folds=3, max_sites=32):
    x, y = np.asarray(discovery), np.asarray(confirmation)
    if len(x) != len(y) or len(x) < 9 or not 2 <= folds <= len(x)//4:
        raise ValueError('At least nine paired independent representatives are needed')
    order = np.random.default_rng(seed).permutation(len(x))
    ratios = np.zeros((len(x), len(BOUNDARY_STRATEGIES)))
    ledger = []
    for k in range(folds):
        test = np.sort(order[k::folds])
        train = np.setdiff1d(np.arange(len(x)), test)
        fitted = fit_boundary_strategies(x[train], y[train], reliability_factory(train), max_sites)
        ratios[test], _, _ = fitted.predict(x[test], y[test])
        ledger.append({'train': train.tolist(), 'test': test.tolist(),
                       'dictionary_size': len(fitted.original.models),
                       'families': len(fitted.family.groups)})
    weights, opt = stack_predictors(ratios)
    old, old_opt = stack_predictors(ratios[:, :len(STRATEGIES)])
    fitted = fit_boundary_strategies(x, y, reliability_factory(np.arange(len(x))), max_sites)
    return CrossfitBoundarySource(fitted, weights, old, ratios,
                                 {'new': opt, 'baseline': old_opt}, ledger)
