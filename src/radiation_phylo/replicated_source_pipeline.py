"""Selection-aware source prediction with fully refitted inner material folds."""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import logsumexp

from .dense_components import discover_dense, fit_many, distill_predictive
from .calibrated_source_ensemble import fit_calibrated_source
from .source_ensemble import stack_predictors

STRATEGIES = ('full', 'balanced', 'adaptive', 'safe', 'blind')


def select_panel(model, mask, budget):
    keep = np.asarray(mask)[model.sites]
    if not keep.any():
        return np.array([], int)
    sub = replace(model, sites=model.sites[keep], blocks=model.blocks[keep],
                  foreground=model.foreground[keep], background=model.background[keep],
                  loo_site_ratio=model.loo_site_ratio[:, keep])
    return distill_predictive(sub, max_sites=budget, seed=6299, drop_probability=0.)[0]


def source_dictionary(x, reliable):
    cfg = dict(departure=0., tau=2., bootstraps=6, min_members=3, max_components=30)
    candidates = discover_dense(x, seed=9129, **cfg)
    distance = discover_dense(x, seed=9129, proposal_mode='distance', **cfg)
    safe = discover_dense(x[:, reliable], seed=9129, **cfg) if reliable.any() else []
    extra = fit_many(x, [m.members for m in safe], departure=0.)
    keys = {np.packbits(m.members).tobytes() for m in candidates}
    for m in distance + extra:
        key = np.packbits(m.members).tobytes()
        if key not in keys:
            candidates.append(m)
            keys.add(key)
    return candidates


@dataclass
class SourceStrategies:
    models: list
    panels: dict
    ensembles: dict
    confirmation: np.ndarray

    def predict(self, discovery, confirmation):
        gains, blind, membership = [], [], {}
        unknown = np.full_like(discovery, 4)
        for name in STRATEGIES:
            source_name = 'full' if name == 'blind' else name
            fitted, panels = self.ensembles[source_name], self.panels[source_name]
            values, post = fitted.predict(self.models, panels, self.confirmation, confirmation,
                                         unknown if name == 'blind' else discovery)
            blind_values, _ = fitted.predict(self.models, panels, self.confirmation, confirmation, unknown)
            gains.append(values)
            blind.append(blind_values)
            membership[name] = post
        return np.stack(gains, axis=1), np.stack(blind, axis=1), membership


def fit_source_strategies(discovery, confirmation, reliable, max_sites=32):
    if max_sites < 4:
        raise ValueError('Use at least four sites for the two-channel panel')
    reliable = np.asarray(reliable, bool)
    models = source_dictionary(discovery, reliable)
    full = [select_panel(m, np.ones(discovery.shape[1], bool), max_sites) for m in models]
    safe = [select_panel(m, reliable, max_sites) for m in models]
    balanced = [np.unique(np.r_[select_panel(m, reliable, max_sites//2),
                                select_panel(m, ~reliable, max_sites-max_sites//2)]) for m in models]
    panels = {'full': full, 'balanced': balanced, 'adaptive': balanced, 'safe': safe}
    ensembles = {name: fit_calibrated_source(confirmation, models, reliable, selected,
                                             calibrate=name == 'adaptive')
                 for name, selected in panels.items()}
    return SourceStrategies(models, panels, ensembles, np.asarray(confirmation).copy())


@dataclass
class CrossfitSourceEnsemble:
    fitted: SourceStrategies
    weights: np.ndarray
    inner_log_ratios: np.ndarray
    optimization: dict
    inner_folds: list

    def predict(self, discovery, confirmation):
        conditional, blind, post = self.fitted.predict(discovery, confirmation)
        log_weights = np.log(np.maximum(self.weights, 1e-300))[None]
        gain = logsumexp(np.c_[np.zeros(len(discovery)), conditional] + log_weights, axis=1)
        blind_gain = logsumexp(np.c_[np.zeros(len(discovery)), blind] + log_weights, axis=1)
        return {'gain': gain, 'blind_gain': blind_gain, 'transfer_gain': gain-blind_gain,
                'strategy_gains': conditional, 'membership': post}


def fit_crossfit_source(discovery, confirmation, reliability_factory, *,
                        seed=129030, folds=3, max_sites=32):
    """Reliability factory receives inner training row indices only.

    Every inner split reruns candidate discovery, feature selection, profile
    fitting and parameter learning. Taxonomic names are absent from the API.
    Input rows must already be independent voucher/locality representatives.
    """
    x, y = np.asarray(discovery), np.asarray(confirmation)
    if len(x) != len(y) or len(x) < 9 or not 2 <= folds <= len(x)//4:
        raise ValueError('At least nine paired representatives and valid material folds are needed')
    order = np.random.default_rng(seed).permutation(len(x))
    ratios = np.zeros((len(x), len(STRATEGIES)))
    ledger = []
    for k in range(folds):
        test = np.sort(order[k::folds])
        train = np.setdiff1d(np.arange(len(x)), test)
        fitted = fit_source_strategies(x[train], y[train], reliability_factory(train), max_sites)
        ratios[test], _, _ = fitted.predict(x[test], y[test])
        ledger.append({'train': train.tolist(), 'test': test.tolist(),
                       'dictionary_size': len(fitted.models)})
    weights, optimization = stack_predictors(ratios)
    fitted = fit_source_strategies(x, y, reliability_factory(np.arange(len(x))), max_sites)
    return CrossfitSourceEnsemble(fitted, weights, ratios, optimization, ledger)
