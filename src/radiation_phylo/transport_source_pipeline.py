"""Combine ROEF1.2 factors and continuous reference predictors using material CV."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from .boundary_source_pipeline import fit_crossfit_boundary, BOUNDARY_STRATEGIES
from .replicated_source_pipeline import fit_source_strategies
from .reference_transport import fit_reference_transport
from .source_ensemble import stack_predictors
from .conservative_transport_stacking import updated_strategy_weights

TRANSPORT_MODES = ('dense_reference', 'sparse_reference', 'hybrid_reference', 'smoothed_reference')


def fit_transport_variants(x, y, reliable, original, budget=32):
    dense = fit_reference_transport(x, y, reliable, sparse=False)
    sparse = fit_reference_transport(x, y, reliable, budget=budget)
    panel = (sparse.sites, sparse.site_weights, sparse.panel_history)
    return [dense, sparse,
        fit_reference_transport(x, y, reliable, original=original, panel=panel),
        fit_reference_transport(x, y, reliable, original=original, smooth=True, panel=panel)]


def aggregate(values, weights):
    return logsumexp(np.c_[np.zeros(len(values)), values]
        +np.log(np.maximum(weights, 1e-300))[None], axis=1)


@dataclass
class CrossfitTransportSource:
    baseline: object
    transports: list
    weights: np.ndarray
    reference_weights: np.ndarray
    inner_log_ratios: np.ndarray
    optimization: dict
    background_control_weights: np.ndarray | None = None
    inner_blind_log_ratios: np.ndarray | None = None

    def predict(self, discovery, confirmation):
        old = self.baseline.predict(discovery, confirmation)
        predictions = [m.predict(discovery, confirmation) for m in self.transports]
        conditional = np.stack([p['gain'] for p in predictions], axis=1)
        blind = np.stack([p['blind_gain'] for p in predictions], axis=1)
        values = np.c_[old['strategy_gains'], conditional]
        unknown = np.c_[old['strategy_blind_gains'], blind]
        if len(self.weights) == values.shape[1]+len(self.transports)+1:
            values = np.c_[values, blind]
            unknown = np.c_[unknown, blind]
        gain = aggregate(values, self.weights)
        unseen = aggregate(unknown, self.weights)
        control = (aggregate(np.c_[old['strategy_gains'], blind], self.background_control_weights)
                   if self.background_control_weights is not None else old['gain'])
        affinity = np.zeros_like(predictions[0]['reference_weights'])
        known = np.zeros(len(discovery), bool)
        for w, p in zip(self.reference_weights[1:], predictions):
            affinity += w*p['reference_weights']
            known |= (w > 1e-8)&p['known']
        mass = self.reference_weights[1:].sum()
        if mass > 0:
            affinity /= mass
        return {'gain': gain, 'blind_gain': unseen, 'transfer_gain': gain-unseen,
            'baseline_gain': old['gain'], 'baseline_transfer_gain': old['transfer_gain'],
            'background_control_gain': control,
            'reference_weights': affinity, 'known': known,
            'transport_predictions': predictions, 'baseline_prediction': old}


def fit_crossfit_transport(discovery, confirmation, reliability_factory, *,
                          seed=129030, folds=3, max_sites=32):
    baseline = fit_crossfit_boundary(discovery, confirmation, reliability_factory,
        seed=seed, folds=folds, max_sites=max_sites)
    x, y = np.asarray(discovery), np.asarray(confirmation)
    ratios = np.zeros((len(x), len(TRANSPORT_MODES)))
    blind = np.zeros_like(ratios)
    for split in baseline.inner_folds:
        train, test = np.array(split['train']), np.array(split['test'])
        reliable = reliability_factory(train)
        original = fit_source_strategies(x[train], y[train], reliable, max_sites)
        fitted = fit_transport_variants(x[train], y[train], reliable, original, max_sites)
        for k, m in enumerate(fitted):
            prediction = m.predict(x[test], y[test])
            ratios[test, k] = prediction['gain']
            blind[test, k] = prediction['blind_gain']
    weights, opt = updated_strategy_weights(baseline.inner_log_ratios, baseline.weights, np.c_[ratios, blind])
    control_weights, copt = updated_strategy_weights(baseline.inner_log_ratios, baseline.weights, blind)
    reference_weights, ropt = stack_predictors(ratios)
    fitted = fit_transport_variants(x, y, reliability_factory(np.arange(len(x))),
        baseline.fitted.original, max_sites)
    return CrossfitTransportSource(baseline, fitted, weights, reference_weights, ratios,
        {'joint': opt, 'reference': ropt, 'background_control': copt,
         'strategy_order': ['pool']+list(BOUNDARY_STRATEGIES)+list(TRANSPORT_MODES)
             +['blind_'+name for name in TRANSPORT_MODES]}, control_weights, blind)
