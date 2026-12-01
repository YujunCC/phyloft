"""Numeric persistence for fitted ROEF paired-source predictors."""
import numpy as np
from .dense_components import DenseContrast
from .calibrated_source_ensemble import CalibratedSourceEnsemble
from .replicated_source_pipeline import SourceStrategies, CrossfitSourceEnsemble


def save_crossfit_source(path, model):
    """Save numeric arrays only; loading never enables Python object pickle."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {'format_version': np.array(1), 'weights': model.weights,
              'inner_log_ratios': model.inner_log_ratios,
              'confirmation': model.fitted.confirmation,
              'factor_count': np.array(len(model.fitted.models))}
    for k, factor in enumerate(model.fitted.models):
        prefix = f'factor{k}_'
        for name in ['members', 'sites', 'blocks', 'foreground', 'background', 'tau', 'departure', 'score']:
            arrays[prefix+name] = np.asarray(getattr(factor, name))
    for name, fitted in model.fitted.ensembles.items():
        arrays[name+'_weights'] = fitted.weights
        arrays[name+'_temperature'] = fitted.temperature
        arrays[name+'_reliable'] = fitted.reliable
        for k, selected in enumerate(model.fitted.panels[name]):
            arrays[f'{name}_panel{k}'] = selected
    np.savez_compressed(path, **arrays)


def load_crossfit_source(path):
    with np.load(path, allow_pickle=False) as arrays:
        if int(arrays['format_version']) != 1:
            raise ValueError('Unsupported source-ensemble format')
        models = []
        for k in range(int(arrays['factor_count'])):
            prefix = f'factor{k}_'
            models.append(DenseContrast(arrays[prefix+'members'], arrays[prefix+'sites'],
                arrays[prefix+'blocks'], arrays[prefix+'foreground'], arrays[prefix+'background'],
                float(arrays[prefix+'tau']), float(arrays[prefix+'departure']), float(arrays[prefix+'score']),
                np.empty((0, len(arrays[prefix+'sites'])))))
        panels, ensembles = {}, {}
        for name in ['full', 'balanced', 'adaptive', 'safe']:
            panels[name] = [arrays[f'{name}_panel{k}'] for k in range(len(models))]
            ensembles[name] = CalibratedSourceEnsemble(arrays[name+'_weights'], arrays[name+'_temperature'],
                arrays[name+'_reliable'], {'success': True, 'state': 'loaded prediction-only model'})
        strategies = SourceStrategies(models, panels, ensembles, arrays['confirmation'])
        return CrossfitSourceEnsemble(strategies, arrays['weights'], arrays['inner_log_ratios'],
                                      {'success': True, 'state': 'loaded'}, [])
