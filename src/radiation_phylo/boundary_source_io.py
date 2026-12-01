"""Prediction-only, numeric NPZ persistence for ROEF joint source models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .source_model_io import save_crossfit_source, load_crossfit_source
from .replicated_source_pipeline import CrossfitSourceEnsemble, STRATEGIES
from .boundary_source_ensemble import BoundarySourceEnsemble
from .compositional_source_ensemble import CompositionalSourceEnsemble
from .structured_source_tilt import StructuredSourceTilt
from .boundary_source_pipeline import BoundaryStrategies, CrossfitBoundarySource


def save_boundary_source(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {'joint_format': np.array(1), 'joint_weights': model.weights,
              'joint_inner_log_ratios': model.inner_log_ratios}
    original = CrossfitSourceEnsemble(model.fitted.original, model.baseline_weights,
        model.inner_log_ratios[:, :len(STRATEGIES)], {}, [])
    with TemporaryDirectory(prefix='roef_save_') as directory:
        temporary = Path(directory)/'original.npz'
        save_crossfit_source(temporary, original)
        with np.load(temporary, allow_pickle=False) as old:
            arrays.update({'original__'+key: old[key] for key in old.files})
    family = model.fitted.family
    arrays.update(family_weights=family.weights, family_temperature=family.temperature,
                  family_reliable=family.reliable, family_count=np.array(len(family.groups)))
    for k, (group, d) in enumerate(zip(family.groups, family.descriptions)):
        arrays[f'group{k}'] = group
        for key in ['core', 'envelope', 'membership', 'flipped', 'minimum_jaccard']:
            arrays[f'group{k}_{key}'] = np.asarray(d[key])
    for name in ['composition', 'structured']:
        fitted = getattr(model.fitted, name)
        keys = ['weights', 'temperature', 'reliable', 'sites', 'profiles', 'log_pool']
        if name == 'structured':
            keys += ['log_base', 'log_weights']
        arrays.update({f'{name}_{key}': getattr(fitted, key) for key in keys})
    np.savez_compressed(path, **arrays)


def load_boundary_source(path):
    with np.load(path, allow_pickle=False) as a:
        if int(a['joint_format']) != 1:
            raise ValueError('Unsupported ROEF joint-source model format')
        with TemporaryDirectory(prefix='roef_load_') as directory:
            temporary = Path(directory)/'original.npz'
            np.savez_compressed(temporary, **{key.removeprefix('original__'): a[key]
                                           for key in a.files if key.startswith('original__')})
            old = load_crossfit_source(temporary)
        groups, descriptions = [], []
        for k in range(int(a['family_count'])):
            groups.append(a[f'group{k}'])
            descriptions.append({key: a[f'group{k}_{key}'] for key in
                ['core', 'envelope', 'membership', 'flipped', 'minimum_jaccard']})
        state = {'success': True, 'state': 'loaded prediction-only model'}
        family = BoundarySourceEnsemble(a['family_weights'], a['family_temperature'],
            a['family_reliable'], groups, descriptions, state)
        composition = CompositionalSourceEnsemble(a['composition_weights'], a['composition_temperature'],
            a['composition_reliable'], groups, descriptions, a['composition_sites'],
            a['composition_profiles'], a['composition_log_pool'], state)
        structured = StructuredSourceTilt(a['structured_weights'], a['structured_temperature'],
            a['structured_reliable'], groups, descriptions, a['structured_sites'],
            a['structured_profiles'], a['structured_log_base'], a['structured_log_weights'],
            a['structured_log_pool'], state)
        fitted = BoundaryStrategies(old.fitted, family, composition, structured)
        return CrossfitBoundarySource(fitted, a['joint_weights'], old.weights,
                                      a['joint_inner_log_ratios'], state, [])
