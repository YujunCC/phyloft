"""Numeric persistence for reference transport and its ROEF factor baseline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .boundary_source_io import save_boundary_source, load_boundary_source
from .reference_transport import ReferenceTransport
from .transport_source_pipeline import CrossfitTransportSource


def save_transport_source(path, model):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {'transport_format': np.array(3), 'weights': model.weights,
        'reference_weights': model.reference_weights, 'inner_log_ratios': model.inner_log_ratios,
        'count': np.array(len(model.transports))}
    if model.background_control_weights is not None:
        arrays['background_control_weights'] = model.background_control_weights
    if model.inner_blind_log_ratios is not None:
        arrays['inner_blind_log_ratios'] = model.inner_blind_log_ratios
    with TemporaryDirectory(prefix='roef_transport_save_') as directory:
        temporary = Path(directory)/'baseline.npz'
        save_boundary_source(temporary, model.baseline)
        with np.load(temporary, allow_pickle=False) as old:
            arrays.update({'baseline__'+key: old[key] for key in old.files})
    for k, m in enumerate(model.transports):
        keys = ['discovery', 'confirmation', 'sites', 'site_weights', 'frequencies',
                'reliable', 'scales', 'parameters', 'tau', 'smoothing']
        arrays.update({f'm{k}_{key}': np.asarray(getattr(m,key)) for key in keys})
        arrays[f'm{k}_uses_roef'] = np.array(m.original is not None)
    np.savez_compressed(path, **arrays)


def load_transport_source(path):
    with np.load(path, allow_pickle=False) as a:
        if int(a['transport_format']) not in [1,2,3]:
            raise ValueError('Unsupported reference transport model format')
        with TemporaryDirectory(prefix='roef_transport_load_') as directory:
            temporary = Path(directory)/'baseline.npz'
            np.savez_compressed(temporary, **{key.removeprefix('baseline__'):a[key]
                for key in a.files if key.startswith('baseline__')})
            baseline = load_boundary_source(temporary)
        state = {'success': True, 'state': 'loaded prediction-only model'}
        models = []
        for k in range(int(a['count'])):
            get = lambda key: a[f'm{k}_{key}']
            models.append(ReferenceTransport(get('discovery'), get('confirmation'), get('sites'),
                get('site_weights'), get('frequencies'), get('reliable'), get('scales'),
                get('parameters'), float(get('tau')), get('smoothing'),
                baseline.fitted.original if bool(get('uses_roef')) else None, state, []))
        return CrossfitTransportSource(baseline, models, a['weights'], a['reference_weights'],
            a['inner_log_ratios'], state,
            a['background_control_weights'] if 'background_control_weights' in a.files else None,
            a['inner_blind_log_ratios'] if 'inner_blind_log_ratios' in a.files else None)
