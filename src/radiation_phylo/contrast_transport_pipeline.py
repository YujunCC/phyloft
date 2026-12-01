"""ROEF reference transport plus crossfitted signed source contrasts."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from scipy.special import logsumexp
from .fast_transport_pipeline import fit_crossfit_transport_fast
from .signed_source import fit_crossfit_signed_source,CrossfitSignedSource,SignedProfile
from .conservative_transport_stacking import conservative_update
from .transport_source_io import save_transport_source,load_transport_source


def _mix(v,w):return logsumexp(v+np.log(np.maximum(w,1e-300))[None],axis=1)


def transport_inner(model):
    columns=np.c_[model.baseline.inner_log_ratios,model.inner_log_ratios,model.inner_blind_log_ratios]
    return _mix(np.c_[np.zeros(len(columns)),columns],model.weights)


@dataclass
class ContrastTransport:
    baseline: object
    signed: CrossfitSignedSource
    weights: np.ndarray
    optimization: dict

    def predict(self,x,y):
        old=self.baseline.predict(x,y);p=self.signed.predict(x,y)
        gain=_mix(np.c_[old['gain'],p['strategy_gains']],self.weights)
        blind=_mix(np.c_[old['blind_gain'],p['strategy_blind_gains']],self.weights)
        return dict(gain=gain,blind_gain=blind,transfer_gain=gain-blind,
                    baseline_gain=old['gain'],baseline_transfer_gain=old['transfer_gain'],
                    signed_gain=p['gain'],reference_weights=old['reference_weights'],known=old['known'])


def fit_contrast_transport(x,y,reliability_factory,*,seed=350201,folds=3,budget=32,baseline=None):
    old=baseline if baseline is not None else fit_crossfit_transport_fast(
        x,y,reliability_factory,seed=seed,folds=folds,max_sites=budget)
    if baseline is not None:
        # A cached baseline is reusable only for these exact ordered matrices.
        assert np.array_equal(old.transports[0].discovery,x) and np.array_equal(old.transports[0].confirmation,y)
    signed=fit_crossfit_signed_source(x,y,seed=seed,folds=folds)
    weights,opt=conservative_update(transport_inner(old),signed.inner_scores)
    return ContrastTransport(old,signed,weights,opt)


def save_contrast_transport(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    signed=model.signed
    arrays=dict(contrast_format=np.array(1),weights=model.weights,signed_weights=signed.weights,
                inner_scores=signed.inner_scores,amplitudes=signed.amplitudes,
                optimization=np.array(json.dumps(model.optimization)),
                signed_optimization=np.array(json.dumps(signed.optimization)),
                candidates=np.array(json.dumps(signed.candidates)))
    with TemporaryDirectory(prefix='roef_contrast_save_') as directory:
        temporary=Path(directory)/'baseline.npz';save_transport_source(temporary,model.baseline)
        with np.load(temporary,allow_pickle=False) as base:
            arrays.update({'baseline__'+k:base[k] for k in base.files})
    unique=[];indices=[]
    for m in signed.models:
        if not any(m is existing for existing in unique):unique.append(m)
        indices.append(next(i for i,u in enumerate(unique) if u is m))
    arrays['model_indices']=np.asarray(indices);arrays['reference']=unique[0].reference
    for i,m in enumerate(unique):
        for k in ['sites','qx','allele_scale','kernel_scale','pool','active_target','coefficients','regularization']:
            arrays[f's{i}__{k}']=np.asarray(getattr(m,k))
    np.savez_compressed(path,**arrays)


def load_contrast_transport(path):
    with np.load(path,allow_pickle=False) as a:
        if int(a['contrast_format'])!=1:raise ValueError('Unsupported contrast transport format')
        with TemporaryDirectory(prefix='roef_contrast_load_') as directory:
            temporary=Path(directory)/'baseline.npz'
            np.savez_compressed(temporary,**{k.removeprefix('baseline__'):a[k] for k in a.files if k.startswith('baseline__')})
            base=load_transport_source(temporary)
        models=[];indices=a['model_indices']
        for i in range(int(indices.max())+1):
            get=lambda k:a[f's{i}__{k}']
            models.append(SignedProfile(a['reference'],get('sites'),get('qx'),get('allele_scale'),float(get('kernel_scale')),
                get('pool'),get('active_target'),get('coefficients'),float(get('regularization'))))
        signed=CrossfitSignedSource([models[i] for i in indices],a['amplitudes'],a['signed_weights'],a['inner_scores'],
                json.loads(str(a['signed_optimization'])),json.loads(str(a['candidates'])))
        return ContrastTransport(base,signed,a['weights'],json.loads(str(a['optimization'])))
