"""Baseline-preserving, linked source residual correction with material crossfit."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from scipy.special import logsumexp
from .fast_transport_pipeline import fit_crossfit_transport_fast
from .transport_source_io import save_transport_source,load_transport_source
from .contrast_transport_pipeline import transport_inner
from .predictive_mixture import compile_transport
from .residual_source_tilt import fit_residual_tilt,ResidualSourceTilt
from .signed_source import SignedProfile
from .conservative_transport_stacking import conservative_update

CONFIG=[dict(regularization=r,balanced=b,strength=s) for b in [False,True] for r in [1.,10.] for s in [.1,.5,1.]]


def residual_predictions(baseline,models,strengths,x,y):
    mix=compile_transport(baseline,x)
    return np.stack([m.predict(x,y,mix,s) for m,s in zip(models,strengths)],axis=1)


@dataclass
class ResidualTransport:
    baseline: object
    residuals: list
    strengths: np.ndarray
    weights: np.ndarray
    inner_scores: np.ndarray
    optimization: dict
    inner_folds: list

    def predict(self,x,y):
        old=self.baseline.predict(x,y)
        values=residual_predictions(self.baseline,self.residuals,self.strengths,x,y)
        weights=self.weights
        gain=logsumexp(np.c_[old['gain'],values]+np.log(np.maximum(weights,1e-300))[None],axis=1)
        # Every source residual is exactly zero for an unobserved source. Thus
        # the blind density equals the original complete linked blind density.
        empty=np.all(np.asarray(x)==4,axis=1)
        gain[empty]=old['gain'][empty]
        return dict(gain=gain,blind_gain=old['blind_gain'],transfer_gain=gain-old['blind_gain'],
            baseline_gain=old['gain'],baseline_transfer_gain=old['transfer_gain'],
            residual_gains=values,reference_weights=old['reference_weights'],known=old['known'])


def fit_residual_transport(x,y,reliability_factory,*,baseline=None,inner_baselines=None,seed=350201,folds=3):
    x,y=np.asarray(x),np.asarray(y)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or folds<2:
        raise ValueError('Paired two-dimensional matrices and at least two folds required')
    if len(x)-int(np.ceil(len(x)/folds))<max(9,4*folds):
        raise ValueError('Too few paired materials for complete nested baseline fitting')
    old=baseline if baseline is not None else fit_crossfit_transport_fast(x,y,reliability_factory,seed=seed,folds=folds)
    assert np.array_equal(old.transports[0].discovery,x) and np.array_equal(old.transports[0].confirmation,y)
    inner=np.zeros((len(x),len(CONFIG)));order=np.random.default_rng(seed).permutation(len(x));ledger=[]
    def fit_heads(base,a):
        loo=compile_transport(base,x[a],leave_one_out=True);models=[]
        for b in [False,True]:
            for r in [1.,10.]:
                model=fit_residual_tilt(x[a],y[a],loo,regularization=r,balanced=b)
                models.extend([model]*3)
        return models
    strengths=np.array([c['strength'] for c in CONFIG])
    for f in range(folds):
        test=np.sort(order[f::folds]);train=np.setdiff1d(np.arange(len(x)),test)
        base=inner_baselines[f] if inner_baselines is not None else fit_crossfit_transport_fast(
            x[train],y[train],lambda ii:reliability_factory(train[ii]),seed=seed,folds=folds)
        assert np.array_equal(base.transports[0].discovery,x[train]) and np.array_equal(base.transports[0].confirmation,y[train])
        models=fit_heads(base,train)
        inner[test]=residual_predictions(base,models,strengths,x[test],y[test])
        ledger.append(dict(train=train.tolist(),test=test.tolist()))
    weights,opt=conservative_update(transport_inner(old),inner)
    models=fit_heads(old,np.arange(len(x)))
    return ResidualTransport(old,models,strengths,weights,inner,opt,ledger)


def save_residual_transport(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays=dict(residual_format=np.array(1),weights=model.weights,strengths=model.strengths,
        inner_scores=model.inner_scores,optimization=np.array(json.dumps(model.optimization)),
        inner_folds=np.array(json.dumps(model.inner_folds)))
    with TemporaryDirectory(prefix='roef_residual_save_') as directory:
        p=Path(directory)/'baseline.npz';save_transport_source(p,model.baseline)
        with np.load(p,allow_pickle=False) as a:arrays.update({'baseline__'+k:a[k] for k in a.files})
    unique=[];indices=[]
    for m in model.residuals:
        if not any(m is old for old in unique):unique.append(m)
        indices.append(next(i for i,u in enumerate(unique) if u is m))
    arrays['model_indices']=np.array(indices)
    for i,m in enumerate(unique):
        arrays[f'r{i}__coefficients']=m.coefficients;arrays[f'r{i}__balanced']=np.array(m.balanced)
        for k in ['reference','sites','qx','allele_scale','kernel_scale','pool','active_target','coefficients','regularization']:
            arrays[f'r{i}__signed__{k}']=np.asarray(getattr(m.signed,k))
    np.savez_compressed(path,**arrays)


def load_residual_transport(path):
    with np.load(path,allow_pickle=False) as a:
        if int(a['residual_format'])!=1:raise ValueError('Unsupported residual transport format')
        with TemporaryDirectory(prefix='roef_residual_load_') as directory:
            p=Path(directory)/'baseline.npz';np.savez_compressed(p,**{k.removeprefix('baseline__'):a[k] for k in a.files if k.startswith('baseline__')})
            base=load_transport_source(p)
        indices=a['model_indices'];models=[]
        for i in range(int(indices.max())+1):
            get=lambda k:a[f'r{i}__signed__{k}']
            signed=SignedProfile(get('reference'),get('sites'),get('qx'),get('allele_scale'),float(get('kernel_scale')),
                get('pool'),get('active_target'),get('coefficients'),float(get('regularization')))
            models.append(ResidualSourceTilt(signed,signed.active_target,a[f'r{i}__coefficients'],
                signed.regularization,bool(a[f'r{i}__balanced'])))
        return ResidualTransport(base,[models[i] for i in indices],a['strengths'],a['weights'],a['inner_scores'],
            json.loads(str(a['optimization'])),json.loads(str(a['inner_folds'])))
