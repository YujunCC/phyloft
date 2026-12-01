"""ROEF-DR 1.0: exact linked conditional DNA prediction with two residual channels.

Promoted from the frozen 2026-10-31 research implementation. The public fitting
entry point needs no study-specific cache, labels, or research-directory imports.
"""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from .signed_source import fit_signed_profile
from .residual_source_tilt import ResidualSourceTilt
from .residual_transport_pipeline import fit_residual_transport, load_residual_transport, save_residual_transport
from .fast_transport_pipeline import fit_crossfit_transport_fast
from .predictive_mixture import compile_transport, ProductMixture
from .conservative_transport_stacking import conservative_update
from .contrast_transport_pipeline import transport_inner
from .locus_units import observations

METHOD_VERSION = "1.0.0"
INNER_SEED = 350201
JOINT_CONFIG = [dict(balanced=b, regularization=r, strength=s)
                for b in [False, True] for r in [1., 10.] for s in [.5, 1.]]
COMPONENT_CONFIG = [dict(balanced=b, regularization=r, strength=s)
                    for b in [False, True] for r in [1., 10.] for s in [.1, .5, 1.]]


def validate_pair(x, y, *, training=False):
    """Validate without silently rounding, wrapping, or replacing invalid calls."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError('Paired material-by-position matrices required')
    if not x.shape[1] or not y.shape[1] or not len(x):
        raise ValueError('Nonempty material and alignment dimensions required')
    if not np.isin(x, [0, 1, 2, 3, 4]).all() or not np.isin(y, [0, 1, 2, 3, 4]).all():
        raise ValueError('DNA calls must be 0/1/2/3 (ACGT) or 4 (unknown)')
    if training and len(x) < 18:
        raise ValueError('At least 18 independent paired training materials required')
    return x.astype(np.uint8, copy=False), y.astype(np.uint8, copy=False)


def fit(x, y, reliability_factory=None, *, progress=None):
    """Fit the complete frozen three-fold method from paired aligned DNA.

    reliability_factory(indices) returns a source-position mask derived only
    from those training rows. By default every alignment position is eligible.
    Material independence (voucher/population deduplication) is an input contract.
    """
    x, y = validate_pair(x, y, training=True)
    if reliability_factory is None:
        reliability_factory = lambda ids: np.ones(x.shape[1], bool)
    order = np.random.default_rng(INNER_SEED).permutation(len(x))
    inner_baselines = []
    for fold in range(3):
        test = np.sort(order[fold::3])
        train = np.setdiff1d(np.arange(len(x)), test)
        inner_baselines.append(fit_crossfit_transport_fast(
            x[train], y[train], lambda ids: reliability_factory(train[ids]),
            seed=INNER_SEED, folds=3))
        if progress:
            progress(f'inner baseline {fold + 1}/3')
    base = fit_crossfit_transport_fast(x, y, reliability_factory, seed=INNER_SEED, folds=3)
    old = fit_residual_transport(x, y, reliability_factory, baseline=base,
        inner_baselines=inner_baselines, seed=INNER_SEED, folds=3)
    scores = np.zeros((len(x), len(JOINT_CONFIG) + len(COMPONENT_CONFIG)))
    for fold in range(3):
        test = np.sort(order[fold::3])
        train = np.setdiff1d(np.arange(len(x)), test)
        b = inner_baselines[fold]
        scores[test, :8] = joint_values(joint_heads(b, x[train], y[train]), b, x[test], y[test])
        scores[test, 8:] = component_values(fit_component_heads(b, x[train], y[train]), b, x[test], y[test])
        if progress:
            progress(f'inner residuals {fold + 1}/3')
    old_inner = logsumexp(np.c_[transport_inner(old.baseline), old.inner_scores]
        + np.log(np.maximum(old.weights, 1e-300))[None], axis=1)
    weights, optimization = conservative_update(old_inner, scores)
    model = DualResidual(old, joint_heads(base, x, y), fit_component_heads(base, x, y),
        weights, scores, optimization)
    if progress:
        progress('complete')
    return model


def compact_components(probabilities,log_weights):
    """Merge exactly identical categorical products; retain all finite mass."""
    n,_,m,_=probabilities.shape;rows=[]
    for i in range(n):
        valid=np.isfinite(log_weights[i]);raw=probabilities[i,valid]
        unique,inverse=np.unique(raw.reshape(len(raw),-1),axis=0,return_inverse=True)
        lw=np.full(len(unique),-np.inf);np.logaddexp.at(lw,inverse,log_weights[i,valid])
        rows.append((unique.reshape(-1,m,4),lw))
    width=max(len(p) for p,_ in rows);p=np.full((n,width,m,4),.25);w=np.full((n,width),-np.inf)
    for i,(pi,wi) in enumerate(rows):p[i,:len(pi)]=pi;w[i,:len(wi)]=wi
    return p,w

def linked_objective(parameters,features,logp,logw,obs,multiplicity,regularization,scales):
    n,m=obs.shape[:2];rank=features.shape[1];b=parameters.reshape(rank,m,4)
    offset=np.einsum('nr,rmb->nmb',features,b,optimize=True)*scales
    logits=logp+offset[:,None];z=logsumexp(logits,axis=-1)
    called=obs.sum(-1);ll=np.einsum('nmb,nkmb->nkm',obs,logits,optimize=True)
    prior=logw+np.einsum('nkm,m->nk',z,multiplicity,optimize=True)
    post=logw+np.einsum('nkm,m->nk',ll+(1-called)[:,None]*z,multiplicity,optimize=True)
    den=logsumexp(prior,axis=1);num=logsumexp(post,axis=1)
    probability=np.exp(logits-z[...,None])
    predicted=np.einsum('nk,nkmb->nmb',np.exp(prior-den[:,None]),probability,optimize=True)
    posterior=np.einsum('nk,nkmb->nmb',np.exp(post-num[:,None]),probability,optimize=True)
    derivative=(predicted-obs-(1-called)[...,None]*posterior)*multiplicity[None,:,None]*scales
    gradient=np.einsum('nr,nmb->rmb',features,derivative,optimize=True)+regularization*b*multiplicity[None,:,None]
    objective=np.sum(den-num)+regularization/2*np.sum(b*b*multiplicity[None,:,None])
    return float(objective),gradient.ravel()

@dataclass
class JointResidual(ResidualSourceTilt):
    fisher: bool
    optimization: dict

    def offset(self,x,mixture,strength=1.):
        value=np.einsum('ir,rmb->imb',self.signed.kernel(x),self.coefficients,optimize=True)
        if self.fisher:value/=mixture.marginal()+.05
        return strength*value

def fit_joint(x,y,loo,regularization,balanced,fisher):
    profile=fit_signed_profile(x,y,balanced=balanced,regularization=regularization)
    if not len(loo.sites):
        return JointResidual(profile,loo.sites,np.zeros_like(profile.coefficients),
            float(regularization),bool(balanced),bool(fisher),
            dict(success=True,iterations=0,message='no variable target'))
    k=profile.kernel(x);ev,v=np.linalg.eigh(k);active=ev>max(1.,ev.max())*1e-10
    basis=v[:,active]/np.sqrt(ev[active])[None];features=v[:,active]*np.sqrt(ev[active])[None]
    selected=y[:,loo.sites];groups={}
    for j in range(selected.shape[1]):groups.setdefault(selected[:,j].tobytes(),[]).append(j)
    # Identical training patterns have identical baseline categorical profiles.
    # Check before sharing a parameter across copies of a pattern.
    units=[]
    for columns in groups.values():
        if all(np.allclose(loo.probabilities[:,:,j],loo.probabilities[:,:,columns[0]],rtol=0.,atol=1e-13) for j in columns):units.append(columns)
        else:units.extend([[j] for j in columns])
    representatives=np.array([g[0] for g in units],dtype=int);multiplicity=np.array([len(g) for g in units],float)
    obs=observations(selected[:,representatives])
    compact,logw=compact_components(loo.probabilities[:,:,representatives],loo.log_weights);logp=np.log(compact)
    scales=1/(loo.marginal()[:,representatives]+.05) if fisher else np.ones_like(obs)
    shape=(features.shape[1],len(units),4);start=np.zeros(shape).ravel()
    if len(start):
        result=minimize(linked_objective,start,args=(features,logp,logw,obs,multiplicity,regularization,scales),
            jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-10,'gtol':2e-5,'maxls':40})
        parameters=result.x.reshape(shape)
        opt=dict(success=bool(result.success),iterations=int(result.nit),objective=float(result.fun),
            gradient_max=float(np.max(np.abs(result.jac))),message=str(result.message),target_groups=len(units),
            original_components=loo.probabilities.shape[1],compact_components=compact.shape[1],
            objective_at_zero=linked_objective(start,features,logp,logw,obs,multiplicity,regularization,scales)[0])
        opt['baseline_fallback']=not opt['success'] or not np.isfinite(result.fun) or result.fun>opt['objective_at_zero']+1e-8
        if opt['baseline_fallback']:parameters=np.zeros(shape)
    else:parameters=np.zeros(shape);opt=dict(success=True,iterations=0,message='no variable source')
    coefficients=np.zeros_like(profile.coefficients);compressed=np.einsum('nr,rmb->nmb',basis,parameters,optimize=True)
    for j,columns in enumerate(units):coefficients[:,columns]=compressed[:,j,None]
    return JointResidual(profile,loo.sites,coefficients,float(regularization),bool(balanced),bool(fisher),opt)

def joint_heads(base,xt,yt):
    loo=compile_transport(base,xt,leave_one_out=True);models=[]
    for b in [False,True]:
        for r in [1.,10.]:
            m=fit_joint(xt,yt,loo,r,b,False);models.extend([m,m])
    return models

def joint_values(models,base,x,y):
    mix=compile_transport(base,x)
    return np.stack([m.predict(x,y,mix,c['strength']) for m,c in zip(models,JOINT_CONFIG)],axis=1)

@dataclass
class ComponentResidual:
    signed: object
    coefficients: np.ndarray
    regularization: float
    balanced: bool

    def predict(self,x,y,mixture,strength):
        delta=self.signed.kernel(x)@self.coefficients
        offset=np.clip(delta/(np.exp(mixture.log_weights)+.01),-3.,3.)
        lw=mixture.log_weights+strength*offset;lw-=logsumexp(lw,axis=1)[:,None]
        return ProductMixture(mixture.sites,mixture.pool,lw,mixture.probabilities).predict(y)

def fit_component_heads(base,x,y):
    loo=compile_transport(base,x,leave_one_out=True);obs=observations(y[:,loo.sites])
    ll=np.einsum('nmb,nkmb->nk',obs,np.log(loo.probabilities),optimize=True)
    posterior=loo.log_weights+ll;posterior-=logsumexp(posterior,axis=1)[:,None]
    response=np.exp(posterior)-np.exp(loo.log_weights);models=[]
    for balanced in [False,True]:
        profile=fit_signed_profile(x,y,balanced=balanced);k=profile.kernel(x)
        for regularization in [1.,10.]:
            coefficients=np.linalg.solve(k+regularization*np.eye(len(x)),response)
            m=ComponentResidual(profile,coefficients,float(regularization),bool(balanced));models.extend([m]*3)
    return models

def component_values(models,base,x,y):
    mix=compile_transport(base,x)
    return np.stack([m.predict(x,y,mix,c['strength']) for m,c in zip(models,COMPONENT_CONFIG)],axis=1)

@dataclass
class DualResidual:
    baseline: object
    joints: list
    components: list
    weights: np.ndarray
    inner_scores: np.ndarray
    optimization: dict

    def predict(self,x,y):
        old=self.baseline.predict(x,y);base=self.baseline.baseline
        j=joint_values(self.joints,base,x,y);c=component_values(self.components,base,x,y)
        gain=logsumexp(np.c_[old['gain'],j,c]+np.log(np.maximum(self.weights,1e-300))[None],axis=1)
        empty=np.all(x==4,axis=1);gain[empty]=old['gain'][empty]
        return dict(gain=gain,baseline_gain=old['gain'],original_gain=old['baseline_gain'],
            blind_gain=old['blind_gain'],transfer_gain=gain-old['blind_gain'])

def fit_dual(x,y,joint,inner_baselines):
    old=joint.baseline;order=np.random.default_rng(350201).permutation(len(x));inner=np.zeros((len(x),12))
    for f in range(3):
        b=np.sort(order[f::3]);a=np.setdiff1d(np.arange(len(x)),b);base=inner_baselines[f]
        assert np.array_equal(base.transports[0].discovery,x[a]) and np.array_equal(base.transports[0].confirmation,y[a])
        models=fit_component_heads(base,x[a],y[a]);inner[b]=component_values(models,base,x[b],y[b])
    combined=np.c_[joint.inner_scores,inner]
    old_inner=logsumexp(np.c_[transport_inner(old.baseline),old.inner_scores]+np.log(np.maximum(old.weights,1e-300))[None],axis=1)
    weights,opt=conservative_update(old_inner,combined)
    return DualResidual(old,joint.residuals,fit_component_heads(old.baseline,x,y),weights,combined,opt)

def save_model(path,model):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays=dict(dual_format=np.array(1),method_version=np.array(METHOD_VERSION),weights=model.weights,inner_scores=model.inner_scores,
        optimization=np.array(json.dumps(model.optimization)))
    with TemporaryDirectory(prefix='dual_roef_save_') as d:
        p=Path(d)/'old.npz';save_residual_transport(p,model.baseline)
        with np.load(p,allow_pickle=False) as a:arrays.update({'old__'+k:a[k] for k in a.files})
    for j,m in enumerate(model.joints[::2]):
        arrays[f'j{j}__coefficients']=m.coefficients;arrays[f'j{j}__optimization']=np.array(json.dumps(m.optimization))
    for j,m in enumerate(model.components[::3]):arrays[f'c{j}__coefficients']=m.coefficients
    np.savez_compressed(path,**arrays)

def load_model(path):
    with np.load(path,allow_pickle=False) as a:
        assert int(a['dual_format'])==1
        with TemporaryDirectory(prefix='dual_roef_load_') as d:
            p=Path(d)/'old.npz';np.savez_compressed(p,**{k.removeprefix('old__'):a[k] for k in a.files if k.startswith('old__')})
            old=load_residual_transport(p)
        joints=[];components=[]
        for j,(b,r) in enumerate((b,r) for b in [False,True] for r in [1.,10.]):
            template=next(m for m in old.residuals if m.balanced==b and m.regularization==r)
            m=JointResidual(template.signed,template.sites,a[f'j{j}__coefficients'],r,b,False,json.loads(str(a[f'j{j}__optimization'])))
            joints.extend([m,m]);c=ComponentResidual(template.signed,a[f'c{j}__coefficients'],r,b);components.extend([c]*3)
        return DualResidual(old,joints,components,a['weights'],a['inner_scores'],json.loads(str(a['optimization'])))

def tilted_marginal(head,strength,x,mixture):
    offset=head.offset(x,mixture,strength)
    logits=np.log(mixture.probabilities)+offset[:,None]
    z=logsumexp(logits,axis=-1);lw=mixture.log_weights+z.sum(-1)
    lw-=logsumexp(lw,axis=1)[:,None]
    return np.einsum('nk,nkmb->nmb',np.exp(lw),np.exp(logits-z[...,None]),optimize=True)

def predictive_marginal(model,x):
    """Return target sites, final probabilities and complete-original marginals."""
    old=model.baseline;base=old.baseline;mix=compile_transport(base,x)
    original=mix.marginal();previous=old.weights[0]*original
    for w,m,strength in zip(old.weights[1:],old.residuals,old.strengths):
        if w>0:previous+=w*tilted_marginal(m,strength,x,mix)
    marginal=model.weights[0]*previous
    for w,m,c in zip(model.weights[1:9],model.joints,JOINT_CONFIG):
        if w>0:marginal+=w*tilted_marginal(m,c['strength'],x,mix)
    for w,m,c in zip(model.weights[9:],model.components,COMPONENT_CONFIG):
        if w<=0:continue
        delta=m.signed.kernel(x)@m.coefficients
        offset=np.clip(delta/(np.exp(mix.log_weights)+.01),-3.,3.)
        lw=mix.log_weights+c['strength']*offset;lw-=logsumexp(lw,axis=1)[:,None]
        marginal+=w*np.einsum('nk,nkmb->nmb',np.exp(lw),mix.probabilities,optimize=True)
    empty=np.all(x==4,axis=1);marginal[empty]=original[empty]
    return dict(sites=mix.sites,probabilities=marginal,original_probabilities=original,
        previous_probabilities=previous)
