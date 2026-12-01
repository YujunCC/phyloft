"""Equivalent one-block distillation without 24 repeated nonlinear evaluations."""
from dataclasses import replace
import numpy as np
from scipy.special import expit
from .dense_components import distill_predictive
from .replicated_source_pipeline import source_dictionary,SourceStrategies
from .calibrated_source_ensemble import fit_calibrated_source


def distill_single_block(model,max_sites=32,dropouts=24,kl_tolerance=.005):
    if model.departure!=0. or len(np.unique(model.blocks))!=1:
        return distill_predictive(model,max_sites=max_sites,drop_probability=0.,seed=6299)
    ratio=model.loo_site_ratio;n,m=ratio.shape
    full=ratio[:,np.ones(m,bool)].sum(axis=1)[:,None]@np.ones((1,dropouts))
    target=expit(full)
    w=np.where(model.members,.5/model.members.sum(),.5/(~model.members).sum())
    entropy=-(target*np.log(np.maximum(target,1e-300))+(1-target)*np.log(np.maximum(1-target,1e-300)))
    constant=float(np.sum(w[:,None]*entropy)/dropouts)
    current=np.zeros(n);total=np.zeros(n);remaining=np.arange(m);selected=[];history=[]
    for _ in range(min(max_sites,m)):
        old=np.broadcast_to(current[:,None],(n,len(remaining)))
        new=current[:,None]+ratio[:,remaining]
        proposal=total[:,None]+(new-old)
        loss=np.logaddexp(0.,proposal)-target[:,0,None]*proposal
        weighted=w[:,None]*loss
        # Keep the original reduction order and repeated arithmetic, while
        # evaluating logaddexp once per distinct mask rather than 24 times.
        repeated=np.broadcast_to(weighted[:,None,:],(n,dropouts,len(remaining)))
        # Match the original temporary's (site, material, mask) memory order.
        # This also preserves its floating-point summation on exact-score ties.
        repeated=repeated.transpose(2,0,1).copy().transpose(1,2,0)
        mean=np.sum(repeated,axis=(0,1))/dropouts-constant
        k=int(np.argmin(mean));j=int(remaining[k]);selected.append(j)
        total+=new[:,k]-old[:,k];current+=ratio[:,j]
        history.append(float(max(mean[k],0.)));remaining=np.delete(remaining,k)
        if len(selected)>=2 and mean[k]<=kl_tolerance:break
    return model.sites[np.array(selected,int)],history


def select_panel_fast(model,mask,budget):
    keep=np.asarray(mask)[model.sites]
    if not keep.any():return np.array([],int)
    sub=replace(model,sites=model.sites[keep],blocks=model.blocks[keep],foreground=model.foreground[keep],
        background=model.background[keep],loo_site_ratio=model.loo_site_ratio[:,keep])
    return distill_single_block(sub,max_sites=budget)[0]


def fit_source_strategies_fast(discovery,confirmation,reliable,max_sites=32):
    if max_sites<4:raise ValueError('Use at least four sites for the two-channel panel')
    reliable=np.asarray(reliable,bool);models=source_dictionary(discovery,reliable)
    full=[select_panel_fast(m,np.ones(discovery.shape[1],bool),max_sites) for m in models]
    safe=[select_panel_fast(m,reliable,max_sites) for m in models]
    balanced=[np.unique(np.r_[select_panel_fast(m,reliable,max_sites//2),
        select_panel_fast(m,~reliable,max_sites-max_sites//2)]) for m in models]
    panels={'full':full,'balanced':balanced,'adaptive':balanced,'safe':safe}
    ensembles={name:fit_calibrated_source(confirmation,models,reliable,selected,calibrate=name=='adaptive')
        for name,selected in panels.items()}
    return SourceStrategies(models,panels,ensembles,np.asarray(confirmation).copy())
