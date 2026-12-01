"""ROEF transport fitting with an equivalent accelerated panel backend."""
import numpy as np
from .fast_source_panels import fit_source_strategies_fast
from .boundary_source_pipeline import BoundaryStrategies,CrossfitBoundarySource,BOUNDARY_STRATEGIES
from .boundary_source_ensemble import fit_boundary_source
from .compositional_source_ensemble import fit_compositional_source
from .structured_source_tilt import fit_structured_tilt
from .replicated_source_pipeline import STRATEGIES
from .source_ensemble import stack_predictors
from .transport_source_pipeline import CrossfitTransportSource,fit_transport_variants,TRANSPORT_MODES
from .conservative_transport_stacking import updated_strategy_weights


def _boundary(x,y,reliable,budget):
    original=fit_source_strategies_fast(x,y,reliable,budget)
    family=fit_boundary_source(y,original.models,reliable,original.panels['adaptive'])
    composition=fit_compositional_source(y,original.models,reliable,original.panels['adaptive'],family)
    structured=fit_structured_tilt(y,original.models,reliable,original.panels['adaptive'],family)
    return BoundaryStrategies(original,family,composition,structured)


def fit_crossfit_transport_fast(discovery,confirmation,reliability_factory,*,seed=129030,folds=3,max_sites=32):
    x,y=np.asarray(discovery),np.asarray(confirmation)
    if len(x)!=len(y) or len(x)<9 or not 2<=folds<=len(x)//4:
        raise ValueError('At least nine independent paired materials and valid folds required')
    order=np.random.default_rng(seed).permutation(len(x))
    old_ratios=np.zeros((len(x),len(BOUNDARY_STRATEGIES)))
    ratios=np.zeros((len(x),len(TRANSPORT_MODES)));blind=np.zeros_like(ratios);ledger=[]
    # Reuse the source fit between old and new strategies inside each fold.
    for k in range(folds):
        test=np.sort(order[k::folds]);train=np.setdiff1d(np.arange(len(x)),test)
        reliable=reliability_factory(train)
        fitted=_boundary(x[train],y[train],reliable,max_sites)
        old_ratios[test],_,_=fitted.predict(x[test],y[test])
        transports=fit_transport_variants(x[train],y[train],reliable,fitted.original,max_sites)
        for j,m in enumerate(transports):
            pred=m.predict(x[test],y[test]);ratios[test,j]=pred['gain'];blind[test,j]=pred['blind_gain']
        ledger.append({'train':train.tolist(),'test':test.tolist(),
            'dictionary_size':len(fitted.original.models),'families':len(fitted.family.groups)})
    weights,old_opt=stack_predictors(old_ratios);old_weights,old_old_opt=stack_predictors(old_ratios[:,:len(STRATEGIES)])
    reliable=reliability_factory(np.arange(len(x)));fitted=_boundary(x,y,reliable,max_sites)
    baseline=CrossfitBoundarySource(fitted,weights,old_weights,old_ratios,
        {'new':old_opt,'baseline':old_old_opt},ledger)
    transports=fit_transport_variants(x,y,reliable,fitted.original,max_sites)
    updated,opt=updated_strategy_weights(old_ratios,weights,np.c_[ratios,blind])
    control,copt=updated_strategy_weights(old_ratios,weights,blind)
    reference,ropt=stack_predictors(ratios)
    return CrossfitTransportSource(baseline,transports,updated,reference,ratios,
        {'joint':opt,'reference':ropt,'background_control':copt,'backend':'fast panel and reused fold source fit',
         'strategy_order':['pool']+list(BOUNDARY_STRATEGIES)+list(TRANSPORT_MODES)+['blind_'+m for m in TRANSPORT_MODES]},
        control,blind)
