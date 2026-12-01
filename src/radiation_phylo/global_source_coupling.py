"""Global source-unit relations with exactly preserved source marginals.

Each complete inherited source has one latent sequence-unit assignment per
material. A single transport matrix couples the two dictionaries for every
material. Its fixed row/column sums preserve both source distributions.
This is a statistical relation model; temporal migration uses a separate
population-history layer.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize,linprog,LinearConstraint
from scipy.special import logsumexp
from .locus_units import fit_units,observations


def _dna(x):
    a=np.asarray(x)
    if a.ndim!=2 or not a.size or not np.isin(a,[0,1,2,3,4]).all():
        raise ValueError('Nonempty material x aligned DNA, ACGT=0..3, unknown=4 required')
    return a.astype(np.uint8,copy=False)


@dataclass
class SourceDictionary:
    sites:np.ndarray
    pool:np.ndarray
    profiles:np.ndarray
    weights:np.ndarray
    config:dict

    def evidence(self,dna):
        x=_dna(dna)
        if x.shape[1]!=len(self.pool):raise ValueError('Preserve training alignment coordinates')
        obs=observations(x)
        background=np.einsum('nmb,mb->n',obs,np.log(self.pool),optimize=True)
        ratio=np.log(self.profiles)-np.log(self.pool[self.sites])[None]
        values=np.einsum('nmb,kmb->nk',obs[:,self.sites],ratio,optimize=True)
        logjoint=values+np.log(self.weights)[None]
        norm=logsumexp(logjoint,axis=1)
        return dict(posterior=np.exp(logjoint-norm[:,None]),log_density=background+norm,
                    pool_density=background,marginal_gain=norm,log_component_ratio=values)


def fit_dictionary(dna,*,units=4,tau=2.,seed=1,starts=3,max_iter=160):
    x=_dna(dna);count=observations(x).sum(0)
    pool=(count+.01)/(count.sum(-1,keepdims=True)+.04)
    active=np.flatnonzero((count>0).sum(-1)>1)
    if units<0 or units>=len(x):raise ValueError('Unit count in 0..n-1 required')
    if units==0 or not len(active):
        return SourceDictionary(np.empty(0,int),pool,np.empty((1,0,4)),np.ones(1),dict(units=0,tau=tau,seed=seed))
    m=fit_units(x,units=units,tau=tau,departure=0.,learn_departure=False,
        starts=starts,seed=seed,max_iter=max_iter,tolerance=1e-7)
    return SourceDictionary(m.sites,pool,m.profiles,m.weights,
        dict(units=units,tau=tau,seed=seed,iterations=m.iterations,objective=m.objective))


def transport_constraints(left,right):
    a,b=np.asarray(left,float),np.asarray(right,float);h,k=len(a),len(b)
    if a.ndim!=1 or b.ndim!=1 or np.any(a<=0) or np.any(b<=0) or not np.isclose(a.sum(),1) or not np.isclose(b.sum(),1):
        raise ValueError('Positive normalized source weights required')
    rows=np.zeros((h+k-1,h*k))
    for j in range(h):rows[j,j*k:(j+1)*k]=1.
    for j in range(k-1):rows[h+j,j::k]=1.
    return rows,np.r_[a,b[:-1]]


def _objective(value,factors,base,penalty):
    density=np.maximum(factors@value,1e-300)
    objective=-np.log(density).mean();gradient=-(factors/density[:,None]).mean(0)
    if penalty:
        positive=np.maximum(value,1e-300)
        lr=np.log(positive/base)
        objective+=penalty*np.sum(value*lr)
        gradient+=penalty*(lr+1.)
    return float(objective),gradient


def fit_coupling(left_posterior,right_posterior,left_prior,right_prior,*,penalty=.1,
                 tolerance=1e-10,max_iter=600,certify=True):
    a,b=np.asarray(left_posterior,float),np.asarray(right_posterior,float)
    p,q=np.asarray(left_prior,float),np.asarray(right_prior,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or a.shape[1]!=len(p) or b.shape[1]!=len(q):
        raise ValueError('Paired source posteriors and matching priors required')
    if np.any(a<0) or np.any(b<0) or not np.allclose(a.sum(1),1) or not np.allclose(b.sum(1),1):
        raise ValueError('Normalized nonnegative source posteriors required')
    if penalty<0 or np.isnan(penalty):raise ValueError('Nonnegative coupling penalty required')
    eq,rhs=transport_constraints(p,q);base=np.outer(p,q)
    # A completely unobserved source has posterior equal to its prior. Such
    # rows have identically unit density ratio throughout this polytope.
    informative=(np.max(abs(a-p),axis=1)>1e-12)&(np.max(abs(b-q),axis=1)>1e-12)
    if np.isinf(penalty) or not informative.any() or min(len(p),len(q))==1:
        return base,dict(success=True,iterations=0,duality_gap=0.,certified=True,objective=0.,marginal_error=0.,informative_rows=int(informative.sum()),independent=True)
    factors=(a[informative,:,None]/p[None,:,None]*b[informative,None,:]/q[None,None,:]).reshape(informative.sum(),-1)
    args=(factors,base.ravel(),penalty);start=base.ravel()
    result=minimize(_objective,start,args=args,jac=True,method='SLSQP',bounds=[(1e-14,None)]*len(start),
        constraints=[LinearConstraint(eq,rhs,rhs)],
        options=dict(maxiter=max_iter,ftol=tolerance,disp=False))
    value=result.x;objective,gradient=_objective(value,*args)
    gap=None;restarted=False;iterations=int(result.nit)
    if certify:
        oracle=linprog(gradient,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
        if not oracle.success:raise ArithmeticError('Transport linear oracle failed')
        gap=float(max(0.,gradient@(value-oracle.x)))
        # Near-zero entropy produces almost empty cells. SLSQP's function
        # tolerance can then report success far from the convex optimum.
        # Follow a regularization path, and retain only an improved feasible
        # solution. A fresh linear oracle certifies the actual returned fit.
        if gap>5e-4:
            restarted=True;warm=base.ravel();total_iterations=0
            path=sorted(set([max(1.,penalty),max(.3,penalty),max(.1,penalty),max(.03,penalty),penalty]),reverse=True)
            for lam in path:
                retry=minimize(_objective,warm,args=(factors,base.ravel(),lam),jac=True,method='SLSQP',
                    bounds=[(1e-14,None)]*len(start),constraints=[LinearConstraint(eq,rhs,rhs)],
                    options=dict(maxiter=max(2000,max_iter),ftol=min(tolerance,1e-13),disp=False))
                warm=retry.x;total_iterations+=retry.nit
            trial,grad=_objective(warm,*args)
            if trial<objective and abs(eq@warm-rhs).max()<1e-7:
                result=retry;value=warm;objective=trial;gradient=grad
                oracle=linprog(gradient,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
                if not oracle.success:raise ArithmeticError('Transport restart linear oracle failed')
                gap=float(max(0.,gradient@(value-oracle.x)))
            iterations+=int(total_iterations)
    error=float(abs(eq@value-rhs).max())
    if error>1e-7 or not np.isfinite(objective) or objective>_objective(start,*args)[0]+1e-8:
        raise ArithmeticError('Coupling optimizer returned an infeasible or worse solution')
    return value.reshape(base.shape),dict(success=bool(result.success),iterations=iterations,
        objective=objective,duality_gap=gap,marginal_error=error,informative_rows=int(informative.sum()),
        certified=bool(gap is not None and gap<=5e-4),regularization_restart=restarted,
        independent=False,message=str(result.message))


@dataclass
class GlobalCoupling:
    left:SourceDictionary
    right:SourceDictionary
    coupling:np.ndarray
    penalty:float
    optimization:dict

    def infer(self,x,y):
        a=self.left.evidence(x);b=self.right.evidence(y)
        if len(a['posterior'])!=len(b['posterior']):raise ValueError('Paired material rows required')
        lift=self.coupling/np.outer(self.left.weights,self.right.weights)
        joint=a['posterior'][:,:,None]*b['posterior'][:,None,:]*lift[None]
        ratio=joint.sum((1,2));joint/=ratio[:,None,None]
        gain=np.log(ratio)
        return dict(joint=joint,left=a['posterior'],right=b['posterior'],association_gain=gain,
            left_to_right_gain=b['marginal_gain']+gain,right_to_left_gain=a['marginal_gain']+gain,
            joint_log_density=a['log_density']+b['log_density']+gain,
            right_conditional_log_density=b['log_density']+gain,
            left_conditional_log_density=a['log_density']+gain)

    def conditional_weights(self,source_dna,direction='left_to_right'):
        if direction=='left_to_right':
            a=self.left.evidence(source_dna)['posterior']
            return (a/self.left.weights[None])@self.coupling
        if direction=='right_to_left':
            b=self.right.evidence(source_dna)['posterior']
            return (b/self.right.weights[None])@self.coupling.T
        raise ValueError('Direction must be left_to_right or right_to_left')

    def predict_target(self,source_dna,direction='left_to_right',sites=None):
        """Target base marginals from source DNA alone, in training coordinates."""
        weights=self.conditional_weights(source_dna,direction)
        target=self.right if direction=='left_to_right' else self.left
        positions=np.arange(len(target.pool)) if sites is None else np.asarray(sites,int)
        if positions.ndim!=1 or (len(positions) and (positions.min()<0 or positions.max()>=len(target.pool))):
            raise ValueError('Valid one-dimensional target alignment positions required')
        probability=np.tile(target.pool[positions],(len(weights),1,1))
        lookup={int(s):j for j,s in enumerate(target.sites)}
        cols=[(j,lookup[int(s)]) for j,s in enumerate(positions) if int(s) in lookup]
        if cols:
            out,profile=map(np.array,zip(*cols))
            probability[:,out]=np.einsum('nk,kmb->nmb',weights,target.profiles[:,profile],optimize=True)
        return dict(sites=positions,probabilities=probability,unit_weights=weights)


def fit_global(x,y,*,left_config=None,right_config=None,penalty=.1,seed=1):
    a=fit_dictionary(x,seed=seed,**(left_config or {}));b=fit_dictionary(y,seed=seed+1,**(right_config or {}))
    w,opt=fit_coupling(a.evidence(x)['posterior'],b.evidence(y)['posterior'],a.weights,b.weights,penalty=penalty)
    return GlobalCoupling(a,b,w,penalty,opt)


def select_dictionaries(x,*,candidates=((0,2.),(1,2.),(2,2.),(4,2.),(6,2.),(8,2.),(4,10.),(8,10.)),
                        seed=1,folds=3,starts=3):
    """Source-only whole-material prediction selects dictionary complexity."""
    x=_dna(x)
    if folds<2 or len(x)-int(np.ceil(len(x)/folds))<4 or not len(candidates):
        raise ValueError('At least four inner training materials, >=2 folds and nonempty dictionary candidates required')
    order=np.random.default_rng(seed).permutation(len(x));scores=np.empty((len(x),len(candidates)));fits=[]
    for f in range(folds):
        test=np.sort(order[f::folds]);train=np.setdiff1d(np.arange(len(x)),test)
        row=[]
        for j,(k,tau) in enumerate(candidates):
            model=fit_dictionary(x[train],units=min(k,len(train)-1),tau=tau,seed=seed+f,starts=starts)
            scores[test,j]=model.evidence(x[test])['log_density'];row.append(model)
        fits.append(dict(train=train,test=test,models=row))
    best=int(np.argmax(scores.mean(0)))
    k,tau=candidates[best]
    return dict(units=min(k,len(x)-1),tau=tau,starts=starts),dict(selected=best,candidates=[list(c) for c in candidates],
        mean_log_density=scores.mean(0).tolist(),score=scores),fits


def select_global(x,y,*,seed=1,candidates=None,penalties=(.01,.1,1.,10.,np.inf),folds=3,starts=3):
    """Nested training selection; external test materials never enter fits."""
    x,y=_dna(x),_dna(y)
    if len(x)!=len(y):raise ValueError('Paired source DNA required')
    kwargs=dict(seed=seed,folds=folds,starts=starts)
    if candidates is not None:kwargs['candidates']=candidates
    ca,sa,fa=select_dictionaries(x,**kwargs);cb,sb,fb=select_dictionaries(y,**kwargs)
    scores=np.empty((len(x),len(penalties)))
    for f in range(folds):
        train,test=fa[f]['train'],fa[f]['test'];left=fa[f]['models'][sa['selected']];right=fb[f]['models'][sb['selected']]
        assert np.array_equal(train,fb[f]['train'])
        a=left.evidence(x[train])['posterior'];b=right.evidence(y[train])['posterior']
        for j,penalty in enumerate(penalties):
            w,opt=fit_coupling(a,b,left.weights,right.weights,penalty=penalty)
            model=GlobalCoupling(left,right,w,penalty,opt)
            scores[test,j]=model.infer(x[test],y[test])['association_gain']
    best=int(np.argmax(scores.mean(0)))
    model=fit_global(x,y,left_config=ca,right_config=cb,penalty=penalties[best],seed=seed)
    return model,dict(left={k:v for k,v in sa.items() if k!='score'},right={k:v for k,v in sb.items() if k!='score'},
        penalties=[None if np.isinf(p) else float(p) for p in penalties],
        coupling_scores=scores.mean(0).tolist(),selected_penalty=best,inner_scores=scores)


def save_global(path,model):
    import json
    np.savez_compressed(path,left_sites=model.left.sites,left_pool=model.left.pool,left_profiles=model.left.profiles,left_weights=model.left.weights,
        right_sites=model.right.sites,right_pool=model.right.pool,right_profiles=model.right.profiles,right_weights=model.right.weights,
        coupling=model.coupling,penalty=model.penalty,left_config=json.dumps(model.left.config),right_config=json.dumps(model.right.config),optimization=json.dumps(model.optimization))


def load_global(path):
    import json
    with np.load(path) as z:
        a=SourceDictionary(z['left_sites'],z['left_pool'],z['left_profiles'],z['left_weights'],json.loads(str(z['left_config'])))
        b=SourceDictionary(z['right_sites'],z['right_pool'],z['right_profiles'],z['right_weights'],json.loads(str(z['right_config'])))
        return GlobalCoupling(a,b,z['coupling'],float(z['penalty']),json.loads(str(z['optimization'])))
