"""Dense weak-signal contrast factors and genealogy-level robust prediction.

Candidate discovery is unlabelled. All variable sites enter a shrinkage
profile. A symmetric latent locus-departure channel bounds the contribution
of any one inherited block. Sparse diagnostics are distilled after discovery.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logsumexp
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from .local_components import pairwise_distances
from .locus_units import observations


def robust_locus_ratio(ratio,departure):
    if not departure:return ratio
    return (np.logaddexp(np.log1p(-departure)+ratio,np.log(departure))
            -np.logaddexp(np.log1p(-departure),np.log(departure)+ratio))


def crossed_predictive_gain(fgq,bgq,blocks,members,departure,partitions=8):
    """Crossed row/locus prediction of observed DNA, with no unit-name targets.

    fgq/bgq are delete-one-row log densities relative to the same pooled
    predictor. Discovery-side loci infer unit membership; disjoint loci are
    scored by the resulting mixture predictive density. The held row's own
    foreground/background indicator never serves as a prediction target.
    """
    members=np.asarray(members);n,c,m=fgq.shape
    unique=np.unique(blocks)
    if len(unique)<2:
        # A single source provides within-source pattern prediction, not
        # independent-locus unit evidence. The locus null is then invariant.
        score=robust_locus_ratio(fgq-bgq,departure).sum(axis=-1).T
        return .5*((-np.logaddexp(0.,-score)*members).sum(axis=1)/members.sum(axis=1)
                   +(-np.logaddexp(0.,score)*~members).sum(axis=1)/(~members).sum(axis=1))+np.log(2)
    f=np.stack([fgq[:,:,blocks==b].sum(axis=-1) for b in unique],axis=-1)
    z=np.stack([bgq[:,:,blocks==b].sum(axis=-1) for b in unique],axis=-1)
    if departure:
        fg=np.logaddexp(np.log1p(-departure)+f,np.log(departure)+z)
        bg=np.logaddexp(np.log1p(-departure)+z,np.log(departure)+f)
    else:fg,bg=f,z
    prior=(members.sum(axis=1)[None,:]-members.T+.5)/n
    log_prior=np.log(prior)-np.log1p(-prior)
    rng=np.random.default_rng(1029);scores=[]
    for _ in range(partitions):
        a=np.zeros(len(unique),bool);a[rng.choice(len(unique),max(1,len(unique)//2),replace=False)]=True
        for discovery in [a,~a]:
            logit=log_prior+(fg[:,:,discovery]-bg[:,:,discovery]).sum(axis=-1)
            lf=-np.logaddexp(0.,-logit);lb=-np.logaddexp(0.,logit)
            prediction=np.logaddexp(lf+fg[:,:,~discovery].sum(axis=-1),lb+bg[:,:,~discovery].sum(axis=-1))
            scores.append(prediction.mean(axis=0))
    return np.mean(scores,axis=0)


@dataclass
class DenseContrast:
    members: np.ndarray
    sites: np.ndarray
    blocks: np.ndarray
    foreground: np.ndarray
    background: np.ndarray
    tau: float
    departure: float
    score: float
    loo_site_ratio: np.ndarray

    def evidence(self,x,sites=None):
        a=np.asarray(x)[:,self.sites];o=observations(a)
        chosen=np.ones(len(self.sites),bool) if sites is None else np.isin(self.sites,sites)
        ratio=np.log(self.foreground)-np.log(self.background)
        per_site=np.einsum('nmb,mb->nm',o,ratio,optimize=True)
        per_block=np.stack([per_site[:,(self.blocks==b)&chosen].sum(axis=1) for b in np.unique(self.blocks)],axis=1)
        calls=np.stack([(a[:,(self.blocks==b)&chosen]<4).sum(axis=1) for b in np.unique(self.blocks)],axis=1)
        robust=robust_locus_ratio(per_block,self.departure)
        return robust.sum(axis=1),calls,robust

    def predict(self,x,sites=None,threshold=np.log(3)):
        score,calls,local=self.evidence(x,sites)
        total=calls.sum(axis=1)
        decision=np.where(total>=2,np.where(score>=threshold,1,np.where(score<=-threshold,0,-1)),-1)
        return decision,score,local


def fit_contrast(x,members,blocks=None,*,tau=2.,departure=.2):
    x=np.asarray(x,np.uint8);members=np.asarray(members,bool)
    if members.sum()<2 or (~members).sum()<2:return None
    o=observations(x);counts=o.sum(axis=0)
    active=np.flatnonzero((counts>0).sum(axis=1)>1)
    if not len(active):return None
    o=o[:,active]
    original=np.zeros(x.shape[1],int) if blocks is None else np.asarray(blocks)
    _,b=np.unique(original[active],return_inverse=True)
    q=counts[active]+.01;q/=q.sum(axis=1)[:,None]
    fg=o[members].sum(axis=0);bg=o[~members].sum(axis=0)
    p=(fg+tau*q)/(fg.sum(axis=1)[:,None]+tau)
    z=(bg+tau*q)/(bg.sum(axis=1)[:,None]+tau)
    loo=np.zeros((len(x),len(active)))
    fgq=np.zeros_like(loo);bgq=np.zeros_like(loo)
    for i in range(len(x)):
        f=fg-o[i] if members[i] else fg
        g=bg if members[i] else bg-o[i]
        qi_pool=f+g+.01;qi_pool/=qi_pool.sum(axis=1)[:,None]
        pi=(f+tau*qi_pool)/(f.sum(axis=1)[:,None]+tau)
        qi=(g+tau*qi_pool)/(g.sum(axis=1)[:,None]+tau)
        loo[i]=np.sum(o[i]*(np.log(pi)-np.log(qi)),axis=1)
        fgq[i]=np.sum(o[i]*(np.log(pi)-np.log(qi_pool)),axis=1)
        bgq[i]=np.sum(o[i]*(np.log(qi)-np.log(qi_pool)),axis=1)
        tied=((f+g)>0).sum(axis=1)<2
        loo[i,tied]=0.;fgq[i,tied]=0.;bgq[i,tied]=0.
    block_llr=np.stack([loo[:,b==j].sum(axis=1) for j in np.unique(b)],axis=1)
    llr=robust_locus_ratio(block_llr,departure).sum(axis=1)
    log_pos=-np.logaddexp(0.,-llr);log_neg=-np.logaddexp(0.,llr)
    gain=crossed_predictive_gain(fgq[:,None,:],bgq[:,None,:],b,members[None,:],departure)[0]
    return DenseContrast(members.copy(),active,b,p,z,tau,departure,float(gain),loo)


def propose_sets(x,blocks=None,*,seed=1,bootstraps=12,proposal_mode='multi'):
    x=np.asarray(x,np.uint8);n=len(x);dictionary={};rng=np.random.default_rng(seed)
    def add(indices):
        membership=np.zeros(n,bool);membership[np.asarray(indices,int)]=True
        if 2<=membership.sum()<=n/2:
            dictionary.setdefault(np.packbits(membership).tobytes(),membership)
    def tree_sets(matrix):
        if matrix.shape[1]==0:return
        tree=linkage(squareform(pairwise_distances(matrix),checks=False),method='average')
        groups=[np.array([i]) for i in range(n)]
        for a,b,_,_ in tree:
            indices=np.r_[groups[int(a)],groups[int(b)]];groups.append(indices);add(indices)
    tree_sets(x)
    if proposal_mode=='distance':return list(dictionary.values())
    if proposal_mode=='legacy':
        from .local_components import discover
        return [c.members for c in discover(x)]
    blocks=np.zeros(x.shape[1],int) if blocks is None else np.asarray(blocks)
    unique=np.unique(blocks)
    for _ in range(bootstraps):
        if len(unique)>1:
            keep=rng.choice(unique,max(1,len(unique)//2),replace=False)
            cols=np.flatnonzero(np.isin(blocks,keep))
        else:cols=np.sort(rng.choice(x.shape[1],max(1,x.shape[1]//2),replace=False))
        tree_sets(x[:,cols])
    for j in range(x.shape[1]):
        called=x[:,j]<4
        states=np.bincount(x[called,j],minlength=4)
        if (states>=2).sum()<2:continue
        for state in range(4):
            ids=np.flatnonzero(x[:,j]==state)
            if 2<=len(ids)<=called.sum()/2:add(ids)
    return list(dictionary.values())


def discover_dense(x,blocks=None,*,tau=2.,departure=.1,seed=1,bootstraps=6,max_components=30,min_members=3,proposal_mode='multi'):
    memberships=[mem for mem in propose_sets(x,blocks,seed=seed,bootstraps=bootstraps,proposal_mode=proposal_mode) if mem.sum()>=min_members]
    result=fit_many(x,memberships,blocks,tau=tau,departure=departure)
    result.sort(key=lambda c:(-c.score,tuple(np.flatnonzero(c.members))))
    selected=[]
    for c in result:
        if any((c.members & d.members).sum()/max(1,(c.members | d.members).sum())>=.8 for d in selected):continue
        selected.append(c)
        if len(selected)>=max_components:break
    return selected


def fit_many(x,memberships,blocks=None,*,tau=2.,departure=.1):
    """Vectorized exact equivalent of fit_contrast for many candidate sets."""
    if not memberships:return []
    x=np.asarray(x,np.uint8);mem=np.stack(memberships);o=observations(x);total=o.sum(axis=0)
    active=np.flatnonzero((total>0).sum(axis=1)>1)
    if not len(active):return []
    o=o[:,active];total=total[active]
    original=np.zeros(x.shape[1],int) if blocks is None else np.asarray(blocks)
    _,b=np.unique(original[active],return_inverse=True)
    q=total+.01;q/=q.sum(axis=1)[:,None]
    fg=np.einsum('cn,nmb->cmb',mem.astype(float),o,optimize=True);bg=total[None]-fg
    p=(fg+tau*q[None])/(fg.sum(axis=-1)[:,:,None]+tau)
    z=(bg+tau*q[None])/(bg.sum(axis=-1)[:,:,None]+tau)
    loo=np.zeros((len(x),len(mem),len(active)))
    fgq=np.zeros_like(loo);bgq=np.zeros_like(loo)
    for i in range(len(x)):
        f=fg-mem[:,i,None,None]*o[i,None];g=bg-(~mem[:,i,None,None])*o[i,None]
        qi_pool=total-o[i]+.01;qi_pool/=qi_pool.sum(axis=-1)[:,None]
        pi=(f+tau*qi_pool[None])/(f.sum(axis=-1)[:,:,None]+tau)
        qi=(g+tau*qi_pool[None])/(g.sum(axis=-1)[:,:,None]+tau)
        loo[i]=np.sum(o[i,None]*(np.log(pi)-np.log(qi)),axis=-1)
        fgq[i]=np.sum(o[i,None]*(np.log(pi)-np.log(qi_pool[None])),axis=-1)
        bgq[i]=np.sum(o[i,None]*(np.log(qi)-np.log(qi_pool[None])),axis=-1)
        tied=((total-o[i])>0).sum(axis=-1)<2
        loo[i,:,tied]=0.;fgq[i,:,tied]=0.;bgq[i,:,tied]=0.
    ratios=np.stack([loo[:,:,b==j].sum(axis=-1) for j in np.unique(b)],axis=-1)
    llr=robust_locus_ratio(ratios,departure).sum(axis=-1).T
    lp=-np.logaddexp(0.,-llr);ln=-np.logaddexp(0.,llr)
    scores=crossed_predictive_gain(fgq,bgq,b,mem,departure)
    return [DenseContrast(m.copy(),active,b,p[k],z[k],tau,departure,float(scores[k]),loo[:,k]) for k,m in enumerate(mem)]


def permute_loci(x,blocks,rng,strata=None):
    """Shuffle whole inherited blocks, preserving their internal site patterns.

    Only rows with/without observations are exchanged with like availability,
    within the supplied study stratum. No new nucleotide is manufactured.
    """
    x=np.asarray(x);y=x.copy()
    strata=np.zeros(len(x),int) if strata is None else np.asarray(strata)
    for block in np.unique(blocks):
        cols=np.flatnonzero(blocks==block);called=(x[:,cols]<4).sum(axis=1)
        # Separate absent, short, medium, long assays to preserve coarse masks.
        bin_id=np.digitize(called/max(1,len(cols)),[1e-12,.4,.8])
        for s in np.unique(strata):
            for g in np.unique(bin_id):
                ids=np.flatnonzero((strata==s)&(bin_id==g))
                if len(ids)>1:y[np.ix_(ids,cols)]=x[np.ix_(rng.permutation(ids),cols)]
    return y


def calibrate_dense(x,blocks,models,*,permutations=99,strata=None,seed=1,**kwargs):
    rng=np.random.default_rng(seed);null=[]
    for j in range(permutations):
        y=permute_loci(x,blocks,rng,strata)
        found=discover_dense(y,blocks,seed=seed+1000,**kwargs)
        null.append(max((m.score for m in found),default=-np.inf))
    p=np.array([(1+np.sum(np.asarray(null)>=m.score))/(permutations+1) for m in models])
    return p,np.asarray(null)


def size_bin(members):
    return int(np.floor(np.log2(np.sum(members))))


def calibrate_size_adaptive(x,blocks,models,*,reference=99,permutations=99,
                            strata=None,seed=1,discovery_seed=1,**kwargs):
    """Two independent permutation batches calibrate size and the full scan.

    First transform scores using size-bin null maxima; then calibrate the
    maximum transformed score across all bins using an independent batch.
    This prevents tiny chance groups from setting the detection threshold for
    every larger unit. The same discovery pipeline is rerun for each null.
    """
    bins=np.arange(1,int(np.floor(np.log2(max(3,len(x)//2))))+1)
    rng=np.random.default_rng(seed);null=np.full((reference+permutations,len(bins)),-np.inf)
    for j in range(len(null)):
        y=permute_loci(x,blocks,rng,strata)
        found=discover_dense(y,blocks,seed=discovery_seed,**kwargs)
        for k,g in enumerate(bins):
            null[j,k]=max((m.score for m in found if size_bin(m.members)==g),default=-np.inf)
    ref=null[:reference];test=null[reference:]
    standardized=np.zeros_like(test)
    for k in range(len(bins)):
        tail=(1+(ref[:,k,None]>=test[None,:,k]).sum(axis=0))/(reference+1)
        standardized[:,k]=-np.log(tail)
    test_max=standardized.max(axis=1)
    pvalues=[]
    for m in models:
        k=int(np.flatnonzero(bins==size_bin(m.members))[0])
        tail=(1+np.sum(ref[:,k]>=m.score))/(reference+1)
        value=-np.log(tail)
        pvalues.append((1+np.sum(test_max>=value))/(permutations+1))
    return np.asarray(pvalues),{'bins':bins.tolist(),'reference_maxima':ref.tolist(),
                               'test_maxima':test.tolist(),'normalized_test_maxima':test_max.tolist()}


def stability_dense(x,blocks,models,*,replicates=50,seed=1,row_fraction=.8,**kwargs):
    rng=np.random.default_rng(seed);hits=np.zeros(len(models));eligible=np.zeros(len(models))
    blocks=np.asarray(blocks);unique=np.unique(blocks)
    for rep in range(replicates):
        rows=np.sort(rng.choice(len(x),max(5,int(len(x)*row_fraction)),replace=False))
        chosen=rng.choice(unique,max(1,int(len(unique)*.8)),replace=False)
        cols=np.flatnonzero(np.isin(blocks,chosen))
        found=discover_dense(x[np.ix_(rows,cols)],blocks[cols],seed=seed+1000,**kwargs)
        for k,m in enumerate(models):
            target=m.members[rows]
            if target.sum()<3 or (~target).sum()<2:continue
            eligible[k]+=1
            best=max(((target & d.members).sum()/max(1,(target | d.members).sum()) for d in found),default=0.)
            hits[k]+=best>=.75
    return [{'eligible':int(e),'frequency':float(h/e) if e else None} for h,e in zip(hits,eligible)]


def nonredundant_cores(models):
    """Keep transferable representatives; retain overlapping factors elsewhere.

    Prefer larger crossed predictive gain and suppress factors sharing at
    least half of the smaller core. This is a resolution rule for diagnostic
    representatives, not a forced assignment of every material.
    """
    kept=[]
    for m in sorted(models,key=lambda c:(-c.score,tuple(np.flatnonzero(c.members)))):
        if not any((m.members & c.members).sum()/min(m.members.sum(),c.members.sum())>=.5 for c in kept):kept.append(m)
    return kept


def distill_contrast(model,max_sites=64,one_se=True):
    n,m=model.loo_site_ratio.shape
    selected=[];remaining=list(range(m));current=np.zeros((n,int(model.blocks.max()+1)))
    history=[];targets=np.where(model.members,1.,-1.)
    w=np.where(model.members,.5/model.members.sum(),.5/(~model.members).sum())
    for _ in range(min(max_sites,m)):
        candidates=[]
        for j in remaining:
            changed=current.copy();changed[:,model.blocks[j]]+=model.loo_site_ratio[:,j]
            score=robust_locus_ratio(changed,model.departure).sum(axis=1)
            loss=np.logaddexp(0.,-targets*score)
            candidates.append((float(w@loss),j,loss))
        mean,j,loss=min(candidates,key=lambda t:t[0])
        selected.append(j);remaining.remove(j);current[:,model.blocks[j]]+=model.loo_site_ratio[:,j]
        history.append((mean,float(np.std(loss,ddof=1)/np.sqrt(n))))
    if not selected:return np.array([],int),history
    optimum=int(np.argmin([h[0] for h in history]))
    if one_se:
        threshold=history[optimum][0]+history[optimum][1]
        optimum=next(k for k,h in enumerate(history) if h[0]<=threshold)
    return model.sites[np.array(selected[:optimum+1])],history


def distill_predictive(model,*,max_sites=128,dropouts=24,drop_probability=.2,
                       kl_tolerance=.005,seed=1):
    """Preserve OOF full-model predictions under whole-locus dropout.

    Target probabilities come from delete-one-row full-site evidence, not the
    in-sample hard grouping. Stop at a predictive KL tolerance rather than
    selecting an arbitrary number of strong SNPs. All masks are training-only.
    """
    ratio=model.loo_site_ratio;n,m=ratio.shape;l=int(model.blocks.max()+1)
    rng=np.random.default_rng(seed)
    masks=(rng.random((dropouts,l))>=drop_probability).astype(float)
    masks[0]=1.
    full_blocks=np.stack([ratio[:,model.blocks==b].sum(axis=1) for b in range(l)],axis=1)
    full_scores=robust_locus_ratio(full_blocks,model.departure)@masks.T
    target=expit(full_scores)
    w=np.where(model.members,.5/model.members.sum(),.5/(~model.members).sum())
    entropy=-(target*np.log(np.maximum(target,1e-300))+(1-target)*np.log(np.maximum(1-target,1e-300)))
    constant=float(np.sum(w[:,None]*entropy)/dropouts)
    current=np.zeros((n,l));total=np.zeros((n,dropouts))
    remaining=np.arange(m);selected=[];history=[]
    for step in range(min(max_sites,m)):
        b=model.blocks[remaining]
        old=robust_locus_ratio(current[:,b],model.departure)
        new=robust_locus_ratio(current[:,b]+ratio[:,remaining],model.departure)
        proposal=total[:,:,None]+(new-old)[:,None,:]*masks[:,b][None,:,:]
        loss=np.logaddexp(0.,proposal)-target[:,:,None]*proposal
        mean=np.sum(w[:,None,None]*loss,axis=(0,1))/dropouts-constant
        k=int(np.argmin(mean));j=int(remaining[k]);selected.append(j)
        delta=new[:,k]-old[:,k]
        total+=delta[:,None]*masks[:,b[k]][None,:]
        current[:,b[k]]+=ratio[:,j]
        history.append(float(max(mean[k],0.)))
        remaining=np.delete(remaining,k)
        if len(selected)>=2 and mean[k]<=kl_tolerance:break
    return model.sites[np.array(selected,int)],history
