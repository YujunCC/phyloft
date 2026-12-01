"""Experimental ROEF-guided, inheritance-block-aware local history model.

ROEF proposes material contexts; original DNA alone scores histories. Every
inherited block has one latent gene topology. The local history layer uses
MSC quartet topology probabilities and a two-parent mixture. Sequence branch
lengths have a separate exchangeable JC prior: this is a topology-level
history approximation, not the full timed MSC-M kernel of v29.1.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import qmc
from scipy.special import roots_laguerre, roots_legendre
from .migration_field import partial_patterns as pp
from .migration_field.geometry_search import PERMUTATIONS
from .migration_field.source_quartet import LENGTH_MAP
from .migration_field.fourier_quartet import COEFFICIENTS


@dataclass
class InheritedBlock:
    name: str
    dna: np.ndarray
    group: str
    coalescent_scale: float = 1.

    def __post_init__(self):
        a=np.asarray(self.dna)
        if a.ndim!=2 or not a.size or not np.isin(a,[0,1,2,3,4]).all():
            raise ValueError('Nonempty material x aligned DNA, ACGT 0..3 and unknown 4 required')
        if not self.name or not self.group or not np.isfinite(self.coalescent_scale) or self.coalescent_scale<=0:
            raise ValueError('Named inherited group and positive coalescent scale required')
        self.dna=a.astype(np.uint8,copy=False)


def merge_blocks(blocks):
    """Fragments of the same inherited block are concatenated before scoring."""
    if not blocks or len({len(b.dna) for b in blocks})!=1:
        raise ValueError('At least one block and matching material rows required')
    groups={}
    for b in blocks: groups.setdefault(b.group,[]).append(b)
    result=[]
    for group,parts in groups.items():
        if len({b.coalescent_scale for b in parts})!=1:
            raise ValueError('Fragments of one block must use the same coalescent scale')
        result.append(InheritedBlock('+'.join(b.name for b in parts),
            np.concatenate([b.dna for b in parts],axis=1),group,parts[0].coalescent_scale))
    return result


def dna_scale(dna):
    """Exchangeable empirical-Bayes branch scale shared by all local histories."""
    a=np.asarray(dna);differences=called=0
    for i,j in combinations(range(len(a)),2):
        ok=(a[i]<4)&(a[j]<4)
        called+=int(ok.sum());differences+=int(((a[i]!=a[j])&ok).sum())
    p=differences/max(called,1)
    return float(max(1e-5,-.375*np.log(max(1-p/.75,1e-4))))


def jc_observation_library(scale,power=10,seed=361101):
    """Positive common-random branch prior; symmetric under tip permutations."""
    u=qmc.Sobol(5,scramble=True,seed=seed).random_base2(power)
    draws=-np.log(np.maximum(u,1e-15))
    symmetry=[]
    for left in ((0,1),(1,0)):
        for right in ((2,3),(3,2)):
            for order in ((*left,*right,4),(*right,*left,4)):
                symmetry.append(draws[:,order])
    draws=np.concatenate(symmetry)
    # All four pendants have the same prior. Internal/terminal relative scales
    # are integrated, with no observed topology used to construct the prior.
    distributions=[]
    for internal_factor in (.25,1.,4.):
        edges=draws*scale
        edges[:,4]*=internal_factor
        p=np.exp(-4/3*(edges@LENGTH_MAP.T))@COEFFICIENTS
        if p.min() < -1e-10: raise ArithmeticError('Invalid JC Fourier probabilities')
        p=np.maximum(p,1e-300)
        distributions.append(np.log(np.maximum(p@pp.MARGINAL_MAP.T,1e-300)))
    return np.concatenate(distributions)


def block_log_evidence(blocks,quartets,power=10,seed=361101):
    blocks=merge_blocks(blocks)
    qq=np.asarray(quartets,int)
    n=len(blocks[0].dna)
    if qq.ndim!=2 or qq.shape[1]!=4 or any(len(set(q))!=4 or min(q)<0 or max(q)>=n for q in qq):
        raise ValueError('Distinct valid four-material contexts required')
    output=np.zeros((len(qq),len(blocks),3))
    scales=[]
    for l,b in enumerate(blocks):
        scale=dna_scale(b.dna);scales.append(scale)
        library=jc_observation_library(scale,power,seed)
        counts=np.stack([pp.pattern_counts(b.dna[q][None])[0] for q in qq])
        for t,perm in enumerate(PERMUTATIONS):
            c=pp.permute_counts(counts,perm)
            unique,inv=np.unique(c,axis=0,return_inverse=True)
            output[:,l,t]=(logsumexp(unique@library.T,axis=1)-np.log(len(library)))[inv]
    return output,dict(groups=[b.group for b in blocks],names=[b.name for b in blocks],
        coalescent_scales=[b.coalescent_scale for b in blocks],branch_scales=scales,
        power=power,seed=seed,independent_blocks=len(blocks),
        observation='One latent topology and branch-length draw for each complete inherited block')


def history_library(scales,order=9):
    """MSC topology marginals plus an unordered two-parent history family."""
    scales=np.asarray(scales,float)
    if scales.ndim!=1 or not len(scales) or np.any(scales<=0): raise ValueError('Positive block scales required')
    # If delta ~ Exponential(1), x=exp(-delta) is exactly Uniform(0,1).
    # Integrating on x resolves narrow tree likelihoods near short branches;
    # a coarse Laguerre delta grid can spuriously favor a flexible network.
    xx,ww=roots_legendre(order);gamma=(xx+1)/2;gw=ww/2
    delta=-np.log(gamma);dw=gw
    tx,tw=roots_legendre(max(48,order*4));tree_delta=-np.log((tx+1)/2);tree_w=tw/2
    families=[];prob=[];weights=[];coordinates=[]
    families.append(dict(kind='unresolved',parents=[]))
    prob.append(np.full((len(scales),3),1/3));weights.append(np.log(.25))
    coordinates.append((0.,0.,0.))
    def msc(t,d):
        e=np.exp(-scales*d)
        return e[:,None]/3+(1-e[:,None])*np.eye(3)[t]
    for t in range(3):
        family=len(families);families.append(dict(kind='tree',parents=[t]))
        for d,w in zip(tree_delta,tree_w):
            prob.append(msc(t,d));weights.append(np.log(.5/3*w))
            coordinates.append((d,0.,0.))
    for a,b in combinations(range(3),2):
        family=len(families);families.append(dict(kind='two_parent',parents=[a,b]))
        for da,wa in zip(delta,dw):
            for db,wb in zip(delta,dw):
                for g,wg in zip(gamma,gw):
                    prob.append((1-g)*msc(a,da)+g*msc(b,db))
                    weights.append(np.log(.25/3*wa*wb*wg));coordinates.append((da,db,g))
    family_ids=np.r_[0,np.repeat(np.arange(1,4),len(tree_delta)),np.repeat(np.arange(4,7),order**3)]
    return dict(probabilities=np.array(prob),logweights=np.array(weights),family_ids=family_ids,
        coordinates=np.array(coordinates),families=families,order=order)


def infer_local_history(log_evidence,scales=None,order=9):
    ell=np.asarray(log_evidence,float)
    if ell.ndim!=2 or ell.shape[1]!=3 or np.any(~np.isfinite(ell)):
        raise ValueError('Finite inherited-block x three-topology log evidence required')
    scales=np.ones(len(ell)) if scales is None else np.asarray(scales,float)
    if scales.shape!=(len(ell),): raise ValueError('One coalescent scale per inherited block required')
    lib=history_library(scales,order)
    centered=ell-ell.max(1,keepdims=True)
    conditional=np.log(np.maximum(np.einsum('hlg,lg->hl',lib['probabilities'],np.exp(centered)),1e-300))
    logpost=conditional.sum(1)+lib['logweights'];evidence=logsumexp(logpost);post=np.exp(logpost-evidence)
    mass=np.bincount(lib['family_ids'],weights=post,minlength=7)
    prior=np.bincount(lib['family_ids'],weights=np.exp(lib['logweights']),minlength=7)
    family_log_evidence=np.log(np.maximum(mass,1e-300))-np.log(prior)+evidence
    null=logsumexp(family_log_evidence[:4]+np.log(prior[:4]/.75))
    alternative=logsumexp(family_log_evidence[4:]-np.log(3.))
    normalized_gene=np.einsum('h,hlg->lg',post,lib['probabilities'])
    observations=softmax(ell,axis=1)
    # A gene topology is updated by both its observed source and the fitted
    # history; this is the feedback from historical context to source links.
    gene_given_history=lib['probabilities']*np.exp(centered)[None]
    gene_given_history/=gene_given_history.sum(-1,keepdims=True)
    updated=np.einsum('h,hlg->lg',post,gene_given_history)
    families=[]
    for i,description in enumerate(lib['families']):
        selected=lib['family_ids']==i;w=post[selected]/max(mass[i],1e-300)
        record=dict(**description,mass=float(mass[i]),prior_mass=float(prior[i]),
                    parameter_mean=(w@lib['coordinates'][selected]).tolist(),
                    log_evidence=float(family_log_evidence[i]+ell.max(1).sum()))
        families.append(record)
    return dict(independent_blocks=len(ell),families=families,
        tree_mass=float(mass[1:4].sum()),unresolved_mass=float(mass[0]),two_parent_mass=float(mass[4:].sum()),
        log_bayes_two_parent=float(alternative-null),gene_source_support=observations.tolist(),
        history_updated_source_support=updated.tolist(),expected_gene_probabilities=normalized_gene.tolist(),
        log_evidence=float(evidence+ell.max(1).sum()),
        model='MSC quartet topology layer with independent two-parent inheritance per block',
        history_scope='Unrooted parental relationships and lineage-sorting scale; parent orientation and calendar time unassigned')


def predictive_affinity(model,x,target):
    """Use the actual ROEF-DR predictive distribution to propose contexts."""
    from .dual_residual import predictive_marginal
    prediction=predictive_marginal(model,x)
    sites=prediction['sites'];p=prediction['probabilities'];y=np.asarray(target)[:,sites]
    o=np.eye(4)[np.minimum(y,3)]*(y<4)[...,None]
    pool=(o.sum(0)+.5)/(o.sum((0,2))[:,None]+2.)
    raw=np.einsum('imb,jmb->ij',np.log(np.maximum(p,1e-300)/pool[None]),o,optimize=True)
    called=(y<4).sum(1)
    raw/=np.maximum(called,1)[None]
    # A repeated target haplotype receives the same predictive score; no
    # arbitrary nearest-reference choice is made inside ties.
    sym=(raw+raw.T)/2
    np.fill_diagonal(sym,0.)
    return sym


def select_contexts(affinities,budget=100,seed=361103):
    """Cover learned neighbors and source changes, with uniform exploration."""
    aa=np.asarray(affinities,float)
    if aa.ndim!=3 or aa.shape[1]!=aa.shape[2] or np.any(~np.isfinite(aa)):
        raise ValueError('Source x material x material finite learned affinities required')
    n=aa.shape[1]
    if n<4 or budget<1: raise ValueError('At least four materials and a positive context budget required')
    rng=np.random.default_rng(seed)
    candidates={}
    scaled=[]
    for a in aa:
        b=a.copy();off=~np.eye(n,dtype=bool)
        b=(b-float(np.mean(b[off])))/max(float(np.std(b[off])),1e-8)
        np.fill_diagonal(b,-np.inf);scaled.append(b)
    scaled=np.array(scaled)
    def add(q,value):
        q=tuple(sorted(int(i) for i in q))
        if len(set(q))==4: candidates[q]=max(candidates.get(q,-np.inf),float(value))
    for i in range(n):
        nearby=set()
        for a in scaled: nearby.update(np.argsort(a[i])[-min(3,n-1):].tolist())
        nearby.discard(i)
        for pair in combinations(sorted(nearby),2):
            reference=scaled[:,i,list(pair)].mean(1)
            contrast=float(np.ptp(scaled[:,i,list(pair)],axis=0).sum())
            for k in rng.permutation(n):
                if k!=i and k not in pair:
                    add((i,*pair,int(k)),max(reference)+.5*contrast)
                    break
    # Keep a prespecified exploration fraction, including in a flat guide.
    exploration=max(1,budget//4)
    ranked=sorted(candidates,key=lambda q:(-candidates[q],q))
    selected=ranked[:max(0,budget-exploration)]
    total=n*(n-1)*(n-2)*(n-3)//24
    while len(selected)<min(budget,total):
        q=tuple(sorted(rng.choice(n,4,replace=False).tolist()))
        if q not in selected: selected.append(q)
    return np.array(selected,int)


def analyze(blocks,quartets,power=10,seed=361101,order=9):
    ell,metadata=block_log_evidence(blocks,quartets,power,seed)
    records=[]
    for q,e in zip(quartets,ell):
        records.append(dict(quartet=[int(i) for i in q],
            **infer_local_history(e,metadata['coalescent_scales'],order)))
    return dict(metadata=metadata,contexts=records,
        guidance='ROEF only selects contexts; original inherited DNA supplies history likelihood',
        factorization='One genealogy per inherited block; contexts are overlapping local analyses')
