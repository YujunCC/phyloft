"""Source-resolved, overlapping evidence atlas for classification assistance.

No taxonomic input is accepted here. Material evidence, known population
blocks, source neighborhoods and sparse diagnostic units remain distinct.
"""
import numpy as np
from dataclasses import replace
from .roef_connections import fit_connections,validate_dna
from .fast_local_components import discover_fast


def top_set(score, eligible, k=3):
    ids=np.flatnonzero(eligible & np.isfinite(score))
    if not len(ids):return np.empty(0,int)
    cut=np.sort(score[ids])[-min(k,len(ids))]
    return ids[score[ids]>=cut-1e-10]


def signature_bounds(component,x,threshold=np.log(9.)):
    """Exact score interval over every possible completion of missing bases.

    This certifies the diagnostic decision relative to the fitted signature;
    it is not a posterior or a biological ancestry confidence interval.
    """
    a=np.asarray(x)[:,component.sites];called=a<4
    llr=np.log(component.foreground/component.background)
    values=llr[np.arange(len(component.sites))[None],np.minimum(a,3)]
    score=np.where(called,values,0).sum(1)
    lower=score+np.where(called,0,llr.min(1)[None]).sum(1)
    upper=score+np.where(called,0,llr.max(1)[None]).sum(1)
    return dict(score=score,lower=lower,upper=upper,calls=called.sum(1),
        identified=(lower>=threshold)&(called.sum(1)>=2),
        compatible=(score>=threshold)&(lower<threshold)&(called.sum(1)>=2),
        excluded=(upper<=-threshold)&(called.sum(1)>=2))


def _units(x,positions,groups,maximum=40):
    # Existing scanner counts independent rows; one best-covered record per
    # provenance block is therefore used only for discovery. All observations
    # are classified afterwards, with explicit uncertainty for missing sites.
    reps=np.array([max(np.flatnonzero(groups==g),key=lambda i:int((x[i,positions]<4).sum()))
                   for g in np.unique(groups)],int)
    result=discover_fast(x[reps][:,positions],max_components=maximum,refine=True)
    keep=[]
    for c in result:
        c.sites=positions[c.sites];b=signature_bounds(c,x)
        if len(np.unique(groups[b['identified']]))<2:continue
        keep.append(replace(c,members=b['identified'],known=b['identified']|b['excluded']))
    return keep


def informative_neighbors(score,prior,eligible,k=3,minimum_lift=2.):
    """Separate predictive enrichment from an unresolved reference tie.

    Lift is posterior/prior within the actually comparable reference set.
    An identical likelihood for all references gives lift exactly one,
    regardless of sequence length or repeated sampling. It supplies no edge.
    """
    ids=np.flatnonzero(eligible & np.isfinite(score))
    lift=np.zeros(len(score))
    if not len(ids):return np.empty(0,int),np.empty(0,int),lift
    weight=prior[ids]/prior[ids].sum()
    rel=np.exp(score[ids]-np.max(score[ids]));normalizer=weight@rel
    lift[ids]=rel/normalizer
    top=top_set(score,eligible,k)
    return top[lift[top]>=minimum_lift],top,lift


def build_atlas(sources,ids,*,populations=None,sampling_blocks=None,reliable=None,replicates=64,seed=871106,
                minimum_bases=20,progress=None):
    """Keep source-only observations, all tied neighbors and overlapping units.

    Full-data edges are descriptive. Each stability vote predicts queries
    from populations excluded from that refit, with 20% columns also omitted.
    Population/site deletion tests reproducibility, not independent histories.
    """
    ids=list(map(str,ids));n=len(ids)
    if len(set(ids))!=n:raise ValueError('Unique material IDs required')
    groups=np.array(ids if populations is None else populations).astype(str)
    if groups.shape!=(n,):raise ValueError('One population identity per material required')
    sampling=groups.copy() if sampling_blocks is None else np.asarray(sampling_blocks).astype(str)
    if sampling.shape!=(n,):raise ValueError('One sampling block per material required')
    if any(len(set(sampling[groups==g]))!=1 for g in np.unique(groups)):
        raise ValueError('Every identity must belong to exactly one sampling block')
    arrays={s:validate_dna(x) for s,x in sources.items()}
    if not arrays or any(len(x)!=n for x in arrays.values()):raise ValueError('Sources must share material rows')
    result=dict(ids=ids,populations=groups.tolist(),sampling_blocks=sampling.tolist(),sources={},taxonomy_input=False,
        replicates=replicates,scope='Observed source connections and reproducible diagnostic units',
        stability_scope='Whole population blocks held out; training columns subsampled within source',
        neighborhood='Top three reference materials, retaining every tie; reciprocal status recorded')
    rng=np.random.default_rng(seed)
    for source,x in arrays.items():
        active=np.flatnonzero((x<4).sum(1)>=minimum_bases)
        if len(active)<4:
            result['sources'][source]=dict(active=active.tolist(),edges=[],units=[],status='too_few_observations');continue
        xa=x[active];g=groups[active];sample=sampling[active];pops=np.unique(sample)
        if len(pops)<4:
            result['sources'][source]=dict(active=active.tolist(),edges=[],units=[],heldout=[],folds=[],
                unresolved=[dict(query=int(i),references=[],maximum_lift=0.,reason='too_few_population_blocks',
                                 available_variable_sites=0) for i in active],status='too_few_population_blocks')
            continue
        safe=np.ones(x.shape[1],bool) if reliable is None else np.asarray(reliable[source],bool)
        model=fit_connections(xa,populations=g,reliable=safe)
        prediction=model.query(xa,budget=None,exclude_populations=g)
        scores=prediction['log_evidence'];base_sets=[];unresolved=[];lifts=[]
        for i in range(len(active)):
            eligible=(g!=g[i]) & (prediction['overlap'][i]>=2) & (scores[i]>0)
            chosen,tied,lift=informative_neighbors(scores[i],model.prior,eligible)
            base_sets.append(chosen);lifts.append(lift)
            if not len(chosen):
                unresolved.append(dict(query=int(active[i]),references=active[tied].tolist(),
                    maximum_lift=float(lift.max()),reason='insufficient_discrimination',
                    available_variable_sites=int((xa[i,model.sites]<4).sum())))
        candidates=_units(xa,np.flatnonzero(safe),g)
        unit_hits=np.zeros(len(candidates));unit_eligible=np.zeros(len(candidates),int)
        edge_hits=np.zeros((len(active),len(active)),int);edge_eligible=np.zeros_like(edge_hits)
        # Store genuine outer-query records for later external annotation.
        heldout=[];folds=[]
        for rep in range(replicates):
            trpop=rng.choice(pops,max(3,int(.8*len(pops))),replace=False)
            train=np.flatnonzero(np.isin(sample,trpop));test=np.flatnonzero(~np.isin(sample,trpop))
            folds.append(dict(rep=rep,train=active[train].tolist(),test=active[test].tolist()))
            cols=np.flatnonzero(safe)
            if len(cols)>1:cols=np.sort(rng.choice(cols,max(2,int(.8*len(cols))),replace=False))
            mask=np.zeros(x.shape[1],bool);mask[cols]=True
            m=fit_connections(xa[train],populations=g[train],reliable=mask)
            pred=m.query(xa[test],budget=None)
            for qi,i in enumerate(test):
                eligible=(pred['overlap'][qi]>=2) & np.isfinite(pred['log_evidence'][qi])
                edge_eligible[i,train[eligible]]+=1
                chosen,_,_=informative_neighbors(pred['log_evidence'][qi],m.prior,
                    eligible & (pred['log_evidence'][qi]>0))
                edge_hits[i,train[chosen]]+=1
                best=top_set(pred['log_evidence'][qi],eligible,k=1)
                heldout.append(dict(rep=rep,query=int(active[i]),references=active[train[best]].tolist(),
                    max_score=float(np.max(pred['log_evidence'][qi,eligible])) if eligible.any() else None))
            found=_units(xa[train],cols,g[train])
            for ci,c in enumerate(candidates):
                target=c.members[train];known=c.known[train]
                if (target&known).sum()<2 or ((~target)&known).sum()<2:continue
                unit_eligible[ci]+=1
                best=max(((target&d.members&known&d.known).sum()/max(1,((target|d.members)&known&d.known).sum())
                          for d in found),default=0.)
                unit_hits[ci]+=best>=.75
            if progress and (rep+1)%16==0:progress(f'{source}: {rep+1}/{replicates} population refits')
        edges=[]
        for i,neighbors in enumerate(base_sets):
            for j in neighbors:
                shared=(xa[i,model.sites]<4)&(xa[j,model.sites]<4)
                js=np.flatnonzero(shared)
                delta=np.log(model.emissions[j,js,xa[i,model.sites[js]]])-np.log(model.pool[js,xa[i,model.sites[js]]])
                order=np.argsort(-delta,kind='stable');positive=order[delta[order]>0][:8]
                features=[dict(column_0based=int(model.sites[js[z]]),state='ACGT'[int(xa[i,model.sites[js[z]]])],
                               contribution=float(delta[z])) for z in positive]
                count=int(edge_eligible[i,j]);hits=int(edge_hits[i,j])
                edges.append(dict(a=int(active[i]),b=int(active[j]),source=source,
                    score=float(scores[i,j]),shared_variable_sites=int(prediction['overlap'][i,j]),
                    relative_enrichment=float(lifts[i][j]),
                    positive_features=features,reciprocal=bool(i in base_sets[j]),
                    hits=hits,eligible=count,stability=hits/count if count else None,
                    tied_neighborhood_size=len(neighbors),
                    status='repeatable' if count>=8 and hits/count>=.8 else 'candidate'))
        units=[]
        for k,c in enumerate(candidates):
            count=int(unit_eligible[k]);rate=float(unit_hits[k]/count) if count else None
            bounds=signature_bounds(c,xa)
            units.append(dict(id=f'{source}-U{k+1:02}',source=source,members=active[c.members].tolist(),
                compatible_members=active[bounds['compatible']].tolist(),known=active[c.known].tolist(),
                population_count=len(np.unique(g[c.members])),
                evidence_bounds=[dict(material=int(active[i]),calls=int(bounds['calls'][i]),
                    score=float(bounds['score'][i]),lower=float(bounds['lower'][i]),upper=float(bounds['upper'][i]))
                    for i in np.flatnonzero(c.members|bounds['compatible'])],
                sites=c.sites.tolist(),foreground=c.foreground.tolist(),background=c.background.tolist(),
                score=c.score,eligible=count,stability=rate,
                status='repeatable' if count>=8 and rate>=.8 else 'candidate'))
        result['sources'][source]=dict(active=active.tolist(),reliable_sites=int(safe.sum()),
            variable_sites=len(model.sites),edges=edges,unresolved=unresolved,units=units,
            heldout=heldout,folds=folds,status='fitted')
    result['all_materials_retained']=len(result['ids'])
    return result
