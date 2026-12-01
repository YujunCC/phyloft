"""Coverage-first repair of the experimental one-event history search.

The latent-history model is unchanged. Every directed pair of disjoint,
non-outgroup backbone branches is initialized in a feasible time interval.
Linked-pair probabilities initialize nuisance parameters; complete-source
likelihood alone supplies the final fit and predictive selection.
"""
from dataclasses import dataclass,asdict,replace
import time
import numpy as np
import networkx as nx
from scipy.optimize import minimize
from scipy.special import logsumexp,comb
from .unified_history import (SourceBatch,UnifiedConfig,HistoryEngine,validate_batches,split_sources,
    build_scaffolds,fit_clock,refine,pulse_interval,relative_pulse,genealogy_relations,
    dictionary_relations,proposal_ranking,combine_observations,make_record)
from .stratified_rate_likelihood import StratifiedRateLikelihood
from .conditioned_rate_likelihood import ConditionedRateLikelihood
from .smooth_history_fit import joint_refine
from .coherent_history import rooted_trees,canonical
from .multiscale_contact import population_chart,history_record,restore_history,ContactEpoch
from .linked_sequence_batch import PopulationPulse,population_parent
from .shared_event_graph import history_graph,equivalent
from .population_contact_fit import PairCountData,LinkedPairObjective,select_regions
from .history_set import predictive_history_set,summarize_population_contacts
from .correlated_introgression import routing_weights


@dataclass(frozen=True)
class CoverageConfig:
    seed:int=862031
    pair_refine:int=10000
    source_refine:int=8
    source_sweeps:int=1
    precision_refine:int=1
    pair_iterations:int=25
    power:int=6
    evaluation_power:int=8
    replicates:int=2
    integration:str='conditioned'
    guide:str='dictionary'
    split:str='auto'
    few_source_penalty:float=2.
    validation_networks:int=24
    joint_iterations:int=35


class Engine(HistoryEngine):
    def __init__(self,batches,*,power,seeds,integration='stratified'):
        super().__init__(batches,power=power,seeds=seeds)
        if integration in ('stratified','conditioned'):
            factory=ConditionedRateLikelihood if integration=='conditioned' else StratifiedRateLikelihood
            self.engines=[[factory(b.partitions,scale=b.scale,
                relative_rates=b.relative_rates,power=power,seed=s,anchor_endpoints=True)
                for s in seeds] for b in batches]
        elif integration!='forward':raise ValueError('Known integration required')


def feasible_chart(c,recipient,donor,gap=None):
    """Enlarge only ancestral intervals needed to expose both contact edges."""
    n=len(c.ages)+1;lookup={int(m):i for i,m in enumerate(c.masks)}
    if recipient&donor or recipient not in lookup or donor not in lookup:
        raise ValueError('Disjoint existing backbone branches required')
    children={int(p):tuple(map(int,ch)) for ch,p in zip(c.children,c.parents)}
    parent={ch:p for p,cc in children.items() for ch in cc}
    a={i:0. for i in range(n)};a.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
    r,d=lookup[recipient],lookup[donor]
    if r not in parent or d not in parent:raise ValueError('Non-root contact edges required')
    gap=max(.08,.15*max(c.ages)) if gap is None else float(gap)
    lo=max(a[r],a[d]);floor=lo+gap
    a[parent[r]]=max(a[parent[r]],floor);a[parent[d]]=max(a[parent[d]],floor)
    for p in range(n,2*n-1):a[p]=max(a[p],max(a[ch] for ch in children[p])+.0001)
    return population_chart(c.tree,[a[p] for p in range(n,2*n-1)])


def structural_pool(scaffolds,outgroup):
    """Keep every pulse realization, including graph-equivalent time orders.

    A pulse has a zero-duration donor-to-hybrid edge. Which incoming parent
    supplies that instantaneous edge constrains the other node ages. Unmarked
    graph isomorphism must not eliminate these distinct parameter families.
    """
    pool=[];buckets={};representations=0
    for c,initial in scaffolds:
        masks=[int(m) for m in c.masks if not int(m)&(1<<outgroup)]
        for r in masks:
            for d in masks:
                if r&d:continue
                representations+=1
                graph=history_graph(c.tree,dict(recipient_mask=r,donor_mask=d))
                key=nx.weisfeiler_lehman_graph_hash(graph,node_attr='label',iterations=5)
                bucket=buckets.setdefault(key,[])
                prior=next((i for i,g in bucket if equivalent(g,graph)),None)
                other=feasible_chart(c,r,d)
                pulse=relative_pulse(other,PopulationPulse(r,d,.001),.5)
                index=len(pool);pool.append((other,pulse,initial))
                if prior is None:bucket.append((index,graph))
    return pool,dict(representations=representations,network_classes=sum(len(b) for b in buckets.values()),timed_families=len(pool))


def pulse_graph(c,event):
    """Graph with the instantaneous edge marked as part of the model."""
    g=history_graph(c.tree,event)
    nx.set_edge_attributes(g,False,'instantaneous')
    if event is not None:g.edges['donor','recipient']['instantaneous']=True
    return g


def same_pulse_family(a,b):
    return nx.is_isomorphic(a,b,node_match=lambda x,y:x['label']==y['label'],
                            edge_match=lambda x,y:x['instantaneous']==y['instantaneous'])


def pair_objective(batches):
    keys=tuple(sorted({(b.clock,b.scale) for b in batches}));index={k:i for i,k in enumerate(keys)}
    blocks=[np.concatenate([p[i] for p in b.partitions],axis=1) for b in batches for i in range(len(b.source_ids))]
    families=[index[b.clock,b.scale] for b in batches for _ in b.source_ids]
    data=PairCountData.from_blocks(blocks,families=families,scales=[k[1] for k in keys])
    obj=LinkedPairObjective(data,np.arange(data.observations),quadrature=24,rate_quadrature=9)
    return obj,keys


def pair_fit(obj,keys,classes,c,pulse,initial,maxiter=0):
    n=obj.n;num=len(classes);ci={k:i for i,k in enumerate(classes)}
    expansion=np.array([ci[k[0]] for k in keys]);children={int(p):tuple(map(int,ch)) for ch,p in zip(c.children,c.parents)}
    age={i:0. for i in range(n)};age.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
    gaps=[max(age[p]-max(age[ch] for ch in children[p]),.002) for p in range(n,2*n-1)]
    family_counts=np.bincount(obj.data.families,minlength=len(keys))
    class_counts=np.bincount(expansion,weights=family_counts,minlength=num)
    variance=np.where(class_counts>=8,np.asarray(initial['sigma'])**2,0.)
    x0=np.r_[gaps,np.log(initial['mu']),variance,.5,.35]
    bounds=[(.0001,12.)]*(n-1)+[(np.log(.00005),np.log(.3))]*num+[(0.,1.96) if count>=8 else (0.,0.) for count in class_counts]+[(.01,.99),(.001,.999)]
    best=None
    def make(x):
        h={i:0. for i in range(n)}
        for j,p in enumerate(range(n,2*n-1)):h[p]=max(h[ch] for ch in children[p])+x[j]
        chart=population_chart(c.tree,[h[p] for p in range(n,2*n-1)])
        p=relative_pulse(chart,pulse,x[-2]);mu=np.exp(x[n-1:n-1+num]);sigma=np.sqrt(x[n-1+num:n-1+2*num])
        return chart,p,mu,sigma
    def loss(x):
        nonlocal best
        try:
            chart,p,mu,sigma=make(x)
            if p is None:return 1e9
            epochs=(ContactEpoch(p.time,((p.recipient_mask,p.donor_mask,float(x[-1])),)),)
            value=obj.score(chart,epochs,mu[expansion],sigma[expansion])
        except ValueError:return 1e9
        if best is None or value>best[-1]:best=(chart,p,mu,sigma,float(x[-1]),float(value))
        return -value/max(len(obj.data.blocks),1)
    for frac in (.2,.5,.8):
        for gamma in (.2,.5,.8):
            x=x0.copy();x[-2:]=frac,gamma;loss(x)
    if maxiter:
        bc,bp,bm,bs,bg,bv=best
        aa={i:0. for i in range(n)};aa.update({int(p):float(t) for p,t in zip(bc.parents,bc.ages)})
        start=np.r_[[aa[p]-max(aa[ch] for ch in children[p]) for p in range(n,2*n-1)],np.log(bm),bs**2,
                    (bp.time-pulse_interval(bc,bp)[0])/np.ptp(pulse_interval(bc,bp)),bg]
        minimize(loss,start,method='L-BFGS-B',bounds=bounds,
                 options=dict(maxiter=maxiter,ftol=1e-9,gtol=1e-5,maxls=15,eps=1e-5))
    bc,bp,bm,bs,bg,bv=best
    return bc,bp,dict(mu=bm,sigma=bs,gamma=bg,rho=0.,weights=routing_weights(bp.recipient_mask.bit_count(),bg),
                     model='homogeneous',score=bv,pair_score=bv)


def record(c,p,f):
    # Preserve boundary fits during search: an unfitted graph is not a tree.
    degree=0 if p is None else p.recipient_mask.bit_count()
    return dict(history=history_record(c),event=None if p is None else dict(asdict(p),gamma=float(f['gamma'])),fit=f,
                complexity=0 if p is None else 2 if degree>=2 and f.get('rho',0)>1e-6 else 1)


def select_event_count(candidates,validation_scores):
    """Freeze one training winner per event count, then test one held-out pair.

    Validation selects between these two preselected fitted models. The size
    of the structural search library does not create extra validation tests.
    """
    best=[]
    for event in (False,True):
        ids=[i for i,r in enumerate(candidates) if bool(r['event'])==event]
        if ids:best.append(max(ids,key=lambda i:candidates[i]['fit']['score']))
    local,audit=select_regions(np.asarray(validation_scores)[best],[0 if candidates[i]['event'] is None else 1 for i in best])
    return best[local],dict(audit,rule='training_winner_per_event_count_then_one_paired_validation_comparison',
                           validation_competitors=best,structures_searched=len(candidates))


def posterior(engine,row):
    c,_=restore_history(row['history']);p=None if row['event'] is None else PopulationPulse(**row['event'])
    f=row['fit'];scores=[];posts=[];priors=[];esses=[];routes=[]
    for b,replicas in zip(engine.batches,engine.engines):
        clock=engine.class_index[b.clock];components=[];relations=[];prior=[];effective=[]
        degree=0 if p is None else p.recipient_mask.bit_count()
        for e in replicas:
            for j in range(degree+1):
                if hasattr(e,'basis_posterior'):
                    norm,rel,pr,eff=e.basis_posterior(c,f['mu'][clock],f['sigma'][clock],p,j)
                    components.append(norm+np.log(max(f['weights'][j],1e-300))-np.log(len(replicas)))
                    relations.append(rel);prior.append(pr);effective.append(eff)
                    continue
                if degree==0 or j in (0,degree):
                    parent=c if j==0 else population_parent(c,p.recipient_mask,p.donor_mask,p.time)
                    em,_,w=e.emissions(parent,f['mu'][clock],f['sigma'][clock])
                    cc,tt=e.support(parent)[:2]
                else:
                    em,rr,w=e.emissions(c,f['mu'][clock],f['sigma'][clock],p)
                    cc,tt=e.support(c,p)[:2];moved,stayed=rr.T;k=moved+stayed
                    w=w*np.exp2(k.astype(float))*comb(degree-k,j-moved)/comb(degree,j)
                with np.errstate(divide='ignore'):lw=np.log(w)-np.log(w.sum())
                joint=em+lw;norm=logsumexp(joint,axis=1);q=np.exp(joint-norm[:,None])
                rel=genealogy_relations(cc,tt).reshape(len(cc),-1)
                components.append(norm+np.log(max(f['weights'][j],1e-300))-np.log(len(replicas)))
                relations.append(q@rel);prior.append((w/w.sum())@rel);effective.append(1/np.sum(q*q,axis=1))
        component=np.array(components).T;norm=logsumexp(component,axis=1);resp=np.exp(component-norm[:,None])
        posts.append(np.einsum('rb,brk->rk',resp,np.array(relations)).reshape(-1,engine.materials,engine.materials))
        prior=np.array(prior).reshape(len(replicas),degree+1,-1).mean(0)
        priors.append(np.tile((f['weights']@prior).reshape(1,engine.materials,engine.materials),(len(b.source_ids),1,1)))
        esses.append(1/np.sum(resp*resp/np.array(effective).T,axis=1))
        routes.append(resp.reshape(len(b.source_ids),len(replicas),degree+1).sum(1));scores.append(norm)
    return dict(source_ids=engine.source_ids,source_scores=np.concatenate(scores),posterior=np.concatenate(posts),
                prior=np.concatenate(priors),effective_genealogies=np.concatenate(esses),routing_basis_posterior=np.concatenate(routes),
                functional='E[exp(-gene MRCA age) | source DNA, fitted common history; discrete paths summed]')


def fit(batches,*,material_ids=None,outgroup=None,config=None,guide_factory=None,progress=None):
    config=CoverageConfig() if config is None else config
    batches,n,source_ids=validate_batches(batches)
    if not 4<=n<=6:raise ValueError('Coverage search supports 4..6 terminal units; no automatic subsampling')
    if config.integration not in ('stratified','conditioned'):raise ValueError('This repaired entry requires summed discrete genealogy choices')
    if not 1<=config.power<=config.evaluation_power<=12 or config.replicates<1:raise ValueError('Valid integration settings required')
    if min(config.pair_refine,config.source_refine,config.validation_networks)<1 or min(config.source_sweeps,config.pair_iterations,config.precision_refine,config.joint_iterations)<0:
        raise ValueError('Positive candidate budgets and nonnegative iteration budgets required')
    outgroup=n-1 if outgroup is None else int(outgroup)
    labels=list(map(str,range(n))) if material_ids is None else list(map(str,material_ids))
    if not 0<=outgroup<n or len(labels)!=n or len(set(labels))!=n:raise ValueError('Valid outgroup and unique material IDs required')
    start=time.perf_counter();audit=[]
    cfg=UnifiedConfig(seed=config.seed,split=config.split)
    (training,validation,testing),split=split_sources(batches,cfg)
    train=Engine(training,power=config.power,seeds=[config.seed+11+i*302 for i in range(config.replicates)],integration=config.integration)
    def note(s):
        if progress:progress(s)
    note('Fitting all backbone initializations')
    scaffolds=build_scaffolds(training,train,outgroup)
    records=[record(c,None,f) for c,f in scaffolds]
    pool,coverage=structural_pool(scaffolds,outgroup)
    note(f'Exposing {len(pool)} pulse time families over {coverage["network_classes"]} network graph classes')
    guide=dictionary_relations(training,config.seed) if guide_factory is None else np.asarray(guide_factory(training),float)
    guide_scores=proposal_ranking(pool,guide,n,outgroup)
    obj,keys=pair_objective(training);pair_rows=[]
    for index,(c,p,initial) in enumerate(pool):
        c,p,f=pair_fit(obj,keys,train.classes,c,p,initial)
        pair_rows.append((c,p,f,index))
        audit.append(dict(stage='all_structures',index=index,history=history_record(c),event=asdict(p),pair_score=f['score'],guide_score=float(guide_scores[index])))
    pair_rows.sort(key=lambda r:r[2]['score'],reverse=True)
    # Preserve both an overall competitive set and coverage of recipient scale.
    chosen=pair_rows[:config.pair_refine]
    for degree in range(1,n-1):
        row=next((r for r in pair_rows if r[1].recipient_mask.bit_count()==degree),None)
        if row is not None and all(r[3]!=row[3] for r in chosen):chosen.append(row)
    fitted=[]
    for j,(c,p,f,index) in enumerate(chosen):
        c,p,f=pair_fit(obj,keys,train.classes,c,p,f,maxiter=config.pair_iterations)
        fitted.append((c,p,f,index))
        audit.append(dict(stage='pair_refined',index=index,history=history_record(c),event=asdict(p),pair_score=f['score']))
        note(f'Linked-pair geometry fit {j+1}/{len(chosen)}')
    for j,(c,p,f,index) in enumerate(fitted):
        for family in (('homogeneous','heterogeneous') if p.recipient_mask.bit_count()>1 else ('homogeneous',)):
            full=train.fit_point(c,p,f['mu'],f['sigma'],family)
            records.append(dict(record(c,p,full),structure_index=index))
        if (j+1)%10==0 or j+1==len(fitted):note(f'Complete-source structural screening {j+1}/{len(fitted)}')
    # Refine actual full-source competitors, without collapsing boundary fits.
    networks=sorted([r for r in records if r['event']],key=lambda r:r['fit']['score'],reverse=True)
    shortlist=[];seen=set()
    for r in networks:
        i=r['structure_index']
        if i in seen:continue
        seen.add(i);shortlist.append(r)
        if len(shortlist)>=config.source_refine:break
    tree_rows=sorted([r for r in records if r['event'] is None],key=lambda r:r['fit']['score'],reverse=True)[:3]
    for j,r in enumerate(tree_rows+shortlist):
        c,_=restore_history(r['history']);p=None if r['event'] is None else PopulationPulse(**r['event'])
        if config.integration=='conditioned':
            c,p,f=joint_refine(train,c,p,r['fit'],r['fit']['model'],iterations=config.joint_iterations)
        else:c,p,f=refine(train,c,p,r['fit'],r['fit']['model'],config.source_sweeps)
        records.append(dict(record(c,p,f),structure_index=r.get('structure_index')))
        note(f'Complete-source refinement {j+1}/{len(tree_rows)+len(shortlist)}')
    # High-precision training rescoring precedes any validation access.
    seeds=[config.seed+101+i*211 for i in range(config.replicates)]
    precise=Engine(training,power=config.evaluation_power,seeds=seeds,integration=config.integration)
    for j,r in enumerate(records):
        c,_=restore_history(r['history']);p=None if r['event'] is None else PopulationPulse(**r['event'])
        high=precise.fit_point(c,p,r['fit']['mu'],r['fit']['sigma'],r['fit']['model'])
        r['low_precision_fit']=r['fit'];r['fit']=high
        note(f'Independent high-precision training score {j+1}/{len(records)}')
    # Recenter clock parameters under the precise objective before validation.
    precise_rows=[]
    for event in (() if config.precision_refine==0 else (False,True)):
        group=sorted([r for r in records if bool(r['event'])==event],key=lambda r:r['fit']['score'],reverse=True)
        seen_precise=set()
        for r in group:
            key=str(r['history']['tree']),None if r['event'] is None else (r['event']['recipient_mask'],r['event']['donor_mask'])
            if key in seen_precise:continue
            seen_precise.add(key);precise_rows.append(r)
            if len(seen_precise)>=config.precision_refine:break
    for j,r in enumerate(precise_rows):
        c,_=restore_history(r['history']);p=None if r['event'] is None else PopulationPulse(**r['event'])
        if config.integration=='conditioned':
            c,p,f=joint_refine(precise,c,p,r['fit'],r['fit']['model'],iterations=min(25,config.joint_iterations))
        else:f=fit_clock(precise,c,p,r['fit'],r['fit']['model'],iterations=16)
        records.append(dict(record(c,p,f),structure_index=r.get('structure_index')))
        note(f'High-precision clock recentering {j+1}/{len(precise_rows)}')
    # Keep every evaluated graph class, selecting only its best fitted point.
    library=[];buckets={}
    for r in sorted(records,key=lambda x:x['fit']['score'],reverse=True):
        c,_=restore_history(r['history']);p=None if r['event'] is None else PopulationPulse(**r['event'])
        effective=make_record(c,p,r['fit'])
        r=dict(r,history=effective['history'],event=effective['event'],fit=effective['fit'],complexity=effective['complexity'])
        c,_=restore_history(r['history']);g=pulse_graph(c,r['event'])
        key=nx.weisfeiler_lehman_graph_hash(g,node_attr='label',iterations=5)
        if any(same_pulse_family(g,h) for h in buckets.get(key,[])):continue
        library.append(r);buckets.setdefault(key,[]).append(g)
    # Lazy held-out prediction preserves both training winners exactly. The
    # complete fitted library remains available for additional uncertainty work.
    candidates=[];counts={False:0,True:0}
    for r in library:
        event=bool(r['event']);limit=config.validation_networks if event else 3
        if counts[event]>=limit:continue
        candidates.append(r);counts[event]+=1
    if split['mode']=='regions':
        ve=Engine(validation,power=config.evaluation_power,seeds=seeds,integration=config.integration)
        te=Engine(testing,power=config.evaluation_power,seeds=[s+1009 for s in seeds],integration=config.integration)
        def score(row,e):
            c,_=restore_history(row['history']);p=None if row['event'] is None else PopulationPulse(**row['event'])
            return e.score(c,p,row['fit'])
        val=np.array([score(r,ve) for r in candidates])
        note('Held-out fixed-candidate predictions completed')
        chosen,selection=select_event_count(candidates,val)
        test=score(candidates[chosen],te)
        pset=predictive_history_set(val.T,seed=config.seed+401,replicates=1000)
        resolution=summarize_population_contacts(candidates,pset['retained']);conditional=False
    else:
        tv=combine_observations(training,validation);full=combine_observations(tv,testing)
        engines=[Engine(b,power=config.evaluation_power,seeds=seeds,integration=config.integration) for b in (training,tv,full)]
        def score(row,e):
            c,_=restore_history(row['history']);p=None if row['event'] is None else PopulationPulse(**row['event'])
            return e.score(c,p,row['fit'])
        val=np.array([score(r,engines[1])-score(r,engines[0]) for r in candidates])
        values=val.sum(1)-config.few_source_penalty*np.array([r['complexity'] for r in candidates])
        chosen=int(np.argmax(values));selection=dict(rule='conditional_predictive_complexity',penalized_scores=values)
        test=score(candidates[chosen],engines[2])-score(candidates[chosen],engines[1])
        pset=None;resolution=dict(contact_presence='few_sources_unresolved',common_backbone_clades=[],contact=None);conditional=True
    full=Engine(batches,power=config.evaluation_power,seeds=seeds,integration=config.integration)
    note('Computing streamed source genealogy posteriors')
    post=posterior(full,candidates[chosen])
    return dict(method='Coverage-first unified history repair',version='0.3.0-experimental',config=asdict(config),
        material_ids=labels,source_ids=source_ids,outgroup=outgroup,split=split,selected=chosen,candidates=candidates,
        fitted_library=library,
        selection=selection,validation_scores=val,test_scores=test,test_conditioning='previous positions of same sources' if conditional else 'new independent sources',
        predictive_set=pset,resolution=resolution,source_relations=post,search_trace=audit,
        guide=dict(kind='categorical_source_dictionary' if guide_factory is None else 'supplied_training_only_factory',relation_matrices=guide,
                   role='recorded proposal affinity; full structural coverage and DNA likelihood decide candidates'),
        search=dict(**coverage,proposals_scored=len(pool),full_source_evaluations=train.evaluations+precise.evaluations,
                    fitted_graph_classes=len(library),validation_graph_classes=len(candidates),
                    full_target_materials=n,scope='All 0/1-event structural classes initialized; finite fitted shortlist; no inferred population reassignment'),
        seconds=time.perf_counter()-start)
