"""Full-quartet inference with data-selected temporal resolution (v29.1).

Demographic geometry is supplied independently or estimated from training
data. This conditional inference mode fits the migration history, not the
species backbone or demographic nuisance coordinates.
"""
from dataclasses import dataclass,asdict
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .deterministic_quartet import DeterministicLikelihood,validate_geometry
from .resolution_fit import fit,reconfigure,project_rates
from .history_resolution import canonical
from .sparse_history import fit_path
from .window_baselines import window_baselines
from .joint_scoring import score_many
from .inference import split_regions,select_one_se,paired_evidence

VERSION='29.1'


@dataclass(frozen=True)
class ResolutionConfig:
    seed:int=293701
    maxiter:int=100
    train_order:int=3
    train_root:tuple=(6,8,2)
    selection_order:int=4
    selection_root:tuple=(8,12,3)
    calibration_order:int=5
    calibration_root:tuple=(10,16,4)
    audit_order:int=6
    audit_root:tuple=(12,20,5)
    presence_se:float=2.
    resolution_se:float=1.

    def validate(self):
        if self.maxiter<1 or not np.isfinite([self.presence_se,self.resolution_se]).all() or min(self.presence_se,self.resolution_se)<0:
            raise ValueError('Positive optimization budget and finite nonnegative calibration thresholds required')
        orders=[self.train_order,self.selection_order,self.calibration_order,self.audit_order]
        roots=[self.train_root,self.selection_root,self.calibration_root,self.audit_root]
        if min(orders)<1 or any(len(r)!=3 or min(r)<1 for r in roots):
            raise ValueError('Positive finite-epoch and three-coordinate root quadrature orders required')
        if orders!=sorted(orders) or any(np.any(np.asarray(a)>b) for a,b in zip(roots[:-1],roots[1:])):
            raise ValueError('Quadrature refinement must be nondecreasing')
        return self


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def difference(a,b,seed=293):
    d=np.asarray(a)-b;rng=np.random.default_rng(seed)
    boot=d[rng.integers(0,len(d),(2000,len(d)))].mean(1)
    return dict(mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),n=len(d))


def has_temporal_structure(candidate):
    """Distinguish a single shared constant window from additional timing."""
    groups=np.asarray(candidate['groups']);mask=np.asarray(candidate['mask'],bool)
    supports=[]
    for direction in (0,1):
        active=np.flatnonzero(mask[direction])
        if not len(active):continue
        if len(set(groups[direction,active].tolist()))>1 or np.any(np.diff(active)>1):return True
        supports.append(active.tolist())
    return len(supports)==2 and supports[0]!=supports[1]


def history_envelope(candidates,eligible):
    """Describe histories with similar selection prediction before calibration."""
    members=[c for c in candidates if c['label'] in eligible]
    if not members:raise ValueError('At least one selection-compatible history required')
    eta=np.array([c['eta'] for c in members])
    temporal=[c['label'] for c in members if has_temporal_structure(c)]
    coarse=[c['label'] for c in members if not has_temporal_structure(c)]
    return dict(criterion='paired one-standard-error prediction equivalence on selection regions',
        role='compatible fitted histories; calibration applies separately to the final selected history',
        labels=[c['label'] for c in members],temporal_labels=temporal,coarse_labels=coarse,
        eta_min=eta.min(0).tolist(),eta_max=eta.max(0).tolist(),
        temporal_resolution_ambiguous=bool(temporal and coarse),
        candidate_graphs_available=True)


def contact_graph(candidate,spec,taxa):
    m=dict(spec,eta_ab=candidate['eta'][0],eta_ba=candidate['eta'][1])
    nodes=[dict(id=a,label=t,time=0.) for a,t in zip('abcd',taxa)]
    nodes += [dict(id='A',label='ancestor A',time=spec['split_a']),
              dict(id='B',label='ancestor B',time=spec['split_b']),dict(id='root',label='root',time=spec['root'])]
    edges=[dict(source=s,target=t,kind='ancestry') for s,t in
           [('root','A'),('root','B'),('A','a'),('A','b'),('B','c'),('B','d')]]
    groups=np.asarray(candidate['groups']);mask=np.asarray(candidate['mask'])
    rates=np.exp(np.asarray(candidate['parameters'])[groups])*mask
    for direction,(source,target) in enumerate([('B','A'),('A','B')]):
        j=0
        while j<3:
            if not mask[direction,j] or rates[direction,j]<=1.0001e-4:j+=1;continue
            stop=j+1
            while stop<3 and mask[direction,stop] and groups[direction,stop]==groups[direction,j]:stop+=1
            lo,hi=spec['breaks'][j],spec['breaks'][stop]
            edges.append(dict(source=source,target=target,kind='migration',lo=lo,hi=hi,
                rate=float(rates[direction,j]),cumulative_hazard=float(rates[direction,j]*(hi-lo)),
                forward_genetic_contribution=True,rate_group=int(groups[direction,j])))
            j=stop
    return dict(type='time-annotated demographic contact graph',fixed_backbone='((a,b),(c,d))',
        time_unit='root-population pairwise coalescent time',nodes=nodes,edges=edges,model=m,
        edge_interpretation='fitted history components; independent calibration assesses the entire history',
        omitted='rates at the optimization lower bound')


def infer_resolution(counts,spec,taxa,config=None,region_ids=None,cache=None):
    config=(config or ResolutionConfig()).validate();spec=validate_geometry(spec)
    if len(spec['breaks'])!=4:raise ValueError('The v29 resolution selector uses exactly three contact bins')
    counts=np.asarray(counts);DeterministicLikelihood(counts,spec,2,4)
    if len(counts)<16:raise ValueError('At least sixteen independent regions required for four disjoint partitions')
    if len(taxa)!=4 or len(set(taxa))!=4:raise ValueError('Four distinct ordered taxon labels required')
    ids=list(map(str,range(len(counts)))) if region_ids is None else list(map(str,region_ids))
    if len(ids)!=len(counts) or len(set(ids))!=len(ids):raise ValueError('Unique region identifiers required')
    began=time.perf_counter();source=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    signature=hashlib.sha256(counts.astype(np.int64).tobytes()+json.dumps(
        [VERSION,source,spec,list(taxa),ids,asdict(config)],sort_keys=True).encode()).hexdigest()
    cache=Path(cache) if cache is not None else None
    if cache:
        marker=cache/'input_signature.json'
        if marker.exists() and json.loads(marker.read_text())['sha256']!=signature:
            raise ValueError('Output cache belongs to different data, source or configuration')
        save(marker,dict(sha256=signature))
    parts=split_regions(len(counts),config.seed);widths=np.diff(spec['breaks'])
    shared=DeterministicLikelihood(counts[parts['train']],spec,config.train_order,config.train_root)
    def fitted(label,l,starts):
        path=cache/(label+'.json') if cache else None
        if path and path.exists():return json.loads(path.read_text())
        f=fit(l,starts,config.maxiter)
        if not f['success']:f=fit(l,[f['parameters']],2*config.maxiter)
        if path:save(path,f)
        return f
    starts=[np.log(np.full(6,.8)),np.log([3.,.2,.2,.2,.2,3.])]
    full=fitted('joint_full',shared,starts)
    shared.evaluate(full['parameters'])
    candidates=fit_path(shared,full,lambda f:save(cache/(f['label']+'.json'),f) if cache else None,config.maxiter)
    full=candidates[0];full['label']='full'
    def cache_function(label,fn):
        path=cache/(label+'.json') if cache else None
        if path and path.exists():return json.loads(path.read_text())
        f=fn()
        if not f['success']:f=fn(f['parameters'])
        if path:save(path,f)
        return f
    candidates.extend(window_baselines(shared,full,cache_function,config.maxiter))
    for c in list(candidates):
        if c['family']!='resolution':continue
        gs=np.array(c['groups']);eta=np.array(c['eta']);mask=np.ones_like(gs,bool)
        for j in range(c['complexity']):
            if eta[gs==j].sum()<.03:mask[gs==j]=False
        if mask.all() or not mask.any():continue
        new_groups=canonical(gs,mask);l=reconfigure(shared,new_groups,mask)
        f=fitted(c['label']+'_zero',l,[project_rates(eta,widths,new_groups)])
        f.update(label=c['label']+'_zero',family='resolution');candidates.append(f)
    null=dict(label='null',family='baseline',parameters=[0.],groups=np.zeros((2,3),int).tolist(),
              mask=np.zeros((2,3),bool).tolist(),eta=np.zeros((2,3)).tolist(),complexity=0,success=True)
    candidates.append(null)
    del shared;gc.collect()
    validation,_=score_many(counts[parts['selection']],spec,candidates,config.selection_order,config.selection_root)
    for c in candidates:c['selection_scores']=validation[c['label']]
    baseline,baseline_eligible=select_one_se([c for c in candidates if c['family']=='baseline'])
    selected,eligible=select_one_se(candidates)
    shortlist=list({c['label']:c for c in [null,baseline,selected]}.values())
    medium,_=score_many(counts[parts['calibration']],spec,shortlist,config.selection_order,config.selection_root)
    dense,calibration_mass=score_many(counts[parts['calibration']],spec,shortlist,config.calibration_order,config.calibration_root)
    def evidence(a,b,se):
        low=np.array(medium[a['label']])-medium[b['label']]
        high=np.array(dense[a['label']])-dense[b['label']]
        return paired_evidence(dense[a['label']],dense[b['label']],se,float(np.mean(np.abs(high-low))))
    base_ev=evidence(baseline,null,config.presence_se)
    fixed_base=baseline if base_ev['retained'] else null
    presence=evidence(selected,null,config.presence_se)
    phase=evidence(selected,fixed_base,config.resolution_se)
    final=selected if presence['retained'] and phase['retained'] else fixed_base
    frozen=dict(selected=final['label'],baseline=fixed_base['label'],candidate=selected['label'],
        baseline_presence=base_ev,presence=presence,resolution=phase,eligible=eligible,
        baseline_eligible=baseline_eligible,data_signature=signature)
    if cache:save(cache/'selection_frozen.json',frozen)
    test_candidates=[dict(c,label=label) for label,c in [('selected',final),('baseline',fixed_base)]]
    test,test_mass=score_many(counts[parts['test']],spec,test_candidates,config.calibration_order,config.calibration_root)
    test_audit,audit_mass=score_many(counts[parts['test']],spec,test_candidates,config.audit_order,config.audit_root)
    delta=difference(test_audit['selected'],test_audit['baseline'],config.seed+1)
    test_numerical=float(np.mean(np.abs((np.array(test_audit['selected'])-test_audit['baseline'])-
                                       (np.array(test['selected'])-test['baseline']))))
    delta.update(numerical_error=test_numerical,
                 numerical_expanded_ci95=[delta['ci95'][0]-test_numerical,delta['ci95'][1]+test_numerical])
    temporal=has_temporal_structure(final)
    conclusion=('No exchange detected' if final['label']=='null' else 'Time-varying exchange retained' if temporal else 'Exchange retained; coarse temporal history selected')
    return dict(version=VERSION,method='deterministic full-quartet likelihood with information-guided temporal equality selection',
        observation='joint fifteen-pattern regional likelihood',regions=len(counts),fixed_backbone=list(taxa),
        geometry=spec,geometry_role='conditioned on supplied demographic times and scales',config=asdict(config),
        data_signature=signature,source_sha256=source,partition_ids={k:[ids[i] for i in v] for k,v in parts.items()},
        selected=final,baseline=fixed_base,candidates=candidates,calibration=frozen,
        history_envelope=history_envelope(candidates,eligible),
        graph=contact_graph(final,spec,taxa),test_scores=test_audit,test_delta=delta,
        numerical_audit=dict(calibration_masses=calibration_mass,test_masses=test_mass,audit_masses=audit_mass,
            test_delta_change=test_numerical,
            training_observation_caches={c['label']:c['observation_cache'] for c in candidates if 'observation_cache' in c}),
        conclusion=conclusion,seconds=time.perf_counter()-began)
