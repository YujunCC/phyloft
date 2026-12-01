"""Whole-study linked-marker history search, with optional ROEF proposals.

Every observation is a tip of ONE shared, timed backbone.  Pair terms are a
composite likelihood; marker partitions within an inherited region share a
coalescence time.  Sparse one-contact marginals are exact and avoid rebuilding
an all-pairs epoch kernel for every proposed contact.  Multiple contacts use
the existing exact dual coalescent recursion.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import time

import numpy as np
from scipy.optimize import minimize_scalar

from .coherent_history import canonical, leaves, nodes
from .global_event_search import average_tree, nni_neighbors
from .multiscale_contact import (population_chart, history_record, restore_history,
                                 ContactEpoch, compile_contacts, active_branches)
from .partitioned_contact import (PartitionedCountData, PartitionedPairObjective,
    fit_partitioned_tree, tree_pair_count_probabilities, divergence_times)
from .population_contact_fit import starting_chart, optimize_route, relocate_contacts
from .population_contact_topology import warm_chart, prune_graft

VERSION = 'study-history-1.0'


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    with temporary.open('w', encoding='utf8') as f:
        json.dump(plain(value), f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


def digest(value):
    return sha256(json.dumps(plain(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Checkpoints:
    """Committed candidate results survive process termination or a reboot."""
    def __init__(self, folder, protocol):
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.hits = 0; self.misses = 0
        p = self.folder / 'protocol.json'
        if p.exists() and digest(json.loads(p.read_text(encoding='utf8'))) != digest(protocol):
            raise ValueError('Checkpoint protocol differs; choose a new output directory')
        if not p.exists(): atomic_json(p, protocol)

    def compute(self, key, calculate):
        target = self.folder / 'cache' / (digest(key) + '.json')
        if target.exists():
            self.hits += 1
            return json.loads(target.read_text(encoding='utf8'))
        value = plain(calculate()); atomic_json(target, value); self.misses += 1
        return value

    def status(self, stage, **kwargs):
        atomic_json(self.folder / 'checkpoint.json', dict(stage=stage, **kwargs))


@dataclass(frozen=True)
class StudyConfig:
    tree_rounds: int = 12
    refine_candidates: int = 5
    spr_neighbors: int = 4
    max_contacts: int = 3
    contact_candidates: int = 36
    quadrature: int = 48
    audit_quadrature: int = 96
    optimizer_iterations: int = 100
    seed: int = 411031
    contact_penalty: float | None = None
    network_moves: int = 2


class SparseContactObjective(PartitionedPairObjective):
    """Exact one-pulse pair law on an arbitrary-sized constant-scale tree.

    A cross-recipient pair has a linear route mixture.  Two recipient
    descendants have a quadratic mixture after survival to the pulse.  The
    pre-pulse part of their genealogy is unchanged.  All marker emissions in
    a region still integrate over the SAME random coalescence time.
    """
    def probabilities(self, c, epochs, rates, sigmas, grid=()):
        if (len(epochs) != 1 or len(epochs[0].routes) != 1 or len(grid)
                or np.any(sigmas)):
            return super().probabilities(c, epochs, rates, sigmas, grid)
        compile_contacts(c, epochs)
        event = epochs[0]; rm, dm, gamma = event.routes[0]; t = event.time
        tau = divergence_times(c); donor = (dm & -dm).bit_length() - 1
        recipient = (rm & -rm).bit_length() - 1
        rd = float(tau[recipient, donor]); answer = []
        for g in self.groups:
            a, b = g['a'], g['b']; ar = np.array([bool(rm & (1 << int(i))) for i in a])
            br = np.array([bool(rm & (1 << int(i))) for i in b])
            scale = self.data.scales[g['family']]; rr = np.asarray(rates)[list(g['ids'])]
            def emission(times, ix):
                return tree_pair_count_probabilities(times, scale, g['lengths'][ix],
                    g['differences'][ix], rr, quadrature=self.quadrature,
                    equilibrium_mismatch=self.equilibrium_mismatch)
            base = emission(tau[a, b], slice(None)); value = base.copy()
            ix = np.flatnonzero(ar ^ br)
            if len(ix):
                other = np.where(ar[ix], b[ix], a[ix])
                shifted = np.maximum(t, tau[donor, other])
                value[ix] = (1-gamma)*base[ix] + gamma*emission(shifted, ix)
            ix = np.flatnonzero(ar & br)
            if len(ix):
                survival = np.exp(-scale * (t-tau[a[ix], b[ix]]))
                delayed = emission(np.full(len(ix), rd), ix)
                unchanged_tail = emission(np.full(len(ix), t), ix)
                value[ix] += 2*gamma*(1-gamma)*survival*(delayed-unchanged_tail)
            answer.append(np.maximum(value, 1e-300))
        return answer


def _record(fit):
    return dict(history=history_record(fit['chart'], fit.get('epochs', ())),
        rates=fit['rates'], sigmas=fit['sigmas'], score=float(fit['score']),
        success=fit.get('success', True), calls=fit.get('calls', 0), message=fit.get('message', ''))


def _state(record):
    chart, epochs = restore_history(record['history'])
    return chart, epochs, np.asarray(record['rates']), np.asarray(record['sigmas'])


def expand_materials(c,mapping):
    """Embed population branches into observation tips using Python-wide masks.

    The older expansion helper used NumPy integer shifts when building its
    lift dictionary. Those overflow above 63 populations. Keep all endpoint
    arithmetic in Python integers here, including multi-observation demes.
    """
    mapping=list(map(int,mapping));k=len(c.ages)+1
    if sorted(set(mapping))!=list(range(k)):raise ValueError('Every population needs observed materials')
    heights={c.masks[int(p)]:float(t) for p,t in zip(c.parents,c.ages)};new_heights={};lift={}
    def visit(t):
        oldmask=sum(1<<i for i in leaves(t))
        if isinstance(t,int):
            samples=[i for i,p in enumerate(mapping) if p==t];tree=samples[0];mask=1<<samples[0]
            for i in samples[1:]:
                tree=canonical((tree,i));mask|=1<<i;new_heights[mask]=0.
        else:
            a,ma=visit(t[0]);b,mb=visit(t[1]);tree=canonical((a,b));mask=ma|mb
            new_heights[mask]=heights[oldmask]
        lift[oldmask]=mask;return tree,mask
    tree,_=visit(c.tree)
    ages=[new_heights[sum(1<<i for i in leaves(t))]for t in nodes(tree) if not isinstance(t,int)]
    return population_chart(tree,ages),lift


def source_distances(data):
    """Rate-normalized distances are proposals, never the acceptance criterion."""
    matrices = []; n = data.observations
    for L, D in zip(data.partition_lengths, data.partition_differences):
        length = L.sum(1); p = D.sum(1)/np.maximum(length, 1)
        v = -.75*np.log(np.maximum(1-4*p/3, 1e-8)); observed = length > 0
        v[~observed] = np.median(v[observed]) if observed.any() else .01
        matrix = np.zeros((n, n)); matrix[data.pairs[:,0], data.pairs[:,1]] = v; matrix += matrix.T
        positive = v[observed & (v > 0)]
        matrix /= max(float(np.median(positive)) if len(positive) else .01, 1e-8)
        matrices.append(matrix)
    return np.asarray(matrices)


def topology_proposals(c, distances, roef=None, spr_neighbors=4):
    proposals = set(nni_neighbors(c.tree)); n = len(c.ages)+1
    # Long-range moves cross zero-length plateaus in one step.  Both raw-source
    # neighborhoods and ROEF neighborhoods can propose; the history score decides.
    for matrix in [*distances, *([1-roef] if roef is not None else [])]:
        for i in range(n):
            nearest = [int(j) for j in np.argsort(matrix[i], kind='stable') if j != i][:spr_neighbors]
            for j in nearest:
                other = prune_graft(c.tree, 1 << i, 1 << j)
                if other != c.tree: proposals.add(other)
    return sorted(proposals, key=str)


def search_tree(objective, distances, store, config, *, roef=None, initial_tree=None, warm_starts=(), progress=print):
    data = objective.data; n = objective.n
    seeds = [initial_tree] if initial_tree is not None else [average_tree(distances.mean(0))]
    seeds += [average_tree(d) for d in distances]
    if roef is not None: seeds.append(average_tree(np.maximum(1-roef, 0.)))
    seeds = list(dict.fromkeys(canonical(t) for t in seeds)); starts = []

    def fit_candidate(c, rates, stage):
        key = dict(stage='tree-fit', history=history_record(c), rates=rates,
                   q=objective.quadrature, iterations=config.optimizer_iterations)
        def calculate():
            fitted = fit_partitioned_tree(objective, c, rates,
                maxiter=config.optimizer_iterations, fit_sigma=False)
            result = _record(fitted)
            original = float(objective.score(c, (), rates, np.zeros(len(rates))))
            if not np.isfinite(result['score']) or result['score'] < original-1e-7:
                result = _record(dict(chart=c, rates=rates, sigmas=np.zeros(len(rates)),
                    score=original, success=False, message='retained better warm state'))
            return result
        return store.compute(key, calculate)

    for i, tree in enumerate(seeds):
        c, rates = starting_chart(data, objective.mapping, tree)
        r = fit_candidate(c, rates, 'initial'); starts.append(r)
        progress(f'global start {i+1}/{len(seeds)}: {r["score"]:.4f}')
    for i,previous in enumerate(warm_starts):
        c,epochs,rates,sigma=_state(previous)
        if len(c.ages)+1!=n or len(rates)!=len(data.scales) or epochs:
            raise ValueError('Warm backbone must match population count, marker rate classes, and have no contacts')
        # Re-evaluate the old fitted state on this run's actual observations.
        # It is an additional starting candidate, not copied historical evidence.
        original=_record(dict(chart=c,rates=rates,sigmas=np.zeros(len(rates)),
            score=objective.score(c,(),rates,np.zeros(len(rates)))))
        improved=fit_candidate(c,rates,'previous-backbone')
        r=max([original,improved],key=lambda r:r['score']);starts.append(r)
        progress(f'previous backbone {i+1}/{len(warm_starts)}: {r["score"]:.4f}')
    best = max(starts, key=lambda r:r['score']); trace = []
    # Search one shared state; every score contains every observed pair/region.
    for iteration in range(config.tree_rounds):
        c, _, rates, sigma = _state(best); proposals = topology_proposals(c, distances, roef, config.spr_neighbors)
        ranked = []
        for t in proposals:
            other = warm_chart(t, c)
            value = float(objective.score(other, (), rates, sigma))
            ranked.append((value, t, other))
        ranked.sort(key=lambda r:(-r[0], str(r[1])))
        candidates = [best]
        for _, _, other in ranked[:config.refine_candidates]:
            candidates.append(fit_candidate(other, rates, 'refinement'))
        winner = max(candidates, key=lambda r:r['score']); gain = winner['score']-best['score']
        trace.append(dict(iteration=iteration+1, screened=len(ranked), refined=len(candidates)-1,
                          score=winner['score'], gain=gain, changed=winner['history']['tree']!=best['history']['tree']))
        best = winner; store.status('backbone', iteration=iteration+1, best=best, trace=trace)
        progress(f'global backbone {iteration+1}: score {best["score"]:.4f}; gain {gain:.4f}; {len(ranked)} proposals')
        if gain <= 1e-6: break
    return best, dict(starts=starts, trace=trace, topology_changes=sum(r['changed'] for r in trace),
                      search_stopped='local_convergence' if trace and trace[-1]['gain']<=1e-6 else 'round_budget')


def contact_routes(c, distances, *, limit=36, roef=None):
    """Rank endpoints on the full backbone; retain both biological directions."""
    n = len(c.ages)+1; tau = divergence_times(c); residual = np.zeros((n,n))
    for d in distances:
        factor = float(np.sum(tau*d)/max(np.sum(d*d),1e-12))
        residual = np.maximum(residual, tau-factor*d)
    if roef is not None:
        # ROEF adds candidate coverage, with no extra pseudo-observations.
        residual += .2*max(float(tau.max()), 1e-6)*roef
    lookup = {m:i for i,m in enumerate(c.masks)}
    age = {i:0. for i in range(n)}; age.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
    parent = {int(ch):int(p) for children,p in zip(c.children,c.parents) for ch in children}
    endpoints = []
    # Rank branch pairs once, rather than material pairs at every epoch.
    masks = [m for m in c.masks if m != c.masks[-1]]
    sets = {m:np.array([i for i in range(n) if m & (1<<i)]) for m in masks}
    for ai, rm in enumerate(masks):
        for dm in masks[ai+1:]:
            if rm & dm: continue
            r,d = lookup[rm],lookup[dm]; lo=max(age[r],age[d]); hi=min(age[parent[r]],age[parent[d]])
            if hi-lo <= 1e-7: continue
            rank = float(residual[np.ix_(sets[rm],sets[dm])].mean())
            endpoints.append((rank, rm, dm, lo, hi))
    endpoints.sort(key=lambda z:(-z[0],z[1],z[2])); result=[]
    for _,r,d,lo,hi in endpoints[:max(1,(limit+3)//4)]:
        for f in (.25,.75):
            t=float(lo+f*(hi-lo))
            for a,b in ((r,d),(d,r)): result.append((t,r if a==r else d,b))
    return result[:limit], len(endpoints)*4


def _profile_route(objective, c, epochs, rates, sigma, route):
    # The one-route path uses sparse exact marginals. Multiple routes retain
    # the exact quadratic route profile of the shared dual recursion.
    result = optimize_route(objective,c,epochs,rates,sigma,route,())
    if result is None: return None
    pointwise = objective.score(c,result['epochs'],rates,sigma,pointwise=True)
    return dict(history=history_record(c,result['epochs']),rates=rates,sigmas=sigma,
                score=float(result['score']),gamma=float(result['gamma']),route=route,
                source_scores=pointwise)


def search_contacts(objective, baseline, distances, store, config, roef=None, progress=print):
    c, _, rates, sigma = _state(baseline); routes, universe = contact_routes(c,distances,
        limit=config.contact_candidates,roef=roef)
    penalty = float(config.contact_penalty if config.contact_penalty is not None else
        np.log(max(universe,2))+.5*np.log(max(len(objective.data.partitions),2)))
    best=baseline; candidates=[]; path=[]
    initial_sources=objective.score(c,(),rates,sigma,pointwise=True)
    for round_number in range(config.max_contacts):
        c, epochs, rates, sigma = _state(best); round_candidates=[]
        for j,route in enumerate(routes):
            if any(abs(route[0]-e.time)<1e-10 for e in epochs): continue
            key=dict(stage='contact-profile',history=best['history'],rates=rates,
                     route=route,q=objective.quadrature)
            r=store.compute(key,lambda:_profile_route(objective,c,epochs,rates,sigma,route))
            if r is None: continue
            r['round']=round_number+1; r['gain_vs_current']=r['score']-best['score']
            r['gain_vs_tree']=r['score']-baseline['score']; r['penalty_per_event']=penalty
            r['source_gain_vs_tree']=np.asarray(r['source_scores'])-initial_sources
            round_candidates.append(r)
            if (j+1)%12==0: progress(f'global contacts {round_number+1}: {j+1}/{len(routes)} profiled')
        if not round_candidates: break
        round_candidates.sort(key=lambda r:-r['score']); candidates.extend(round_candidates)
        winner=round_candidates[0]; accepted=winner['gain_vs_current']>penalty
        path.append(dict(round=round_number+1,accepted=accepted,gain=winner['gain_vs_current'],penalty=penalty,
                         best=winner))
        store.status('contacts',round=round_number+1,best=winner if accepted else best,path=path)
        progress(f'global contacts {round_number+1}: gain {winner["gain_vs_current"]:.4f}; penalty {penalty:.4f}; accepted {accepted}')
        if not accepted: break
        best=winner
    return best,dict(candidates=candidates,path=path,penalty_per_event=penalty,route_universe=universe)


def refine_network(objective, initial, distances, store, config, roef=None, progress=print):
    """Backbone moves and contact coordinates optimize the SAME network score."""
    best=initial; trace=[]
    for iteration in range(config.network_moves):
        c,epochs,rates,sigma=_state(best)
        if not epochs: break
        ranked=[]
        for tree in topology_proposals(c,distances,roef,config.spr_neighbors):
            other=warm_chart(tree,c)
            try:contacts=relocate_contacts(c,other,epochs);compile_contacts(other,contacts)
            except (ValueError,KeyError):continue
            value=objective.score(other,contacts,rates,sigma)
            if value>best['score']+1e-6:
                ranked.append(dict(history=history_record(other,contacts),rates=rates,sigmas=sigma,score=value))
        if ranked: best=max(ranked,key=lambda r:r['score'])
        c,epochs,rates,sigma=_state(best)
        # Coordinate contact time and strength, on the full shared graph.
        for ei,event in enumerate(tuple(epochs)):
            for rm,dm,_ in event.routes:
                clean=tuple(e for e in epochs if e.time!=event.time)
                masks={m:i for i,m in enumerate(c.masks)};age={i:0. for i in range(objective.n)}
                age.update({int(p):float(t) for p,t in zip(c.parents,c.ages)})
                parent={int(ch):int(p) for chs,p in zip(c.children,c.parents) for ch in chs}
                r,d=masks[rm],masks[dm];lo=max(age[r],age[d]);hi=min(age[parent[r]],age[parent[d]])
                options=[]
                for time_value in sorted(set([event.time,lo+.2*(hi-lo),lo+.5*(hi-lo),lo+.8*(hi-lo)])):
                    if any(abs(time_value-e.time)<1e-10 for e in clean):continue
                    fit=_profile_route(objective,c,clean,rates,sigma,(time_value,rm,dm))
                    if fit is not None: options.append(fit)
                if options:
                    winner=max(options,key=lambda r:r['score'])
                    if winner['score']>best['score']+1e-6:best=winner;c,epochs,rates,sigma=_state(best)
        gain=best['score']-initial['score'];trace.append(dict(iteration=iteration+1,score=best['score'],total_gain=gain,
                                                           improving_backbone_moves=len(ranked)))
        store.status('network-refinement',best=best,trace=trace)
        progress(f'global network refinement {iteration+1}: {best["score"]:.4f}')
        if not ranked and (len(trace)==1 and gain<=1e-6 or len(trace)>1 and trace[-1]['score']-trace[-2]['score']<=1e-6):break
    return best,trace


def branch_evidence(objective, fitted):
    c,epochs,rates,sigma=_state(fitted);n=objective.n
    # Backbone resolution is assessed in the no-contact backbone model; the
    # network is reported separately, avoiding incompatible endpoint deletion.
    baseline=objective.score(c,(),rates,sigma,pointwise=True)
    ages={int(p):float(t) for p,t in zip(c.parents,c.ages)}
    parent={int(ch):int(p) for chs,p in zip(c.children,c.parents) for ch in chs}
    records=[]
    for p in range(n,2*n-2):
        length=ages[parent[p]]-ages[p];other=dict(ages);other[p]=ages[parent[p]]
        contracted=population_chart(c.tree,[other[i] for i in range(n,2*n-1)])
        delta=baseline-objective.score(contracted,(),rates,sigma,pointwise=True)
        records.append(dict(mask=str(c.masks[p]),members=[i for i in range(n) if c.masks[p]&(1<<i)],
            length=length,contraction_loss=float(delta.sum()),source_losses=delta,
            status='unresolved' if length<=1e-7 else 'source_concordant' if np.all(delta>=-1e-6) and np.sum(delta>1e-4)>1 else 'source_dependent'))
    return records


def fit_study(regions, *, ids=None, rate_groups=None, source_scales=None, roef=None, population_ids=None,
              out, config=None, initial_tree=None, warm_starts=(), progress=print):
    """Public all-material API. Taxonomic names are never fitting arguments."""
    start=time.perf_counter();config=StudyConfig() if config is None else config
    regions=tuple(tuple(np.asarray(p) for p in r) for r in regions)
    if not regions or any(not r for r in regions):raise ValueError('At least one partition per region required')
    n=len(regions[0][0]);ids=[str(i) for i in range(n)] if ids is None else list(map(str,ids))
    if n<3 or len(ids)!=n or len(set(ids))!=n:raise ValueError('At least three uniquely identified observations required')
    if any(p.ndim!=2 or len(p)!=n or not np.isin(p,[0,1,2,3,4]).all() for r in regions for p in r):
        raise ValueError('Each aligned partition must contain all materials and ACGT=0..3/missing=4')
    if config.quadrature<8 or config.audit_quadrature<config.quadrature:raise ValueError('Audit quadrature must be at least training quadrature >=8')
    if roef is not None:
        roef=np.asarray(roef,float)
        if roef.shape!=(n,n) or not np.isfinite(roef).all() or not np.allclose(roef,roef.T) or np.any((roef<0)|(roef>1)):
            raise ValueError('ROEF affinity must be a finite symmetric material-by-material matrix in [0,1]')
    known_populations=population_ids is not None
    supplied=[None]*n if population_ids is None else list(population_ids)
    if len(supplied)!=n:raise ValueError('One population assignment or None per observed material required')
    # Unknown populations are kept separate as unresolved sampling origins.
    # Neither species names nor genetically inferred units assign demes.
    keys=[('known',str(p)) if p is not None and str(p) else ('unknown',ids[i]) for i,p in enumerate(supplied)]
    lookup={key:j for j,key in enumerate(dict.fromkeys(keys))};mapping=np.array([lookup[key] for key in keys],int)
    population_labels=[key[1] if key[0]=='known' else 'unassigned:'+key[1] for key in lookup]
    k=len(lookup)
    if k<2:raise ValueError('At least two population hypotheses required for a history tree')
    data=PartitionedCountData.from_partitions(regions,source_scales=source_scales,rate_groups=rate_groups)
    if np.any(np.sum([np.sum(p<4,axis=1) for r in regions for p in r],axis=0)==0):
        raise ValueError('A completely unobserved material cannot be placed; remove or supply observations explicitly')
    files=[Path(__file__),Path(__file__).with_name('partitioned_contact.py'),Path(__file__).with_name('multiscale_contact.py'),
           Path(__file__).with_name('population_contact_topology.py'),Path(__file__).with_name('population_contact_fit.py')]
    protocol=dict(version=VERSION,configuration=asdict(config),ids=ids,population_assignment=supplied,source_scales=data.scales,rate_groups=data.rate_ids,
        dna_hashes=[[sha256(np.ascontiguousarray(p).tobytes()).hexdigest() for p in r] for r in regions],
        roef_hash=digest(roef),initial_tree=initial_tree,warm_starts=warm_starts,
        code_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in files})
    store=Checkpoints(out,protocol);observed_distances=source_distances(data)
    def aggregate(matrix):
        answer=np.zeros((k,k))
        for a in range(k):
            for b in range(a):answer[a,b]=answer[b,a]=matrix[np.ix_(mapping==a,mapping==b)].mean()
        return answer
    distances=np.array([aggregate(d) for d in observed_distances])
    pop_roef=None if roef is None else aggregate(roef)
    if pop_roef is not None:np.fill_diagonal(pop_roef,1.)
    objective=SparseContactObjective(data,mapping,quadrature=config.quadrature)
    tree,tree_search=search_tree(objective,distances,store,config,roef=pop_roef,initial_tree=initial_tree,
        warm_starts=warm_starts,progress=progress)
    network,contact_search=search_contacts(objective,tree,distances,store,config,roef=pop_roef,progress=progress)
    network,network_trace=refine_network(objective,network,distances,store,config,roef=pop_roef,progress=progress)
    c,epochs,rates,sigma=_state(network);compile_contacts(c,epochs)
    audit=SparseContactObjective(data,mapping,quadrature=config.audit_quadrature)
    audits=[]
    for kind,r in [('tree',tree),('selected',network)]:
        cc,ee,rr,ss=_state(r);score=audit.score(cc,ee,rr,ss)
        audits.append(dict(kind=kind,training_score=r['score'],audit_score=float(score),difference=float(score-r['score'])))
    deletion=[]
    for j,e in enumerate(epochs):
        clean=tuple(x for x in epochs if x!=e)
        delta=audit.score(c,epochs,rates,sigma,pointwise=True)-audit.score(c,clean,rates,sigma,pointwise=True)
        deletion.append(dict(event=j,loss=float(delta.sum()),source_losses=delta))
    evidence=branch_evidence(objective,tree)
    # Fit population histories to every material's DNA. Export an explicit
    # zero-age sampling fan only for display, retaining the population object.
    def expand(record):
        record=dict(record);cc,ee,rr,ss=_state(record);expanded,lift=expand_materials(cc,mapping)
        record['population_history']=record['history']
        record['history']=history_record(expanded,tuple(ContactEpoch(e.time,tuple((lift[r],lift[d],g)for r,d,g in e.routes))for e in ee))
        if 'route' in record:
            t,r,d=record['route'];record['route']=(t,lift[r],lift[d])
        return record
    for row in evidence:
        pm=int(row['mask']);row['population_mask']=row['mask'];row['population_members']=row['members']
        row['members']=[i for i,p in enumerate(mapping) if pm&(1<<int(p))]
        row['mask']=str(sum(1<<i for i in row['members']))
    tree=expand(tree);network=expand(network)
    tree_search['starts']=[expand(r)for r in tree_search['starts']]
    contact_search['candidates']=[expand(r)for r in contact_search['candidates']]
    for row in contact_search['path']:row['best']=expand(row['best'])
    result=dict(method=VERSION,inference_stage='global_composite_search',materials=n,material_ids=ids,populations=k,population_labels=population_labels,
        observation_to_population=mapping,population_assignments_supplied=known_populations,
        population_origin_known=[key[0]=='known' for key in keys],independent_regions=len(regions),
        marker_partitions=sum(map(len,regions)),configuration=asdict(config),backbone=tree,selected=network,
        tree_search=tree_search,contact_search=contact_search,network_trace=network_trace,
        branches=evidence,numerical_audit=audits,event_deletions=deletion,
        source_scores=objective.score(c,epochs,rates,sigma,pointwise=True),roef_used=roef is not None,
        objective='2/(N-1) weighted pair composite log likelihood; linked marker count law; constant-scale MSC + time-compatible contact routes',
        rooting='clock-model root; no externally supplied ancestral direction',
        event_status='regularized_exploratory' if len(regions)<12 else 'fitted_requires_independent_region_validation',
        seconds=time.perf_counter()-start,checkpoint_hits=store.hits,checkpoint_new=store.misses,
        material_coverage=[int(sum(np.sum(p[i]<4) for r in regions for p in r)) for i in range(n)],
        protocol_digest=digest(protocol))
    atomic_json(Path(out)/'result.json',result);store.status('complete',seconds=result['seconds'],result='result.json')
    return plain(result)
