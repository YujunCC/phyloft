"""Targeted development: discriminating panels and exact incremental search."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
from hashlib import sha256

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

CODE_ROOT=Path(__file__).resolve().parents[2]
ROOT=CODE_ROOT.parent.parent.parent if CODE_ROOT.name=='source_snapshot' else CODE_ROOT
sys.path[:0]=[str(CODE_ROOT/'src'),str(CODE_ROOT/'research/regional_fast_bridge'),
             str(CODE_ROOT/'research/local_history_pilot'),str(CODE_ROOT/'research/fast_comparison')]
# Load the previous experiment under a unique name: both modules are named
# experiment.py, and frozen workers must select their own source snapshot.
import importlib.util
spec=importlib.util.spec_from_file_location('regional_bridge_previous',CODE_ROOT/'research/regional_fast_bridge/experiment.py')
bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
from coherent import CoherentLibrary
from complete_quartets import InternalLibrary
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.coherent_history import canonical,newick,leaves
from radiation_phylo.regional_backbone import QuartetEvidence,distance_starts
from radiation_phylo.adaptive_regional import IncrementalScorer,search,select_completion,split_masks

read=bridge.read;dump=bridge.dump;common=bridge.common
OUT=Path(os.environ.get('RADIATION_FAST_COMPARE_OUT',str(ROOT/'results/adaptive_regional_2026-11-06')))
BASE=ROOT/'results/regional_fast_bridge_2026-11-06'


class AdditionalEvidence:
    """Append exact local evidences with an unchanged outgroup calibration."""
    def __init__(self,dna,folder,calibration_distance):
        self.dna=dna;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.distance=float(calibration_distance);self.anchored=None;self.internal=None
        record=dict(dna_sha256=sha256(np.ascontiguousarray(dna).tobytes()).hexdigest(),
                    calibration_distance=self.distance,order=3,model='unchanged-bridge-local-likelihood')
        protocol=self.folder/'protocol.json'
        if protocol.exists() and read(protocol)!=record:raise ValueError('DNA or calibration changed')
        if not protocol.exists():dump(protocol,record)

    def fetch(self,quartets):
        quartets=np.asarray(quartets,int);values=np.empty((len(quartets),3))
        unknown_anchor=[];start=time.perf_counter();computed=0
        for i,q in enumerate(quartets):
            path=self.folder/('q_'+'_'.join(map(str,q))+'.npy')
            if path.exists():values[i]=np.load(path);continue
            if self.dna.shape[1]-1 in q:unknown_anchor.append(i);continue
            if self.internal is None:self.internal=InternalLibrary()
            result=self.internal.evidence(pp.pattern_counts(self.dna[:,q]))
            values[i]=logsumexp(result,axis=0)-np.log(5);self.save(path,values[i]);computed+=1
            dump(self.folder/'checkpoint.json',dict(computed= computed,requested=len(quartets),stage='internal'))
        if unknown_anchor:
            if self.anchored is None:self.anchored=CoherentLibrary(cache=ROOT/'tmp/regional_bridge_library')
            counts=np.stack([pp.pattern_counts(self.dna[:,quartets[i]]) for i in unknown_anchor])
            fields,_=self.anchored.fields(counts,calibration_distance=self.distance)
            result=logsumexp(fields+bridge.local_prior()[None,None,:,:,None],axis=(0,2,3))-np.log(len(fields))
            for i,v in zip(unknown_anchor,result):
                values[i]=v;self.save(self.folder/('q_'+'_'.join(map(str,quartets[i]))+'.npy'),v)
            computed+=len(unknown_anchor)
        return values,dict(seconds=time.perf_counter()-start,computed=computed,requested=len(quartets))

    @staticmethod
    def save(path,value):
        temp=path.with_suffix('.part.npy');np.save(temp,value);temp.replace(path)


def diversity_starts(trees,limit=5):
    trees=list(dict.fromkeys(canonical(t) for t in trees))
    if len(trees)<=limit:return trees
    chosen=[trees.pop(0)]
    while len(chosen)<limit:
        best=max(trees,key=lambda t:(min(len(set(split_masks(t))^set(split_masks(s))) for s in chosen),str(t)))
        chosen.append(best);trees.remove(best)
    return chosen


def initialize(dna,folder,previous_folder=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if previous_folder is not None:
        p=Path(previous_folder)
        with np.load(p/'evidence.npz') as z:
            evidence=QuartetEvidence(dna.shape[1],z['quartets'],z['log_evidence'],dna.shape[1]-1)
        meta=read(p/'evidence_metadata.json');anchor=read(p/'anchored_metadata.json')
    else:
        evidence,meta=bridge.raw_evidence(dna,folder/'initial_evidence',budget=512)
        anchor=read(folder/'initial_evidence/anchored_metadata.json')
    return evidence,meta,anchor['outgroup_distance']


def random_completion(evidence,reference,seed):
    n=evidence.n;existing=set(map(tuple,evidence.quartets));rng=np.random.default_rng(seed);result=[]
    anchor_count=int(np.any(np.asarray(reference)==n-1,axis=1).sum())
    for anchored,count in ((True,anchor_count),(False,len(reference)-anchor_count)):
        chosen=set()
        while len(chosen)<count:
            q=tuple(sorted([n-1,*map(int,rng.choice(n-1,3,replace=False))])) if anchored else tuple(sorted(map(int,rng.choice(n-1,4,replace=False))))
            if q not in existing:chosen.add(q)
        result.extend(sorted(chosen))
    return np.array(result,int)


def run_variant(dna,base_evidence,calibration,starts,folder,*,variant='adaptive',stages=2,budget=96,reference=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);final=folder/'prediction.json'
    if final.exists():return read(final)
    start=time.perf_counter();scorer=IncrementalScorer(base_evidence)
    initial,_=search(base_evidence,starts,scorer=scorer,rounds=32)
    dump(folder/'initial_prediction.json',initial)
    initial_seconds=initial['seconds'];prediction=initial;trace=[]
    evidence=base_evidence;provider=AdditionalEvidence(dna,folder/'extra_evidence',calibration)
    if len(evidence.quartets)==int(__import__('math').comb(evidence.n,4)):stages=0
    for stage in range(stages):
        stagefolder=folder/f'stage_{stage+1}';stagefolder.mkdir(exist_ok=True)
        selection=stagefolder/'selection.json'
        if selection.exists():
            saved=read(selection);quartets=np.asarray(saved['quartets'],int);metadata=saved['metadata']
        else:
            if variant=='adaptive':
                trees=[prediction['tree'],*prediction['ties'],*prediction['elite_trees']]
                quartets,metadata=select_completion(evidence,trees,budget=budget,seed=611061+stage)
            elif variant=='random':
                ref=read(Path(reference)/f'stage_{stage+1}/selection.json')['quartets']
                quartets=random_completion(evidence,ref,seed=611064+stage)
                metadata=dict(selection='uniform matched added count and outgroup proportion',added=len(quartets))
            else:raise ValueError(variant)
            dump(selection,dict(quartets=quartets,metadata=metadata))
        if not len(quartets):break
        values,emeta=provider.fetch(quartets)
        scorer.append(quartets,values);evidence=scorer.evidence
        ranked=sorted(scorer.cache,key=lambda t:(-scorer.cache[t],str(t)))
        continued=diversity_starts([ranked[0],prediction['tree'],*ranked[:24]],limit=5)
        prediction,scorer=search(evidence,continued,scorer=scorer,rounds=32)
        trace.append(dict(stage=stage+1,panels=len(evidence.quartets),selection=metadata,evidence=emeta,
                          search_seconds=prediction['seconds'],ties=len(prediction['ties'])))
        dump(stagefolder/'prediction.json',prediction)
        dump(folder/'checkpoint.json',dict(stage=stage+1,completed=True,panels=len(evidence.quartets)))
    result=dict(**prediction,variant=variant,initial_search_seconds=initial_seconds,stages=trace,
                incremental_seconds=time.perf_counter()-start,initial_panels=len(base_evidence.quartets),
                final_panels=len(evidence.quartets),calibration_distance=calibration,
                tree_string=newick(prediction['tree'],[f'p{i}' for i in range(evidence.n)])+';')
    dump(final,result)
    return result


def development_one(name,variant):
    target=OUT/'development'/name/variant/'result.json'
    if target.exists():return read(target)
    source=BASE/'cases'/name
    with np.load(source/'input.npz') as z:dna=z['dna']
    evidence,meta,calibration=initialize(dna,target.parent,source/'regional_evidence')
    old=read(source/'region.prediction.json');pair=read(source/'fast.prediction.json')['backbone']['history']['tree']
    starts=[canonical(pair),*distance_starts(bridge.distances(dna))]
    if variant=='fixed':
        result,_=search(evidence,starts,rounds=20)
        result.update(incremental_seconds=result['seconds'],final_panels=len(evidence.quartets))
    else:
        result=run_variant(dna,evidence,calibration,starts,target.parent,variant=variant,
            reference=target.parent.parent/'adaptive')
    dump(target.parent/'committed_prediction.json',result)
    truth=read(source/'truth.json')['tree'];metrics=bridge.evaluate(result,truth,dna.shape[1])
    row=dict(name=name,variant=variant,**metrics,old_metrics=bridge.evaluate(old,truth,dna.shape[1]),
        old_search_seconds=old['seconds'],new_compute_seconds=result['incremental_seconds'],
        final_panels=result['final_panels'],ties=len(result['ties']),score=result['score'])
    dump(target,row);print(json.dumps(row),flush=True);return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',default='n24_moderate_r00')
    p.add_argument('--variant',choices=('fixed','adaptive','random'),default='fixed')
    args=p.parse_args();threadpool_limits(1);development_one(args.case,args.variant)


if __name__=='__main__':main()
