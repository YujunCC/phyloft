"""Combine linked-region evidence with scalable whole-study topology search."""
from pathlib import Path
from io import StringIO
from itertools import combinations
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
from Bio import Phylo
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

CODE_ROOT = Path(__file__).resolve().parents[2]
ROOT = CODE_ROOT.parent.parent.parent if CODE_ROOT.name=='source_snapshot' else CODE_ROOT
sys.path[:0] = [str(CODE_ROOT/'src'),str(CODE_ROOT/'research/local_history_pilot'),str(CODE_ROOT/'research/fast_comparison')]
from coherent import AGES, CoherentLibrary
from complete_quartets import InternalLibrary
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.regional_backbone import (QuartetEvidence, restriction_codes,
    search_backbone, distance_starts, select_quartets, root_on_outgroup)
from radiation_phylo.robust_backbone import tree_bank
from radiation_phylo.coherent_history import canonical, leaves, newick
from radiation_phylo.study_history import SparseContactObjective, source_distances
from radiation_phylo.partitioned_contact import PartitionedCountData, fit_partitioned_tree
from radiation_phylo.population_contact_fit import starting_chart
from radiation_phylo.multiscale_contact import restore_history

spec = importlib.util.spec_from_file_location('bridge_common',CODE_ROOT/'research/fast_comparison/suite.py')
common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
dump = common.atomic_json; read = common.read
OUT = Path(os.environ.get('RADIATION_FAST_COMPARE_OUT',str(ROOT/'results/regional_fast_bridge_2026-11-06')))
OLD = ROOT/'results/coherent_history_2026-10-31/complete_confirmation'
WEAK = ROOT/'results/weak_signal_comparison_2026-11-06'


def parse_tree(text, n):
    t = Phylo.read(StringIO(text),'newick')
    t.root_with_outgroup(next(v for v in t.get_terminals() if int(v.name[1:])==n-1))
    def visit(c):
        return int(c.name[1:]) if c.is_terminal() else canonical(tuple(visit(v) for v in c.clades))
    return visit(t.root)


def local_prior():
    ages = np.array(AGES); size = len(ages)
    widths = np.diff(np.r_[0.,(ages[1:]+ages[:-1])/2,1.])
    prior = np.log(widths[:,None]*widths[None,:])
    prior[np.tril_indices(size,-1)] = -np.inf
    return prior-logsumexp(prior)


def cached_evidence(folder):
    """Load local sufficient likelihoods, never a saved best-tree candidate."""
    bank = tree_bank(7,ROOT/'tmp/treebanks')
    anchored = [i for i,q in enumerate(bank.quartets) if 6 in q]
    internal = [i for i,q in enumerate(bank.quartets) if 6 not in q]
    with np.load(folder/'fields.npz') as z:
        values = logsumexp(z['fields']+local_prior()[None,None,:,:,None],axis=(0,2,3))-np.log(9)
    loge = np.empty((35,3)); loge[anchored] = values
    with np.load(folder/'complete_quartets/evidence.npz') as z:
        loge[internal] = logsumexp(z['evidence'],axis=1)-np.log(5)
    return QuartetEvidence(7,bank.quartets,loge,6)


def distances(dna):
    data = PartitionedCountData.from_partitions([(a,) for a in dna],rate_groups=[(0,)]*len(dna))
    return source_distances(data)


def evaluate(prediction, truth, n):
    wanted = common.newick_splits(truth,n)
    metrics = [common.tree_metrics(common.newick_splits(newick(t,[f'p{i}' for i in range(n)])+';',n),wanted)
        for t in prediction['ties']]
    return dict(split_f1=float(np.mean([v['split_f1'] for v in metrics])),
        exact_tree=float(np.mean([v['exact_tree'] for v in metrics])))


def replay_one(name):
    target = OUT/'replay'/name/'result.json'
    if target.exists():
        return read(target)
    folder = OLD/name; evidence = cached_evidence(folder)
    with np.load(folder/'input.npz') as z:
        dna = z['chars']
    fast = read(WEAK/'cases'/name/'fast.prediction.json')['backbone']
    pair_tree = canonical(fast['history']['tree'])
    starts = [pair_tree,*distance_starts(distances(dna))]
    result = search_backbone(evidence,starts)
    # Oracle enumeration checks search only, using exactly the same local score.
    # These candidates and the true tree never enter the search procedure.
    bank = tree_bank(7,ROOT/'tmp/treebanks')
    oracle = evidence.centered[np.arange(35)[None,:],bank.topologies].sum(1)
    old = np.load(folder/'complete_quartets/candidate_scores.npz')['all_quartets_root_averaged']
    error = float(np.max(abs((oracle-oracle.max())-(old-old.max()))))
    if error > 1e-7:
        raise ArithmeticError('Loaded local potentials disagree with old integrated scores')
    truth = read(WEAK/'cases'/name/'truth.json')['tree']
    metrics = evaluate(result,truth,7)
    row = dict(name=name,scenario=name.split('.')[0],**result,**metrics,
        oracle_gap=float(oracle.max()-result['score']),local_score_reconstruction_error=error,
        old_f1=read(folder/'complete_quartets/result.json')['scores']['all_quartets_root_averaged']['branch_accuracy'],
        evidence='historical cached linked-region likelihoods',
        prediction_tree=newick(result['tree'],[f'p{i}' for i in range(7)])+';')
    dump(target,row)
    print('replay',name,metrics,'gap',row['oracle_gap'],'seconds',round(row['seconds'],3),flush=True)
    return row


def diagnose_one(name):
    """Diagnostic refits distinguish pair-score misspecification from search loss."""
    target = OUT/'diagnosis'/name/'result.json'
    if target.exists():
        return read(target)
    with np.load(OLD/name/'input.npz') as z:
        dna = z['chars']
    data = PartitionedCountData.from_partitions([(a,) for a in dna],rate_groups=[(0,)]*len(dna))
    objective = SparseContactObjective(data,np.arange(7),quadrature=48)
    fast = read(WEAK/'cases'/name/'fast.prediction.json')['backbone']
    current, _ = restore_history(fast['history'])
    region = canonical(read(OUT/'replay'/name/'result.json')['tree'])
    truth = parse_tree(read(OLD/name/'input.json')['true_tree'],7)
    fits = {}
    for label,tree in [('fast',current.tree),('regional',region),('truth_diagnostic_only',truth)]:
        chart,rates = starting_chart(data,np.arange(7),tree)
        fit = fit_partitioned_tree(objective,chart,rates,maxiter=200,fit_sigma=False)
        fits[label] = dict(score=fit['score'],success=fit.get('success'),rates=fit['rates'],
                           tree=tree)
    if fits['fast']['score']<fast['score']:
        fits['fast']['score']=fast['score']
    row = dict(name=name,scenario=name.split('.')[0],fits=fits,
        interpretation='True topology used only here, after prediction, to diagnose the pair scoring objective')
    dump(target,row); print('diagnosis',name,{k:round(v['score'],5) for k,v in fits.items()},flush=True)
    return row


def raw_evidence(dna, folder, *, budget=128):
    """Build potentials from sequence patterns, checkpointing each local panel."""
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    n = dna.shape[1]; qlist = select_quartets(n,budget=budget,outgroup=n-1)
    signature=dict(dna=common.sha256(np.ascontiguousarray(dna).tobytes()).hexdigest(),budget=budget,
                   quartets=qlist.tolist(),model='regional-bridge-1')
    protocol_path=folder/'protocol.json'
    if protocol_path.exists() and read(protocol_path)!=signature:
        raise ValueError('DNA or evidence configuration changed on resume')
    if not protocol_path.exists():
        dump(protocol_path,signature)
    target = folder/'evidence.npz'; start = time.perf_counter()
    if target.exists():
        with np.load(target) as z:
            if not np.array_equal(z['quartets'],qlist):
                raise ValueError('Panel changed on resume')
            evidence = QuartetEvidence(n,qlist,z['log_evidence'],n-1)
        return evidence,read(folder/'evidence_metadata.json')
    anchored = np.flatnonzero(np.any(qlist==n-1,axis=1))
    internal = np.flatnonzero(np.all(qlist!=n-1,axis=1))
    loge = np.empty((len(qlist),3)); anchor_path=folder/'anchored.npz'
    if anchor_path.exists():
        with np.load(anchor_path) as z:
            loge[anchored] = z['values']
    elif len(anchored):
        counts = np.stack([pp.pattern_counts(dna[:,q]) for q in qlist[anchored]])
        library = CoherentLibrary(cache=ROOT/'tmp/regional_bridge_library')
        fields,metadata = library.fields(counts)
        loge[anchored] = logsumexp(fields+local_prior()[None,None,:,:,None],axis=(0,2,3))-np.log(9)
        np.savez_compressed(anchor_path,values=loge[anchored],quartets=qlist[anchored])
        dump(folder/'anchored_metadata.json',metadata)
        dump(folder/'checkpoint.json',dict(stage='anchor_complete',quartets=len(anchored),total=len(qlist)))
    library = None
    for j,index in enumerate(internal):
        q = qlist[index]; path=folder/('q_'+'_'.join(map(str,q))+'.npy')
        if path.exists():
            loge[index] = np.load(path)
        else:
            if library is None:
                library=InternalLibrary()
            values = library.evidence(pp.pattern_counts(dna[:,q]))
            loge[index] = logsumexp(values,axis=0)-np.log(5)
            temp=path.with_suffix('.part.npy');np.save(temp,loge[index]);temp.replace(path)
        dump(folder/'checkpoint.json',dict(stage='internal',finished=j+1,total=len(internal)))
    np.savez_compressed(target,quartets=qlist,log_evidence=loge)
    metadata=dict(seconds=time.perf_counter()-start,quartets=len(qlist),anchored=len(anchored),
        observations=n,regions=len(dna),cubature_order=3,budget=budget,
        model='linked region JC69 + MSC; local geometry integrated; compatible global topology',
        inference_input='DNA and designated outgroup only; one observation per supplied population')
    dump(folder/'evidence_metadata.json',metadata)
    return QuartetEvidence(n,qlist,loge,n-1),metadata


def summarize():
    rows=[read(p) for p in sorted((OUT/'replay').glob('*/result.json'))]
    summary=[]
    for condition in ('all','moderate','rapid','variable'):
        chosen=[r for r in rows if condition=='all' or r['scenario']==condition]
        if chosen:
            summary.append(dict(condition=condition,datasets=len(chosen),
                split_f1=float(np.mean([r['split_f1'] for r in chosen])),
                exact_tree=float(np.mean([r['exact_tree'] for r in chosen])),
                oracle_matches=sum(r['oracle_gap']<=1e-7 for r in chosen),
                mean_gain_over_exhaustive_old=float(np.mean([r['split_f1']-r['old_f1'] for r in chosen])),
                median_search_seconds=float(np.median([r['seconds'] for r in chosen]))))
    diag=[read(p) for p in sorted((OUT/'diagnosis').glob('*/result.json'))]
    diagnosis=dict(cases=len(diag),
        truth_pair_score_worse=sum(r['fits']['truth_diagnostic_only']['score']<r['fits']['fast']['score']-1e-5 for r in diag),
        regional_pair_score_better=sum(r['fits']['regional']['score']>r['fits']['fast']['score']+1e-5 for r in diag))
    dump(OUT/'replay_summary.json',dict(summary=summary,diagnosis=diagnosis,
        historical='Search transfer on existing 180 datasets; fresh confirmation required'))
    print(json.dumps(dict(summary=summary,diagnosis=diagnosis)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('replay','diagnose','raw-check','summary'))
    p.add_argument('--limit',type=int,default=60);args=p.parse_args();threadpool_limits(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='replay':
        for rep in range(args.limit):
            for condition in ('moderate','rapid','variable'):
                replay_one(f'{condition}.{rep:03}')
    elif args.mode=='diagnose':
        for rep in range(args.limit):
            for condition in ('moderate','rapid','variable'):
                diagnose_one(f'{condition}.{rep:03}')
    elif args.mode=='raw-check':
        with np.load(OLD/'moderate.000/input.npz') as z:
            dna=z['chars']
        evidence,meta=raw_evidence(dna,OUT/'raw_check',budget=128)
        old=cached_evidence(OLD/'moderate.000')
        error=float(np.max(abs((evidence.centered-old.centered))))
        dump(OUT/'raw_check/result.json',dict(max_potential_difference=error,**meta))
        if error>1e-7:
            raise ArithmeticError('Fresh sequence computation disagrees with historical potentials')
        print('Raw evidence reproduced',error,meta,flush=True)
    summarize()


if __name__=='__main__':
    main()
