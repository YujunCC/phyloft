"""Pilot: pool ancestral-scale evidence across compatible local relationships.

The sum over overlapping quartets is a tempered composite score, not a full
seven-tip likelihood. Tree coherence and shared nuisance structure are tested
separately. No true topology enters candidate scoring or hyperparameter choice.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import combinations
from io import StringIO
from hashlib import sha256
import argparse,json,sys,time
import numpy as np
import msprime
from Bio import Phylo
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from ancestral import AncestralLibrary,RATE_PRIOR
from study import dump
from radiation_phylo.migration_field import partial_patterns as pp
from radiation_phylo.robust_backbone import tree_bank,gene_tree_masks,tree_newick


def generate(name,seed):
    rng=np.random.default_rng(seed);alpha=float(np.exp(rng.uniform(np.log(.3),np.log(3.)))) if name=='variable' else 1.
    a=float(rng.uniform(.25,.55));g=float(rng.uniform(.15,.6));mu=float(rng.uniform(.00012,.0006))
    d=msprime.Demography()
    for p in ('A','B','C','D','E','F','O','AB','CD','EF','ABCD','IN','ROOT'):
        d.add_population(name=p,initial_size=.5/alpha if p in ('AB','CD','EF','ABCD','IN') else .5)
    for t,derived,ancestor in [(a,['A','B'],'AB'),(a*.9,['C','D'],'CD'),(a*1.1,['E','F'],'EF'),
        (a+g,['AB','CD'],'ABCD'),(a+2*g,['ABCD','EF'],'IN'),(a+2*g+1.4,['IN','O'],'ROOT')]:
        d.add_population_split(time=t,derived=derived,ancestral=ancestor)
    d.sort_events();rows=[]
    for ts in msprime.sim_ancestry(samples=[msprime.SampleSet(1,p,ploidy=1) for p in ('A','B','C','D','E','F','O')],
            demography=d,sequence_length=250,recombination_rate=0,num_replicates=48,
            random_seed=int(rng.integers(1,2**31-1))):
        mt=msprime.sim_mutations(ts,rate=mu,model=msprime.JC69(),random_seed=int(rng.integers(1,2**31-1)))
        x=np.tile(rng.integers(0,4,250),(7,1)).astype(np.uint8)
        for v in mt.variants():x[:,int(v.site.position)]=np.array(['ACGT'.index(b) for b in v.alleles])[v.genotypes]
        rows.append(x)
    order=[*rng.permutation(6),6];new={old:f'P{order.index(old)}' for old in range(7)}
    tree=f'(((({new[0]},{new[1]}),({new[2]},{new[3]})),({new[4]},{new[5]})),{new[6]});'
    return np.array(rows)[:,order],tree,dict(alpha=alpha,terminal=a,gap=g,mutation=mu)


def one(name,rep,args):
    threadpool_limits(1);out=ROOT/args['out']/'shared'/f'{name}.{rep:03d}'
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    start=time.perf_counter();seed=1351103000+(10000 if name=='variable' else 0)+rep
    chars,true_tree,history=generate(name,seed)
    bank=tree_bank(7,ROOT/'tmp/treebanks');labels=[f'P{i}' for i in range(7)]
    qlist=[(*q,6) for q in combinations(range(6),3)]
    qindex={tuple(q):i for i,q in enumerate(bank.quartets)};indices=[qindex[q] for q in qlist]
    restriction=bank.topologies[:,indices]
    lib=AncestralLibrary(order=3,cache=ROOT/args['out']/'ancestral_library')
    order=np.random.default_rng(seed+999).permutation(48);train=order[:32]
    local=[]
    for q in qlist:
        c=pp.pattern_counts(chars[:,q])
        a,_,_=lib.emissions(c,train);b,_,_=lib.emissions(c,train,True)
        e=np.concatenate([a,b]).sum(1).reshape(2,5,24,3,3)
        local.append(logsumexp(e,axis=(0,2,3))-np.log(2*24*3))
    local=np.array(local);prior=np.log(np.array(RATE_PRIOR));nq=len(qlist)
    choose=np.arange(nq)[None,:]
    fixed=local[:,0,:][choose,restriction].sum(1)/nq
    independent=logsumexp(local+prior[None,:,None],axis=1)[choose,restriction].sum(1)/nq
    by_rate=np.stack([local[:,r,:][choose,restriction].sum(1)/nq for r in range(5)],axis=1)
    shared=logsumexp(by_rate+prior[None,:],axis=1)
    # Ground truth is read below, after the scores for every candidate exist.
    masks=gene_tree_masks(Phylo.read(StringIO(true_tree),'newick'),labels)
    truth=np.flatnonzero(((masks[None]&(1<<bank.topologies))>0).all(1))
    if len(truth)!=1:raise ArithmeticError('Expected one exact reference tree')
    truth=int(truth[0]);true_splits=set(bank.splits[truth]);scores={}
    for method,values in [('constant_ancestor',fixed),('independent_ancestor',independent),('shared_ancestor',shared)]:
        ties=np.flatnonzero(np.isclose(values,values.max(),atol=1e-8,rtol=0))
        scores[method]=dict(whole_tree=float(np.mean(ties==truth)),
            branch_accuracy=float(np.mean([len(set(bank.splits[i])&true_splits)/4 for i in ties])),
            quartet_accuracy=float(np.mean(bank.topologies[ties]==bank.topologies[truth])),
            tree=tree_newick(bank,int(ties[0]),labels),ties=len(ties))
    r=dict(name=name,replicate=rep,seed=seed,scores=scores,truth_tree=true_tree,
        true_history_for_scoring_only=history,seconds=time.perf_counter()-start,
        question='Does shared ancestral scale help beyond a coherent tree assembled from independent local evidence?',
        score_scope='1/20 tempered overlapping-quartet composite score, point relation recovery only')
    dump(out/'result.json',r)
    np.savez_compressed(out/'input.npz',chars=chars,local_scores=local)
    print('shared',name,rep,{m:round(v['branch_accuracy'],3) for m,v in scores.items()},'sec',round(r['seconds'],1),flush=True)
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--replicates',type=int,default=24);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    out=ROOT/a.out
    dump(out/'shared/protocol.json',dict(**vars(a),
        design='Six ingroup populations plus explicit outgroup, 48x250bp; unknown tree among all 945 candidates',
        model='20 overlapping local likelihoods, each integrates geometry; one ancestral-scale class can be shared',
        temperature='fixed 1/20 for shared composite score; no posterior confidence claims',
        role='Exploratory hypothesis test after independent-local ancestral-size extension failed confirmation',
        source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}))
    AncestralLibrary(order=3,cache=out/'ancestral_library');tree_bank(7,ROOT/'tmp/treebanks')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,n,r,vars(a)) for n in ('constant','variable') for r in range(a.replicates)]
        rows=[j.result() for j in as_completed(jobs)]
    dump(out/'shared/summary.json',dict(cases=rows,summary=[dict(name=n,n=a.replicates,
        metrics={m:{k:float(np.mean([r['scores'][m][k] for r in rows if r['name']==n]))
                   for k in ('whole_tree','branch_accuracy','quartet_accuracy')}
                 for m in ('constant_ancestor','independent_ancestor','shared_ancestor')}) for n in ('constant','variable')]))


if __name__=='__main__':main()
