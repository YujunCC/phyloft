"""Untuned model-misspecification tests for the local-history prototype."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import argparse,json,sys,time
import numpy as np
import msprime
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from model import Config,demography,infer,join_rate_models,distance_support
from quadrature import QuadratureLibrary
from study import dump,evaluate
from radiation_phylo.migration_field import partial_patterns as pp

SCENARIOS=('ancestral_Ne','within_region_recombination','HKY_composition')


def generate(name,seed):
    rng=np.random.default_rng(seed)
    terminal=float(rng.uniform(.2,1.4));gap=float(rng.uniform(.3,.75));outer=float(rng.uniform(1.1,2.1))
    mu=float(np.exp(rng.uniform(np.log(.00012),np.log(.0006))))
    d=demography(terminal,gap,outer)
    if name=='ancestral_Ne':
        for pop in ('AB','ABC','ROOT'):d[pop].initial_size=float(.5*np.exp(rng.normal(0,.8)))
    rec=.001 if name=='within_region_recombination' else 0.
    mutation=msprime.HKY(kappa=5.,equilibrium_frequencies=[.4,.1,.1,.4]) if name=='HKY_composition' else msprime.JC69()
    rows=[];segments=[]
    for ts in msprime.sim_ancestry(samples=[msprime.SampleSet(1,p,ploidy=1) for p in ('A','B','C','O')],
            demography=d,sequence_length=250,recombination_rate=rec,num_replicates=48,
            random_seed=int(rng.integers(1,2**31-1))):
        mt=msprime.sim_mutations(ts,rate=mu,model=mutation,random_seed=int(rng.integers(1,2**31-1)))
        # Assign invariant roots from equilibrium. JC equality-pattern results
        # are unchanged; HKY export also retains ordinary base composition.
        eq=np.array([.4,.1,.1,.4]) if name=='HKY_composition' else np.full(4,.25)
        a=np.tile(rng.choice(4,250,p=eq),(4,1)).astype(np.uint8)
        for v in mt.variants():a[:,int(v.site.position)]=np.array(['ACGT'.index(b) for b in v.alleles])[v.genotypes]
        rows.append(a);segments.append(ts.num_trees)
    perm=[*rng.permutation(3),3];truth=[{0,1},{0,2},{1,2}].index({perm.index(0),perm.index(1)})
    return np.array(rows)[:,perm],truth,dict(demography=d.asdict(),mutation_rate=mu,
            recombination=rec,mean_local_trees=float(np.mean(segments)))


def one(name,rep,args):
    threadpool_limits(1);folder=ROOT/args['out']/'stress'/f'{name}.{rep:03d}'
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    start=time.perf_counter();seed=1171103000+SCENARIOS.index(name)*10000+rep
    chars,truth,history=generate(name,seed);counts=pp.pattern_counts(chars)
    order=np.random.default_rng(seed+129).permutation(len(chars));train,test=order[:32],order[32:]
    lib=QuadratureLibrary(Config(),order=3,cache=ROOT/args['out']/'quadrature/library')
    homo,_,_=lib.emissions(counts,train);hetero,_,_=lib.emissions(counts,train,True)
    result=infer(join_rate_models(homo,hetero),train,test)
    supports=dict(rate_linked_MSC=result['pure_support'],concatenated_NJ=distance_support(counts),
                  locus_NJ_vote=distance_support(counts,True))
    record=dict(scenario=name,replicate=rep,seed=seed,truth=truth,history_for_scoring_only=history,
        scores={m:evaluate(p,truth,m=='rate_linked_MSC') for m,p in supports.items()},
        supports=supports,fitted=result,seconds=time.perf_counter()-start)
    dump(folder/'result.json',record)
    np.savez_compressed(folder/'input.npz',chars=chars,counts=counts,train=train,test=test)
    print('stress',name,rep,record['scores'],flush=True);return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--replicates',type=int,default=60);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    out=ROOT/a.out
    dump(out/'stress/protocol.json',dict(**vars(a),scenarios=SCENARIOS,
        code_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')},
        status='untuned stress cases, design set after main confirmation; no method refit on these outcomes',
        scope='Pure population tree; ancestral-Ne heterogeneity, intra-region recombination, HKY+unequal bases'))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,n,r,vars(a)) for n in SCENARIOS for r in range(a.replicates)]
        rows=[j.result() for j in as_completed(jobs)]
    dump(out/'stress/summary.json',dict(cases=rows,
        summary=[dict(scenario=n,n=a.replicates,accuracy={m:float(np.mean([r['scores'][m]['correct'] for r in rows if r['scenario']==n]))
            for m in ['rate_linked_MSC','concatenated_NJ','locus_NJ_vote']}) for n in SCENARIOS]))


if __name__=='__main__':main()
