"""Small mechanistic pulse check, separate from the frozen tree confirmation.

Pulse candidates simulate actual lineage transfer, not mixture of species-tree
sequence distributions. Sister-tip exchangeability integrates the two possible
endpoints within the sister pair; event direction is not an output here.
"""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import argparse,json,sys,time
import numpy as np
import msprime
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from model import Config,Library,demography,tree_arrays,pure_posterior,posterior_predictive,join_rate_models
from study import dump,generate,evaluate
from radiation_phylo.migration_field import partial_patterns as pp


class PulseLibrary(Library):
    def __init__(self,config=Config(),cache=None):
        self.config=config
        rows=[(a,g,o,frac,direction) for a in config.terminal for g in config.internal
              if g>0 for o in config.outer for frac in (.15,.4) for direction in ('ac','ca')]
        signature=sha256((json.dumps(config.__dict__,sort_keys=True)+Path(__file__).read_text()).encode()).hexdigest()
        path=Path(cache)/(signature[:20]+'.npz') if cache else None
        self.geometries=[r[:3] for r in rows]
        self.parameters=rows
        if path and path.exists():
            with np.load(path,allow_pickle=False) as z:self.children,self.times=z['children'],z['times']
        else:
            values=[]
            for i,(a,g,o,frac,direction) in enumerate(rows):
                d=demography(a,g,o)
                source,dest=('A','C') if direction=='ac' else ('C','A')
                d.add_mass_migration(time=.5*a,source=source,dest=dest,proportion=frac)
                d.sort_events()
                values.append(tree_arrays(d,config.genealogies,config.seed+i*113))
            self.children=np.array([r[0] for r in values]);self.times=np.array([r[1] for r in values])
            if path:
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,children=self.children,times=self.times)
        self.signature=signature


def high_information(seed,pulse):
    rng=np.random.default_rng(seed)
    terminal=float(rng.uniform(.25,1.2));gap=float(rng.uniform(.18,.6));outer=float(rng.uniform(1.,2.2))
    mu=float(rng.uniform(.0002,.0006));d=demography(terminal,gap,outer)
    if pulse:
        d.add_mass_migration(time=.4*terminal,source='A',dest='C',proportion=.3);d.sort_events()
    chars=[]
    for ts in msprime.sim_ancestry(samples=[msprime.SampleSet(1,p,ploidy=1) for p in ('A','B','C','O')],
            demography=d,sequence_length=500,recombination_rate=0,num_replicates=192,
            random_seed=int(rng.integers(1,2**31-1))):
        mt=msprime.sim_mutations(ts,rate=mu,model=msprime.JC69(),random_seed=int(rng.integers(1,2**31-1)))
        a=np.zeros((4,500),np.uint8)
        for v in mt.variants():a[:,int(v.site.position)]=np.array(['ACGT'.index(x) for x in v.alleles])[v.genotypes]
        chars.append(a)
    perm=[*rng.permutation(3),3];truth=[{0,1},{0,2},{1,2}].index({perm.index(0),perm.index(1)})
    return np.array(chars)[:,perm],truth,dict(terminal=terminal,internal=gap,outer=outer,mutation=mu,pulse=.3 if pulse else 0)


def one(name,rep,args):
    threadpool_limits(1);out=ROOT/args['out']/args['phase']/f'{name}.{rep:03d}'
    if (out/'result.json').exists():return json.loads((out/'result.json').read_text())
    start=time.perf_counter();names=['weak_tree','weak_pulse','informative_tree','informative_pulse']
    seed=args['seed']+names.index(name)*10000+rep
    if name.startswith('informative'):x,truth,history=high_information(seed,name.endswith('pulse'))
    else:x,truth,history=generate('pulse' if name.endswith('pulse') else 'rapid',seed)
    counts=pp.pattern_counts(x);order=np.random.default_rng(seed+333).permutation(len(x));cut=2*len(x)//3
    train,test=order[:cut],order[cut:]
    config=Config(genealogies=args['genealogies'],seed=args['bank_seed'])
    pure=Library(config,cache=ROOT/args['out']/'library')
    pulse=PulseLibrary(config,cache=ROOT/args['out']/'pulse_library')
    pure_e,_,_=pure.emissions(counts,train,rate_heterogeneity=True)
    pulse_e,_,_=pulse.emissions(counts,train,rate_heterogeneity=True)
    a=posterior_predictive(pure_e,train,test);b=posterior_predictive(pulse_e,train,test)
    delta=b-a;se=float(delta.std(ddof=1)/np.sqrt(len(delta)))
    selected=bool(delta.mean()>2*se)
    pure_support=pure_posterior(pure_e);pulse_support=pure_posterior(pulse_e)
    result=dict(name=name,replicate=rep,seed=seed,truth=truth,history_for_scoring_only=history,
        pulse_selected=selected,delta_mean=float(delta.mean()),delta_se=se,
        scores=dict(pure=evaluate(pure_support,truth),pulse=evaluate(pulse_support,truth),
                    selected=evaluate(pulse_support if selected else pure_support,truth)),
        supports=dict(pure=pure_support,pulse=pulse_support),seconds=time.perf_counter()-start)
    dump(out/'result.json',result)
    np.savez_compressed(out/'input.npz',chars=x,counts=counts,train=train,test=test)
    np.savez_compressed(out/'emissions.npz',pure=pure_e,pulse=pulse_e)
    print(name,rep,'selected',selected,'correct',[v['correct'] for v in result['scores'].values()],
          's',round(result['seconds'],1),flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--phase',default='pulse_mechanism');p.add_argument('--seed',type=int,default=1061103000)
    p.add_argument('--bank-seed',type=int,default=1061101);p.add_argument('--genealogies',type=int,default=256)
    p.add_argument('--replicates',type=int,default=24);p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();out=ROOT/a.out
    dump(out/a.phase/'protocol.json',dict(**vars(a),
        population_parameters='Unknown coalescent geometry and mutation scale, integrated as in tree model',
        event_grid='Native sister pair exchangeable; non-sister pulse in both directions; fraction .15/.4; time .5 terminal',
        generation='Pulse fractions .25 weak/.3 informative, event time .45/.4 terminal; no exact grid match',
        objectives='Native relationship recovery and heldout pulse selection, with pure-tree false positives',
        status='mechanism feasibility experiment, not new-method performance confirmation',
        sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}))
    config=Config(genealogies=a.genealogies,seed=a.bank_seed)
    Library(config,cache=out/'library');PulseLibrary(config,cache=out/'pulse_library')
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,n,r,vars(a)) for n in ['weak_tree','weak_pulse','informative_tree','informative_pulse']
              for r in range(a.replicates)]
        for job in as_completed(jobs):rows.append(job.result())
    summary=[]
    for name in sorted(set(r['name'] for r in rows)):
        group=[r for r in rows if r['name']==name]
        summary.append(dict(name=name,n=len(group),pulse_selected=sum(r['pulse_selected'] for r in group),
            accuracy={m:float(np.mean([r['scores'][m]['correct'] for r in group])) for m in ['pure','pulse','selected']}))
    dump(out/a.phase/'summary.json',dict(summary=summary,cases=rows))


if __name__=='__main__':main()
