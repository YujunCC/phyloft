"""Finite-budget relationship-recovery experiment and public Heliconius pilot."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from itertools import combinations
from io import StringIO
from hashlib import sha256
import argparse
import json
import re
import sys
import tarfile
import time
import numpy as np
import msprime
from scipy.special import logsumexp
from Bio import SeqIO
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).parent)]
from model import Config, Library, demography, infer, pure_posterior, distance_support, join_rate_models
from radiation_phylo.migration_field import partial_patterns as pp

SCENARIOS = ('rapid', 'moderate', 'pulse', 'missing', 'few_long', 'rate_heterogeneity')


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode), encoding='utf8')


def generate(scenario, seed):
    rng = np.random.default_rng(seed)
    terminal = float(rng.uniform(.2, 1.4))
    gap = float(rng.uniform(.06, .18) if scenario in ('rapid', 'pulse') else rng.uniform(.3, .75))
    outer = float(rng.uniform(1.1, 2.1))
    mu = float(np.exp(rng.uniform(np.log(.00012), np.log(.0006))))
    d = demography(terminal, gap, outer)
    if scenario == 'pulse':
        d.add_mass_migration(time=.45*terminal, source='A', dest='C', proportion=.25)
        d.sort_events()
    loci, length = (8, 1500) if scenario == 'few_long' else (48, 250)
    arrays = []
    for ts in msprime.sim_ancestry(
        samples=[msprime.SampleSet(1,p,ploidy=1) for p in ('A','B','C','O')],
        demography=d, sequence_length=length, recombination_rate=0,
        num_replicates=loci, random_seed=int(rng.integers(1, 2**31-1))):
        rate = mu * (np.exp(rng.normal(-.32, .8)) if scenario == 'rate_heterogeneity' else 1.)
        mt = msprime.sim_mutations(ts, rate=rate, model=msprime.JC69(),
                                  random_seed=int(rng.integers(1, 2**31-1)))
        a = np.zeros((4, length), np.uint8)
        for v in mt.variants():
            a[:,int(v.site.position)] = np.array(['ACGT'.index(b) for b in v.alleles],np.uint8)[v.genotypes]
        if scenario == 'missing':
            a[rng.random(4)<.12] = 4
            a[rng.random(a.shape)<.08] = 4
        arrays.append(a)
    permutation = [*rng.permutation(3), 3]
    truth_pair = {permutation.index(0), permutation.index(1)}
    truth = [{0,1}, {0,2}, {1,2}].index(truth_pair)
    return np.array(arrays)[:,permutation], truth, dict(
        terminal=terminal, internal=gap, outer=outer, mutation=mu,
        pulse=.25 if scenario=='pulse' else 0., permutation=permutation)


def evaluate(support, truth, probability=True):
    p = np.asarray(support)
    tied = np.isclose(p, p.max(), atol=1e-9, rtol=0)
    return dict(correct=float(tied[truth]/tied.sum()),
                true_log_weight=float(np.log(max(p[truth],1e-300))) if probability else None,
                confidence=float(p.max()) if probability else None, best=int(p.argmax()))


def one(scenario, rep, options):
    threadpool_limits(1)
    out = ROOT/options['out']/options['phase']/f'{scenario}.{rep:03d}'
    if (out/'result.json').exists():
        return json.loads((out/'result.json').read_text(encoding='utf8'))
    start = time.perf_counter()
    seed = options['seed'] + 10000*SCENARIOS.index(scenario) + rep
    chars, truth, history = generate(scenario, seed)
    c = pp.pattern_counts(chars)
    order = np.random.default_rng(seed+901).permutation(len(c))
    cut = max(3, len(c)*2//3)
    train, test = order[:cut], order[cut:]
    lib = Library(Config(genealogies=options['genealogies'], seed=options['bank_seed']),
                  cache=ROOT/options['out']/'library')
    linked, sitewise, coordinates = lib.emissions(c, train)
    fitted = infer(linked, train, test)
    supports = dict(concatenated_NJ=distance_support(c),
                    locus_NJ_vote=distance_support(c, True),
                    site_marginal=pure_posterior(sitewise),
                    linked_MSC=np.array(fitted['pure_support']),
                    linked_mixture=np.array(fitted['selected_support']))
    if options['rates']:
        hetero, _, _ = lib.emissions(c,train,rate_heterogeneity=True)
        joint=join_rate_models(linked,hetero)
        rate_fit=infer(joint,train,test)
        supports['rate_linked_MSC']=np.array(rate_fit['pure_support'])
        supports['rate_linked_mixture']=np.array(rate_fit['selected_support'])
    else:hetero=None;rate_fit=None
    result = dict(scenario=scenario, replicate=rep, seed=seed, truth=truth,
                  scores={m:evaluate(p, truth, not m.endswith('NJ') and m!='locus_NJ_vote') for m,p in supports.items()},
                  supports=supports, fitted=fitted, library=lib.signature,
                  rate_fitted=rate_fit,
                  simulated_history_for_scoring_only=history,
                  seconds=time.perf_counter()-start,
                  variable_sites=int(c[:,pp.VARIABLE].sum()))
    dump(out/'result.json', result)
    np.savez_compressed(out/'input.npz', chars=chars, counts=c, train=train, test=test)
    values=dict(linked=linked,sitewise=sitewise,coordinates=coordinates)
    if hetero is not None:values['heterogeneous']=hetero
    np.savez_compressed(out/'emissions.npz',**values)
    print(scenario, rep, [(m,round(v['correct'],2)) for m,v in result['scores'].items()],
          'sec',round(result['seconds'],1),flush=True)
    return result


def summarize(rows):
    result=[]
    for scenario in SCENARIOS:
        group=[r for r in rows if r['scenario']==scenario]
        if not group: continue
        result.append(dict(scenario=scenario, n=len(group),
            methods={m:dict(accuracy=float(np.mean([r['scores'][m]['correct'] for r in group])),
                           log_weight=float(np.mean([r['scores'][m]['true_log_weight'] for r in group]))
                                      if group[0]['scores'][m]['true_log_weight'] is not None else None,
                           high_confidence_errors=sum(r['scores'][m]['confidence']>.95
                                                      and r['scores'][m]['correct']==0 for r in group)
                                      if group[0]['scores'][m]['confidence'] is not None else None)
                     for m in group[0]['scores']},
            mixtures_selected=sum(r['fitted']['mixture_selected'] for r in group),
            mean_variable_sites=float(np.mean([r['variable_sites'] for r in group]))))
    return result


def prepare_public(out, per_chromosome=10):
    archive=ROOT/'data/public/v8/eratoClade.phyloNetFastas.tar.gz'
    rng=np.random.default_rng(831102)
    chosen=[]; taxa=None; used={}
    with tarfile.open(archive) as t:
        members=[m for m in t.getmembers() if m.isfile() and m.size>3000 and m.name.endswith('.fa')]
        rng.shuffle(members)
        for m in members:
            match=re.search(r'chr(\d+)_',m.name)
            if not match: continue
            chromosome=int(match[1])
            if used.get(chromosome,0)>=per_chromosome: continue
            records=list(SeqIO.parse(StringIO(t.extractfile(m).read().decode()),'fasta'))
            names=sorted(r.id for r in records)
            if len(names)!=7 or 'Etal' not in names or len({len(r.seq) for r in records})!=1:continue
            if taxa is not None and names!=taxa:continue
            seq={r.id:str(r.seq).upper() for r in records}
            length=len(records[0].seq)
            if length<500:continue
            start=int(rng.integers(length-500+1))
            letters=np.array([list(seq[n][start:start+500]) for n in names])
            x=np.full(letters.shape,4,np.uint8)
            for k,b in enumerate('ACGT'):x[letters==b]=k
            if (x<4).mean(1).min()<.9:continue
            used[chromosome]=used.get(chromosome,0)+1;taxa=names
            chosen.append(dict(member=m.name,chromosome=chromosome,column_start=start,chars=x))
    chosen.sort(key=lambda r:(r['chromosome'],r['member']))
    chars=np.array([r['chars'] for r in chosen]);chrom=np.array([r['chromosome'] for r in chosen])
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'input.npz',chars=chars,chromosome=chrom,taxa=np.array(taxa))
    dump(out/'inputs.json',dict(archive=str(archive.relative_to(ROOT)),sha256=sha256(archive.read_bytes()).hexdigest(),
        source_doi='10.5061/dryad.b7bj832',taxa=taxa,regions=len(chosen),per_chromosome=used,
        sampling='fixed seed; random continuous 500 columns per eligible gene; at most one fragment per gene',
        scope='Genes may be linked within chromosomes. Chromosomes, not genes, are split/bootstrapped.',
        entries=[{k:v for k,v in r.items() if k!='chars'} for r in chosen]))


def public_one(triple, options):
    threadpool_limits(1); start=time.perf_counter()
    out=ROOT/options['out']/'heliconius'
    folder=out/('rate_triple_' if options['rates'] else 'triple_')
    folder=folder.parent/(folder.name+''.join(map(str,triple)))
    if (folder/'result.json').exists():
        return json.loads((folder/'result.json').read_text(encoding='utf8'))
    with np.load(out/'input.npz',allow_pickle=False) as z:
        taxa=z['taxa'].tolist(); chrom=z['chromosome']; chars=z['chars']
    ingroup=[i for i,n in enumerate(taxa) if n!='Etal']; ids=[ingroup[i] for i in triple]+[taxa.index('Etal')]
    c=pp.pattern_counts(chars[:,ids])
    # Chromosome parity fixed without inspecting sequences or taxonomy.
    train=np.flatnonzero(chrom%2==0); test=np.flatnonzero(chrom%2==1)
    lib=Library(Config(genealogies=options['genealogies'],seed=options['bank_seed']),
                cache=ROOT/options['out']/'library')
    linked,sitewise,coordinates=lib.emissions(c,train)
    if options['rates']:
        hetero,_,_=lib.emissions(c,train,rate_heterogeneity=True)
        evidence=join_rate_models(linked,hetero)
    else:evidence=linked;hetero=None
    result=infer(evidence,train,test)
    # Validate mixture preference using chromosome blocks instead of pseudo-replicate genes.
    delta=np.array(result['predictive_delta'])
    chromosome_delta=np.array([delta[chrom[test]==ch].sum() for ch in sorted(set(chrom[test]))])
    se=float(chromosome_delta.std(ddof=1)/np.sqrt(len(chromosome_delta)))
    selected=bool(chromosome_delta.mean()>2*se)
    result.update(mixture_selected=selected,
                  selected_support=result['mixture_mass'] if selected else result['pure_support'],
                  heldout_chromosome_delta=chromosome_delta.tolist(),
                  heldout_chromosome_delta_mean=float(chromosome_delta.mean()),
                  heldout_chromosome_delta_se=se)
    result.update(taxa=[taxa[i] for i in ids], triple=list(triple),
                  baselines=dict(concatenated_NJ=distance_support(c).tolist(),
                                 locus_NJ_vote=distance_support(c,True).tolist(),
                                 site_marginal=pure_posterior(sitewise).tolist()),
                  train_regions=len(train), test_regions=len(test),
                  variable_sites=int(c[:,pp.VARIABLE].sum()),seconds=time.perf_counter()-start)
    dump(folder/'result.json',result)
    values=dict(linked=linked,sitewise=sitewise,coordinates=coordinates,
                counts=c,chromosome=chrom,train=train,test=test)
    if hetero is not None:values['heterogeneous']=hetero
    np.savez_compressed(folder/'emissions.npz',**values)
    print('Heliconius',[taxa[i] for i in ids], 'mixture',selected,'sec',round(result['seconds'],1),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--phase',default='development')
    p.add_argument('--seed',type=int,default=831103000)
    p.add_argument('--bank-seed',type=int,default=831101)
    p.add_argument('--genealogies',type=int,default=256)
    p.add_argument('--replicates',type=int,default=12)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--public',action='store_true')
    p.add_argument('--rates',action='store_true')
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=SCENARIOS)
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    protocol=dict(**vars(a),model=as_config(a),
        source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')},
        primary='Correct three-ingroup sister relationship, per independent simulated dataset; ties fractional',
        nuisance='terminal/internal/outgroup separation and mutation scale unknown; coalescent grid integrated',
        biological_scope='local rooted three-ingroup histories with an explicit outgroup; no taxonomy groups fit',
        mixture='two local species-history components with the same nuisance geometry, not directed gene flow',
        selection='train two thirds of loci, heldout predictive improvement > 2 SE to enable mixture',
        status='development pilot; no significance claim from development seeds')
    dump(out/a.phase/'protocol.json',protocol)
    # Build once before concurrent readers to avoid a cache write race.
    Library(Config(genealogies=a.genealogies,seed=a.bank_seed),cache=out/'library')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.public:
            prepare_public(out/'heliconius')
            jobs=[pool.submit(public_one,t,vars(a)) for t in combinations(range(6),3)]
        else:
            jobs=[pool.submit(one,s,r,vars(a)) for s in a.scenarios for r in range(a.replicates)]
        rows=[j.result() for j in as_completed(jobs)]
    dump(out/(('heliconius/rate_summary.json' if a.rates else 'heliconius/summary.json') if a.public else a.phase+'/summary.json'),
         dict(cases=rows,summary=None if a.public else summarize(rows)))


def as_config(a):
    from dataclasses import asdict
    return asdict(Config(genealogies=a.genealogies,seed=a.bank_seed))


if __name__=='__main__':main()
