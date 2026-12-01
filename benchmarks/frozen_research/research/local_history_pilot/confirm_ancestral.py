"""Fresh-data confirmation of the targeted ancestral-size extension."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import argparse,json,sys
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(Path(__file__).parent)]
from stress import generate
from model import Config,pure_posterior,join_rate_models
from quadrature import QuadratureLibrary
from ancestral import AncestralLibrary,one as ancestral_one
from study import dump,evaluate
from radiation_phylo.migration_field import partial_patterns as pp


def one(name,rep,args):
    threadpool_limits(1);base=ROOT/args['out'];folder=base/'ancestral_confirmation'/f'{name}.{rep:03d}'
    if (folder/'result.json').exists():
        result=json.loads((folder/'result.json').read_text())
        if result.get('complete'):return result
    seed=1291103000+(10000 if name=='ancestral_Ne' else 0)+rep
    chars,truth,history=generate(name,seed);counts=pp.pattern_counts(chars)
    order=np.random.default_rng(seed+777).permutation(48);train,test=order[:32],order[32:]
    lib=QuadratureLibrary(Config(),order=3,cache=base/'quadrature/library')
    a,_,_=lib.emissions(counts,train);b,_,_=lib.emissions(counts,train,True)
    old=pure_posterior(join_rate_models(a,b))
    result=dict(scenario=name,replicate=rep,seed=seed,truth=truth,history_for_scoring_only=history,
                scores=dict(rate_linked_MSC=evaluate(old,truth)))
    dump(folder/'result.json',result)
    np.savez_compressed(folder/'input.npz',chars=chars,counts=counts,train=train,test=test)
    updated=ancestral_one(folder,args)
    result['scores'].update(updated['scores']);result['complete']=True
    result['ancestral_support']=updated['support'];result['common_support']=old
    dump(folder/'result.json',result)
    print('fresh_ancestral',name,rep,[v['correct'] for v in result['scores'].values()],flush=True)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/local_history_pilot_2026-10-31')
    p.add_argument('--replicates',type=int,default=120);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    base=ROOT/a.out
    dump(base/'ancestral_confirmation/protocol.json',dict(**vars(a),seed_base=1291103000,
        method='Fixed five ancestral-rate pairs and prior .5/.125/.125/.125/.125, deterministic order3',
        data='120 common ancestral-size controls and 120 independently varied ancestral-size datasets; 48x250bp JC69',
        primary='Native relationship correctness, new ancestral extension vs constant-ancestral-rate model and soft MSC control',
        source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}))
    # Both libraries must exist before workers read them. A source change can
    # invalidate the constant-size cache independently of the expanded cache.
    QuadratureLibrary(Config(),order=3,cache=base/'quadrature/library')
    AncestralLibrary(order=3,cache=base/'ancestral_library')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[pool.submit(one,n,r,vars(a)) for n in ('common_Ne','ancestral_Ne') for r in range(a.replicates)]
        rows=[j.result() for j in as_completed(jobs)]
    dump(base/'ancestral_confirmation/summary.json',dict(cases=rows,
        summary=[dict(scenario=n,n=a.replicates,accuracy={m:float(np.mean([r['scores'][m]['correct'] for r in rows if r['scenario']==n]))
            for m in ('rate_linked_MSC','ancestral_MSC')}) for n in ('common_Ne','ancestral_Ne')]))


if __name__=='__main__':main()
